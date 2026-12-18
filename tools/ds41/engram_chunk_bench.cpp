// Xenithium · ds41 prompt-chunk Engram host bench (c841). CPU + real tables only, no device, no SYCL.
//
// The 1M prompt read's Engram phase is the host side of layers 1 and 14: 24 hash ids per token and layer, 24 table rows (256 B fp8 + 8 B e8m0) gathered with
// model::RowReader's 8-thread pread pool, then scalar dequant to bf16 (engram_flow.hpp gather_emb), then an upload + wkv + gate on the card. The c831 1M profile
// (host exchange, per-phase drains, c749=0, 512-row chunks, engram = 0.097 ms/token) measured the synchronous path: ids + gather_emb on the calling thread, then
// q_.memcpy + q_.wait(). c841 moves the gather + dequant of BOTH Engram layers onto a helper thread at the call start (the token ids are known then), while the
// card computes layers 0 .. 13. This bench measures the host part on the real tables for a real token stream:
//   sync      ids + gather_emb layer 1 + ids + gather_emb layer 14 on the calling thread (what E::step does today; the 1M profile's serialized host work)
//   prefetch  ids on the calling thread (HashState::ids in engram_prefetch_start), then a helper thread gathers layer 1 then layer 14 into its own buffers;
//             reports when each layer's rows are ready and the wait the call would have with a given per-layer card time (--layer-ms; the chunk's ~867 ms /
//             40 backbone layers = 21.7 ms average, so layer 1 is needed at ~layer-ms and layer 14 at ~14 x layer-ms). The gather is the same gather_emb, so
//             the rows are bit-identical (checked here for chunk 0 against the sync output).
// Build (octo): g++ -std=c++20 -O2 -pthread -I include -I src -I src/kernels -I src/arch/ds41 tools/ds41/engram_chunk_bench.cpp
//               src/arch/ds41/engram_rows.cpp src/model/row_reader.cpp src/arch/deepseek41/ref_engram.cpp src/util/json.cpp -o engram_chunk_bench
// Usage: engram_chunk_bench --json engram.json --tokens tokens.i32 [--chunk 512] [--chunks 0 (all)] [--threads 8] [--layer-ms 21.7]
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "engram_rows.hpp"

namespace E = xenithium::ds41::engram;
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

int main(int argc, char **argv) {
  std::string json, toks_path;
  int chunk = 512, threads = 8, chunks = 0;
  double layer_ms = 21.7;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--json") json = need();
    else if (a == "--tokens") toks_path = need();
    else if (a == "--chunk") chunk = std::stoi(need());
    else if (a == "--threads") threads = std::stoi(need());
    else if (a == "--chunks") chunks = std::stoi(need());
    else if (a == "--layer-ms") layer_ms = std::stod(need());
    else {
      std::fprintf(stderr, "usage: %s --json engram.json --tokens ids.i32 [--chunk 512] [--chunks 0] [--threads 8] [--layer-ms 21.7]\n", argv[0]);
      return 2;
    }
  }
  if (json.empty() || toks_path.empty()) {
    std::fprintf(stderr, "--json and --tokens are required\n");
    return 2;
  }
  std::vector<int32_t> toks;
  {
    std::ifstream f(toks_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + toks_path);
    toks.resize(static_cast<size_t>(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(toks.data()), static_cast<std::streamsize>(toks.size() * 4));
  }
  const E::Plan plan = E::Plan::load(json);
  const E::Geometry g{};
  E::FileRows rows(plan, g, threads);
  E::HashState hs(g, plan.layers, plan.primes, plan.multipliers, plan.pad, plan.token_map);
  const int64_t total = static_cast<int64_t>(toks.size());
  hs.push_tokens(toks.data(), static_cast<int>(total));
  if (chunks <= 0) chunks = static_cast<int>((total + chunk - 1) / chunk);
  const int nlayers = static_cast<int>(plan.layers.size());
  if (nlayers < 2) {
    std::fprintf(stderr, "the bench expects the two Engram layers (1 and 14)\n");
    return 2;
  }
  const int L0 = plan.layers[0], L1 = plan.layers[1];
  std::printf("engram_chunk_bench: %zu tokens, chunk %d, %d chunks, layers %d/%d, FileRows %d threads, layer_ms %.1f\n", toks.size(), chunk, chunks, L0, L1, threads,
              layer_ms);
  const size_t emb_elems = static_cast<size_t>(chunk) * g.emb();
  const size_t id_elems = static_cast<size_t>(chunk) * g.cols();
  // warm-up: one chunk's ids + gather (also faults the table pages in), not counted
  {
    std::vector<int64_t> h(id_elems);
    hs.ids(L0, 0, chunk, h.data());
    std::vector<uint16_t> e(emb_elems);
    E::gather_emb(g, rows, L0, h.data(), chunk, e.data());
    std::printf("warm-up: layer %d chunk 0 gathered (%zu rows, %.1f MiB of bf16)\n", L0, static_cast<size_t>(chunk) * g.cols(), static_cast<double>(e.size()) * 2 / 1048576.0);
  }
  // ---- sync: ids + gather_emb per layer on this thread, exactly the E::step host work ----
  double sync_total = 0, ids_total = 0, g0_total = 0, g1_total = 0;
  std::vector<uint16_t> ref0;
  {
    std::vector<int64_t> h(id_elems);
    std::vector<uint16_t> e(emb_elems);
    for (int c = 0; c < chunks; ++c) {
      const int64_t pos0 = static_cast<int64_t>(c) * chunk;
      const int n = static_cast<int>(std::min<int64_t>(chunk, total - pos0));
      if (n < 1) break;
      const auto t0 = Clock::now();
      auto ti = Clock::now();
      hs.ids(L0, pos0, n, h.data());
      ids_total += ms_since(ti);
      ti = Clock::now();
      E::gather_emb(g, rows, L0, h.data(), n, e.data());
      g0_total += ms_since(ti);
      if (c == 0) ref0 = e;  // chunk 0, layer L0: what the helper gathers below
      ti = Clock::now();
      hs.ids(L1, pos0, n, h.data());
      ids_total += ms_since(ti);
      ti = Clock::now();
      E::gather_emb(g, rows, L1, h.data(), n, e.data());
      g1_total += ms_since(ti);
      sync_total += ms_since(t0);
    }
  }
  // ---- prefetch: ids on the calling thread, then a helper thread gathers layer 1 then layer 14 ----
  double pf_ids = 0, pf_done1 = 0, pf_done14 = 0, pf_wait1 = 0, pf_wait14 = 0;
  bool same0 = false;
  {
    std::vector<int64_t> h0(id_elems), h1(id_elems);
    std::vector<uint16_t> e0(emb_elems), e1(emb_elems);
    for (int c = 0; c < chunks; ++c) {
      const int64_t pos0 = static_cast<int64_t>(c) * chunk;
      const int n = static_cast<int>(std::min<int64_t>(chunk, total - pos0));
      if (n < 1) break;
      const auto t0 = Clock::now();
      // engram_prefetch_start: the ids of both layers on the calling thread, before the helper starts
      hs.ids(L0, pos0, n, h0.data());
      hs.ids(L1, pos0, n, h1.data());
      pf_ids += ms_since(t0);
      double d0 = 0, d1 = 0;
      std::thread th([&] {
        E::gather_emb(g, rows, L0, h0.data(), n, e0.data());
        d0 = ms_since(t0);
        E::gather_emb(g, rows, L1, h1.data(), n, e1.data());
        d1 = ms_since(t0);
      });
      th.join();
      pf_done1 += d0;
      pf_done14 += d1;
      pf_wait1 += std::max(0.0, d0 - layer_ms);             // layer 1 is needed after layer 0
      pf_wait14 += std::max(0.0, d1 - 14.0 * layer_ms);     // layer 14 is needed after layers 0..13
      if (c == 0) same0 = e0 == ref0;
    }
  }
  const double nt = static_cast<double>(std::min<int64_t>(total, static_cast<int64_t>(chunk) * chunks));
  std::printf("sync (E::step host work): %.2f ms/chunk = %.3f ms/token | ids %.2f, gather L%d %.2f, gather L%d %.2f ms/chunk\n", sync_total / chunks, sync_total / nt,
              ids_total / chunks, L0, g0_total / chunks, L1, g1_total / chunks);
  std::printf("prefetch (helper thread): ids %.2f ms/chunk on the caller; L%d ready at %.2f ms, L%d ready at %.2f ms; wait at L%d %.2f ms, at L%d %.2f ms (model: %.1f ms/layer)\n",
              pf_ids / chunks, L0, pf_done1 / chunks, L1, pf_done14 / chunks, L0, pf_wait1 / chunks, L1, pf_wait14 / chunks, layer_ms);
  std::printf("bit check: chunk 0 layer %d helper rows == sync rows: %s (the gather_emb call is the same; the host gate ds41-engram-flow checks 512 rows bit for bit)\n", L0,
              same0 ? "PASS" : "FAIL");
  return same0 ? 0 : 1;
}
