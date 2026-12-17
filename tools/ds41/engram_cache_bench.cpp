// Xenithium · ds41 Engram cache bench (c761; tools/ds41, NOT a ctest gate: it needs the real 2 x 101 GB tables). CPU and disk only, no device.
// Replays an ordered row stream (XEN_DS41_ENGRAM_LOG words, or engram_cachesim --out-stream) through RowCache the way the TP4 server reads it:
//   decode: per token, `--stages` threads (the 4 TP4 stages' c749 prefetch threads) each gather layer 1's 24 rows then layer 14's 24 rows, at once;
//   prefill (--chunk C > 1): per chunk of C tokens, every stage gathers C x 24 rows of layer 1, then of layer 14.
// and reports the time per token (all stages done), the hit rate and the disk rows read; every --check-every'th gather is compared with FileRows
// (the page-cache path) byte for byte. --gib 0 = today's path (FileRows per stage, no cache) for the baseline.
// Build (octo): g++ -std=c++20 -O2 -pthread -I include -I src -I src/arch/ds41 tools/ds41/engram_cache_bench.cpp src/arch/ds41/engram_cache.cpp
//               src/arch/ds41/engram_rows.cpp src/model/row_reader.cpp src/util/json.cpp -o engram_cache_bench
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "engram_cache.hpp"

namespace E = xenithium::ds41::engram;
using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) {
  std::string json, stream;
  double gib = 1;
  int stages = 4, chunk = 1, check_every = 16, threads = 32;
  long max_tokens = 200000;
  bool direct = true;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--json") json = need();
    else if (a == "--stream") stream = need();
    else if (a == "--gib") gib = std::stod(need());
    else if (a == "--stages") stages = std::stoi(need());
    else if (a == "--chunk") chunk = std::stoi(need());
    else if (a == "--check-every") check_every = std::stoi(need());
    else if (a == "--threads") threads = std::stoi(need());
    else if (a == "--max-tokens") max_tokens = std::stol(need());
    else if (a == "--buffered") direct = false;
    else {
      std::fprintf(stderr, "usage: %s --json engram.json --stream rows.u32 [--gib G (0 = FileRows)] [--stages 4] [--chunk 1] [--threads 32] [--buffered] [--max-tokens N]\n", argv[0]);
      return 2;
    }
  }
  const E::Plan plan = E::Plan::load(json);
  const E::Geometry g{};
  const int cols = g.cols(), nl = static_cast<int>(plan.layers.size());
  std::vector<uint32_t> st;
  {
    std::ifstream f(stream, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + stream);
    st.resize(static_cast<size_t>(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(st.data()), static_cast<std::streamsize>(st.size() * 4));
  }
  const size_t per_tok = static_cast<size_t>(cols) * static_cast<size_t>(nl);
  const long tokens = std::min<long>(max_tokens, static_cast<long>(st.size() / per_tok));
  // ids[layer slot][token * cols + c]
  std::vector<std::vector<int64_t>> ids(static_cast<size_t>(nl), std::vector<int64_t>(static_cast<size_t>(tokens) * static_cast<size_t>(cols)));
  for (long t = 0; t < tokens; ++t)
    for (int l = 0; l < nl; ++l)
      for (int c = 0; c < cols; ++c) {
        const uint32_t w = st[static_cast<size_t>(t) * per_tok + static_cast<size_t>(l) * static_cast<size_t>(cols) + static_cast<size_t>(c)];
        if (static_cast<int>(w >> 30) != l) throw std::runtime_error("stream is not token-aligned (layer slot order)");
        ids[static_cast<size_t>(l)][static_cast<size_t>(t) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = w & ((1u << 30) - 1);
      }

  E::CacheConfig cfg = E::CacheConfig::from_env();
  cfg.budget_bytes = static_cast<uint64_t>(gib * 1073741824.0);
  cfg.direct = direct;
  cfg.miss_threads = threads;
  std::unique_ptr<E::RowCache> cache;
  std::vector<std::unique_ptr<E::RowSource>> src;
  const auto t_open = Clock::now();
  if (gib > 0) {
    cache = std::make_unique<E::RowCache>(plan, g, cfg);
    for (int s = 0; s < stages; ++s) src.push_back(std::make_unique<E::CachedRows>(*cache, false));
  } else {
    for (int s = 0; s < stages; ++s) src.push_back(std::make_unique<E::FileRows>(plan, g, 8));
  }
  const double open_s = std::chrono::duration<double>(Clock::now() - t_open).count();
  E::FileRows ref(plan, g, 8);

  const long steps = (tokens + chunk - 1) / chunk;
  std::vector<double> step_ms(static_cast<size_t>(steps));
  std::atomic<long> mism{0}, checked{0};
  std::barrier sync(stages);
  Clock::time_point t_step;
  std::vector<double> done_ms(static_cast<size_t>(stages));
  const auto t0 = Clock::now();
  auto run = [&](int s) {
    const size_t cap = static_cast<size_t>(chunk) * static_cast<size_t>(cols);
    std::vector<uint8_t> w(cap * 256), sc(cap * 8), rw(cap * 256), rs(cap * 8);
    for (long k = 0; k < steps; ++k) {
      sync.arrive_and_wait();
      if (s == 0) t_step = Clock::now();
      sync.arrive_and_wait();
      const long t0k = k * chunk, n = std::min<long>(chunk, tokens - t0k);
      const size_t m = static_cast<size_t>(n) * static_cast<size_t>(cols);
      for (int l = 0; l < nl; ++l) {
        const int64_t *p = ids[static_cast<size_t>(l)].data() + static_cast<size_t>(t0k) * static_cast<size_t>(cols);
        src[static_cast<size_t>(s)]->gather(plan.layers[static_cast<size_t>(l)], p, m, w.data(), sc.data());
        if (s == 0 && check_every > 0 && (k * nl + l) % check_every == 0) {
          ref.gather(plan.layers[static_cast<size_t>(l)], p, m, rw.data(), rs.data());
          checked.fetch_add(1);
          if (std::memcmp(w.data(), rw.data(), m * 256) || std::memcmp(sc.data(), rs.data(), m * 8)) mism.fetch_add(1);
        }
      }
      done_ms[static_cast<size_t>(s)] = std::chrono::duration<double, std::milli>(Clock::now() - t_step).count();
      sync.arrive_and_wait();
      if (s == 0) step_ms[static_cast<size_t>(k)] = *std::max_element(done_ms.begin(), done_ms.end());
    }
  };
  std::vector<std::thread> th;
  for (int s = 0; s < stages; ++s) th.emplace_back(run, s);
  for (auto &x : th) x.join();
  const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
  std::vector<double> sorted = step_ms;
  std::sort(sorted.begin(), sorted.end());
  double sum = 0;
  for (double x : step_ms) sum += x;
  auto pct = [&](double q) { return sorted.empty() ? 0.0 : sorted[std::min(sorted.size() - 1, static_cast<size_t>(q * static_cast<double>(sorted.size())))]; };
  // the second half alone (the cache warm from the first half)
  double sum2 = 0;
  for (size_t k = step_ms.size() / 2; k < step_ms.size(); ++k) sum2 += step_ms[k];
  const double n2 = static_cast<double>(step_ms.size() - step_ms.size() / 2);
  std::printf("RESULT mode=%s gib=%.3f stages=%d chunk=%d threads=%d tokens=%ld open_s=%.1f wall_s=%.1f | per step ms: mean %.4f p50 %.4f p90 %.4f p99 %.4f max %.2f | "
              "2nd half mean %.4f | per token ms %.4f | identity: %ld gathers checked, %ld mismatched\n",
              gib > 0 ? (direct ? "cache-direct" : "cache-buffered") : "filerows", gib, stages, chunk, threads, tokens, open_s, wall, sum / static_cast<double>(steps), pct(0.5),
              pct(0.9), pct(0.99), sorted.empty() ? 0.0 : sorted.back(), sum2 / n2, sum / static_cast<double>(tokens), checked.load(), mism.load());
  if (cache) {
    const auto cs = cache->stats();
    std::printf("CACHE %s | row misses per token %.2f (%.2f%% of the token's distinct lookups) | disk rows/s %.0f\n", cache->stats_line().c_str(),
                static_cast<double>(cs.misses) / static_cast<double>(tokens), 100.0 * static_cast<double>(cs.misses) / (static_cast<double>(cs.lookups) / stages),
                static_cast<double>(cs.disk_reads) / wall);
  }
  return mism.load() ? 1 : 0;
}
