// Xenithium · ds41 (c731): ONE-card microbenchmark of the attention output projections (wo_a grouped 8192 x 4096 x 8 groups, wo_b 5120 x 8192) at the real
// DeepSeek-1214 shapes and real trunk-fp8 weights: today's gemv_fp8_grouped / gemv_fp8 vs the tile-contiguous wo_tile_gemv. Bit identity is checked for every
// R in {1,2,3,4,8} and both columns-per-sub-group variants; times are per call (events: kernel only; wall: back-to-back launches over rotating layers).
// usage: ds41_wo_tile_bench <model dir with trunk-fp8-LNN.safetensors> [nlayers=4] [iters=200]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <csignal>
#include <execinfo.h>
#include <unistd.h>
#include <sycl/sycl.hpp>

#include "ds41/gemv.hpp"
#include "ds41/wo_tile.hpp"

using namespace xenithium::kernels::ds41;

struct Layer { uint8_t *wa, *sa, *wb, *sb, *wat, *sat, *wbt, *sbt; };

static std::vector<uint8_t> read_tensor(const std::string &path, const std::string &name, size_t expect) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
  uint64_t hl = 0;
  f.read(reinterpret_cast<char *>(&hl), 8);
  std::string h(hl, '\0');
  f.read(h.data(), static_cast<std::streamsize>(hl));
  const size_t p = h.find("\"" + name + "\"");
  if (p == std::string::npos) { std::fprintf(stderr, "missing %s\n", name.c_str()); std::exit(2); }
  const size_t o = h.find("data_offsets", p);
  unsigned long long a = 0, b = 0;
  std::sscanf(h.c_str() + h.find('[', o), "[%llu, %llu]", &a, &b);
  if (b - a != expect) { std::fprintf(stderr, "%s: size %llu != %zu\n", name.c_str(), b - a, expect); std::exit(2); }
  std::vector<uint8_t> v(expect);
  f.seekg(static_cast<std::streamoff>(8 + hl + a));
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(expect));
  return v;
}

// c731: the driver segfaulted (libze_intel_gpu, host-side) on a memcpy from pageable std::vector memory right after the first big upload: stage through pinned host memory
static uint8_t *dev_up(sycl::queue &q, const std::vector<uint8_t> &v) {
  uint8_t *d = sycl::malloc_device<uint8_t>(v.size(), q);
  uint8_t *h = sycl::malloc_host<uint8_t>(v.size(), q);
  std::memcpy(h, v.data(), v.size());
  q.memcpy(d, h, v.size()).wait();
  sycl::free(h, q);
  return d;
}

static void on_segv(int) { void *bt[40]; int n = backtrace(bt, 40); backtrace_symbols_fd(bt, n, 2); _exit(139); }

int main(int argc, char **argv) {
  std::signal(SIGSEGV, on_segv);
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const std::string dir = argc > 1 ? argv[1] : ".";
  const int nl = argc > 2 ? std::atoi(argv[2]) : 4, iters = argc > 3 ? std::atoi(argv[3]) : 200;
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};  // c731: no profiling property (a profiling queue crashed the driver in memcpy); times are wall over back-to-back launches
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  constexpr int G = 8, KG = 4096, NG = 1024, NB = 5120, KB = 8192, MAXR = 8;
  std::vector<Layer> L(nl);
  for (int l = 0; l < nl; ++l) {
    char fn[64], nm[64];
    std::snprintf(fn, sizeof fn, "/trunk-fp8-L%02d.safetensors", l);
    const std::string path = dir + fn;
    auto rd = [&](const char *t, size_t n) { std::snprintf(nm, sizeof nm, "layers.%d.attn.%s", l, t); return read_tensor(path, nm, n); };
    auto wa = rd("wo_a.weight", size_t(G) * NG * KG), sa = rd("wo_a.scale", size_t(G) * NG / 32 * (KG / 32));
    auto wb = rd("wo_b.weight", size_t(NB) * KB), sb = rd("wo_b.scale", size_t(NB / 32) * (KB / 32));
    std::fprintf(stderr, "layer %d read\n", l);
    Layer &y = L[l];
    y.wa = dev_up(q, wa); std::fprintf(stderr, "wa up\n"); std::fprintf(stderr, "sa size %zu\n", sa.size()); y.sa = dev_up(q, sa); std::fprintf(stderr, "sa up\n"); y.wb = dev_up(q, wb); y.sb = dev_up(q, sb);
    std::fprintf(stderr, "up done\n");
    y.wat = sycl::malloc_device<uint8_t>(wa.size(), q); y.sat = sycl::malloc_device<uint8_t>(sa.size(), q);
    y.wbt = sycl::malloc_device<uint8_t>(wb.size(), q); y.sbt = sycl::malloc_device<uint8_t>(sb.size(), q);
    std::fprintf(stderr, "alloc done\n");
    wo_tile_repack_w(q, y.wa, y.wat, int64_t(G) * NG, KG);
    std::fprintf(stderr, "repack w launched\n");
    wo_tile_repack_s(q, y.sa, y.sat, int64_t(G) * NG, KG);
    wo_tile_repack_w(q, y.wb, y.wbt, NB, KB);
    wo_tile_repack_s(q, y.sb, y.sbt, NB, KB);
    q.wait();
    std::fprintf(stderr, "layer %d uploaded + repacked\n", l);
  }
  std::printf("loaded %d layers (real weights), repacked\n", nl);

  // activations: bf16 of N(0,1)-ish values, MAXR rows
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return uint16_t(u >> 16); };
  std::vector<uint16_t> xa(size_t(MAXR) * G * KG), xb(size_t(MAXR) * KB);
  for (auto &v : xa) v = bf(nd(rng));
  for (auto &v : xb) v = bf(nd(rng));
  uint16_t *dxa = sycl::malloc_device<uint16_t>(xa.size(), q), *dxb = sycl::malloc_device<uint16_t>(xb.size(), q);
  { uint16_t *h = sycl::malloc_host<uint16_t>(xa.size(), q); std::memcpy(h, xa.data(), xa.size() * 2); q.memcpy(dxa, h, xa.size() * 2).wait(); sycl::free(h, q); }
  { uint16_t *h = sycl::malloc_host<uint16_t>(xb.size(), q); std::memcpy(h, xb.data(), xb.size() * 2); q.memcpy(dxb, h, xb.size() * 2).wait(); sycl::free(h, q); }
  uint16_t *oa0 = sycl::malloc_device<uint16_t>(size_t(MAXR) * G * NG, q), *oa1 = sycl::malloc_device<uint16_t>(size_t(MAXR) * G * NG, q);
  float *ob0 = sycl::malloc_device<float>(size_t(MAXR) * NB, q), *ob1 = sycl::malloc_device<float>(size_t(MAXR) * NB, q);

  int bad = 0;
  const int Rs[] = {1, 2, 3, 4, 8};
  for (int R : Rs) {
    for (int nc = 1; nc <= 2; ++nc) {
     for (int il = 0; il < nl; ++il) {  // c738: identity on EVERY loaded layer (c731 checked layer 0 only)
      const Layer &y = L[il];
      std::fprintf(stderr, "identity layer %d R=%d nc=%d: today wo_a\n", il, R, nc);
      gemv_fp8_grouped(q, dxa, y.wa, y.sa, R, G, KG, NG, oa0);
      q.wait();
      std::fprintf(stderr, "tile wo_a\n");
      wo_tile_gemv<uint16_t>(q, dxa, y.wat, y.sat, R, G, KG, NG, oa1, false, nc);
      q.wait();
      std::fprintf(stderr, "today wo_b\n");
      gemv_fp8<uint16_t, float>(q, dxb, y.wb, y.sb, R, NB, KB, ob0, true);
      q.wait();
      std::fprintf(stderr, "tile wo_b\n");
      wo_tile_gemv<float>(q, dxb, y.wbt, y.sbt, R, 1, KB, NB, ob1, true, nc);
      q.wait();
      std::vector<uint16_t> h0(size_t(R) * G * NG), h1(h0.size());
      uint16_t *p0 = sycl::malloc_host<uint16_t>(h0.size(), q), *p1 = sycl::malloc_host<uint16_t>(h0.size(), q);
      q.memcpy(p0, oa0, h0.size() * 2).wait(); q.memcpy(p1, oa1, h0.size() * 2).wait();
      std::memcpy(h0.data(), p0, h0.size() * 2); std::memcpy(h1.data(), p1, h0.size() * 2); sycl::free(p0, q); sycl::free(p1, q);
      std::vector<float> f0(size_t(R) * NB), f1(f0.size());
      float *g0 = sycl::malloc_host<float>(f0.size(), q), *g1 = sycl::malloc_host<float>(f0.size(), q);
      q.memcpy(g0, ob0, f0.size() * 4).wait(); q.memcpy(g1, ob1, f0.size() * 4).wait();
      std::memcpy(f0.data(), g0, f0.size() * 4); std::memcpy(f1.data(), g1, f0.size() * 4); sycl::free(g0, q); sycl::free(g1, q);
      size_t da = 0, db = 0;
      for (size_t i = 0; i < h0.size(); ++i) da += h0[i] != h1[i];
      for (size_t i = 0; i < f0.size(); ++i) db += std::memcmp(&f0[i], &f1[i], 4) != 0;
      std::printf("identity layer %d R=%d nc=%d: wo_a differing %zu / %zu, wo_b differing %zu / %zu\n", il, R, nc, da, h0.size(), db, f0.size());
      bad += (da != 0) + (db != 0);
     }
    }
  }

  auto bench = [&](const char *name, auto &&call) {
    for (int i = 0; i < 20; ++i) call(i % nl);
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) call(i % nl);
    q.wait();
    // c738: wall time per call in us, divided by iters ONCE (the c731 version divided twice: the 'kernel us' column was 1/iters of the real value and GB/s inflated by iters)
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    return std::pair<double, double>(wall, wall);
  };
  const double bytes_a = double(G) * NG * KG * (1 + 1.0 / 32.0 / 32.0 * 32.0 / 32.0), bytes_b = double(NB) * KB;
  (void)bytes_a;
  std::printf("%-34s %10s %10s %10s\n", "kernel (R)", "wall us", "wall us", "GB/s");
  for (int R : {1, 2, 3, 4}) {
    struct Row { const char *n; double wb; std::function<sycl::event(int)> f; };
    const double wa_b = double(G) * NG * KG, wb_b = double(NB) * KB;
    std::vector<Row> rows = {
        {"wo_a today", wa_b, [&](int l) { return gemv_fp8_grouped(q, dxa, L[l].wa, L[l].sa, R, G, KG, NG, oa0); }},
        {"wo_a tile nc=2", wa_b, [&](int l) { return wo_tile_gemv<uint16_t>(q, dxa, L[l].wat, L[l].sat, R, G, KG, NG, oa1, false, 2); }},
        {"wo_a tile nc=1", wa_b, [&](int l) { return wo_tile_gemv<uint16_t>(q, dxa, L[l].wat, L[l].sat, R, G, KG, NG, oa1, false, 1); }},
        {"wo_b today", wb_b, [&](int l) { return gemv_fp8<uint16_t, float>(q, dxb, L[l].wb, L[l].sb, R, NB, KB, ob0, true); }},
        {"wo_b tile nc=2", wb_b, [&](int l) { return wo_tile_gemv<float>(q, dxb, L[l].wbt, L[l].sbt, R, 1, KB, NB, ob1, true, 2); }},
        {"wo_b tile nc=1", wb_b, [&](int l) { return wo_tile_gemv<float>(q, dxb, L[l].wbt, L[l].sbt, R, 1, KB, NB, ob1, true, 1); }},
    };
    for (auto &r : rows) {
      auto [k, w] = bench(r.n, r.f);
      char nm[64];
      std::snprintf(nm, sizeof nm, "%s R=%d", r.n, R);
      std::printf("%-34s %10.1f %10.1f %10.1f\n", nm, k, w, r.wb / (k * 1e3));
    }
  }
  std::printf("RESULT %s (differing groups: %d)\n", bad ? "MISMATCH" : "BIT-IDENTICAL", bad);
  return bad ? 1 : 0;
}
