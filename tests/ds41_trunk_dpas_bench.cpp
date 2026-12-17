// Xenithium · ds41 (c747): ONE-CARD microbenchmark of the dense-trunk fp8 GEMVs rebuilt on DPAS + split-K (src/kernels/ds41/trunk_dpas_body.hpp) against today's
// kernels (gemv_fp8, gemv_fp8_grouped, shared_*_fp8_v2) and the c730 v2 (gemv_fp8_v2), with the REAL 1214 trunk weights at the TP4 per-card shapes, rows R = 1..4.
// Checks per case: rel L2 of the fp32 outputs against an fp64 host reference (today's kernel printed beside it), bit equality of row r between R = 1 and R = 4
// launches (determinism per row), time (median device time of one call over L layers, and pipelined wall time).
// usage: ds41_trunk_dpas_bench <model dir> [layers=40] [reps=20] [sweep=1]
// Our port on Niluthon's Xenithium (Apache-2.0).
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

#include <level_zero/ze_api.h>
#include <sycl/backend.hpp>

#include "ds41/fp8_decode.hpp"
#include "ds41/gemv.hpp"
#include "ds41/gemv_qkv.hpp"
#include "ds41/moe_body.hpp"
#include "ds41/trunk_dpas.hpp"
#include "ds41/trunk_dpas_body.hpp"

namespace K = xenithium::kernels::ds41;
namespace T = xenithium::kernels::ds41::tdp;
template <class C> using C8 = T::Cfg<C::NCH, C::KS, C::PD, 8, C::MODE>;

template <class C, int TAG> class TK;

// IGC spill report through Level Zero: spillMemSize of the compiled kernel (must be 0)
template <class Name>
static void print_spill(sycl::queue &q, const char *tag) {
  static bool done = false;
  if (done) return;
  done = true;
  try {
    auto id = sycl::get_kernel_id<Name>();
    auto b = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {id});
    sycl::kernel k = b.get_kernel(id);
    auto zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(k);
    ze_kernel_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(zk, &p);
    std::printf("SPILL %-28s spillMemSize=%u privateMemSize=%u\n", tag, p.spillMemSize, p.privateMemSize);
  } catch (std::exception &e) { std::printf("SPILL %s query failed: %s\n", tag, e.what()); }
}

// ---- safetensors (as the c730 bench) ----
struct Ten { uint64_t a = 0, b = 0; };
static bool find_tensor(const std::string &hdr, const std::string &name, Ten &t) {
  const size_t p = hdr.find("\"" + name + "\"");
  if (p == std::string::npos) return false;
  const size_t d = hdr.find("\"data_offsets\":[", p);
  if (d == std::string::npos) return false;
  unsigned long long a = 0, b = 0;
  std::sscanf(hdr.c_str() + d + 16, "%llu,%llu", &a, &b);
  t.a = a; t.b = b;
  return true;
}
struct File {
  std::string path, hdr; uint64_t base = 0;
  bool open(const std::string &p) {
    path = p;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    uint64_t n = 0; f.read(reinterpret_cast<char *>(&n), 8);
    hdr.resize(n); f.read(hdr.data(), static_cast<std::streamsize>(n));
    base = 8 + n;
    return static_cast<bool>(f);
  }
  std::vector<uint8_t> read(const std::string &name, size_t maxbytes = ~size_t(0)) const {
    Ten t;
    if (!find_tensor(hdr, name, t)) { std::printf("missing tensor %s\n", name.c_str()); std::exit(2); }
    std::vector<uint8_t> v(std::min<size_t>(t.b - t.a, maxbytes));
    std::ifstream f(path, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(base + t.a));
    f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size()));
    return v;
  }
};

struct Wt { std::vector<uint8_t *> w, s; std::vector<std::vector<uint8_t>> hw, hs; };  // device pointers per layer; host copy of layer 0 only
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }
static float bf2f(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Shape {
  const char *name;
  int n, k;
  int64_t ld;       // weight row stride
  int ng;           // rows per x group (0 none)
  int64_t xs, xg;   // x row stride, x group stride
  int wc0;          // first weight column (shared down slice)
  int sld, sc0;     // scale row stride, first scale column
};

template <class C>
static sycl::event run_single(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *s, const Shape &sh, int R, float *out) {
  T::Mat m;
  m.w = w; m.s = s; m.ld = sh.ld; m.sld = sh.sld; m.wc0 = sh.wc0; m.sc0 = sh.sc0; m.n = sh.n; m.k = sh.k; m.xs = sh.xs; m.xg = sh.xg; m.ng = sh.ng;
  const int n = sh.n;
  auto epi = [=](int j, int r, float v) [[intel::sycl_explicit_simd]] { out[static_cast<int64_t>(r) * n + j] = v; };
  if (R > 4) {  // the RMAX = 8 instance (rows 5..8)
    print_spill<TK<C8<C>, 0>>(q, (std::string(sh.name) + " R8 nch" + std::to_string(C::NCH) + " ks" + std::to_string(C::KS)).c_str());
    return T::launch<TK<C8<C>, 0>, C8<C>, uint16_t>(q, x, m, R, epi);
  }
  print_spill<TK<C, 0>>(q, (std::string(sh.name) + " nch" + std::to_string(C::NCH) + " ks" + std::to_string(C::KS)).c_str());
  return T::launch<TK<C, 0>, C, uint16_t>(q, x, m, R, epi);
}

int main(int argc, char **argv) {
  if (argc < 2) { std::printf("usage: %s <model dir> [layers] [reps] [sweep]\n", argv[0]); return 2; }
  const std::string dir = argv[1];
  const int L = argc > 2 ? std::atoi(argv[2]) : 40, reps = argc > 3 ? std::atoi(argv[3]) : 20, sweep = argc > 4 ? std::atoi(argv[4]) : 1;
  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  sycl::queue qp{q.get_context(), q.get_device(), sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
  std::printf("device: %s\nRUNNING_ON_ONE_CARD devices_visible=%zu\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
              sycl::device::get_devices(sycl::info::device_type::gpu).size());

  // matrices: name, tensor, rows used (TP4 per-card slice = the first rows), k
  struct Spec { const char *name, *tensor; int n, k; int64_t full_k; };
  const Spec specs[] = {{"wq_a320", "attn.wq_a", 320, 5120, 5120}, {"wq_a1280", "attn.wq_a", 1280, 5120, 5120}, {"wkv", "attn.wkv", 512, 5120, 5120},
                        {"wq_b", "attn.wq_b", 8192, 1280, 1280}, {"wo_a", "attn.wo_a", 2048, 4096, 4096}, {"wo_b", "attn.wo_b", 1280, 8192, 8192},
                        {"sh_w1", "ffn.shared_experts.w1", 576, 5120, 5120}, {"sh_w3", "ffn.shared_experts.w3", 576, 5120, 5120},
                        {"sh_w2", "ffn.shared_experts.w2", 5120, 2304, 2304}};
  const int NS = static_cast<int>(sizeof(specs) / sizeof(specs[0]));
  std::vector<Wt> W(NS);
  auto up = [&](const std::vector<uint8_t> &h) { uint8_t *d = sycl::malloc_device<uint8_t>(h.size(), q); q.memcpy(d, h.data(), h.size()).wait(); return d; };
  int smax_bad = 0, nan_codes = 0;
  for (int l = 0; l < L; ++l) {
    char fn[512]; std::snprintf(fn, sizeof fn, "%s/trunk-fp8-L%02d.safetensors", dir.c_str(), l);
    File f; if (!f.open(fn)) { std::printf("cannot open %s\n", fn); return 2; }
    for (int i = 0; i < NS; ++i) {
      const std::string pre = "layers." + std::to_string(l) + "." + specs[i].tensor;
      std::vector<uint8_t> hw = f.read(pre + ".weight", static_cast<size_t>(specs[i].n) * specs[i].full_k);
      const int skc = static_cast<int>((specs[i].full_k + 31) / 32);
      std::vector<uint8_t> hs = f.read(pre + ".scale", static_cast<size_t>((specs[i].n + 31) / 32) * skc);
      for (uint8_t b : hs) smax_bad += b > 134;
      for (uint8_t b : hw) nan_codes += (b & 0x7f) == 0x7f;
      W[i].w.push_back(up(hw)); W[i].s.push_back(up(hs));
      if (l == 0) { W[i].hw.push_back(hw); W[i].hs.push_back(hs); }
    }
  }
  {  // full scan (every layer, every row of every used tensor): scale bytes > 134 and NaN codes
    long sbad = 0, nbad = 0, tens = 0, subn = 0, total = 0;
    const char *names[] = {"attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3"};
    for (int l = 0; l < 40; ++l) {
      char fn[512]; std::snprintf(fn, sizeof fn, "%s/trunk-fp8-L%02d.safetensors", dir.c_str(), l);
      File f; if (!f.open(fn)) continue;
      for (const char *nm : names) {
        const std::string pre = "layers." + std::to_string(l) + "." + nm;
        for (uint8_t b : f.read(pre + ".scale")) sbad += b > 134;
        for (uint8_t b : f.read(pre + ".weight")) { nbad += (b & 0x7f) == 0x7f; subn += ((b >> 3) & 15) == 0 && (b & 7) != 0; ++total; }
        ++tens;
      }
    }
    std::printf("FULL SCAN %ld tensors (all 40 layers, all rows): scale bytes > 134: %ld, NaN codes: %ld (both must be 0); fp8 subnormal codes (e==0, m!=0): %ld of %ld (%.3f %%)\n", tens, sbad, nbad, subn, total, 100.0 * subn / (total ? total : 1));
  }
  std::printf("loaded %d layers of real trunk weights; scale bytes > 134: %d, NaN codes: %d (both must be 0)\n", L, smax_bad, nan_codes);

  // inputs: R <= 8 rows of bf16, magnitude like fq'd activations (normal, some large)
  const int RMAX = 8;
  std::vector<uint16_t> hx(static_cast<size_t>(RMAX) * 8192);
  { std::mt19937 g(1234); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto &v : hx) v = f2bf(nd(g) * (g() % 64 == 0 ? 8.f : 1.f)); }
  uint16_t *dx = sycl::malloc_device<uint16_t>(hx.size(), q);
  q.memcpy(dx, hx.data(), hx.size() * 2).wait();
  // dense x for each k: rows contiguous
  auto make_x = [&](int k, int rows, int64_t stride) {
    std::vector<uint16_t> v(static_cast<size_t>(rows) * stride);
    for (int r = 0; r < rows; ++r) for (int i = 0; i < stride; ++i) v[static_cast<size_t>(r) * stride + i] = hx[static_cast<size_t>(r) * 8192 + (i % 8192)];
    (void)k;
    uint16_t *d = sycl::malloc_device<uint16_t>(v.size(), q); q.memcpy(d, v.data(), v.size() * 2).wait();
    return std::make_pair(d, v);
  };
  float *out = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 8192, q);
  float *outb = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 8192, q);
  float *refd = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 8192 * L, q);
  std::vector<float> ho(static_cast<size_t>(RMAX) * 8192), hb(static_cast<size_t>(RMAX) * 8192);

  auto time_pipe = [&](const std::function<void(int)> &call) {
    for (int l = 0; l < L; ++l) call(l);
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) for (int l = 0; l < L; ++l) call(l);
    q.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (static_cast<double>(reps) * L);
  };
  auto time_dev = [&](const std::function<sycl::event(int)> &call) {
    std::vector<sycl::event> evs;
    for (int r = 0; r < 2; ++r) for (int l = 0; l < L; ++l) evs.push_back(call(l));
    qp.wait();
    std::vector<double> v;
    for (auto &e : evs) v.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
    return median(v);
  };

  // fp64 reference of layer 0: out[r][j] = sum_k x[r][k] * w[j][k]
  auto host_ref = [&](int mi, const Shape &sh, const std::vector<uint16_t> &xv, int R, std::vector<double> &o) {
    o.assign(static_cast<size_t>(R) * sh.n, 0.0);
    const auto &hw = W[mi].hw[0], &hs = W[mi].hs[0];
    for (int j = 0; j < sh.n; ++j) {
      std::vector<double> wr(sh.k);
      for (int kk = 0; kk < sh.k; ++kk) {
        const uint8_t code = hw[static_cast<size_t>(j) * sh.ld + sh.wc0 + kk];
        const uint8_t sc = hs[static_cast<size_t>(j >> 5) * sh.sld + sh.sc0 + (kk >> 5)];
        wr[kk] = static_cast<double>(K::fp8dec::e4m3(code)) * static_cast<double>(K::fp8dec::e8m0(sc));
      }
      for (int r = 0; r < R; ++r) {
        const int64_t xb = static_cast<int64_t>(r) * sh.xs + (sh.ng ? static_cast<int64_t>(j / sh.ng) * sh.xg : 0);
        double a = 0;
        for (int kk = 0; kk < sh.k; ++kk) a += wr[kk] * static_cast<double>(bf2f(xv[static_cast<size_t>(xb + kk)]));
        o[static_cast<size_t>(r) * sh.n + j] = a;
      }
    }
  };
  auto rel_l2 = [&](const float *got, const std::vector<double> &ref, int R, int n) {
    double worst = 0;
    for (int r = 0; r < R; ++r) {
      double d = 0, nn = 0;
      for (int j = 0; j < n; ++j) { const double e = got[static_cast<size_t>(r) * n + j] - ref[static_cast<size_t>(r) * n + j]; d += e * e; nn += ref[static_cast<size_t>(r) * n + j] * ref[static_cast<size_t>(r) * n + j]; }
      worst = std::max(worst, std::sqrt(d / (nn > 0 ? nn : 1)));
    }
    return worst;
  };

  int bad_total = 0;
  struct Cand { std::string name; std::function<sycl::event(sycl::queue &, int, int, int)> run; };  // (queue, layer, R, which) -> out
  // one case: matrix index mi; shape; baseline function; candidates
  auto do_case = [&](int mi, const Shape &sh, const std::function<sycl::event(sycl::queue &, const uint16_t *, int, int, float *)> &today, const std::vector<std::pair<std::string, std::function<sycl::event(sycl::queue &, const uint16_t *, int, int, float *)>>> &cands) {
    auto xp = make_x(sh.k, RMAX, sh.xs);
    const uint16_t *x = xp.first;
    const double bytes = static_cast<double>(sh.n) * sh.k + static_cast<double>((sh.n + 31) / 32) * (sh.k / 32);
    for (int R : {1, 2, 3, 4, 5, 8}) {
      std::vector<double> ref; host_ref(mi, sh, xp.second, R, ref);
      q.memset(out, 0, RMAX * 8192 * 4).wait();
      today(q, x, 0, R, out).wait();
      q.memcpy(ho.data(), out, static_cast<size_t>(R) * sh.n * 4).wait();
      const double e_today = rel_l2(ho.data(), ref, R, sh.n);
      const double t_dev = time_dev([&](int l) { return today(qp, x, l, R, out); });
      const double t_pipe = time_pipe([&](int l) { today(q, x, l, R, out); });
      std::printf("RES %-9s R=%d %-12s dev=%8.2f us pipe=%8.2f us %6.1f GB/s(dev) relL2=%.2e\n", sh.name, R, "today", t_dev, t_pipe, bytes / (t_dev * 1e3), e_today);
      for (auto &c : cands) {
        q.memset(out, 0, RMAX * 8192 * 4).wait();
        c.second(q, x, 0, R, out).wait();
        q.memcpy(ho.data(), out, static_cast<size_t>(R) * sh.n * 4).wait();
        const double e = rel_l2(ho.data(), ref, R, sh.n);
        // determinism: row r of this R equals row r of a 4-row launch of the same x (R=4 > R) and of an R=1 launch for r = 0
        long bad = 0;
        { q.memset(outb, 0, RMAX * 8192 * 4).wait(); c.second(q, x, 0, R == 8 ? 5 : 8, outb).wait(); q.memcpy(hb.data(), outb, static_cast<size_t>(R == 8 ? 5 : 8) * sh.n * 4).wait();
          const int rc = std::min(R, R == 8 ? 5 : 8);
          for (int r = 0; r < rc; ++r) for (int j = 0; j < sh.n; ++j) bad += std::memcmp(&ho[static_cast<size_t>(r) * sh.n + j], &hb[static_cast<size_t>(r) * sh.n + j], 4) != 0; }
        const double dev = time_dev([&](int l) { return c.second(qp, x, l, R, out); });
        const double pipe = time_pipe([&](int l) { c.second(q, x, l, R, out); });
        std::printf("RES %-9s R=%d %-12s dev=%8.2f us pipe=%8.2f us %6.1f GB/s(dev) relL2=%.2e rowdiff=%ld speedup dev %.2fx pipe %.2fx\n", sh.name, R, c.first.c_str(), dev, pipe,
                    bytes / (dev * 1e3), e, bad, t_dev / dev, t_pipe / pipe);
        bad_total += (e > 5e-5) || bad != 0;
      }
    }
  };

  using Fn = std::function<sycl::event(sycl::queue &, const uint16_t *, int, int, float *)>;
  auto mk = [&](int mi, const Shape &sh, auto cfgtag) {
    using C = decltype(cfgtag);
    return Fn([&, mi, sh](sycl::queue &qq, const uint16_t *x, int l, int R, float *o) { return run_single<C>(qq, x, W[mi].w[l], W[mi].s[l], sh, R, o); });
  };
  auto cl = [](int nch, int ks) { return std::string("c") + std::to_string(nch) + "k" + std::to_string(ks); };
  (void)sweep; (void)bad_total;

  // today = gemv_fp8 (plain matrices), gemv_fp8_grouped (wo_a); also the c730 v2 for the attention inputs
  auto plain_today = [&](int mi, const Shape &sh) {
    return Fn([&, mi, sh](sycl::queue &qq, const uint16_t *x, int l, int R, float *o) { return K::gemv_fp8<uint16_t, float>(qq, x, W[mi].w[l], W[mi].s[l], R, sh.n, sh.k, o, false); });
  };
  auto v2_today = [&](int mi, const Shape &sh) {
    return Fn([&, mi, sh](sycl::queue &qq, const uint16_t *x, int l, int R, float *o) { return K::gemv_fp8_v2<uint16_t, float>(qq, x, W[mi].w[l], W[mi].s[l], R, sh.n, sh.k, o, false); });
  };
  struct Item { int mi; Shape sh; bool v2; };
  std::vector<Item> items = {
      {0, {"wq_a320", 320, 5120, 5120, 0, 5120, 0, 0, 160, 0}, true},   {1, {"wq_a1280", 1280, 5120, 5120, 0, 5120, 0, 0, 160, 0}, true},
      {2, {"wkv", 512, 5120, 5120, 0, 5120, 0, 0, 160, 0}, true},       {3, {"wq_b", 8192, 1280, 1280, 0, 1280, 0, 0, 40, 0}, true},
      {5, {"wo_b", 1280, 8192, 8192, 0, 8192, 0, 0, 256, 0}, false}};
  for (const Item &it : items) {
    const Shape &sh = it.sh;
    std::vector<std::pair<std::string, Fn>> cs;
    const int mi = it.mi;
    cs.push_back({cl(1, 16), mk(mi, sh, T::Cfg<1, 16, 2>{})});
    cs.push_back({cl(1, 8), mk(mi, sh, T::Cfg<1, 8, 2>{})});
    cs.push_back({cl(2, 8), mk(mi, sh, T::Cfg<2, 8, 2>{})});
    cs.push_back({cl(2, 4), mk(mi, sh, T::Cfg<2, 4, 2>{})});
    cs.push_back({cl(4, 4), mk(mi, sh, T::Cfg<4, 4, 2>{})});
    cs.push_back({cl(4, 2), mk(mi, sh, T::Cfg<4, 2, 2>{})});
    cs.push_back({cl(1, 4), mk(mi, sh, T::Cfg<1, 4, 2>{})});
    cs.push_back({cl(1, 8) + "pd1", mk(mi, sh, T::Cfg<1, 8, 1>{})});
    cs.push_back({cl(1, 8) + "pd4", mk(mi, sh, T::Cfg<1, 8, 4>{})});
    if (it.v2) cs.push_back({"c730v2", v2_today(mi, sh)});
    do_case(mi, sh, plain_today(mi, sh), cs);
  }
  // wo_a grouped: 2 groups of ng = 1024 rows, kg = 4096, x [R][2][4096]
  {
    Shape sh{"wo_a", 2048, 4096, 4096, 1024, 8192, 4096, 0, 128, 0};
    const int mi = 4;
    Fn today = [&](sycl::queue &qq, const uint16_t *x, int l, int R, float *o) {
      static uint16_t *tmp = sycl::malloc_device<uint16_t>(static_cast<size_t>(8) * 2048, qq);
      auto e = K::gemv_fp8_grouped(qq, x, W[mi].w[l], W[mi].s[l], R, 2, 4096, 1024, tmp);
      return e;  // bf16 output: compared separately below
    };
    (void)today;
    std::vector<std::pair<std::string, Fn>> cs;
    cs.push_back({cl(1, 16), mk(mi, sh, T::Cfg<1, 16, 2>{})});
    cs.push_back({cl(1, 8), mk(mi, sh, T::Cfg<1, 8, 2>{})});
    cs.push_back({cl(2, 8), mk(mi, sh, T::Cfg<2, 8, 2>{})});
    cs.push_back({cl(2, 4), mk(mi, sh, T::Cfg<2, 4, 2>{})});
    cs.push_back({cl(4, 4), mk(mi, sh, T::Cfg<4, 4, 2>{})});
    cs.push_back({cl(1, 4), mk(mi, sh, T::Cfg<1, 4, 2>{})});
    // today's grouped kernel writes bf16: time it, error from the bf16 output widened
    Fn today_f = [&](sycl::queue &qq, const uint16_t *x, int l, int R, float *o) {
      uint16_t *tmp = reinterpret_cast<uint16_t *>(outb) + 0;  // scratch inside outb: [R][2048] bf16
      auto e = K::gemv_fp8_grouped(qq, x, W[mi].w[l], W[mi].s[l], R, 2, 4096, 1024, tmp);
      (void)o;
      return e;
    };
    // the generic harness reads `out`; for the grouped baseline only the time is meaningful (bf16 output), error printed as n/a
    auto xp = make_x(4096, RMAX, 8192);
    const uint16_t *x = xp.first;
    const double bytes = 2048.0 * 4096 + 64.0 * 128;
    for (int R : {1, 2, 3, 4, 5, 8}) {
      std::vector<double> ref; host_ref(mi, sh, xp.second, R, ref);
      const double t_dev = time_dev([&](int l) { return today_f(qp, x, l, R, out); });
      const double t_pipe = time_pipe([&](int l) { today_f(q, x, l, R, out); });
      std::printf("RES %-9s R=%d %-12s dev=%8.2f us pipe=%8.2f us %6.1f GB/s(dev)\n", sh.name, R, "today", t_dev, t_pipe, bytes / (t_dev * 1e3));
      for (auto &c : cs) {
        q.memset(out, 0, RMAX * 8192 * 4).wait();
        c.second(q, x, 0, R, out).wait();
        q.memcpy(ho.data(), out, static_cast<size_t>(R) * sh.n * 4).wait();
        const double e = rel_l2(ho.data(), ref, R, sh.n);
        long bad = 0;
        { const int R2 = R == 8 ? 5 : 8; q.memset(outb, 0, RMAX * 8192 * 4).wait(); c.second(q, x, 0, R2, outb).wait(); q.memcpy(hb.data(), outb, static_cast<size_t>(R2) * sh.n * 4).wait();
          for (int r = 0; r < std::min(R, R2); ++r) for (int j = 0; j < sh.n; ++j) bad += std::memcmp(&ho[static_cast<size_t>(r) * sh.n + j], &hb[static_cast<size_t>(r) * sh.n + j], 4) != 0; }
        const double dev = time_dev([&](int l) { return c.second(qp, x, l, R, out); });
        const double pipe = time_pipe([&](int l) { c.second(q, x, l, R, out); });
        std::printf("RES %-9s R=%d %-12s dev=%8.2f us pipe=%8.2f us %6.1f GB/s(dev) relL2=%.2e rowdiff=%ld speedup dev %.2fx pipe %.2fx\n", sh.name, R, c.first.c_str(), dev, pipe,
                    bytes / (dev * 1e3), e, bad, t_dev / dev, t_pipe / pipe);
        bad_total += (e > 5e-5) || bad != 0;
      }
    }
  }

  // ---- shared expert at the TP4 slice (nc = 576, c0 = 0): gate | up pair with swiglu, and down (y += w2 . sact) ----
  {
    K::MoeShape ms; ms.hidden = 5120; ms.inter = 2304; ms.c0 = 0; ms.nc = 576; ms.ref_round = false;  // fp32 flow: errors comparable to 1e-6
    const double bytes_gu = 2.0 * 576 * 5120 + 2.0 * 18 * 160, bytes_dn = 5120.0 * 576 + 160.0 * 18;
    auto xp = make_x(5120, RMAX, 5120);
    const uint16_t *x = xp.first;
    std::vector<float> hs_(static_cast<size_t>(RMAX) * 576);
    { std::mt19937 g(77); std::normal_distribution<float> nd(0.f, 1.f); for (auto &v : hs_) v = bf2f(f2bf(nd(g))); }
    float *dsact = sycl::malloc_device<float>(hs_.size(), q);
    q.memcpy(dsact, hs_.data(), hs_.size() * 4).wait();
    float *a0 = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 576, q), *a1 = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 576, q);
    float *y0 = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 5120, q), *y1 = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 5120, q);
    std::vector<float> h0(static_cast<size_t>(RMAX) * 5120), h1(static_cast<size_t>(RMAX) * 5120);
    auto gu_dpas = [&](auto cfgtag, sycl::queue &qq, int l, int R, float *o) {
      using C = decltype(cfgtag);
      T::Mat m;
      m.w = W[6].w[l]; m.s = W[6].s[l]; m.w2 = W[7].w[l]; m.s2 = W[7].s[l]; m.ld = 5120; m.sld = 160; m.n = 576; m.k = 5120; m.xs = 5120;
      const float lim = ms.limit;
      auto epi = [=](int j, int r, float vg, float vu) [[intel::sycl_explicit_simd]] { o[static_cast<int64_t>(r) * 576 + j] = K::swiglu_clamped(vg, vu, lim, 1.f); };
      if (R > 4) {
        print_spill<TK<C8<C>, 1>>(qq, (std::string("sh_gu R8 nch") + std::to_string(C::NCH) + " ks" + std::to_string(C::KS)).c_str());
        return T::launch<TK<C8<C>, 1>, C8<C>, uint16_t>(qq, x, m, R, epi);
      }
      print_spill<TK<C, 1>>(qq, (std::string("sh_gu nch") + std::to_string(C::NCH) + " ks" + std::to_string(C::KS)).c_str());
      return T::launch<TK<C, 1>, C, uint16_t>(qq, x, m, R, epi);
    };
    auto dn_dpas = [&](auto cfgtag, sycl::queue &qq, int l, int R, float *o) {
      using C = decltype(cfgtag);
      T::Mat m;
      m.w = W[8].w[l]; m.s = W[8].s[l]; m.ld = 2304; m.sld = 72; m.n = 5120; m.k = 576; m.xs = 576;
      auto epi = [=](int j, int r, float v) [[intel::sycl_explicit_simd]] { o[static_cast<int64_t>(r) * 5120 + j] += v; };
      if (R > 4) {
        print_spill<TK<C8<C>, 2>>(qq, (std::string("sh_dn R8 nch") + std::to_string(C::NCH) + " ks" + std::to_string(C::KS)).c_str());
        return T::launch<TK<C8<C>, 2>, C8<C>, float>(qq, dsact, m, R, epi);
      }
      print_spill<TK<C, 2>>(qq, (std::string("sh_dn nch") + std::to_string(C::NCH) + " ks" + std::to_string(C::KS)).c_str());
      return T::launch<TK<C, 2>, C, float>(qq, dsact, m, R, epi);
    };
    auto gu_today = [&](sycl::queue &qq, int l, int R, float *o) { return K::shared_gate_up_fp8_v2(qq, ms, R, reinterpret_cast<const K::bf16 *>(x), W[6].w[l], W[6].s[l], W[7].w[l], W[7].s[l], o); };
    auto dn_today = [&](sycl::queue &qq, int l, int R, float *o) { return K::shared_down_fp8_v2(qq, ms, R, dsact, W[8].w[l], W[8].s[l], o); };
    struct GC { std::string name; std::function<sycl::event(sycl::queue &, int, int, float *)> gu, dn; };
    std::vector<GC> gcs;
#define GCFG(NCH, KS) gcs.push_back({std::string("c") + #NCH + "k" + #KS, [&](sycl::queue &qq, int l, int R, float *o) { return gu_dpas(T::Cfg<NCH, KS, 2, 4, 1>{}, qq, l, R, o); }, [&](sycl::queue &qq, int l, int R, float *o) { return dn_dpas(T::Cfg<(NCH > 2 ? 2 : NCH), (KS > 3 ? 3 : KS), 2>{}, qq, l, R, o); }})
    GCFG(2, 16); GCFG(2, 8); GCFG(2, 4); GCFG(4, 8); GCFG(4, 4); GCFG(2, 2); GCFG(2, 1);
#undef GCFG
    for (int R : {1, 2, 3, 4, 5, 8}) {
      auto cmp = [&](const char *what, double byt, auto today, auto get, int cols) {
        q.memset(y0, 0, RMAX * 5120 * 4).wait();
        today(q, 0, R, y0).wait();
        q.memcpy(h0.data(), y0, static_cast<size_t>(R) * cols * 4).wait();
        const double t_dev = time_dev([&](int l) { qp.memset(y0, 0, RMAX * 5120 * 4); return today(qp, l, R, y0); });
        std::printf("RES %-9s R=%d %-12s dev=%8.2f us %6.1f GB/s(dev)\n", what, R, "today", t_dev, byt / (t_dev * 1e3));
        for (auto &c : gcs) {
          auto fn = get(c);
          q.memset(y1, 0, RMAX * 5120 * 4).wait();
          fn(q, 0, R, y1).wait();
          q.memcpy(h1.data(), y1, static_cast<size_t>(R) * cols * 4).wait();
          double d = 0, nn = 0;
          for (size_t i = 0; i < static_cast<size_t>(R) * cols; ++i) { const double e = h1[i] - h0[i]; d += e * e; nn += static_cast<double>(h0[i]) * h0[i]; }
          const double rel = std::sqrt(d / (nn > 0 ? nn : 1));
          long bad = 0;
          { const int R2 = R == 8 ? 5 : 8; q.memset(outb, 0, RMAX * 5120 * 4).wait(); fn(q, 0, R2, outb).wait(); q.memcpy(hb.data(), outb, static_cast<size_t>(R2) * cols * 4).wait();
            for (int r = 0; r < std::min(R, R2); ++r) for (int j = 0; j < cols; ++j) bad += std::memcmp(&h1[static_cast<size_t>(r) * cols + j], &hb[static_cast<size_t>(r) * cols + j], 4) != 0; }
          const double dev = time_dev([&](int l) { qp.memset(y1, 0, RMAX * 5120 * 4); return fn(qp, l, R, y1); });
          std::printf("RES %-9s R=%d %-12s dev=%8.2f us %6.1f GB/s(dev) relL2_vs_today=%.2e rowdiff=%ld speedup dev %.2fx\n", what, R, c.name.c_str(), dev, byt / (dev * 1e3), rel, bad, t_dev / dev);
          bad_total += (rel > 5e-5) || bad != 0;
        }
      };
      cmp("sh_gu", bytes_gu, gu_today, [](GC &c) { return c.gu; }, 576);
      cmp("sh_dn", bytes_dn, dn_today, [](GC &c) { return c.dn; }, 5120);
    }
    (void)a0; (void)a1;
  }

  // ---- PRODUCTION entry points (trunk_dpas.cpp) against today's production calls, with the production epilogues ----
  {
    auto ulps = [&](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t cnt, double &rel, long &maxu, long &ndiff) {
      double d = 0, nn = 0; maxu = 0; ndiff = 0;
      for (size_t i = 0; i < cnt; ++i) { const double x = bf2f(a[i]), y = bf2f(b[i]); d += (x - y) * (x - y); nn += y * y; const long u = std::labs(static_cast<long>(a[i]) - static_cast<long>(b[i])); maxu = std::max(maxu, u); ndiff += u != 0; }
      rel = std::sqrt(d / (nn > 0 ? nn : 1));
    };
    uint16_t *o1 = sycl::malloc_device<uint16_t>(static_cast<size_t>(RMAX) * 8192, q), *o2 = sycl::malloc_device<uint16_t>(static_cast<size_t>(RMAX) * 8192, q);
    std::vector<uint16_t> g1(static_cast<size_t>(RMAX) * 8192), g2(static_cast<size_t>(RMAX) * 8192);
    auto xp5120 = make_x(5120, RMAX, 5120), xp1280 = make_x(1280, RMAX, 1280), xp8192 = make_x(8192, RMAX, 8192);
    struct QC { const char *name; int mi, n, k; const uint16_t *x; };
    const QC qcs[] = {{"wq_a320", 0, 320, 5120, xp5120.first}, {"wkv", 2, 512, 5120, xp5120.first}, {"wq_b", 3, 8192, 1280, xp1280.first}};
    for (const QC &c : qcs) for (int R : {1, 2, 3, 4, 5, 8}) {   // TagBf: bf16 out, vs gemv_fp8_v2 (R <= 4; gemv_fp8 above 4: v2 falls back to it)
      for (int l = 0; l < std::min(L, 3); ++l) {
        K::gemv_fp8_v2<uint16_t, uint16_t>(q, c.x, W[c.mi].w[l], W[c.mi].s[l], R, c.n, c.k, o1, false);
        const bool ok = K::dpas_gemv(q, c.x, W[c.mi].w[l], W[c.mi].s[l], R, c.n, c.k, o2, nullptr, false);
        q.wait();
        q.memcpy(g1.data(), o1, static_cast<size_t>(R) * c.n * 2).wait(); q.memcpy(g2.data(), o2, static_cast<size_t>(R) * c.n * 2).wait();
        double rel; long mu, nd; ulps(g2, g1, static_cast<size_t>(R) * c.n, rel, mu, nd);
        std::printf("PROD QKV-bf16 %-9s R=%d layer %d ok=%d relL2_vs_v2=%.2e max_ulp=%ld ndiff=%ld/%zu\n", c.name, R, l, ok, rel, mu, nd, static_cast<size_t>(R) * c.n);
        bad_total += !ok || rel > 4e-3 || mu > 2;
        // vs the callee of trunk_gemm<u16,u16> (gemv_fp8, XEN_DS41_GEMV on): the non-v2 path that R = 5..8 take today
        K::gemv_fp8<uint16_t, uint16_t>(q, c.x, W[c.mi].w[l], W[c.mi].s[l], R, c.n, c.k, o1, false);
        q.wait(); q.memcpy(g1.data(), o1, static_cast<size_t>(R) * c.n * 2).wait();
        ulps(g2, g1, static_cast<size_t>(R) * c.n, rel, mu, nd);
        std::printf("PROD QKV-bf16-vs-trunk_gemm_callee %-9s R=%d layer %d relL2=%.2e max_ulp=%ld ndiff=%ld/%zu\n", c.name, R, l, rel, mu, nd, static_cast<size_t>(R) * c.n);
        bad_total += rel > 4e-3 || mu > 2;
      }
    }
    // TagFr: wo_b, float out rounded to bf16 values, vs trunk path gemv_fp8<u16,float>(round_out = true)
    for (int R : {1, 2, 3, 4, 5, 8}) {
      for (int l = 0; l < std::min(L, 3); ++l) {
        K::gemv_fp8<uint16_t, float>(q, xp8192.first, W[5].w[l], W[5].s[l], R, 1280, 8192, out, true);
        const bool ok = K::dpas_gemv(q, xp8192.first, W[5].w[l], W[5].s[l], R, 1280, 8192, nullptr, outb, true);
        q.wait();
        q.memcpy(ho.data(), out, static_cast<size_t>(R) * 1280 * 4).wait(); q.memcpy(hb.data(), outb, static_cast<size_t>(R) * 1280 * 4).wait();
        double d = 0, nn = 0; long nd = 0, notbf = 0; float mx = 0;
        for (size_t i = 0; i < static_cast<size_t>(R) * 1280; ++i) { const double e = hb[i] - ho[i]; d += e * e; nn += static_cast<double>(ho[i]) * ho[i]; nd += hb[i] != ho[i]; uint32_t u; std::memcpy(&u, &hb[i], 4); notbf += (u & 0xffffu) != 0; mx = std::max(mx, std::fabs(hb[i] - ho[i])); }
        std::printf("PROD WOB-round wo_b R=%d layer %d ok=%d relL2_vs_trunk=%.2e ndiff=%ld/%zu not_bf16_valued=%ld\n", R, l, ok, std::sqrt(d / (nn > 0 ? nn : 1)), nd, static_cast<size_t>(R) * 1280, notbf);
        bad_total += !ok || notbf != 0 || std::sqrt(d / (nn > 0 ? nn : 1)) > 4e-3;
      }
    }
    // shared_down with a pre-filled NONZERO y: y += v must equal today's
    {
      K::MoeShape ms; ms.hidden = 5120; ms.inter = 2304; ms.c0 = 0; ms.nc = 576;
      std::vector<float> hs_(static_cast<size_t>(RMAX) * 576), yinit(static_cast<size_t>(RMAX) * 5120);
      { std::mt19937 g(78); std::normal_distribution<float> nd(0.f, 1.f); for (auto &v : hs_) v = bf2f(f2bf(nd(g))); for (auto &v : yinit) v = nd(g) * 3.f; }
      float *dsa = sycl::malloc_device<float>(hs_.size(), q), *ya = sycl::malloc_device<float>(yinit.size(), q), *yb = sycl::malloc_device<float>(yinit.size(), q);
      q.memcpy(dsa, hs_.data(), hs_.size() * 4).wait();
      for (bool rr : {true, false}) for (int R : {1, 3, 4, 5, 8}) {
        ms.ref_round = rr;
        q.memcpy(ya, yinit.data(), yinit.size() * 4); q.memcpy(yb, yinit.data(), yinit.size() * 4); q.wait();
        K::shared_down_fp8_v2(q, ms, R, dsa, W[8].w[0], W[8].s[0], ya);
        const bool ok = K::dpas_shared_down(q, ms, R, dsa, W[8].w[0], W[8].s[0], yb);
        q.wait();
        q.memcpy(ho.data(), ya, static_cast<size_t>(R) * 5120 * 4).wait(); q.memcpy(hb.data(), yb, static_cast<size_t>(R) * 5120 * 4).wait();
        double d = 0, nn = 0;
        for (size_t i = 0; i < static_cast<size_t>(R) * 5120; ++i) { const double e = hb[i] - ho[i]; d += e * e; nn += static_cast<double>(ho[i]) * ho[i]; }
        std::printf("PROD SHARED-down-prefilled ref_round=%d R=%d ok=%d relL2_vs_today=%.2e (y init nonzero)\n", rr, R, ok, std::sqrt(d / (nn > 0 ? nn : 1)));
        bad_total += !ok || std::sqrt(d / (nn > 0 ? nn : 1)) > 1e-5;
      }
      // gate|up production entry, ref_round true (the real setting): bf16-rounded outputs vs today's
      std::vector<uint16_t> ha, hb2;
      float *y0 = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 576, q), *y1 = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * 576, q);
      std::vector<float> h0(static_cast<size_t>(RMAX) * 576), h1(static_cast<size_t>(RMAX) * 576);
      for (int R : {1, 4, 5, 8}) {
        ms.ref_round = true;
        const uint16_t *xx = xp5120.first;
        K::shared_gate_up_fp8_v2(q, ms, R, reinterpret_cast<const K::bf16 *>(xx), W[6].w[0], W[6].s[0], W[7].w[0], W[7].s[0], y0);
        const bool ok = K::dpas_shared_gate_up(q, ms, R, reinterpret_cast<const K::bf16 *>(xx), W[6].w[0], W[6].s[0], W[7].w[0], W[7].s[0], y1);
        q.wait();
        q.memcpy(h0.data(), y0, static_cast<size_t>(R) * 576 * 4).wait(); q.memcpy(h1.data(), y1, static_cast<size_t>(R) * 576 * 4).wait();
        double d = 0, nn = 0; long nd = 0;
        for (size_t i = 0; i < static_cast<size_t>(R) * 576; ++i) { const double e = h1[i] - h0[i]; d += e * e; nn += static_cast<double>(h0[i]) * h0[i]; nd += h1[i] != h0[i]; }
        std::printf("PROD SHARED-gateup ref_round=1 R=%d ok=%d relL2_vs_today=%.2e ndiff=%ld/%zu\n", R, ok, std::sqrt(d / (nn > 0 ? nn : 1)), nd, static_cast<size_t>(R) * 576);
        bad_total += !ok || std::sqrt(d / (nn > 0 ? nn : 1)) > 4e-3;
      }
      (void)ha; (void)hb2;
    }
  }

  // ---- synthetic exactness: EVERY e4m3 code (subnormals included) x several scale bytes, one-hot x: out must equal e4m3(code) * 2^(s-127) EXACTLY (checks fp32-subnormal handling of the decode on the card) ----
  {
    const int SN = 256, SK = 64;
    int bad_exact = 0; long checked = 0;
    for (int sbyte : {127, 120, 134, 100, 113}) {
      std::vector<uint8_t> hw(static_cast<size_t>(SN) * SK), hs(static_cast<size_t>(SN / 32) * (SK / 32), static_cast<uint8_t>(sbyte));
      for (int j = 0; j < SN; ++j) for (int c = 0; c < SK; ++c) { uint8_t code = static_cast<uint8_t>((j * 7 + c * 13 + j / 16) & 0xff); if ((code & 0x7f) == 0x7f) code = 0; hw[static_cast<size_t>(j) * SK + c] = code; }
      uint8_t *dw = up(hw), *ds = up(hs);
      for (int pass = 0; pass < SK / 8; ++pass) {
        std::vector<uint16_t> xs(static_cast<size_t>(8) * SK, 0);
        for (int r = 0; r < 8; ++r) xs[static_cast<size_t>(r) * SK + pass * 8 + r] = 0x3f80;  // 1.0 bf16
        uint16_t *dxx = sycl::malloc_device<uint16_t>(xs.size(), q); q.memcpy(dxx, xs.data(), xs.size() * 2).wait();
        float *dout = sycl::malloc_device<float>(static_cast<size_t>(8) * SN, q);
        const bool ok = K::dpas_gemv(q, dxx, dw, ds, 8, SN, SK, nullptr, dout, false);
        q.wait();
        std::vector<float> ho2(static_cast<size_t>(8) * SN); q.memcpy(ho2.data(), dout, ho2.size() * 4).wait();
        for (int r = 0; r < 8; ++r) for (int j = 0; j < SN; ++j) {
          const float want = K::fp8dec::e4m3(hw[static_cast<size_t>(j) * SK + pass * 8 + r]) * K::fp8dec::e8m0(static_cast<uint8_t>(sbyte));
          float got = ho2[static_cast<size_t>(r) * SN + j];
          ++checked; if (!ok || !(got == want)) { if (bad_exact < 5) std::printf("EXACT MISMATCH s=%d j=%d col=%d code=0x%02x got %.9g want %.9g ok=%d\n", sbyte, j, pass * 8 + r, hw[static_cast<size_t>(j) * SK + pass * 8 + r], got, want, ok); ++bad_exact; }
        }
        sycl::free(dxx, q); sycl::free(dout, q);
      }
      sycl::free(dw, q); sycl::free(ds, q);
    }
    std::printf("SYNTH EXACT: %ld element checks (all e4m3 codes x scale bytes 127,120,134,100,113), mismatches %d\n", checked, bad_exact);
    bad_total += bad_exact != 0;
  }
  std::printf("BAD_TOTAL %d\n", bad_total);
  return bad_total ? 1 : 0;
}
