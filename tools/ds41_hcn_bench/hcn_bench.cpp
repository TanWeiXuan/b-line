// c732 one-card microbench: today's mHC + norm + act-quant chain (c510 fused launches + as-coded rmsnorm + fq) vs hc_norm_fused.
// Real 1214 shapes (hidden 5120, 4 streams, nsplit 20) and REAL trunk weights (hc fn/base/scale, attn_norm, ffn_norm) from a model dir.
// usage: hcn_bench --model DIR [--rows 1,3] [--layers 40] [--reps 20] [--probe]
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include "ds41/hc.hpp"
#include "ds41/hc_fused.hpp"
#include "ds41/hc_norm_fused.hpp"
#include "attn_core.hpp"
namespace K = xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;
using bf16 = K::hcbf16;
using u16 = uint16_t;
static sycl::queue *Q;
static std::vector<void *> g_alloc;
static void free_all() { try { if (Q) Q->wait(); } catch (...) {} for (void *p : g_alloc) sycl::free(p, *Q); g_alloc.clear(); }
template <class T> static T *dev(size_t n) { T *p = sycl::malloc_device<T>(n, *Q); if (!p) { std::printf("ABORT: device alloc failed\n"); free_all(); std::exit(4); } g_alloc.push_back(p); Q->memset(p, 0, n * sizeof(T)).wait(); return p; }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <class T> static std::vector<T> down(const T *p, size_t n) { std::vector<T> h(n); Q->memcpy(h.data(), p, n * sizeof(T)).wait(); return h; }
template <class T> static size_t bitdiff(const std::vector<T> &a, const std::vector<T> &b) { size_t d = 0; for (size_t i = 0; i < a.size(); ++i) if (std::memcmp(&a[i], &b[i], sizeof(T))) ++d; return d; }

// ---- today's norm + fq: VERBATIM copies of src/arch/ds41/forward_ops.cpp (rmsnorm<float>, fq_fp8_rows_bf16_to), same kWg and flags ----
namespace today {
constexpr int kWg = 128;
class RmsK; class FqBf16ToK;
sycl::event rmsnorm(sycl::queue &q, const float *x, const float *w, int rows, int n, float eps, bool round_in, uint16_t *out) {
  return q.parallel_for<RmsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int64_t r = static_cast<int64_t>(it.get_group(0));
    const int li = static_cast<int>(it.get_local_id(0));
    const float *xr = x + r * n;
    float ss = 0.f;
    for (int i = li; i < n; i += kWg) {
      float v = xr[i];
      if (round_in) v = A::bfround(v);
      ss += v * v;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float rs = 1.0f / sycl::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = li; i < n; i += kWg) {
      float v = xr[i];
      if (round_in) v = A::bfround(v);
      out[r * n + i] = A::f2bf(w[i] * (v * rs));
    }
  });
}
sycl::event fq_fp8_rows_bf16_to(sycl::queue &q, const uint16_t *src, uint16_t *dst, int64_t rows, int n) {
  const int nb = n / 32;
  return q.parallel_for<FqBf16ToK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(nb)), [=](sycl::id<2> id) {
    const int64_t off = static_cast<int64_t>(id[0]) * n + static_cast<int64_t>(id[1]) * 32;
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bf16f(src[off + i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) dst[off + i] = A::f2bf(t[i]);
  });
}
}  // namespace today

// ---- safetensors (tiny reader) ----
struct Tens { std::vector<uint8_t> raw; std::string dtype; };
static Tens st_read(const std::string &path, const std::string &name) {
  FILE *f = std::fopen(path.c_str(), "rb"); if (!f) { std::printf("ABORT: open %s\n", path.c_str()); std::exit(2); }
  uint64_t n = 0; if (std::fread(&n, 8, 1, f) != 1) std::exit(2);
  std::string h(n, 0); if (std::fread(&h[0], 1, n, f) != n) std::exit(2);
  size_t p = h.find("\"" + name + "\""); if (p == std::string::npos) { std::printf("ABORT: %s not in %s\n", name.c_str(), path.c_str()); std::exit(2); }
  size_t d = h.find("\"dtype\"", p), o = h.find("\"data_offsets\"", p);
  size_t q1 = h.find('"', h.find(':', d) + 1), q2 = h.find('"', q1 + 1);
  Tens t; t.dtype = h.substr(q1 + 1, q2 - q1 - 1);
  size_t b = h.find('[', o); unsigned long long a0 = 0, a1 = 0; std::sscanf(h.c_str() + b, "[%llu,%llu]", &a0, &a1);
  t.raw.resize(a1 - a0); std::fseek(f, static_cast<long>(8 + n + a0), SEEK_SET);
  if (std::fread(t.raw.data(), 1, t.raw.size(), f) != t.raw.size()) std::exit(2);
  std::fclose(f); return t;
}
static std::vector<float> to_f32(const Tens &t) {
  std::vector<float> v;
  if (t.dtype == "F32") { v.resize(t.raw.size() / 4); std::memcpy(v.data(), t.raw.data(), t.raw.size()); }
  else if (t.dtype == "BF16") { v.resize(t.raw.size() / 2); for (size_t i = 0; i < v.size(); ++i) { uint32_t u = static_cast<uint32_t>(t.raw[2 * i]) << 16 | static_cast<uint32_t>(t.raw[2 * i + 1]) << 24; std::memcpy(&v[i], &u, 4); } }
  else { std::printf("ABORT: dtype %s\n", t.dtype.c_str()); std::exit(2); }
  return v;
}
struct LayerW { float *fn_a, *fn_f, *base_a, *base_f, *nw_a, *nw_f; float sc_a[3], sc_f[3]; };
static float *up(const std::vector<float> &h) { float *p = dev<float>(h.size()); Q->memcpy(p, h.data(), h.size() * 4).wait(); return p; }
static LayerW load_layer(const std::string &dir, int L) {
  char fn[64]; std::snprintf(fn, sizeof fn, "/trunk-fp8-L%02d.safetensors", L); std::string path = dir + fn;
  auto g = [&](const char *n) { return to_f32(st_read(path, "layers." + std::to_string(L) + "." + n)); };
  LayerW w; w.fn_a = up(g("hc_attn_fn")); w.fn_f = up(g("hc_ffn_fn")); w.base_a = up(g("hc_attn_base")); w.base_f = up(g("hc_ffn_base"));
  w.nw_a = up(g("attn_norm.weight")); w.nw_f = up(g("ffn_norm.weight"));
  auto sa = g("hc_attn_scale"), sf = g("hc_ffn_scale"); for (int i = 0; i < 3; ++i) { w.sc_a[i] = sa[i]; w.sc_f[i] = sf[i]; }
  return w;
}
static void fill(float *p, size_t n, uint64_t seed, float s, bool round) {
  Q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
    uint64_t z = (i[0] + 1) * 0x9E3779B97F4A7C15ull + seed * 0xD1B54A32D192ED03ull; z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ull; z ^= z >> 27; z *= 0x94D049BB133111EBull; z ^= z >> 31;
    float u = (float)(uint32_t)(z >> 32) / 4294967296.f * 2.f - 1.f; float v = u * u * u * s * 2.f; p[i[0]] = round ? A::bfround(v) : v;  // cubic: heavy tail like activations
  }).wait();
}
static void fill_bf(bf16 *p, size_t n, uint64_t seed, float s) {
  Q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
    uint64_t z = (i[0] + 1) * 0x9E3779B97F4A7C15ull + seed; z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ull; z ^= z >> 27; z *= 0x94D049BB133111EBull; z ^= z >> 31;
    float u = (float)(uint32_t)(z >> 32) / 4294967296.f * 2.f - 1.f; p[i[0]] = bf16(u * u * u * s);
  }).wait();
}

struct State {
  int R; bf16 *stream, *stream2; float *partial, *ypre; u16 *xn, *xq; float *c0, *c1, *c2; float *coef_carry, *coef_attn, *coef_ffn; int *counter;
  State(int R_) : R(R_) {
    const size_t D = 5120; stream = dev<bf16>(R * 4 * D); stream2 = dev<bf16>(R * 4 * D); partial = dev<float>(R * 20 * 25); ypre = dev<float>(R * D);
    xn = dev<u16>(R * D); xq = dev<u16>(R * D); c0 = dev<float>(R * 24); c1 = dev<float>(R * 24); c2 = dev<float>(R * 24); counter = dev<int>(R);
    std::vector<float> id(R * 24, 0.f); for (int r = 0; r < R; ++r) id[r * 24] = 1.f; Q->memcpy(c0, id.data(), id.size() * 4).wait();
    coef_carry = c0; coef_attn = c1; coef_ffn = c2;
  }
};
static K::HcParams hp(const float *sc) { K::HcParams p; for (int i = 0; i < 3; ++i) p.scale[i] = sc[i]; p.iters = 20; p.eps = 1e-6f; p.norm_eps = 1e-6f; return p; }
static const float kEps = 1e-6f;

// ---- today: per-layer launches (forward.cpp hcf path, no taps) ----
static void t_front(State &S, const LayerW &w, K::HcShape hs) {   // 4 launches
  K::hc_mix_partial_f(*Q, hs, S.R, S.stream, w.fn_a, S.partial, 1);
  K::hc_pre_finish(*Q, hs, S.R, S.stream, S.coef_carry, S.ypre, S.partial, w.base_a, hp(w.sc_a), S.coef_attn);
  today::rmsnorm(*Q, S.ypre, w.nw_a, S.R, 5120, kEps, true, S.xn);
  today::fq_fp8_rows_bf16_to(*Q, S.xn, S.xq, S.R, 5120);
}
static void t_mid(State &S, const LayerW &w, K::HcShape hs, const float *yw) {  // 5 launches
  K::hc_post_partial(*Q, hs, S.R, yw, S.stream, S.coef_attn, S.stream2, w.fn_f, S.partial, 1);
  K::hc_finish4(*Q, hs, S.R, S.partial, w.base_f, hp(w.sc_f), S.coef_ffn);
  K::hc_pre<bf16>(*Q, hs, S.R, S.stream2, S.coef_attn, S.ypre);
  today::rmsnorm(*Q, S.ypre, w.nw_f, S.R, 5120, kEps, true, S.xn);
  today::fq_fp8_rows_bf16_to(*Q, S.xn, S.xq, S.R, 5120);
}
static void t_post(State &S, K::HcShape hs, const float *my) { K::hc_post_round_y(*Q, hs, S.R, my, S.stream2, S.coef_ffn, S.stream); }  // 1 launch
// ---- new ----
static void n_front(State &S, const LayerW &w, K::HcShape hs, bool first, const float *my_prev) {   // 1 launch
  if (first) K::hc_norm_fused<false, false>(*Q, hs, S.R, S.stream, nullptr, nullptr, S.coef_carry, nullptr, w.fn_a, w.base_a, hp(w.sc_a), S.partial, S.counter, S.coef_attn, w.nw_a, kEps, S.xn, S.xq);
  else K::hc_norm_fused<true, true>(*Q, hs, S.R, nullptr, my_prev, S.stream2, S.coef_carry, S.stream, w.fn_a, w.base_a, hp(w.sc_a), S.partial, S.counter, S.coef_attn, w.nw_a, kEps, S.xn, S.xq);
}
static void n_mid(State &S, const LayerW &w, K::HcShape hs, const float *yw) {   // 1 launch
  K::hc_norm_fused<true, false>(*Q, hs, S.R, nullptr, yw, S.stream, S.coef_attn, S.stream2, w.fn_f, w.base_f, hp(w.sc_f), S.partial, S.counter, S.coef_ffn, w.nw_f, kEps, S.xn, S.xq);
}
static void swapc(State &S) { std::swap(S.coef_carry, S.coef_ffn); }

struct Tm { double wall_us, dev_us; };
static Tm timeit(const std::function<void()> &f, int nl, bool prof, int reps) {  // wall: batch of reps on in-order queue / nl; dev: profiled single submits not available for lambdas -> use queue-profiling per-event below
  for (int i = 0; i < 3; ++i) f();
  Q->wait();
  std::vector<double> b;
  for (int k = 0; k < 15; ++k) { auto a = std::chrono::steady_clock::now(); for (int i = 0; i < reps; ++i) f(); Q->wait(); b.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / reps / nl); }
  (void)prof; return {med(b), 0.0};
}
static double evdur(sycl::event e) { e.wait(); return (e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0; }
template <class F> static double devmed(F f) { std::vector<double> d; for (int k = 0; k < 41; ++k) d.push_back(evdur(f())); return med(d); }

// ---- reduction-order probe: dump the 128 per-lane partials + the as-coded reduce_over_group result, search orders on the host ----
class ProbeRef; class ProbeLanes;
typedef std::vector<float> VF;
static float r_seq(const VF &v) { float a = v[0]; for (size_t i = 1; i < v.size(); ++i) a += v[i]; return a; }
static float r_half(VF v) { for (size_t off = v.size() / 2; off >= 1; off >>= 1) { for (size_t i = 0; i < off; ++i) v[i] += v[i + off]; if (off == 1) break; } return v[0]; }
static float r_adj(VF v) { for (size_t off = 1; off < v.size(); off <<= 1) for (size_t i = 0; i + off < v.size(); i += 2 * off) v[i] += v[i + off]; return v[0]; }
static float r_xorb(VF v, bool down) { // butterfly (every lane) lane 0
  if (!down) { for (size_t off = 1; off < v.size(); off <<= 1) { VF w = v; for (size_t i = 0; i < v.size(); ++i) w[i] = v[i] + v[i ^ off]; v = w; } }
  else { for (size_t off = v.size() / 2; off >= 1; off >>= 1) { VF w = v; for (size_t i = 0; i < v.size(); ++i) w[i] = v[i] + v[i ^ off]; v = w; if (off == 1) break; } }
  return v[0]; }
typedef float (*RF)(VF);
static float f_seq(VF v) { return r_seq(v); } static float f_half(VF v) { return r_half(v); } static float f_adj(VF v) { return r_adj(v); } static float f_xu(VF v) { return r_xorb(v, false); } static float f_xd(VF v) { return r_xorb(v, true); }
static void probe() {
  const int rows = 2048, n = 5120; float *x = dev<float>((size_t)rows * n); fill(x, (size_t)rows * n, 99, 1.f, true);
  float *ref = dev<float>(rows), *lanes = dev<float>((size_t)rows * 128);
  Q->parallel_for<ProbeRef>(sycl::nd_range<1>(rows * 128, 128), [=](sycl::nd_item<1> it) {
    const int r = it.get_group(0), li = it.get_local_id(0); float ss = 0.f;
    for (int i = li; i < n; i += 128) { float v = x[(size_t)r * n + i]; ss += v * v; }
    lanes[(size_t)r * 128 + li] = ss;
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()); if (li == 0) ref[r] = ss; }).wait();
  auto hr = down(ref, rows); auto hl = down(lanes, (size_t)rows * 128);
  struct C { const char *name; int sg; RF inner, outer; } cands[] = {};
  (void)cands;
  const char *nm[] = {"seq", "half", "adj", "xor-up", "xor-down"}; RF fs[] = {f_seq, f_half, f_adj, f_xu, f_xd};
  int best = 1 << 30;
  for (int sgs : {8, 16, 32, 64, 128}) for (int a = 0; a < 5; ++a) for (int b = 0; b < 5; ++b) {  // inner order inside a sub-group of sgs lanes, outer order over the 128/sgs sums
    size_t d = 0;
    for (int r = 0; r < rows; ++r) { VF sums; for (int g = 0; g < 128 / sgs; ++g) { VF l(hl.begin() + (size_t)r * 128 + g * sgs, hl.begin() + (size_t)r * 128 + (g + 1) * sgs); sums.push_back(fs[a](l)); }
      float v = (sums.size() == 1) ? sums[0] : fs[b](sums); if (std::memcmp(&v, &hr[r], 4)) ++d; }
    if (sgs == 128 && b > 0) continue;
    std::printf("probe sg=%d inner=%s outer=%s: %zu/%d rows differ\n", sgs, nm[a], nm[b], d, rows); best = std::min<int>(best, (int)d);
  }
  std::printf("probe best: %d differing rows\n", best);
}

int main(int argc, char **argv) {
  std::string model; std::vector<int> rowsv{1, 3}, wgs{512}; int nlayers = 40, reps = 20; bool dop = false;
  for (int i = 1; i < argc; ++i) { std::string a = argv[i];
    if (a == "--model") model = argv[++i]; else if (a == "--layers") nlayers = std::atoi(argv[++i]); else if (a == "--reps") reps = std::atoi(argv[++i]); else if (a == "--probe") dop = true;
    else if (a == "--wgs") { wgs.clear(); std::string s = argv[++i]; size_t p = 0; while (p < s.size()) { wgs.push_back(std::atoi(s.c_str() + p)); p = s.find(',', p); if (p == std::string::npos) break; ++p; } }
    else if (a == "--rows") { rowsv.clear(); std::string s = argv[++i]; size_t p = 0; while (p < s.size()) { rowsv.push_back(std::atoi(s.c_str() + p)); p = s.find(',', p); if (p == std::string::npos) break; ++p; } } }
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}}; Q = &q;
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  if (dop) { probe(); free_all(); return 0; }
  std::vector<LayerW> W; for (int L = 0; L < nlayers; ++L) W.push_back(load_layer(model, L));
  std::printf("loaded %d layers of real weights from the model dir\n", nlayers);
  K::HcShape hs; hs.hidden = 5120; hs.nsplit = 20;
  for (int wgv : wgs) for (int R : rowsv) {
    setenv("XEN_DS41_HC_NORM_WG", std::to_string(wgv).c_str(), 1);
    std::printf("\n==== rows %d, norm work-group %d ====\n", R, wgv);
    State T(R), N(R);
    float *yw = dev<float>(R * 5120), *my = dev<float>(R * 5120), *my_prev = dev<float>(R * 5120);
    // ---- identity: both chains, layer by layer, real weights, per-layer random attention / FFN outputs ----
    fill_bf(T.stream, R * 4 * 5120, 7, 3.f); Q->memcpy(N.stream, T.stream, R * 4 * 5120 * 2).wait();
    size_t dxn = 0, dxq = 0, dst = 0, dco = 0, tot = 0;
    for (int L = 0; L < nlayers; ++L) {
      const LayerW &w = W[L];
      fill(yw, R * 5120, 1000 + L, 0.7f, true); fill(my, R * 5120, 5000 + L, 0.7f, false);
      t_front(T, w, hs); n_front(N, w, hs, L == 0, my_prev); Q->wait();
      if (L > 0) { dst += bitdiff(down(T.stream, R * 4 * 5120LL), down(N.stream, R * 4 * 5120LL)); }
      dxn += bitdiff(down(T.xn, R * 5120), down(N.xn, R * 5120)); dxq += bitdiff(down(T.xq, R * 5120), down(N.xq, R * 5120)); dco += bitdiff(down(T.coef_attn, R * 24), down(N.coef_attn, R * 24)); tot += R * 5120;
      t_mid(T, w, hs, yw); n_mid(N, w, hs, yw); Q->wait();
      dxn += bitdiff(down(T.xn, R * 5120), down(N.xn, R * 5120)); dxq += bitdiff(down(T.xq, R * 5120), down(N.xq, R * 5120)); dco += bitdiff(down(T.coef_ffn, R * 24), down(N.coef_ffn, R * 24));
      dst += bitdiff(down(T.stream2, R * 4 * 5120LL), down(N.stream2, R * 4 * 5120LL)); tot += R * 5120;
      t_post(T, hs, my); swapc(T); swapc(N);
      Q->memcpy(my_prev, my, R * 5120 * 4).wait();
    }
    K::hc_post_round_y(*Q, hs, R, my, N.stream2, N.coef_carry, N.stream).wait();  // the last layer's explicit post on the new path (coef_carry = swapped ffn)
    dst += bitdiff(down(T.stream, R * 4 * 5120LL), down(N.stream, R * 4 * 5120LL));
    std::printf("IDENTITY %d layers: xn words differing %zu, xn_q %zu, stream %zu, coefs %zu (of %zu xn words per stage)\n", nlayers, dxn, dxq, dst, dco, tot);
    // ---- per call device time (isolated, one layer = layer 5 weights, steady state) ----
    const LayerW &w = W[std::min(5, nlayers - 1)];
    fill(yw, R * 5120, 11, 0.7f, true); fill(my, R * 5120, 12, 0.7f, false);
    auto ev = [&](auto fn) { return devmed(fn); };
    std::printf("TODAY per call device us (R=%d):\n", R);
    double s1 = ev([&] { return K::hc_mix_partial_f(*Q, hs, R, T.stream, w.fn_a, T.partial, 1); });
    double s2 = ev([&] { return K::hc_pre_finish(*Q, hs, R, T.stream, T.coef_carry, T.ypre, T.partial, w.base_a, hp(w.sc_a), T.coef_attn); });
    double s3 = ev([&] { return today::rmsnorm(*Q, T.ypre, w.nw_a, R, 5120, kEps, true, T.xn); });
    double s4 = ev([&] { return today::fq_fp8_rows_bf16_to(*Q, T.xn, T.xq, R, 5120); });
    double s5 = ev([&] { return K::hc_post_partial(*Q, hs, R, yw, T.stream, T.coef_attn, T.stream2, w.fn_f, T.partial, 1); });
    double s6 = ev([&] { return K::hc_finish4(*Q, hs, R, T.partial, w.base_f, hp(w.sc_f), T.coef_ffn); });
    double s7 = ev([&] { return K::hc_pre<bf16>(*Q, hs, R, T.stream2, T.coef_attn, T.ypre); });
    double s8 = ev([&] { return today::rmsnorm(*Q, T.ypre, w.nw_f, R, 5120, kEps, true, T.xn); });
    double s9 = ev([&] { return today::fq_fp8_rows_bf16_to(*Q, T.xn, T.xq, R, 5120); });
    double s10 = ev([&] { return K::hc_post_round_y(*Q, hs, R, my, T.stream2, T.coef_ffn, T.stream); });
    std::printf("  partial %.1f pre_finish %.1f rmsnorm %.1f fq %.1f | post_partial %.1f finish4 %.1f pre %.1f rmsnorm %.1f fq %.1f | post_round_y %.1f  => sum %.1f us / layer (10 launches)\n", s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s1+s2+s3+s4+s5+s6+s7+s8+s9+s10);
    std::printf("NEW per call device us (R=%d):\n", R);
    double n1 = ev([&] { return K::hc_norm_fused<false, false>(*Q, hs, R, N.stream, nullptr, nullptr, N.coef_carry, nullptr, w.fn_a, w.base_a, hp(w.sc_a), N.partial, N.counter, N.coef_attn, w.nw_a, kEps, N.xn, N.xq); });
    double n2 = ev([&] { return K::hc_norm_fused<true, false>(*Q, hs, R, nullptr, yw, N.stream, N.coef_attn, N.stream2, w.fn_f, w.base_f, hp(w.sc_f), N.partial, N.counter, N.coef_ffn, w.nw_f, kEps, N.xn, N.xq); });
    double n3 = ev([&] { return K::hc_norm_fused<true, true>(*Q, hs, R, nullptr, my, N.stream2, N.coef_carry, N.stream, w.fn_a, w.base_a, hp(w.sc_a), N.partial, N.counter, N.coef_attn, w.nw_a, kEps, N.xn, N.xq); });
    std::printf("  front(first) %.1f | front(post+round, layers>=1) %.1f | mid %.1f  => %.1f us / layer (2 launches: front + mid)\n", n1, n3, n2, n3 + n2);
    // ---- chain wall + device-summed per step (all layers, real weights, cold fn reads as in decode) ----
    auto chain_t = [&] { for (int L = 0; L < nlayers; ++L) { t_front(T, W[L], hs); t_mid(T, W[L], hs, yw); t_post(T, hs, my); swapc(T); } };
    auto chain_n = [&] { for (int L = 0; L < nlayers; ++L) { n_front(N, W[L], hs, L == 0, my); n_mid(N, W[L], hs, yw); swapc(N); } K::hc_post_round_y(*Q, hs, R, my, N.stream2, N.coef_carry, N.stream); };
    fill_bf(T.stream, R * 4 * 5120, 7, 3.f); fill_bf(N.stream, R * 4 * 5120, 7, 3.f);
    Tm a = timeit(chain_t, 1, false, 5), b = timeit(chain_n, 1, false, 5);
    std::printf("CHAIN %d layers wall per step: today %.0f us (%.2f ms), new %.0f us (%.2f ms); saved %.2f ms/step on one card\n", nlayers, a.wall_us, a.wall_us / 1000, b.wall_us, b.wall_us / 1000, (a.wall_us - b.wall_us) / 1000);
  }
  free_all();
  return 0;
}
