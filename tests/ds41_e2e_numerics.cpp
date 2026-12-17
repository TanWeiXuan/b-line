// Xenithium · ds41 device-numerics checks, HOST SIDE ONLY (no SYCL device, no Level Zero): what the B70 may do differently from the host
// path of our kernels, measured on the REAL value ranges of the torch golden (tools/ds41_golden, layers 0 and 2 + head, 7 prompts).
//
// A GPU cannot be run here, so a device function is represented by models (stated in every row):
//   precise-bound  the result of the host function moved by a pseudo-random +-k ulp (k = the OpenCL/SYCL accuracy bound: exp 3, log1p 2,
//                  rsqrt 2, sin/cos 4, divide 2.5 -> 3): a worst case for "correct SYCL maths without fast-math"
//   native         the fast hardware path a fast-math build selects: exp = exp2(x * log2e) with the argument rounded to fp32, log1p(e) =
//                  log(1 + e) in fp32, sin/cos of an argument reduced in fp32, x / y = x * (1 / y) with the reciprocal rounded to fp32
// What is measured is the effect on the numbers the engine compares with the golden (coefficients, scores, top-6, bf16 outputs, fp4 codes).
// Also here: the SLM each kernel needs vs the B70 limit the Qwen4 kernels already assume.
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference and weights MIT.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "attn_args.hpp"
#include "attn_comp.hpp"
#include "ds41/hc_body.hpp"
#include "ds41/moe_body.hpp"
#include "ds41/router_body.hpp"
#include "ds41_e2e_io.hpp"

namespace A = xenithium::ds41::attn;
namespace K = xenithium::kernels::ds41;
using namespace e2e;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char *what) {
  (ok ? g_pass : g_fail)++;
  if (!ok) std::printf("  FAIL: %s\n", what);
}

// ---- models -------------------------------------------------------------------------------------------------------------------------
static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static int rnd_ulps(int k) {  // uniform in [-k, k]
  g_seed ^= g_seed << 13;
  g_seed ^= g_seed >> 7;
  g_seed ^= g_seed << 17;
  return static_cast<int>(g_seed % static_cast<uint64_t>(2 * k + 1)) - k;
}
static float bump(float x, int k) {  // x moved by a random whole number of ulps in [-k, k]
  if (x == 0.f || !std::isfinite(x)) return x;
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  const int d = rnd_ulps(k);
  u = (x > 0) ? u + static_cast<uint32_t>(d) : u - static_cast<uint32_t>(d);
  return __builtin_bit_cast(float, u);
}
static float exp_precise(float x) { return std::exp(x); }
static float exp_bound(float x) { return bump(std::exp(x), 3); }
static float exp_native(float x) { return static_cast<float>(std::exp2(static_cast<double>(x * 1.44269504088896341f))); }
static float log1p_precise(float x) { return std::log1p(x); }
static float log1p_bound(float x) { return bump(std::log1p(x), 2); }
static float rcp_f(float y) { return 1.0f / y; }
static float div_ieee(float x, float y) { return x / y; }
static float div_bound(float x, float y) { return bump(x / y, 3); }
static float div_native(float x, float y) { return x * rcp_f(y); }
static float rsqrt_precise(float x) { return 1.0f / std::sqrt(x); }
static float rsqrt_bound(float x) { return bump(1.0f / std::sqrt(x), 2); }
static float rsqrt_double(float x) { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(x))); }

struct Models {
  const char *name;
  float (*ex)(float);
  float (*l1p)(float);
  float (*dv)(float, float);
};
static const Models kModels[] = {{"precise (host libm)", exp_precise, log1p_precise, div_ieee},
                                 {"precise-bound (+-3/2/3 ulp)", exp_bound, log1p_bound, div_bound},
                                 {"native (fast-math model)", exp_native, log1p_precise, div_native}};

static std::string data_dir() {
  const char *h = std::getenv("HOME");
  return std::string(h ? h : "") + "/octoserver-tests/xenithium-upgrades/xen-ds41-data";
}

// ==============================================================================================================================================
// 1. SLM
// ==============================================================================================================================================
static void slm_table() {
  std::printf("\n== 1. Shared local memory per work-group (bytes) vs the B70 limit ==\n");
  constexpr int kLimit = 128 * 1024;  // Xe2 SLM per Xe core; the Qwen4 kernels assume this ceiling (src/kernels/attention/gqa_rows.cpp:40 static_assert(kSlm <= 128 * 1024))
  struct R {
    const char *name;
    size_t bytes;
  };
  const R rows[] = {
      {"attn core tile (CoreSlm: q 16 KiB + K sub-tile 32 keys 32 KiB + scores 4 KiB + state)", sizeof(A::CoreSlm)},
      {"compressor group (CompSlm)", sizeof(A::CompSlm)},
      {"indexer key (IdxKeySlm)", sizeof(A::IdxKeySlm)},
      {"indexer q prep (IdxQSlm)", sizeof(A::IdxQSlm)},
      {"indexer score (IdxScoreSlm: q 8 KiB + w)", sizeof(A::IdxScoreSlm)},
      {"kv prep / rmsnorm (PrepSlm)", sizeof(A::PrepSlm)},
      {"moe gate_up (local_accessor<float>(2 * 128))", 2 * 128 * 4},
      {"moe down (local_accessor<float>(128))", 128 * 4},
      {"hc partial / router scores / shared expert (reduce_over_group, runtime-managed)", 0},
  };
  for (const R &r : rows) std::printf("  %-96s %7zu B  %5.1f%% of 128 KiB  work-groups per Xe core by SLM: %zu\n", r.name, r.bytes, 100.0 * static_cast<double>(r.bytes) / kLimit, r.bytes ? kLimit / r.bytes : size_t(0));
  std::printf("  existing Qwen4 kernels (source comments): gqa_staged / gqa_fa 64 KiB, qsa 32 KiB, gqa_rows <= 128 KiB (static_assert); the core tile below is %.0f%% of the ceiling\n",
              100.0 * static_cast<double>(sizeof(A::CoreSlm)) / kLimit);
  check(sizeof(A::CoreSlm) <= kLimit, "core tile fits 128 KiB");
  check(sizeof(A::CoreSlm) <= 64 * 1024, "core tile fits the largest SLM use proven on the B70 by the Qwen4 kernels (64 KiB)");
  std::printf("  => fits the 128 KiB Xe2 SLM (%zu B), one work-group per Xe core; within the 64 KiB the Qwen4 kernels already use on the B70 (S0 still reads local_mem_size >= %zu)\n", sizeof(A::CoreSlm), sizeof(A::CoreSlm));
}

// ==============================================================================================================================================
// 2. mHC split (sigmoid, softmax, Sinkhorn divides)
// ==============================================================================================================================================
static void hc_split_var(const float mixes[24], const float *base, const float scale[3], int iters, float eps, const Models &M, float coef[24]) {
  auto sig = [&](float v) { return M.dv(1.f, 1.f + M.ex(-v)); };
  for (int j = 0; j < 4; ++j) {
    coef[j] = sig(mixes[j] * scale[0] + base[j]) + eps;
    coef[4 + j] = 2.f * sig(mixes[4 + j] * scale[1] + base[4 + j]);
  }
  float c[4][4];
  for (int j = 0; j < 4; ++j) {
    float mx = -3.4e38f;
    for (int k = 0; k < 4; ++k) {
      c[j][k] = mixes[8 + j * 4 + k] * scale[2] + base[8 + j * 4 + k];
      mx = c[j][k] > mx ? c[j][k] : mx;
    }
    float sum = 0.f;
    for (int k = 0; k < 4; ++k) sum += (c[j][k] = M.ex(c[j][k] - mx));
    for (int k = 0; k < 4; ++k) c[j][k] = M.dv(c[j][k], sum) + eps;
  }
  auto col = [&] {
    for (int k = 0; k < 4; ++k) {
      float s = 0.f;
      for (int j = 0; j < 4; ++j) s += c[j][k];
      for (int j = 0; j < 4; ++j) c[j][k] = M.dv(c[j][k], s + eps);
    }
  };
  auto row = [&] {
    for (int j = 0; j < 4; ++j) {
      float s = 0.f;
      for (int k = 0; k < 4; ++k) s += c[j][k];
      for (int k = 0; k < 4; ++k) c[j][k] = M.dv(c[j][k], s + eps);
    }
  };
  col();
  for (int it = 0; it < iters - 1; ++it) {
    row();
    col();
  }
  for (int j = 0; j < 4; ++j)
    for (int k = 0; k < 4; ++k) coef[8 + j * 4 + k] = c[j][k];
}

static void hc_check(const std::string &data, const std::vector<std::string> &prompts) {
  std::printf("\n== 2. mHC split + Sinkhorn on the golden mixes (sigmoid exp, softmax exp, 39 divides) ==\n");
  int64_t rows = 0;
  double lo = 1e30, hi = -1e30;
  double wm[3][3] = {};
  for (int li = 0; li < 2; ++li) {
    const int L = li == 0 ? 0 : 2;
    St w = St::open(data + (L == 0 ? "/m1/trunk-L00.safetensors" : "/m2/trunk-L02.safetensors"));
    for (int kind = 0; kind < 2; ++kind) {
      const std::string nm = std::string("layers.") + std::to_string(L) + (kind == 0 ? ".hc_attn_" : ".hc_ffn_");
      const std::vector<float> base = w.f32(nm + "base"), sc = w.f32(nm + "scale");
      for (const std::string &pr : prompts) {
        St g = St::open(data + "/golden/fq1/" + pr + "/prefill.safetensors");
        const std::string P = "layers." + std::to_string(L) + "/hc_split_sinkhorn.";
        const std::string suf = kind == 0 ? "" : "#1";
        if (!g.has(P + "mixes" + suf)) continue;
        const std::vector<float> mixes = g.f32(P + "mixes" + suf), o0 = g.f32(P + "out.0" + suf), o1 = g.f32(P + "out.1" + suf), o2 = g.f32(P + "out.2" + suf);
        const int n = static_cast<int>(mixes.size() / 24);
        for (int t = 0; t < n; ++t)
          for (int j = 0; j < 8; ++j) {
            const double a = mixes[static_cast<size_t>(t) * 24 + j] * sc[j < 4 ? 0 : 1] + base[static_cast<size_t>(j)];
            lo = std::min(lo, a);
            hi = std::max(hi, a);
          }
        for (size_t mi = 0; mi < 3; ++mi)
          for (int t = 0; t < n; ++t) {
            float coef[24];
            hc_split_var(mixes.data() + static_cast<size_t>(t) * 24, base.data(), sc.data(), 20, 1e-6f, kModels[mi], coef);
            for (int j = 0; j < 4; ++j) {
              wm[mi][0] = std::max<double>(wm[mi][0], std::fabs(coef[j] - o0[static_cast<size_t>(t) * 4 + j]));
              wm[mi][1] = std::max<double>(wm[mi][1], std::fabs(coef[4 + j] - o1[static_cast<size_t>(t) * 4 + j]));
            }
            for (int j = 0; j < 16; ++j) wm[mi][2] = std::max<double>(wm[mi][2], std::fabs(coef[8 + j] - o2[static_cast<size_t>(t) * 16 + j]));
          }
        rows += n;
      }
    }
  }
  std::printf("  %lld token-rows x 2 layers x 2 sub-blocks; sigmoid argument range seen on the golden: [%.3f, %.3f]\n", static_cast<long long>(rows / 4), lo, hi);
  for (int mi = 0; mi < 3; ++mi)
    std::printf("  %-30s max |coef - golden|: pre %.2e  post %.2e  comb %.2e\n", kModels[mi].name, wm[mi][0], wm[mi][1], wm[mi][2]);
  check(wm[0][0] < 2e-6 && wm[0][1] < 2e-6 && wm[0][2] < 2e-6, "hc coefficients (host libm) within 2e-6 of torch");
  check(wm[1][0] < 2e-5 && wm[1][1] < 2e-5 && wm[1][2] < 2e-5, "hc coefficients stay within 2e-5 of torch with +-3 ulp exp / divide");
  std::printf("  native model (x*(1/y), exp2 path) %s the 2e-5 budget\n", (wm[2][0] < 2e-5 && wm[2][1] < 2e-5 && wm[2][2] < 2e-5) ? "stays inside" : "EXCEEDS");
}

// ==============================================================================================================================================
// 3. router: softplus = log1p(exp(x)), sqrt, top-6
// ==============================================================================================================================================
static void router_check(const std::string &data, const std::vector<std::string> &prompts) {
  std::printf("\n== 3. router scores sqrt(softplus(logit)) and top-6 on the golden logits ==\n");
  int64_t tokens = 0;
  double lmin = 1e30, lmax = -1e30;
  int64_t flips[3] = {0, 0, 0};
  double wmax[3] = {0, 0, 0}, smax[3] = {0, 0, 0}, flip_gap[3] = {0, 0, 0};  // flip_gap: largest 6th/7th biased-score gap on a row whose set differs (a tie-level flip has a gap near 0)
  for (int L : {0, 2}) {
    St w = St::open(data + (L == 0 ? "/m1/trunk-L00.safetensors" : "/m2/trunk-L02.safetensors"));
    const std::vector<float> bias = w.f32("layers." + std::to_string(L) + ".ffn.gate.bias");
    for (const std::string &pr : prompts) {
      St g = St::open(data + "/golden/fq1/" + pr + "/prefill.safetensors");
      const std::string P = "layers." + std::to_string(L) + ".ffn.gate/";
      const std::vector<float> lg = g.f32(P + "router_logits"), gw = g.f32(P + "out.0"), topin = g.f32(P + "topk.in");
      const std::vector<int64_t> gi = g.i64(P + "out.1");
      const int n = static_cast<int>(lg.size() / 384);
      tokens += n;
      for (float v : lg) {
        lmin = std::min<double>(lmin, v);
        lmax = std::max<double>(lmax, v);
      }
      for (int mi = 0; mi < 3; ++mi) {
        const Models &M = kModels[mi];
        for (int t = 0; t < n; ++t) {
          float score[384];
          for (int e = 0; e < 384; ++e) {
            const float x = lg[static_cast<size_t>(t) * 384 + e];
            const float sp = x > 20.f ? x : M.l1p(M.ex(x));
            score[e] = mi == 1 ? bump(std::sqrt(sp), 1) : std::sqrt(sp);
            smax[mi] = std::max<double>(smax[mi], std::fabs(score[e] + bias[static_cast<size_t>(e)] - topin[static_cast<size_t>(t) * 384 + e]));
          }
          K::RouterParams rp;
          int idx[8];
          float wt[8];
          K::router_select_row(score, bias.data(), rp, idx, wt);
          std::set<int> a, b;
          for (int j = 0; j < 6; ++j) {
            a.insert(idx[j]);
            b.insert(static_cast<int>(gi[static_cast<size_t>(t) * 6 + j]));
          }
          flips[mi] += a != b;
          if (a != b) {  // the gap between the best pick and the best non-pick, in the golden's own biased scores
            std::vector<float> tb(topin.begin() + static_cast<long>(t) * 384, topin.begin() + static_cast<long>(t + 1) * 384);
            std::sort(tb.begin(), tb.end(), std::greater<float>());
            flip_gap[mi] = std::max<double>(flip_gap[mi], tb[5] - tb[6]);
          }
          if (a == b)
            for (int j = 0; j < 6; ++j)
              for (int j2 = 0; j2 < 6; ++j2)
                if (idx[j] == static_cast<int>(gi[static_cast<size_t>(t) * 6 + j2])) wmax[mi] = std::max<double>(wmax[mi], std::fabs(wt[j] - gw[static_cast<size_t>(t) * 6 + j2]));
        }
      }
    }
  }
  std::printf("  token-rows %lld (2 layers x 7 prompts), logit range [%.2f, %.2f] (softplus shortcut above 20)\n", static_cast<long long>(tokens), lmin, lmax);
  for (int mi = 0; mi < 3; ++mi)
    std::printf("  %-30s top-6 set differs on %lld rows (gap 6th/7th on those rows <= %.2e), max |score+bias - golden topk.in| %.2e, max |route weight - golden| %.2e\n", kModels[mi].name, static_cast<long long>(flips[mi]), flip_gap[mi], smax[mi], wmax[mi]);
  check(flips[0] <= 2 && flip_gap[0] < 1e-5, "router top-6 sets equal torch's with host libm, apart from exact near-ties (gap < 1e-5)");
  check(flips[1] <= 2 && flip_gap[1] < 1e-5, "router top-6 sets equal torch's with +-3 ulp exp / +-2 ulp log1p, apart from near-ties");
  check(wmax[1] < 2e-5, "route weights within 2e-5 of torch with bounded-ulp maths");
  std::printf("  (the native model %s)\n", flips[2] <= flips[0] ? "changes no top-6 set beyond the host-libm near-tie" : "CHANGES top-6 sets: use precise log1p/exp in the router");
}

// ==============================================================================================================================================
// 4. attention softmax: exp arguments and the merge division
// ==============================================================================================================================================
static void attn_softmax_check(const std::string &data) {
  std::printf("\n== 4. attention softmax exp arguments, weights, and the final 1/L ==\n");
  struct Sample {
    std::string pr;
    int L;
    int stride;
  };
  const Sample samples[] = {{"p5", 0, 1}, {"p5", 2, 1}, {"pL", 2, 97}};
  const float scale = 0.044194174f;
  double amin = 0, below20 = 0, total = 0, below87 = 0;
  double pmaxrel[3] = {0, 0, 0}, pmaxabs[3] = {0, 0, 0};
  int64_t flips[3] = {0, 0, 0}, nelem = 0, rcpflips = 0;
  for (const Sample &sm : samples) {
    St g = St::open(data + "/golden/fq1/" + sm.pr + "/prefill.safetensors");
    St w = St::open(data + (sm.L == 0 ? "/m1/trunk-L00.safetensors" : "/m2/trunk-L02.safetensors"));
    const std::string P = "layers." + std::to_string(sm.L) + ".attn/sparse_attn.";
    const std::vector<float> sink = w.f32("layers." + std::to_string(sm.L) + ".attn.attn_sink");
    const auto &qi = g.info(P + "q");
    const int T = static_cast<int>(qi.shape[1]), H = static_cast<int>(qi.shape[2]);
    const auto &ii = g.info(P + "idxs");
    const int topk = static_cast<int>(ii.shape[2]);
    const uint16_t *qp = reinterpret_cast<const uint16_t *>(g.ptr(P + "q"));
    const uint16_t *kp = reinterpret_cast<const uint16_t *>(g.ptr(P + "kv"));
    const int32_t *ip = reinterpret_cast<const int32_t *>(g.ptr(P + "idxs"));
    for (int t = T - 1; t >= 0; t -= sm.stride) {
      std::vector<int> js;
      for (int j = 0; j < topk; ++j)
        if (ip[static_cast<size_t>(t) * topk + j] >= 0) js.push_back(ip[static_cast<size_t>(t) * topk + j]);
      if (js.empty()) continue;
      for (int h = 0; h < H; h += 3) {
        std::vector<double> s(js.size());
        for (size_t a = 0; a < js.size(); ++a) {
          double acc = 0;
          const uint16_t *kr = kp + static_cast<size_t>(js[a]) * A::kD, *qr = qp + (static_cast<size_t>(t) * H + h) * A::kD;
          for (int d = 0; d < A::kD; ++d) acc += static_cast<double>(A::bf16f(qr[d])) * A::bf16f(kr[d]);
          s[a] = acc * scale;
        }
        double m = sink[static_cast<size_t>(h)];
        for (double v : s) m = std::max(m, v);
        std::vector<float> arg(js.size());
        for (size_t a = 0; a < js.size(); ++a) {
          arg[a] = static_cast<float>(s[a] - m);
          amin = std::min<double>(amin, arg[a]);
          below20 += arg[a] < -20.f;
          below87 += arg[a] < -87.f;
          total += 1;
        }
        const float sarg = static_cast<float>(sink[static_cast<size_t>(h)] - m);
        // reference weights in double, attention output o = sum p v (V = K) in double for the first 8 dims + all dims for the flip test
        double den = std::exp(static_cast<double>(sarg));
        for (float a : arg) den += std::exp(static_cast<double>(a));
        std::vector<double> o_ref(A::kD, 0.0);
        for (size_t a = 0; a < js.size(); ++a) {
          const double p = std::exp(static_cast<double>(arg[a])) / den;
          const uint16_t *kr = kp + static_cast<size_t>(js[a]) * A::kD;
          for (int d = 0; d < A::kD; ++d) o_ref[static_cast<size_t>(d)] += p * A::bf16f(kr[d]);
        }
        for (int mi = 0; mi < 3; ++mi) {
          const Models &M = kModels[mi];
          std::vector<float> e(js.size());
          float sum = M.ex(sarg);
          for (size_t a = 0; a < js.size(); ++a) {
            e[a] = M.ex(arg[a]);
            sum += e[a];
          }
          std::vector<double> o(A::kD, 0.0);
          for (size_t a = 0; a < js.size(); ++a) {
            const double pref = std::exp(static_cast<double>(arg[a])) / den;
            const double p = static_cast<double>(e[a]) / sum;
            pmaxabs[mi] = std::max(pmaxabs[mi], std::fabs(p - pref));
            if (pref > 1e-4) pmaxrel[mi] = std::max(pmaxrel[mi], std::fabs(p - pref) / pref);
            const uint16_t *kr = kp + static_cast<size_t>(js[a]) * A::kD;
            for (int d = 0; d < A::kD; ++d) o[static_cast<size_t>(d)] += static_cast<double>(e[a]) * A::bf16f(kr[d]);
          }
          // the final division: acc / L (reference) vs acc * (1 / L) (the merge kernel's code) vs the model's divide
          for (int d = 0; d < A::kD; ++d) {
            const float accf = static_cast<float>(o[static_cast<size_t>(d)]);
            const float refv = A::bfround(static_cast<float>(o_ref[static_cast<size_t>(d)]));
            const float got = A::bfround(M.dv(accf, sum));
            flips[mi] += refv != got;
            if (mi == 0) rcpflips += A::bfround(accf * (1.f / sum)) != A::bfround(accf / sum);
          }
        }
        nelem += A::kD;
      }
    }
  }
  std::printf("  exp arguments (s - running max, sink included): min %.2f, %.2f%% below -20, %.3f%% below -87 (underflow region), %.0f arguments\n", amin, 100 * below20 / total, 100 * below87 / total, total);
  for (int mi = 0; mi < 3; ++mi)
    std::printf("  %-30s softmax weight error: max abs %.2e, max rel (p > 1e-4) %.2e;  bf16 attention output differs from the double reference on %lld of %lld elements (%.4f%%)\n", kModels[mi].name, pmaxabs[mi], pmaxrel[mi], static_cast<long long>(flips[mi]),
                static_cast<long long>(nelem), 100.0 * static_cast<double>(flips[mi]) / static_cast<double>(nelem));
  std::printf("  merge kernel computes acc * (1 / L); torch divides acc / L: %lld of %lld bf16 outputs differ (%.5f%%)\n", static_cast<long long>(rcpflips), static_cast<long long>(nelem), 100.0 * static_cast<double>(rcpflips) / static_cast<double>(nelem));
  check(static_cast<double>(rcpflips) / static_cast<double>(nelem) < 1e-3, "acc * (1/L) instead of acc / L flips under 0.1% of bf16 outputs");
  check(pmaxrel[1] < 1e-5, "softmax weights within 1e-5 relative with +-3 ulp exp");
  check(100.0 * static_cast<double>(flips[1]) / static_cast<double>(nelem) < 0.5, "bf16 attention output flips below 0.5% with bounded-ulp exp / divide");
  std::printf("  (flips here include the bf16 rounding noise of float accumulation vs the double reference; compare models against each other)\n");
}

// ==============================================================================================================================================
// 5. rope sin / cos
// ==============================================================================================================================================
static void rope_check(const std::string &data) {
  std::printf("\n== 5. rope sin / cos: float32 angle pos * inv, positions up to 2047 (golden table) and up to 1M ==\n");
  St rt = St::open(data + "/golden/rope_tables.safetensors");
  const double ulp_cos_max[2] = {0, 0};
  (void)ulp_cos_max;
  for (int li = 0; li < 2; ++li) {
    const int L = li == 0 ? 0 : 2;
    const std::vector<float> inv = A::inv_freq_f32(64, L == 0 ? 10000.0 : 160000.0, L == 0 ? 0 : 65536, 16.0, 32.0, 1.0);
    const std::vector<float> tab = rt.f32("layers." + std::to_string(L) + "/freqs_cis");
    double e_libm = 0, e_bound = 0, e_native = 0, amax = 0;
    for (int pos = 0; pos < 2048; ++pos)
      for (int i = 0; i < 32; ++i) {
        const float ang = static_cast<float>(pos) * inv[static_cast<size_t>(i)];
        amax = std::max<double>(amax, ang);
        const double tc = tab[(static_cast<size_t>(pos) * 32 + i) * 2], ts = tab[(static_cast<size_t>(pos) * 32 + i) * 2 + 1];
        e_libm = std::max({e_libm, std::fabs(std::cos(ang) - tc), std::fabs(std::sin(ang) - ts)});
        e_bound = std::max({e_bound, std::fabs(bump(std::cos(ang), 4) - tc), std::fabs(bump(std::sin(ang), 4) - ts)});
        // native model: reduce the float32 angle with a float32 2*pi, then evaluate exactly
        const float twopi = 6.28318530717958647692f;
        const float red = ang - twopi * std::nearbyint(ang / twopi);
        e_native = std::max({e_native, std::fabs(std::cos(static_cast<double>(red)) - tc), std::fabs(std::sin(static_cast<double>(red)) - ts)});
      }
    std::printf("  layer %d (theta %s): max angle %.1f rad; max |cos/sin - torch table|: host libm %.2e, +-4 ulp bound %.2e, fp32-reduced native %.2e\n", L, L == 0 ? "1e4" : "1.6e5", amax, e_libm, e_bound, e_native);
    check(e_libm < 2e-7, "rope sin/cos with host libm within 2e-7 of the torch table (to 2047)");
    check(e_bound < 8e-7, "rope sin/cos with +-4 ulp bound within 8e-7 of the torch table");
    // long positions: truth = double sin of the SAME float32 angle
    double lm = 0, ln = 0;
    for (int pos : {4096, 16384, 65536, 131072, 262144, 524288, 1000000})
      for (int i = 0; i < 32; ++i) {
        const float ang = static_cast<float>(pos) * inv[static_cast<size_t>(i)];
        const double tc = std::cos(static_cast<double>(ang)), ts = std::sin(static_cast<double>(ang));
        const float twopi = 6.28318530717958647692f;
        const float red = ang - twopi * std::nearbyint(ang / twopi);
        lm = std::max({lm, std::fabs(std::cos(ang) - tc), std::fabs(std::sin(ang) - ts)});
        ln = std::max({ln, std::fabs(std::cos(static_cast<double>(red)) - tc), std::fabs(std::sin(static_cast<double>(red)) - ts)});
      }
    std::printf("      positions 4096..1M vs double sin/cos of the same float32 angle: host libm %.2e, fp32-reduced native %.2e\n", lm, ln);
    // effect on bf16: the golden rope.in -> rope.out of the q tails (prefill p5), with variant cos/sin
    St g = St::open(data + "/golden/fq1/p5/prefill.safetensors");
    const std::string P = "layers." + std::to_string(L) + ".attn/rope.";
    const std::vector<float> xin = g.f32(P + "in"), xout = g.f32(P + "out");
    const int T = static_cast<int>(g.info(P + "in").shape[1]), H = static_cast<int>(g.info(P + "in").shape[2]);
    int64_t fl[3] = {0, 0, 0}, n = 0;
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < H; ++h)
        for (int i = 0; i < 32; ++i) {
          const float ang = static_cast<float>(t) * inv[static_cast<size_t>(i)];
          const float x0 = xin[(static_cast<size_t>(t) * H + h) * 64 + 2 * i], x1 = xin[(static_cast<size_t>(t) * H + h) * 64 + 2 * i + 1];
          const float twopi = 6.28318530717958647692f;
          const float red = ang - twopi * std::nearbyint(ang / twopi);
          const float cs[3][2] = {{std::cos(ang), std::sin(ang)}, {bump(std::cos(ang), 4), bump(std::sin(ang), 4)}, {static_cast<float>(std::cos(static_cast<double>(red))), static_cast<float>(std::sin(static_cast<double>(red)))}};
          for (int mi = 0; mi < 3; ++mi) {
            const float y0 = A::bfround(x0 * cs[mi][0] - x1 * cs[mi][1]), y1 = A::bfround(x0 * cs[mi][1] + x1 * cs[mi][0]);
            fl[mi] += (y0 != xout[(static_cast<size_t>(t) * H + h) * 64 + 2 * i]) + (y1 != xout[(static_cast<size_t>(t) * H + h) * 64 + 2 * i + 1]);
          }
          n += 2;
        }
    std::printf("      bf16 rope output vs golden rope.out (%lld values): host libm %lld differ, +-4 ulp bound %lld, fp32-reduced native %lld\n", static_cast<long long>(n), static_cast<long long>(fl[0]), static_cast<long long>(fl[1]), static_cast<long long>(fl[2]));
    check(fl[1] <= std::max<int64_t>(8, n / 2000), "bounded-ulp sin/cos flips at most 0.05% of the bf16 rope outputs");
  }
}

// ==============================================================================================================================================
// 6. fp32 divide in the fake quant (E4M3-scale fp4: divide by a scale that is not a power of two)
// ==============================================================================================================================================
static void fq4_div(float *x, int n, int block, bool e4m3_scale, float (*dv)(float, float), int64_t *sflips_out = nullptr) {
  for (int b = 0; b < n; b += block) {
    float amax = 0.f;
    for (int j = 0; j < block; ++j) amax = A::fmax_(amax, A::fabs_(x[b + j]));
    float s;
    if (e4m3_scale) {
      amax = A::fmax_(amax, 6.f * (1.0f / 512.0f));
      s = A::q_e4m3(dv(amax, 6.f));
    } else {
      amax = A::fmax_(amax, 6.f * A::pow2i(-126));
      s = A::round_scale(amax, dv(1.0f, 6.0f));
    }
    for (int j = 0; j < block; ++j) {
      float t = dv(x[b + j], s);
      t = t > 6.f ? 6.f : (t < -6.f ? -6.f : t);
      x[b + j] = A::bfround(A::q_e2m1(t) * s);
    }
  }
  (void)sflips_out;
}
static void div_check(const std::string &data) {
  std::printf("\n== 6. fp32 divide in the fp4 / fp8 fake quant on the golden tensors ==\n");
  struct Job {
    const char *what;
    std::string pr, in, out;
    int block;
    bool e4;
  };
  const Job jobs[] = {{"compressed KV fp4 (E4M3 scale / 16, divide by a non-power-of-2)", "pL", "layers.2.attn/fakequant_fp4_b16.in", "layers.2.attn/fakequant_fp4_b16.out", 16, true},
                      {"compressed KV fp4, short prompts", "p5", "layers.2.attn/fakequant_fp4_b16.in", "layers.2.attn/fakequant_fp4_b16.out", 16, true},
                      {"indexer key fp4 (E8M0 scale / 32, power of 2)", "pL", "layers.2.attn.indexer/fakequant_fp4_b32.in", "layers.2.attn.indexer/fakequant_fp4_b32.out", 32, false},
                      {"indexer q fp4 (E8M0 scale / 32)", "p5", "layers.2.attn.indexer/fakequant_fp4_b32.in#1", "layers.2.attn.indexer/fakequant_fp4_b32.out#1", 32, false}};
  for (const Job &j : jobs) {
    St g = St::open(data + "/golden/fq1/" + j.pr + "/prefill.safetensors");
    const std::vector<float> in = g.f32(j.in), out = g.f32(j.out);
    int64_t bad[3] = {0, 0, 0};
    float (*dvs[3])(float, float) = {div_ieee, div_bound, div_native};
    for (int mi = 0; mi < 3; ++mi) {
      std::vector<float> x = in;
      fq4_div(x.data(), static_cast<int>(x.size()), j.block, j.e4, dvs[mi]);
      for (size_t i = 0; i < x.size(); ++i) bad[mi] += x[i] != out[i];
    }
    std::printf("  %-66s %9zu values: IEEE divide %lld differ from torch, +-3 ulp divide %lld, x*(1/y) %lld\n", j.what, in.size(), static_cast<long long>(bad[0]), static_cast<long long>(bad[1]), static_cast<long long>(bad[2]));
    check(bad[0] == 0, "fake quant with IEEE divide equals torch bit for bit");
    if (j.e4 && bad[2] > 0) std::printf("      => an approximate divide (what fast-math / default device division gives) flips fp4 codes: IEEE fp32 divide REQUIRED on the device\n");
  }
  // fp8 activation quant: scale is a power of two, so x / s is exact in either form
  {
    St g = St::open(data + "/golden/fq1/p5/prefill.safetensors");
    const std::vector<float> in = g.f32("layers.0.attn/fakequant_fp8.in"), out = g.f32("layers.0.attn/fakequant_fp8.out");
    // (the golden in/out of the window KV include the rope; only the scale divide is exercised here, so compare IEEE vs x*(1/s) on the same input)
    std::vector<float> a = in, b = in;
    A::fq_fp8_block(a.data(), static_cast<int>(a.size()), 32);
    int64_t diff = 0;
    for (size_t i = 0; i < b.size(); i += 32) {
      float amax = 0.f;
      for (int j = 0; j < 32; ++j) amax = A::fmax_(amax, A::fabs_(b[i + j]));
      amax = A::fmax_(amax, 1e-4f);
      const float s = A::round_scale(amax, 1.0f / 448.0f);
      for (int j = 0; j < 32; ++j) {
        float t = b[i + j] * rcp_f(s);
        t = t > 448.f ? 448.f : (t < -448.f ? -448.f : t);
        diff += A::bfround(A::q_e4m3(t) * s) != a[i + static_cast<size_t>(j)];
      }
    }
    std::printf("  fp8 block-32 (power-of-2 scale), %zu values: x*(1/s) vs IEEE divide: %lld differ (expected 0: the reciprocal of a power of two is exact)\n", in.size(), static_cast<long long>(diff));
    check(diff == 0, "fp8 fake quant is divide-insensitive (power-of-2 scale)");
    (void)out;
  }
}

// ==============================================================================================================================================
// 7. rsqrt in RMSNorm
// ==============================================================================================================================================
static void rms_check(const std::string &data) {
  std::printf("\n== 7. RMSNorm 1/sqrt on the golden layer-0 / layer-2 attn_norm and ffn_norm (width 5120) ==\n");
  int64_t fl[3] = {0, 0, 0}, n = 0;
  for (int L : {0, 2}) {
    St w = St::open(data + (L == 0 ? "/m1/trunk-L00.safetensors" : "/m2/trunk-L02.safetensors"));
    for (const char *nm : {"attn_norm", "ffn_norm"}) {
      const std::vector<float> wt = w.f32("layers." + std::to_string(L) + "." + nm + ".weight");
      for (const char *pr : {"p0", "p5", "pL"}) {
        St g = St::open(data + "/golden/fq1/" + pr + "/prefill.safetensors");
        const std::string P = "layers." + std::to_string(L) + "." + nm + "/";
        const auto &ti = g.info(P + "in0");
        const int T = static_cast<int>(std::min<int64_t>(ti.shape[1], 64));
        const std::vector<float> xin = g.f32(P + "in0"), xo = g.f32(P + "out");
        for (int t = 0; t < T; ++t) {
          float part[128];
          for (int li = 0; li < 128; ++li) {
            float ss = 0.f;
            for (int i = 0; i < 40; ++i) {
              const float v = xin[static_cast<size_t>(t) * 5120 + li * 40 + i];
              ss += v * v;
            }
            part[li] = ss;
          }
          const float var = A::sum_partials(part, 128) / 5120.f + 1e-20f;
          const float rs[3] = {rsqrt_precise(var), rsqrt_bound(var), rsqrt_double(var)};
          for (int mi = 0; mi < 3; ++mi)
            for (int i = 0; i < 5120; ++i) fl[mi] += A::bfround(xin[static_cast<size_t>(t) * 5120 + i] * rs[mi] * wt[static_cast<size_t>(i)]) != xo[static_cast<size_t>(t) * 5120 + i];
          n += 5120;
        }
      }
    }
  }
  std::printf("  %lld bf16 outputs: host 1/sqrt %lld differ from torch, +-2 ulp rsqrt %lld, correctly rounded rsqrt %lld\n", static_cast<long long>(n), static_cast<long long>(fl[0]), static_cast<long long>(fl[1]), static_cast<long long>(fl[2]));
  check(static_cast<double>(fl[1]) / static_cast<double>(n) < 2e-3, "bounded-ulp rsqrt flips under 0.2% of the bf16 norm outputs");
}

int main(int argc, char **argv) {
  std::string data = data_dir();
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--data") data = argv[i + 1];
  const std::vector<std::string> prompts = {"p0", "p1", "p2", "p3", "p4", "p5", "pL"};
  std::printf("ds41-e2e-numerics: host only (no device). data=%s\n", data.c_str());
  slm_table();
  try {
    hc_check(data, prompts);
    router_check(data, prompts);
    attn_softmax_check(data);
    rope_check(data);
    div_check(data);
    rms_check(data);
  } catch (const std::exception &e) {
    std::printf("EXCEPTION: %s\n", e.what());
    ++g_fail;
  }
  std::printf("\nds41-e2e-numerics: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
