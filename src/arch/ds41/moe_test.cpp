// Xenithium · ds41 moe kernels, host emulation test: the kernel bodies (moe_body.hpp) in the kernels' work decomposition (16 lanes x
// 8 k-splits per tile, one pick per item row in the down GEMM, TP slices of the inter dimension) vs the M1 host refs
// (ref_moe.cpp moe/expert). Experts are real packed int4 g128 tiles made by the engine's own pack_w4_gptq (xenithium_pack), dequantised
// for the reference. No SYCL, no device. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference (MIT).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41/moe_body.hpp"
#include "ds41/router_body.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels::ds41;
namespace kp = xenithium::kernels;
namespace ref = xenithium::arch::deepseek41::ref;
static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...)                                  \
  do {                                                 \
    if (c) ++g_pass;                                   \
    else {                                             \
      ++g_fail;                                        \
      std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

static uint16_t to_half_bits(float f) {  // normal range only (scales 1e-4 .. 1)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const int e = int((u >> 23) & 255) - 127 + 15;
  const uint32_t m = (u >> 13) & 1023u;
  const uint32_t r = (u >> 12) & 1u;  // round half up on the dropped bit
  uint32_t h = (uint32_t(e) << 10) | m;
  h += r;
  return uint16_t((u >> 31) << 15 | h);
}
static uint16_t to_bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
static float round_bf16(float f) {
  uint32_t u = uint32_t(to_bf16_bits(f)) << 16;
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}

// One packed matrix: n columns, kk rows (k). qw = GPTQ words [kk/8][n]; scales fp16 bits [kk/128][n].
struct QMat {
  int n = 0, kk = 0;
  std::vector<uint32_t> qw;
  std::vector<uint16_t> sc;
  std::vector<float> scf;
  void make(std::mt19937 &rng, int n_, int k_, float sc_lo, float sc_hi) {
    n = n_, kk = k_;
    qw.resize(size_t(kk / 8) * n);
    for (auto &w : qw) w = uint32_t(rng());
    sc.resize(size_t(kk / 128) * n);
    scf.resize(sc.size());
    std::uniform_real_distribution<float> u(sc_lo, sc_hi);
    for (size_t i = 0; i < sc.size(); ++i) {
      sc[i] = to_half_bits(u(rng));
      scf[i] = k::half_bits_to_float(sc[i]);
    }
  }
  // row-major float [n][k] dequantised weights for the reference
  void dequant(float *out) const {
    for (int c = 0; c < n; ++c)
      for (int kx = 0; kx < kk; ++kx) {
        const int q = int((qw[size_t(kx / 8) * n + c] >> (4 * (kx % 8))) & 15u);
        out[size_t(c) * kk + kx] = float(q - 8) * scf[size_t(kx / 128) * n + c];
      }
  }
};

struct Expert {
  QMat gate, up, down;
  std::vector<uint8_t> gu_codes, dn_codes;
  std::vector<uint16_t> gu_scales;
  void build(std::mt19937 &rng, int hidden, int inter, float lo, float hi) {
    gate.make(rng, inter, hidden, lo, hi);
    up.make(rng, inter, hidden, lo, hi);
    down.make(rng, hidden, inter, lo, hi);
    gu_codes.resize(size_t(hidden / 128) * (2 * inter / 16) * 1024);
    kp::pack_w4_gptq_cat(gate.qw.data(), up.qw.data(), inter, 2 * inter, hidden, gu_codes.data());
    dn_codes.resize(size_t(inter / 128) * (hidden / 16) * 1024);
    kp::pack_w4_gptq(down.qw.data(), hidden, inter, dn_codes.data());
    gu_scales.resize(size_t(hidden / 128) * 2 * inter);
    for (int g = 0; g < hidden / 128; ++g)
      for (int c = 0; c < inter; ++c) {
        gu_scales[size_t(g) * 2 * inter + c] = gate.sc[size_t(g) * inter + c];
        gu_scales[size_t(g) * 2 * inter + inter + c] = up.sc[size_t(g) * inter + c];
      }
  }
};

// ---- kernel emulation: one slice [c0, c0 + nc) of moe_gate_up, moe_down, shared_gate_up, shared_down -------------------------------
struct Shape {
  int hidden, inter, topk, c0, nc;
  float limit;
};
static void emu_gate_up(const Shape &s, const float *x, const int *idx, const float *wt, const std::vector<Expert> &ex, float *act) {
  const int splits = 8, kg = s.hidden / 128;
  for (int j = 0; j < s.topk; ++j) {
    const Expert &E = ex[idx[j]];
    for (int c = 0; c < s.nc; ++c) {
      const int col = s.c0 + c;
      float g = 0.f, u = 0.f;
      for (int ks = 0; ks < splits; ++ks) {  // the SLM sum, ks in order
        g += k::w4_col_groups(E.gu_codes.data(), E.gu_scales.data(), 2 * s.inter, col, ks, splits, kg, x, 0);
        u += k::w4_col_groups(E.gu_codes.data(), E.gu_scales.data(), 2 * s.inter, s.inter + col, ks, splits, kg, x, 0);
      }
      act[size_t(j) * s.nc + c] = k::swiglu_clamped(g, u, s.limit, wt[j]);
    }
  }
}
static void emu_down(const Shape &s, const int *idx, const std::vector<Expert> &ex, const float *act, float *y) {
  const int g0 = s.c0 / 128, g1 = g0 + s.nc / 128;
  for (int d = 0; d < s.hidden; ++d) {
    float a = 0.f;
    for (int j = 0; j < s.topk; ++j) {
      const Expert &E = ex[idx[j]];
      a += k::w4_col_groups(E.dn_codes.data(), E.down.sc.data(), s.hidden, d, g0, 1, g1, act + size_t(j) * s.nc, g0);
    }
    y[d] = a;
  }
}
static void emu_shared_gate_up(const Shape &s, const float *x, const float *w1, const float *w3, float *sact) {
  for (int c = 0; c < s.nc; ++c) {
    float g = 0.f, u = 0.f;
    for (int lid = 0; lid < 128; ++lid) {
      g += k::dense_dot(w1 + size_t(s.c0 + c) * s.hidden, x, 0, s.hidden, lid, 128);
      u += k::dense_dot(w3 + size_t(s.c0 + c) * s.hidden, x, 0, s.hidden, lid, 128);
    }
    sact[c] = k::swiglu_clamped(g, u, s.limit, 1.f);
  }
}
static void emu_shared_down(const Shape &s, const float *sact, const float *w2, float *y) {
  for (int d = 0; d < s.hidden; ++d) {
    float r = 0.f;
    for (int lid = 0; lid < 128; ++lid) r += k::dense_dot(w2 + size_t(d) * s.inter, sact, s.c0, s.nc, lid, 128);
    y[d] += r;
  }
}

struct Layer {
  int hidden, inter, E, topk;
  float limit, scale;
  std::vector<Expert> ex;
  std::vector<float> gate_w, bias, s1, s2, s3;  // shared weights bf16-rounded floats
  std::vector<float> d1, d2, d3;                // dequantised routed weights (flattened per expert) for the reference
  ref::MoeWeights mw;
};

static void make_layer(Layer &L, std::mt19937 &rng, int hidden, int inter, int E, int topk, float limit, float lo, float hi) {
  L.hidden = hidden, L.inter = inter, L.E = E, L.topk = topk, L.limit = limit, L.scale = 1.5f;
  std::normal_distribution<float> nd(0.f, 1.f);
  L.ex.resize(E);
  L.mw.d = hidden, L.mw.inter = inter, L.mw.n_experts = E, L.mw.topk = topk, L.mw.limit = limit, L.mw.route_scale = 1.5f;
  L.mw.w1.resize(E), L.mw.w2.resize(E), L.mw.w3.resize(E);
  for (int e = 0; e < E; ++e) {
    L.ex[e].build(rng, hidden, inter, lo, hi);
    L.mw.w1[e].resize(size_t(inter) * hidden), L.mw.w3[e].resize(size_t(inter) * hidden), L.mw.w2[e].resize(size_t(hidden) * inter);
    L.ex[e].gate.dequant(L.mw.w1[e].data());
    L.ex[e].up.dequant(L.mw.w3[e].data());
    L.ex[e].down.dequant(L.mw.w2[e].data());
  }
  L.gate_w.resize(size_t(E) * hidden), L.bias.resize(E);
  for (auto &v : L.gate_w) v = nd(rng) * 0.03f;
  for (auto &v : L.bias) v = nd(rng) * 0.1f;
  const float shi = hi * 0.5f;
  auto fill = [&](std::vector<float> &v, size_t n) {
    v.resize(n);
    for (auto &x : v) x = round_bf16(nd(rng) * shi * 4.6f);
  };
  fill(L.s1, size_t(inter) * hidden), fill(L.s3, size_t(inter) * hidden), fill(L.s2, size_t(hidden) * inter);
  L.mw.gate_w = L.gate_w, L.mw.bias = L.bias, L.mw.s1 = L.s1, L.mw.s2 = L.s2, L.mw.s3 = L.s3;
}

// full MoE forward as the kernels would run it, for `slices` TP slices summed; returns y and the picks
static void emu_moe(const Layer &L, const float *x, int slices, std::vector<float> &y, int *idx, float *wt) {
  k::RouterParams rp;
  rp.n_experts = L.E, rp.topk = L.topk, rp.route_scale = L.scale;
  std::vector<float> score(L.E);
  for (int e = 0; e < L.E; ++e) {
    float lg = 0.f;
    for (int lid = 0; lid < 128; ++lid) lg += k::router_dot(L.gate_w.data() + size_t(e) * L.hidden, x, L.hidden, lid, 128);
    score[e] = k::router_score(lg, 1.f);
  }
  k::router_select_row(score.data(), L.bias.data(), rp, idx, wt);
  y.assign(L.hidden, 0.f);
  const int nc = L.inter / slices;
  for (int sl = 0; sl < slices; ++sl) {
    Shape s{L.hidden, L.inter, L.topk, sl * nc, nc, L.limit};
    std::vector<float> act(size_t(L.topk) * nc), yp(L.hidden), sact(nc);
    emu_gate_up(s, x, idx, wt, L.ex, act.data());
    emu_down(s, idx, L.ex, act.data(), yp.data());
    emu_shared_gate_up(s, x, L.s1.data(), L.s3.data(), sact.data());
    emu_shared_down(s, sact.data(), L.s2.data(), yp.data());
    for (int i = 0; i < L.hidden; ++i) y[i] += yp[i];  // the 6-card sum
  }
}

static void compare(const char *name, const Layer &L, const float *x, int slices, bool print) {
  std::vector<float> y, ry(L.hidden);
  int idx[8], ridx[8];
  float wt[8], rwt[8];
  emu_moe(L, x, slices, y, idx, wt);
  ref::moe(L.mw, x, ry.data(), ridx, rwt);
  bool same = true;
  for (int j = 0; j < L.topk; ++j) same = same && idx[j] == ridx[j];
  double num = 0, den = 0, dot = 0, na = 0, nb = 0;
  for (int i = 0; i < L.hidden; ++i) {
    num = std::max(num, double(std::fabs(y[i] - ry[i])));
    den = std::max(den, double(std::fabs(ry[i])));
    dot += double(y[i]) * ry[i], na += double(y[i]) * y[i], nb += double(ry[i]) * ry[i];
  }
  const double rel = num / den, cosv = dot / std::sqrt(na * nb);
  CHECK(same, "%s: top-%d ids differ from ref", name, L.topk);
  CHECK(rel < 1e-4, "%s: max|y-ref|/max|ref| = %g", name, rel);
  CHECK(cosv > 0.9999999, "%s: cosine %.10f", name, cosv);
  if (print) std::printf("ds41-moe: %-34s ids identical=%d  rel err=%.3g  cosine=%.10f\n", name, int(same), rel, cosv);
}

int main() {
  std::mt19937 rng(2304);
  std::normal_distribution<float> nd(0.f, 1.f);

  // 1. layout: the body's tile decode equals naive dequant of the same codes (n = 2 * 2304 style, k = 5120 groups)
  {
    QMat m;
    m.make(rng, 64, 512, 0.002f, 0.01f);
    std::vector<uint8_t> codes(size_t(512 / 128) * (64 / 16) * 1024);
    kp::pack_w4_gptq(m.qw.data(), 64, 512, codes.data());
    std::vector<float> w(size_t(64) * 512), x(512);
    m.dequant(w.data());
    for (auto &v : x) v = nd(rng);
    double worst = 0;
    for (int c = 0; c < 64; ++c) {
      double a = 0;
      for (int kx = 0; kx < 512; ++kx) a += double(w[size_t(c) * 512 + kx]) * x[kx];
      const float got = k::w4_col_groups(codes.data(), m.sc.data(), 64, c, 0, 1, 4, x.data(), 0);
      worst = std::max(worst, std::fabs(got - a) / (1.0 + std::fabs(a)));
    }
    CHECK(worst < 1e-5, "w4 tile decode vs naive dequant: %g", worst);
    std::printf("ds41-moe: int4 tile decode vs dequant dot: worst rel %.3g\n", worst);
    // half decode
    for (float f : {1e-4f, 0.00391f, 0.5f, 1.f, 3.25f, 100.f, 6e4f}) CHECK(std::fabs(k::half_bits_to_float(to_half_bits(f)) - f) / f < 1e-3, "half %g", f);
  }

  // 2. clamp: both sides on the up branch, upper only on the gate branch
  {
    CHECK(k::swiglu_clamped(50.f, 50.f, 10.f, 1.f) == k::silu_f(10.f) * 10.f, "upper clamps");
    CHECK(k::swiglu_clamped(-50.f, -50.f, 10.f, 2.f) == k::silu_f(-50.f) * -10.f * 2.f, "gate unclamped below, up clamped to -10");
    CHECK(k::swiglu_clamped(-50.f, 3.f, 0.f, 1.f) == k::silu_f(-50.f) * 3.f, "limit 0 = no clamp");
  }

  // 3. small shape with big scales so the clamp bites; TP slices 1 and 3; 12 experts, top 6
  {
    Layer L;
    make_layer(L, rng, 512, 384, 12, 6, 10.f, 0.05f, 0.2f);
    std::vector<float> x(512);
    int clamped = 0;
    for (int t = 0; t < 6; ++t) {
      for (auto &v : x) v = nd(rng);
      for (int e = 0; e < 12; ++e)
        for (int c = 0; c < 384; ++c) {
          double a = 0, b = 0;
          for (int kx = 0; kx < 512; ++kx) a += double(L.mw.w1[e][size_t(c) * 512 + kx]) * x[kx], b += double(L.mw.w3[e][size_t(c) * 512 + kx]) * x[kx];
          clamped += (a > 10) + (std::fabs(b) > 10);
        }
      char nm[64];
      std::snprintf(nm, sizeof nm, "small 512/384 clamp-active slices=1 t=%d", t);
      compare(nm, L, x.data(), 1, t == 0);
      std::snprintf(nm, sizeof nm, "small 512/384 clamp-active slices=3 t=%d", t);
      compare(nm, L, x.data(), 3, false);
    }
    CHECK(clamped > 100, "clamp was exercised: %d values over the limit", clamped);
    std::printf("ds41-moe: small shape clamp exercised on %d gate/up values\n", clamped);
  }

  // 4. the real shape: hidden 5120, inter 2304, top 6 of 8 experts (memory), TP1 and TP6 (384 per slice = 3 groups)
  {
    Layer L;
    make_layer(L, rng, 5120, 2304, 8, 6, 10.f, 0.003f, 0.006f);
    std::vector<float> x(5120);
    for (int t = 0; t < 3; ++t) {
      for (auto &v : x) v = nd(rng);
      char nm[64];
      std::snprintf(nm, sizeof nm, "full 5120/2304 TP1 t=%d", t);
      compare(nm, L, x.data(), 1, true);
      std::snprintf(nm, sizeof nm, "full 5120/2304 TP6 t=%d", t);
      compare(nm, L, x.data(), 6, true);
    }
  }

  // 5. c220 m5-ffn: the reference's roundings
  {
    // bf16_round (device-safe bit version) == the test's own RNE, incl. ties, subnormal-ish and large values
    int bad = 0;
    for (int i = 0; i < 400000; ++i) {
      float f = nd(rng) * std::pow(2.f, float(int(rng() % 40) - 20));
      if (i % 5 == 0) {  // force exact ties: low 16 bits = 0x8000
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u = (u & 0xffff0000u) | 0x8000u;
        std::memcpy(&f, &u, 4);
      }
      bad += k::bf16_round(f) != round_bf16(f);
    }
    CHECK(bad == 0, "bf16_round differs from RNE on %d values", bad);

    // swiglu_clamped_ref = the reference's step order: gate, up bf16; clamp; silu * up * w in fp32; bf16
    int bad2 = 0, moved = 0;
    for (int i = 0; i < 100000; ++i) {
      const float g = nd(rng) * 6.f, u = nd(rng) * 6.f, w = 0.1f + std::fabs(nd(rng));
      float gb = round_bf16(g), ub = round_bf16(u);
      ub = ub > 10.f ? 10.f : (ub < -10.f ? -10.f : ub);
      gb = gb > 10.f ? 10.f : gb;
      const float want = round_bf16(k::silu_f(gb) * ub * w);
      bad2 += k::swiglu_clamped_ref(g, u, 10.f, w) != want;
      moved += want != k::swiglu_clamped(g, u, 10.f, w);
    }
    CHECK(bad2 == 0, "swiglu_clamped_ref differs from the step model on %d", bad2);
    CHECK(moved > 1000, "the rounding was not exercised (%d)", moved);

    // expert order: ascending id, skips idx < 0, picks are permuted slots
    int bad3 = 0;
    for (int i = 0; i < 20000; ++i) {
      int ids[8], ord[8];
      const int topk = 1 + int(rng() % 8);
      std::vector<int> pool(384);
      for (int e = 0; e < 384; ++e) pool[e] = e;
      std::shuffle(pool.begin(), pool.end(), rng);
      for (int j = 0; j < topk; ++j) ids[j] = (rng() % 7 == 0) ? -1 : pool[j];
      const int n = k::moe_pick_order(ids, topk, ord);
      int want = 0;
      for (int j = 0; j < topk; ++j) want += ids[j] >= 0;
      bad3 += n != want;
      for (int q2 = 0; q2 < n; ++q2) {
        bad3 += ids[ord[q2]] < 0;
        if (q2) bad3 += ids[ord[q2 - 1]] >= ids[ord[q2]];
      }
    }
    CHECK(bad3 == 0, "moe_pick_order wrong on %d checks", bad3);
    std::printf("ds41-moe: bf16_round / swiglu_clamped_ref / pick order: %d values differ from the unrounded fp32 product (so the rounding is exercised), 0 differences to the step model\n", moved);
  }

  // 6. XF4 (lossless mxfp4): tile decode, e8m0 scale per 32 k, TP slice and k-split structure, vs a naive dequant dot in double
  {
    const int n = 64, kk = 512;  // 4 groups of 128, 4 tiles
    std::vector<uint8_t> w(size_t(n) * (kk / 2)), sc(size_t(n) * (kk / 32));
    for (auto &b : w) b = uint8_t(rng());
    for (auto &b : sc) b = uint8_t(120 + rng() % 12);  // 2^-7 .. 2^4, no NaN
    std::vector<uint8_t> codes(size_t(kk / 128) * (n / 16) * 1024), s8(size_t(kk / 32) * n);
    for (int c = 0; c < n; ++c) {
      const int tile = c / 16, lane = c % 16;
      for (int kx = 0; kx < kk; kx += 2) {
        const int g = kx / 128, kg = kx % 128;
        codes[(size_t(g) * (n / 16) + tile) * 1024 + size_t(kg / 2) * 16 + lane] = w[size_t(c) * (kk / 2) + kx / 2];
      }
      for (int b = 0; b < kk / 32; ++b) s8[size_t(b) * n + c] = sc[size_t(c) * (kk / 32) + b];
    }
    std::vector<float> x(kk);
    for (auto &v : x) v = nd(rng);
    double worst = 0, worst_slice = 0, worst_split = 0;
    for (int c = 0; c < n; ++c) {
      double a = 0, abs_sum = 0;  // errors are measured against the sum of |terms| (fp32 cancellation, not the decode, sets the floor)
      for (int kx = 0; kx < kk; ++kx) {
        const uint8_t b = w[size_t(c) * (kk / 2) + kx / 2];
        const double term = double(k::e2m1_value((kx & 1) ? (b >> 4) : (b & 15u))) * double(k::e8m0_value(sc[size_t(c) * (kk / 32) + kx / 32])) * x[kx];
        a += term;
        abs_sum += std::fabs(term);
      }
      const float got = k::xf4_col_groups(codes.data(), s8.data(), n, c, 0, 1, kk / 128, x.data(), 0);
      worst = std::max(worst, std::fabs(got - a) / abs_sum);
      // a TP slice of k: groups 1..2 only, x pointing at group 1
      double as = 0, as_abs = 0;
      for (int kx = 128; kx < 384; ++kx) {
        const uint8_t b = w[size_t(c) * (kk / 2) + kx / 2];
        const double term = double(k::e2m1_value((kx & 1) ? (b >> 4) : (b & 15u))) * double(k::e8m0_value(sc[size_t(c) * (kk / 32) + kx / 32])) * x[kx];
        as += term;
        as_abs += std::fabs(term);
      }
      const float gs = k::xf4_col_groups(codes.data(), s8.data(), n, c, 1, 1, 3, x.data() + 128, 1);
      worst_slice = std::max(worst_slice, std::fabs(gs - as) / as_abs);
      // the kernel's strided k-splits (2 splits over 4 groups)
      float sp = 0.f;
      for (int ks = 0; ks < 2; ++ks) sp += k::xf4_col_groups(codes.data(), s8.data(), n, c, ks, 2, kk / 128, x.data(), 0);
      worst_split = std::max(worst_split, std::fabs(sp - a) / abs_sum);
    }
    CHECK(worst < 1e-6, "xf4 decode vs naive: %g", worst);
    CHECK(worst_slice < 1e-6, "xf4 TP slice vs naive: %g", worst_slice);
    CHECK(worst_split < 1e-6, "xf4 k-split vs naive: %g", worst_split);
    std::printf("ds41-moe: XF4 tile decode vs naive dequant dot: worst rel %.3g (slice %.3g, k-split %.3g)\n", worst, worst_slice, worst_split);
  }
  std::printf("ds41-moe: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
