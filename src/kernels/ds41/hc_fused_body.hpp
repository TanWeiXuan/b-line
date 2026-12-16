// Xenithium · ds41 hyper-connection (mHC) fused-kernel bodies: the arithmetic of the fast mHC launches, free of SYCL types, so the
// host emulation test (tests/ds41_hc_fused.cpp) runs the SAME source the device runs. No SYCL here; the launches are in hc_fused.cpp.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (model.py / kernel.py, MIT).
// Ported from the c510 single-card study (hc_fast.cpp): finish4 (4 lanes per Sinkhorn row), the fused pre+finish and post+next-partial
// launches, the exact partial reduction order and 16-row tiling. Every op order below is the as-coded order of hc_body.hpp.
#pragma once

#include "ds41/hc_body.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace xenithium::kernels::ds41 {

// ---- the switch ---------------------------------------------------------------------------------------------------------------
// XEN_DS41_HC_FAST: unset / "" / "0" = the as-coded launches (hc.cpp), anything else = the fused launches (default ON).
// The fused path is bit-identical to the as-coded one (host test tests/ds41_hc_fused.cpp; on the card c510 measured 0 differing words).
// c542: split-K work-groups of the mHC partial (default 20, the c510 value; more = more parallel reads of the 2 MB fn matrix at one row,
// a different but fixed fp32 sum order of the partials). Read once. 1..128; the fused path also needs hc_fused_shape_ok.
inline int hc_split() {
  static const int v = [] {
    const char *e = std::getenv("XEN_DS41_HC_SPLIT");
    const int n = (e && *e) ? std::atoi(e) : 20;
    return (n >= 1 && n <= 128) ? n : 20;
  }();
  return v;
}
inline bool hc_fast_enabled() {
  const char *e = std::getenv("XEN_DS41_HC_FAST");
  return !(e && *e && std::string(e) == "0");
}

// The fused partial needs the split chunk to fit four 256-item tiles; the fused post+partial needs the chunk to divide the hidden
// size (each work-group then owns whole streams, so its post slice is exactly the slice of x it consumes).
inline bool hc_fused_shape_ok(int64_t hidden, int nsplit) {
  const int64_t K = kHcS * hidden, chunk = hc_chunk(K, nsplit);
  if (chunk > 4 * 256) return false;
  return hidden % chunk == 0;
}

// ---- math shims ---------------------------------------------------------------------------------------------------------------
// The device passes sycl::{exp,sqrt,native::recip,fma}; the host test passes std::{exp,sqrt}, 1/d and std::fma. One source, both sides.
struct HcHostMath {
  float exp(float v) const { return std::exp(v); }
  float sqrt(float v) const { return std::sqrt(v); }
  float recip(float d) const { return 1.f / d; }
  float fma(float a, float b, float c) const { return std::fma(a, b, c); }
};

// Correctly rounded fp32 division by Markstein's fma correction (positive normal x, d; no over/underflow). Replaces the ~40-instruction
// IEEE division sequence inside the Sinkhorn loops. c510 measured 0 of 268M random pairs differing from IEEE x/d on the card.
template <class M>
inline float hc_fdiv(M &m, float x, float d) {
  float y = m.recip(d);
  float e = m.fma(-d, y, 1.f);
  y = m.fma(y, e, y);
  e = m.fma(-d, y, 1.f);
  y = m.fma(y, e, y);
  const float q = x * y;
  const float r = m.fma(-d, q, x);
  return m.fma(r, y, q);
}

// ---- finish4: one sub-group of 16 lanes, lane j (= lane & 3) owns row j of the 4x4 Sinkhorn matrix ----------------------------
// Split into steps because the host runs the 16 lanes in lockstep: a cross-lane step reads the values committed by the previous step,
// which is exactly what select_from_group sees on the device (all lanes execute the same instruction).
template <class M>
inline void hc_finish4_init(M &m, int j, const float *partial, int nsplit, int64_t K, const float *base, const HcParams &p, float cm[4],
                            float &apre, float &apost, float c[4]) {
  // the row's partial sums in split order (hc_finish_row adds them in the same order), the flat RMS scale, the softmax init of row j
  for (int s = 0; s < nsplit; ++s) {
    const float *pp = partial + static_cast<int64_t>(s) * kHcPartial;
    for (int k = 0; k < 4; ++k) cm[k] += pp[8 + 4 * j + k];
    apre += pp[j];
    apost += pp[4 + j];
  }
  float ss = 0.f;
  for (int s = 0; s < nsplit; ++s) ss += partial[static_cast<int64_t>(s) * kHcPartial + kHcMix];
  const float rs = 1.f / m.sqrt(ss / static_cast<float>(K) + p.norm_eps);
  apre *= rs;
  apost *= rs;
  float mx = -3.4e38f;
  for (int k = 0; k < 4; ++k) {
    cm[k] *= rs;
    c[k] = cm[k] * p.scale[2] + base[8 + 4 * j + k];
    mx = c[k] > mx ? c[k] : mx;
  }
  float sum = 0.f;
  for (int k = 0; k < 4; ++k) {
    c[k] = m.exp(c[k] - mx);
    sum += c[k];
  }
  for (int k = 0; k < 4; ++k) c[k] = c[k] / sum + p.eps;
}

// One column normalisation (cross-lane): every lane sums its own column in the order j = 0..3 and divides its own element.
// SEL provides `template <int JJ> float pick(float v) const` (the device: select_from_group over the lane's own register, so JJ is a
// compile-time constant; the host: the value lane JJ committed for element `k`) and an `int k` the step sets.
template <class M, class SEL>
inline void hc_finish4_col(M &m, SEL &sel, float c[4], const HcParams &p) {
  for (int k = 0; k < 4; ++k) {
    sel.k = k;
    float sc = 0.f;
    sc += sel.template pick<0>(c[k]);
    sc += sel.template pick<1>(c[k]);
    sc += sel.template pick<2>(c[k]);
    sc += sel.template pick<3>(c[k]);
    c[k] = hc_fdiv(m, c[k], sc + p.eps);
  }
}

// One row normalisation (lane-local): lane j is row j, so the row sum needs no broadcasts.
template <class M>
inline void hc_finish4_row(M &m, float c[4], const HcParams &p) {
  float sr = 0.f;
  for (int k = 0; k < 4; ++k) sr += c[k];
  for (int k = 0; k < 4; ++k) c[k] = hc_fdiv(m, c[k], sr + p.eps);
}

// The whole finish for one lane, as the device runs it (the host test drives the steps itself, in lockstep).
template <class M, class SEL>
inline void hc_finish4_run(M &m, SEL &sel, int lane, const float *partial, int nsplit, int64_t K, const float *base, const HcParams &p,
                           float *coef) {
  const int j = lane & 3;
  float cm[4] = {0.f, 0.f, 0.f, 0.f}, c[4] = {0.f, 0.f, 0.f, 0.f}, apre = 0.f, apost = 0.f;
  hc_finish4_init(m, j, partial, nsplit, K, base, p, cm, apre, apost, c);
  hc_finish4_col(m, sel, c, p);
  for (int it = 0; it < p.iters - 1; ++it) {
    hc_finish4_row(m, c, p);
    hc_finish4_col(m, sel, c, p);
  }
  if (lane < 4) {
    coef[j] = 1.f / (1.f + m.exp(-(apre * p.scale[0] + base[j]))) + p.eps;
    coef[kHcS + j] = 2.f / (1.f + m.exp(-(apost * p.scale[1] + base[kHcS + j])));
    for (int k = 0; k < 4; ++k) coef[8 + 4 * j + k] = c[k];
  }
}

// ---- the fused partial: one item's share of the flat GEMV ---------------------------------------------------------------------
// Four tiles of 256 elements (the as-coded stride of hc_mix_accum), the 24 dot products and the sum of squares. POST first writes
// out = post(y, res, coef) rounded to the stream dtype and consumes that rounded value as x (the fused post + next partial).
template <class T, bool POST>
inline void hc_partial_tile(const T *x, const float *y, const T *res, const float *coef, T *out, int64_t k0, int64_t D, int64_t K, int row,
                            int64_t i, float &vf) {
  if (POST) {
    const int h = static_cast<int>(k0 / D);
    const int64_t col = i - static_cast<int64_t>(h) * D;
    const T vb = static_cast<T>(hc_post_elem(y[static_cast<int64_t>(row) * D + col], res + static_cast<int64_t>(row) * kHcS * D, D,
                                             coef + static_cast<int64_t>(row) * kHcCoef, h, col));
    out[static_cast<int64_t>(row) * kHcS * D + i] = vb;
    vf = static_cast<float>(vb);
  } else {
    vf = static_cast<float>(x[static_cast<int64_t>(row) * K + i]);
  }
}

// The 16-lane xor butterfly (offsets 8, 4, 2, 1) over a sub-group's 16 values, all lanes at once. The device does the same with
// sycl::permute_group_by_xor; lane 0's value is the one the kernel keeps.
inline void hc_xor_tree16(float a[16]) {
  for (int off = 8; off >= 1; off >>= 1) {
    float w[16];
    for (int i = 0; i < 16; ++i) w[i] = a[i] + a[i ^ off];
    for (int i = 0; i < 16; ++i) a[i] = w[i];
  }
}

// The 16 sub-group sums reduced by a halving tree (offsets 8, 4, 2, 1): what the kernel does after its SLM exchange, and what
// sycl::reduce_over_group of a 256-item work-group does for the as-coded kernel (c510's host search over reduction orders).
inline float hc_halving_tree16(const float t[16]) {
  float u[16];
  for (int i = 0; i < 16; ++i) u[i] = t[i];
  for (int off = 8; off >= 1; off >>= 1) {
    for (int g = 0; g < off; ++g) u[g] += u[g + off];
    if (off == 1) break;
  }
  return u[0];
}

}  // namespace xenithium::kernels::ds41
