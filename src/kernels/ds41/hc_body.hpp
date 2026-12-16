// Xenithium · ds41 hyper-connection (mHC) math, portable bodies: the same inline functions run inside the SYCL kernels
// (hc.cpp) and in the host emulation tests (src/arch/ds41/hc_test.cpp). No SYCL types here.
// Formulas: DeepSeek-V4.1 reference (model.py Block.hc_mixes / hc_pre / hc_post, kernel.py hc_split_sinkhorn; DeepSeek, MIT licence).
// Our port on Xenithium (Niluthon, Apache-2.0). Shapes: S = 4 streams, hidden D (5120), flat K = S * D = 20480, 24 = (2 + S) * S mixes.
#pragma once

#include <cmath>
#include <cstdint>

namespace xenithium::kernels::ds41 {

inline constexpr int kHcS = 4;                 // streams (hc_mult)
inline constexpr int kHcMix = (2 + kHcS) * kHcS;  // 24 mix outputs: pre[4] post[4] comb[16]
inline constexpr int kHcCoef = kHcMix;         // floats per row of coefficients: pre[4] | post[4] | comb[4][4]
inline constexpr int kHcPartial = kHcMix + 1;  // per (row, split): 24 dot products + sum of squares

struct HcParams {
  float scale[3] = {1.f, 1.f, 1.f};  // hc_scale: pre / post / comb
  int iters = 20;                    // Sinkhorn iterations
  float eps = 1e-6f;                 // hc_eps
  float norm_eps = 1e-20f;           // flat RMS eps
};

inline int64_t hc_chunk(int64_t K, int nsplit) { return (K + nsplit - 1) / nsplit; }

// One work-item's share of the flat GEMV: elements i = k0 + first + j * step (j >= 0, below k1) of the row x[K],
// 24 dot products against fn[24][K] and the sum of squares. Accumulates in fp32 (the reference's fp32 gemv).
template <class T>
inline void hc_mix_accum(const T *x, const float *fn, int64_t K, int64_t k0, int64_t k1, int64_t first, int64_t step, float acc[kHcMix], float &ss) {
  for (int64_t i = k0 + first; i < k1; i += step) {
    const float v = static_cast<float>(x[i]);
    ss += v * v;
    for (int m = 0; m < kHcMix; ++m) acc[m] += fn[static_cast<int64_t>(m) * K + i] * v;
  }
}

// TP4 row slice of the mixer: the same work-item accumulation for the mix rows [m0, m0 + mcount) of fn (fn_slice points at
// fn + m0 * K, so fn_slice[m * K + i] is the same float as fn[(m0 + m) * K + i]). The per-mix sums are independent fp32
// accumulators; the split reduction and the split-order sum are the same as hc_mix_accum + hc_finish_row, so gathering the
// finished mixes of every rank and calling hc_finish_mixes gives the one-card coefficients bit for bit.
template <class T>
inline void hc_mix_accum_rows(const T *x, const float *fn_slice, int mcount, int64_t K, int64_t k0, int64_t k1, int64_t first, int64_t step,
                              float *acc /*[mcount]*/, float &ss) {
  for (int m = 0; m < mcount; ++m) acc[m] = 0.f;
  ss = 0.f;
  for (int64_t i = k0 + first; i < k1; i += step) {
    const float v = static_cast<float>(x[i]);
    ss += v * v;
    for (int m = 0; m < mcount; ++m) acc[m] += fn_slice[static_cast<int64_t>(m) * K + i] * v;
  }
}

// Finish the mix rows of one card: partial is [nsplit][mcount + 1] (mixes, then ss); sums the splits in split order.
inline void hc_mix_finish_rows(const float *partial, int nsplit, int mcount, float *mixes, float &ss) {
  for (int m = 0; m < mcount; ++m) mixes[m] = 0.f;
  ss = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    for (int m = 0; m < mcount; ++m) mixes[m] += partial[static_cast<int64_t>(s) * (mcount + 1) + m];
    ss += partial[static_cast<int64_t>(s) * (mcount + 1) + mcount];
  }
}

// Split of the 24 mixes (fp32, as the reference kernel): coef = pre[4] | post[4] | comb[4][4].
// comb[j][k]: j = source stream, k = destination; softmax(-1) + eps, column norm, then iters - 1 x (row norm, column norm).
// base[24] = hc_base (learned).
inline void hc_split(const float mixes[kHcMix], const float *base, const HcParams &p, float coef[kHcCoef]) {
  for (int j = 0; j < kHcS; ++j) {
    coef[j] = 1.f / (1.f + std::exp(-(mixes[j] * p.scale[0] + base[j]))) + p.eps;
    coef[kHcS + j] = 2.f / (1.f + std::exp(-(mixes[kHcS + j] * p.scale[1] + base[kHcS + j])));
  }
  float c[kHcS][kHcS];
  for (int j = 0; j < kHcS; ++j) {
    float mx = -3.4e38f;
    for (int k = 0; k < kHcS; ++k) {
      c[j][k] = mixes[2 * kHcS + j * kHcS + k] * p.scale[2] + base[2 * kHcS + j * kHcS + k];
      mx = c[j][k] > mx ? c[j][k] : mx;
    }
    float sum = 0.f;
    for (int k = 0; k < kHcS; ++k) sum += (c[j][k] = std::exp(c[j][k] - mx));
    for (int k = 0; k < kHcS; ++k) c[j][k] = c[j][k] / sum + p.eps;
  }
  auto col_norm = [&] {
    for (int k = 0; k < kHcS; ++k) {
      float s = 0.f;
      for (int j = 0; j < kHcS; ++j) s += c[j][k];
      for (int j = 0; j < kHcS; ++j) c[j][k] /= (s + p.eps);
    }
  };
  auto row_norm = [&] {
    for (int j = 0; j < kHcS; ++j) {
      float s = 0.f;
      for (int k = 0; k < kHcS; ++k) s += c[j][k];
      for (int k = 0; k < kHcS; ++k) c[j][k] /= (s + p.eps);
    }
  };
  col_norm();
  for (int it = 0; it < p.iters - 1; ++it) {
    row_norm();
    col_norm();
  }
  for (int j = 0; j < kHcS; ++j)
    for (int k = 0; k < kHcS; ++k) coef[2 * kHcS + j * kHcS + k] = c[j][k];
}

// Finish from the gathered full mixes [24] and ss (computed with hc_mix_finish_rows as well): same scale and hc_split as
// hc_finish_row after the split sums.
inline void hc_finish_mixes(const float mixes[kHcMix], float ss, int64_t K, const float *base, const HcParams &p, float coef[kHcCoef]) {
  const float rs = 1.f / std::sqrt(ss / static_cast<float>(K) + p.norm_eps);
  float acc[kHcMix];
  for (int m = 0; m < kHcMix; ++m) acc[m] = mixes[m] * rs;
  hc_split(acc, base, p, coef);
}

// Finish one row: add the nsplit partials (in order), RMS of the flat row, mixes = dots * rsqrt(mean(x^2) + norm_eps), split.
inline void hc_finish_row(const float *partial /*[nsplit][kHcPartial]*/, int nsplit, int64_t K, const float *base, const HcParams &p, float coef[kHcCoef]) {
  float acc[kHcMix];
  float ss = 0.f;
  for (int m = 0; m < kHcMix; ++m) acc[m] = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    for (int m = 0; m < kHcMix; ++m) acc[m] += partial[s * kHcPartial + m];
    ss += partial[s * kHcPartial + kHcMix];
  }
  const float rs = 1.f / std::sqrt(ss / static_cast<float>(K) + p.norm_eps);
  for (int m = 0; m < kHcMix; ++m) acc[m] *= rs;
  hc_split(acc, base, p, coef);
}

// hc_pre: y[i] = sum_h pre[h] x[h][i]
template <class T>
inline float hc_pre_elem(const T *x, int64_t D, const float *coef, int64_t i) {
  float a = 0.f;
  for (int h = 0; h < kHcS; ++h) a += coef[h] * static_cast<float>(x[h * D + i]);
  return a;
}
// hc_post: out[h][i] = post[h] y[i] + sum_j comb[j][h] residual[j][i]
template <class T>
inline float hc_post_elem(float y, const T *residual, int64_t D, const float *coef, int h, int64_t i) {
  float a = coef[kHcS + h] * y;
  for (int j = 0; j < kHcS; ++j) a += coef[2 * kHcS + j * kHcS + h] * static_cast<float>(residual[j * D + i]);
  return a;
}

}  // namespace xenithium::kernels::ds41
