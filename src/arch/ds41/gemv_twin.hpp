// Xenithium · ds41: HOST TWIN of the c542 GEMV kernels (src/kernels/ds41/gemv.cpp). Plain C++, no SYCL: it performs, step for step, the fp32
// arithmetic of one output element of the device kernel, so the host test (tests/ds41_gemv_test.cpp) can check the order and the rounding.
//
// The fixed order of ONE output (dot product of an x row with a weight row of length k), identical for every `rows`, every pass and every
// work-group shape:
//   1. 16 lanes l = 0..15, each with its own fp32 accumulator acc[l] = 0.
//   2. blocks b = 0, 1, ... (128 elements each) ascending; lane l owns elements 128*b + 8*l + e, e = 0..7 ascending (one 16-byte load of the
//      weight row). For each owned element i < k:  acc[l] = acc[l] + x[i] * w[i]   (separate fp32 multiply and add, no fma; elements >= k are
//      skipped, not added as zero).
//   3. the 16 lane partials are reduced by the xor butterfly with masks 8, 4, 2, 1:  in every step all lanes at once  v'[l] = v[l] + v[l ^ mask]
//      (sycl::permute_group_by_xor). The pairs added are therefore, for the value that lane 0 ends with:
//        mask 8: (0,8) (1,9) (2,10) (3,11) (4,12) (5,13) (6,14) (7,15)
//        mask 4: (0,4)+(8,12), (1,5)+(9,13), (2,6)+(10,14), (3,7)+(11,15)   i.e. s0 = (a0+a8)+(a4+a12), s1 = (a1+a9)+(a5+a13), ...
//        mask 2: s0 + s2, s1 + s3                                            i.e. t0 = ((a0+a8)+(a4+a12)) + ((a2+a10)+(a6+a14))
//        mask 1: t0 + t1                                                     (lane 0 stores)
//      fp32 addition is commutative, so lane l and lane l ^ mask compute the same value in a step: every lane ends with the same sum.
//   4. the store: bf16 outputs round to nearest even (f2bf); float outputs with round_out are rounded to a bf16 value, else kept.
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "ds41/fp8_decode.hpp"

namespace xenithium::ds41::gemv_twin {

inline float bf2f(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline uint16_t f2bf(float f) {  // same as attn::f2bf: round to nearest even, NaN stays NaN
  uint32_t u; std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float bfround(float f) { return bf2f(f2bf(f)); }

inline constexpr int kLanes = 16, kPerLane = 8, kBlock = kLanes * kPerLane;  // 128

// the 16-lane partial sums -> the single result, butterfly masks 8, 4, 2, 1 (see the header comment)
inline float butterfly(const float (&p)[kLanes]) {
  float v[kLanes];
  for (int l = 0; l < kLanes; ++l) v[l] = p[l];
  for (int mask = 8; mask >= 1; mask >>= 1) {
    float nv[kLanes];
    for (int l = 0; l < kLanes; ++l) nv[l] = v[l] + v[l ^ mask];
    for (int l = 0; l < kLanes; ++l) v[l] = nv[l];
  }
  return v[0];
}

// one output element: xf(i) / wf(i) return the fp32 value of element i (a bf16 widened, or a float).
template <class XF, class WF>
inline float dot(int k, XF xf, WF wf) {
  float acc[kLanes];
  for (int l = 0; l < kLanes; ++l) acc[l] = 0.f;
  for (int l = 0; l < kLanes; ++l)
    for (int base = kPerLane * l; base < k; base += kBlock)
      for (int e = 0; e < kPerLane && base + e < k; ++e) {
        const float prod = xf(base + e) * wf(base + e);  // two statements: the product is rounded before the add (no fma)
        acc[l] = acc[l] + prod;
      }
  return butterfly(acc);
}

template <class X>
inline float xval(X v) {
  if constexpr (sizeof(X) == 2) return bf2f(static_cast<uint16_t>(v));
  else return static_cast<float>(v);
}
template <class O>
inline void store(O *p, float v, bool round_out) {
  if constexpr (sizeof(O) == 2) *p = f2bf(v);
  else *p = round_out ? bfround(v) : v;
}

// gemm_bf16 twin: x [rows][k] (uint16_t bf16 bits or float), w [n][k] bf16 bits, out [rows][n] (uint16_t or float)
template <class X, class O>
inline void gemv_bf16(const X *x, const uint16_t *w, int rows, int n, int k, O *out, bool round_out) {
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < n; ++j) {
      const X *xr = x + static_cast<int64_t>(r) * k;
      const uint16_t *wr = w + static_cast<int64_t>(j) * k;
      const float v = dot(k, [&](int i) { return xval<X>(xr[i]); }, [&](int i) { return bf2f(wr[i]); });
      store<O>(out + static_cast<int64_t>(r) * n + j, v, round_out);
    }
}

// gemm_bf16_grouped twin: x [rows][groups][kg], w [groups * ng][kg], out [rows][groups * ng] bf16
inline void gemv_bf16_grouped(const uint16_t *x, const uint16_t *w, int rows, int groups, int kg, int ng, uint16_t *out) {
  const int64_t cols = static_cast<int64_t>(groups) * ng;
  for (int r = 0; r < rows; ++r)
    for (int64_t c = 0; c < cols; ++c) {
      const int64_t g = c / ng;
      const uint16_t *xr = x + (static_cast<int64_t>(r) * groups + g) * kg;
      const uint16_t *wr = w + c * kg;
      const float v = dot(kg, [&](int i) { return bf2f(xr[i]); }, [&](int i) { return bf2f(wr[i]); });
      out[static_cast<int64_t>(r) * cols + c] = f2bf(v);
    }
}

// ---- c542 fp8 trunk twins -------------------------------------------------------------------------------------------------------------------
// The element value of an fp8 weight: e4m3(code) * e8m0(scale) in fp32 -- exactly the bf16 of the same weight, so `dot` forms the very products
// the bf16 twin forms and the two twins agree bit for bit (tests/ds41_gemv_fp8_test.cpp). s [ceil(n / 32)][ceil(k / 32)], one byte per 32 x 32 block.
inline float fp8_w(const uint8_t *w, const uint8_t *s, int64_t j, int64_t i, int64_t k) {
  const int64_t sk = (k + 31) / 32;
  return xenithium::kernels::ds41::fp8dec::e4m3(w[j * k + i]) * xenithium::kernels::ds41::fp8dec::e8m0(s[(j / 32) * sk + i / 32]);
}

// gemv_fp8 twin: w8 [n][k] codes, s8 the scales; everything else as gemv_bf16
template <class X, class O>
inline void gemv_fp8(const X *x, const uint8_t *w8, const uint8_t *s8, int rows, int n, int k, O *out, bool round_out) {
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < n; ++j) {
      const X *xr = x + static_cast<int64_t>(r) * k;
      const float v = dot(k, [&](int i) { return xval<X>(xr[i]); }, [&](int i) { return fp8_w(w8, s8, j, i, k); });
      store<O>(out + static_cast<int64_t>(r) * n + j, v, round_out);
    }
}

// gemv_fp8_grouped twin: w8 [groups * ng][kg] with the scales of that whole matrix
inline void gemv_fp8_grouped(const uint16_t *x, const uint8_t *w8, const uint8_t *s8, int rows, int groups, int kg, int ng, uint16_t *out) {
  const int64_t cols = static_cast<int64_t>(groups) * ng;
  for (int r = 0; r < rows; ++r)
    for (int64_t c = 0; c < cols; ++c) {
      const int64_t g = c / ng;
      const uint16_t *xr = x + (static_cast<int64_t>(r) * groups + g) * kg;
      const float v = dot(kg, [&](int i) { return bf2f(xr[i]); }, [&](int i) { return fp8_w(w8, s8, c, i, kg); });
      out[static_cast<int64_t>(r) * cols + c] = f2bf(v);
    }
}

}  // namespace xenithium::ds41::gemv_twin
