// Xenithium · ds41: the Engram gate maths shared by the device kernel (forward_ops.cpp ops::engram_gate) and its host twin (c360, ds41-ready).
// Header-only, no SYCL. Per (token, stream c) of d = 5120 elements, with h = the stream row (bf16), key = kv row c, value = kv row hc (the shared one):
//   hh = sum h^2, kk = sum key^2, dot = sum h * (q_w[c] * k_w[c]) * key
//   rstd = rsqrt(hh / d + eps) * rsqrt(kk / d + eps);  dot = dot * rstd / sqrt(d)
//   gate = sigmoid(copysign(sqrt(max(|dot|, clamp)), dot));  h = bf16(h + gate * value)
// The reference sums in fp32 (torch) and the host oracle in double; the card sums per work-item and tree-reduces, so the sums differ in the last
// bits - the gate is checked against the oracle with the sub-3 bound max(3 x reference error, 1e-3), not bit-exactly.
// Our port on Niluthon's Xenithium (Apache-2.0); formulas from the DeepSeek-V4.1 reference engram.py (MIT).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "attn_core.hpp"  // bf16f / f2bf

namespace xenithium::ds41::engram_math {

inline float gate_of(float hh, float kk, float dot, int d, float eps, float clamp) {
  const float rstd = (1.0f / std::sqrt(hh / static_cast<float>(d) + eps)) * (1.0f / std::sqrt(kk / static_cast<float>(d) + eps));
  const float x = dot * rstd / std::sqrt(static_cast<float>(d));
  const float sq = std::sqrt(std::max(std::fabs(x), clamp));
  return 1.0f / (1.0f + std::exp(-std::copysign(sq, x)));
}

// Host twin of one (token, stream) work-group: `lanes` partial sums in the kernel's strided order, summed left to right.
inline void gate_row_cpu(uint16_t *h, const uint16_t *key, const uint16_t *value, const float *qw, const float *kw, int d, float eps, float clamp, int lanes = 128) {
  namespace A = xenithium::ds41::attn;
  float hh = 0.f, kk = 0.f, dt = 0.f;
  for (int l = 0; l < lanes; ++l) {
    float a = 0.f, b = 0.f, c = 0.f;
    for (int i = l; i < d; i += lanes) {
      const float hv = A::bf16f(h[i]), kv = A::bf16f(key[i]);
      a += hv * hv;
      b += kv * kv;
      c += hv * (qw[i] * kw[i]) * kv;
    }
    hh += a;
    kk += b;
    dt += c;
  }
  const float g = gate_of(hh, kk, dt, d, eps, clamp);
  for (int i = 0; i < d; ++i) h[i] = A::f2bf(A::bf16f(h[i]) + g * A::bf16f(value[i]));
}

}  // namespace xenithium::ds41::engram_math
