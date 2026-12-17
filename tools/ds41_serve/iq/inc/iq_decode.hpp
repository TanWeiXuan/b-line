// c676 IQ preview: portable (host + SYCL device) decode + row dot for ggml-style IQ1_XS (46 B / 256, fork type 64) and IQ2_XXS (66 B / 256).
// Formats: unslothai/llama.cpp PR171 (IQ1_XS) and ggml-common.h (IQ2_XXS), MIT. Dequant mirrors dequantize_row_iq1_xs / iq2_xxs exactly.
#pragma once
#include <cstdint>
#include <cstring>
#include <bit>
#include "iq_tables.hpp"
namespace iqd {
inline constexpr int kIq1xs = 0, kIq2xxs = 1;
inline constexpr int kBytesIq1xs = 46, kBytesIq2xxs = 66, kQK = 256;
inline constexpr int kUnits = 8;  // 32-weight units per 256 block

inline float half_to_f(uint16_t h) {
  const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  if (e == 0) { const float v = static_cast<float>(m) * 5.9604644775390625e-8f; return s ? -v : v; }
  return std::bit_cast<float>((s << 31) | (e == 31 ? (0xFFu << 23) | (m ? 0x400000u : 0u) : ((e + 112u) << 23) | (m << 13)));
}
inline uint32_t ld32(const uint8_t *p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24); }
inline uint16_t ld16(const uint8_t *p) { return uint16_t(p[0] | (p[1] << 8)); }

// decode unit ib (0..7) of IQ1_XS block b -> 32 floats w[32] (dl*(grid+delta))
inline void iq1xs_unit(const uint8_t *b, int ib, float *w) {
  const float d = half_to_f(ld16(b));
  const uint8_t *qs = b + 2, *qh = b + 34, *sc = b + 42;
  const int nib = (sc[ib >> 1] >> (4 * (ib & 1))) & 0xf;
  const float dl = d * static_cast<float>(2 * (nib & 7) + 1);
  const float delta = (nib & 8) ? -0.125f : 0.125f;
  for (int l = 0; l < 4; ++l) {
    const uint64_t g = iqtab::iq1_xs_grid[qs[4 * ib + l] | (((qh[ib] >> (2 * l)) & 3) << 8)];
    for (int j = 0; j < 8; ++j) w[8 * l + j] = dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xff)) + delta);
  }
}
inline void iq2xxs_unit(const uint8_t *b, int ib, float *w) {
  const float d = half_to_f(ld16(b));
  const uint8_t *q = b + 2 + 8 * ib;
  const uint32_t a0 = ld32(q), a1 = ld32(q + 4);
  const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
  for (int l = 0; l < 4; ++l) {
    const uint64_t g = iqtab::iq2xxs_grid[(a0 >> (8 * l)) & 0xff];
    const uint8_t sg = iqtab::ksigns[(a1 >> (7 * l)) & 127];
    for (int j = 0; j < 8; ++j) { const float v = db * static_cast<float>((g >> (8 * j)) & 0xff); w[8 * l + j] = (sg & iqtab::kmask[j]) ? -v : v; }
  }
}
inline void unit(int fmt, const uint8_t *b, int ib, float *w) { if (fmt == kIq1xs) iq1xs_unit(b, ib, w); else iq2xxs_unit(b, ib, w); }
inline int block_bytes(int fmt) { return fmt == kIq1xs ? kBytesIq1xs : kBytesIq2xxs; }
// partial dot over units u = first, first+step, ... < nblk*8 of one row against x (float-convertible T)
template <class T>
inline float row_dot_part(int fmt, const uint8_t *row, int nblk, int first, int step, const T *x) {
  float acc = 0.f, w[32];
  const int bb = block_bytes(fmt);
  for (int u = first; u < nblk * kUnits; u += step) {
    unit(fmt, row + static_cast<int64_t>(u >> 3) * bb, u & 7, w);
    const T *xs = x + static_cast<int64_t>(u) * 32;
    float p = 0.f;
    for (int i = 0; i < 32; ++i) p += w[i] * static_cast<float>(xs[i]);
    acc += p;
  }
  return acc;
}
}  // namespace iqd
