// Xenithium - ds41 compact-expert kernels: portable bodies (SYCL kernels in iqk.cpp and the host reference/tests share them).
// Weight formats: ggml IQ1_XS (unsloth fork type 64, 46 B), IQ2_XXS (66 B), IQ1_S (50 B), IQ1_M (56 B); 256 weights per block, rows of K/256 blocks packed
// back to back (see FORMATS.md). Dequantisation reproduces the ggml library bit for bit (grids dumped from it, MIT); the dot is ours.
// Exact path dot contract (host == device, build with -ffp-contract=off): one SUB-BLOCK = 32 weights = 4 groups of 8; group sum = sequential fp32 sum of
// w*x over its 8 weights; sub-block sum = (g0 + g1) + (g2 + g3). A 16-lane sub-group takes sub-block s = it*16 + lane of the row (block s/8, ib s%8) at
// iteration it; each lane accumulates its sub-block sums in iteration order; the 16 lane partials are combined by the xor butterfly (offsets 8,4,2,1).
// Ideas credit: Maya (no licence, ideas only: IQ-class lean kernels, dp4a, plain-mv for small windows). Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <cstdint>
#include <bit>
#include <cmath>
#include <cstring>
#if defined(__SYCL_DEVICE_ONLY__)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>
#endif

#include "ds41/iq_tables.hpp"

namespace xenithium::kernels::ds41 {

inline constexpr int kIqXs = 0, kIqXxs = 1, kIqS = 2, kIqM = 3;
inline constexpr int kIqBlockBytes[4] = {46, 66, 50, 56};
inline constexpr int kIqBlock = 256, kIqSub = 32, kIqLanes = 16;
inline constexpr float kIq1Delta = 0.125f;

// IEEE half bits -> float by bit assembly (no library calls: host and device AOT).
inline float iq_half_to_float(uint16_t h) {
#if defined(__SYCL_DEVICE_ONLY__)
  return static_cast<float>(sycl::bit_cast<sycl::half>(h));  // hardware conversion (exact, same value as the bit assembly below)
#else
  const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  if (e == 0) {
    const float v = static_cast<float>(m) * 5.9604644775390625e-8f;
    return s ? -v : v;
  }
  return std::bit_cast<float>((s << 31) | (e == 31 ? (0xFFu << 23) | (m ? 0x400000u : 0u) : ((e + 112u) << 23) | (m << 13)));
#endif
}
// fp32 -> bf16 -> fp32, round to nearest even (same as moe_body.hpp bf16_round).
inline float iq_bf16_round(float f) {
  uint32_t u = std::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return std::bit_cast<float>((u | 0x00400000u) & 0xffff0000u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::bit_cast<float>(u & 0xffff0000u);
}
inline uint16_t iq_u16(const uint8_t *p) { uint16_t v; std::memcpy(&v, p, 2); return v; }  // p is 2-byte aligned (little endian): one 16-bit load
inline uint32_t iq_u32(const uint8_t *p) { return iq_u16(p) | (static_cast<uint32_t>(iq_u16(p + 2)) << 16); }

// Dequantised weights of sub-block ib (0..7) of one block: w[32] in fp32 (library-exact).
inline void iq_sub_dequant(int fmt, const uint8_t *blk, int ib, float *w) {
  using namespace iqtab;
  switch (fmt) {
    case kIqXs: {
      const float d = iq_half_to_float(iq_u16(blk));
      const uint8_t *qs = blk + 2 + 4 * ib;
      const int qh = blk[34 + ib], nib = (blk[42 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
      const float dl = static_cast<float>(2 * (nib & 7) + 1) * d, delta = (nib & 8) ? -kIq1Delta : kIq1Delta;
      for (int l = 0; l < 4; ++l) {
        const int idx = qs[l] | (((qh >> (2 * l)) & 3) << 8);
        const uint64_t g = iq1_xs_grid[idx];
        for (int j = 0; j < 8; ++j) w[8 * l + j] = (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 255)) + delta) * dl;
      }
      break;
    }
    case kIqXxs: {
      const float d = iq_half_to_float(iq_u16(blk));
      const uint8_t *q = blk + 2 + 8 * ib;
      const uint32_t a1 = iq_u32(q + 4);
      const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = iq2xxs_grid[q[l]];
        const uint8_t sg = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
        for (int j = 0; j < 8; ++j) w[8 * l + j] = db * static_cast<float>((g >> (8 * j)) & 255) * ((sg >> j) & 1 ? -1.f : 1.f);
      }
      break;
    }
    case kIqS: {
      const float d = iq_half_to_float(iq_u16(blk));
      const uint8_t *qs = blk + 2 + 4 * ib;
      const int qh = iq_u16(blk + 34 + 2 * ib);
      const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -kIq1Delta : kIq1Delta;
      for (int l = 0; l < 4; ++l) {
        const int idx = qs[l] | (((qh >> (3 * l)) & 7) << 8);
        const uint64_t g = iq1s_grid[idx];
        for (int j = 0; j < 8; ++j) w[8 * l + j] = dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 255)) + delta);
      }
      break;
    }
    default: {  // kIqM: qs[32] @0, qh[16] @32, scales[8] @48 (4 u16; fp16 d packed in their top nibbles)
      const uint16_t s0 = iq_u16(blk + 48), s1 = iq_u16(blk + 50), s2 = iq_u16(blk + 52), s3 = iq_u16(blk + 54);
      const uint16_t dbits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
      const float d = iq_half_to_float(dbits);
      const uint16_t sc = iq_u16(blk + 48 + 2 * (ib >> 1));
      const float dl1 = d * static_cast<float>(2 * ((sc >> (6 * (ib & 1) + 0)) & 7) + 1);
      const float dl2 = d * static_cast<float>(2 * ((sc >> (6 * (ib & 1) + 3)) & 7) + 1);
      const uint8_t *qs = blk + 4 * ib, *qh = blk + 32 + 2 * ib;
      const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
      const float dlt[4] = {(qh[0] & 0x08) ? -kIq1Delta : kIq1Delta, (qh[0] & 0x80) ? -kIq1Delta : kIq1Delta,
                            (qh[1] & 0x08) ? -kIq1Delta : kIq1Delta, (qh[1] & 0x80) ? -kIq1Delta : kIq1Delta};
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = iq1s_grid[idx[l]];
        const float dl = l < 2 ? dl1 : dl2;
        for (int j = 0; j < 8; ++j) w[8 * l + j] = dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 255)) + dlt[l]);
      }
      break;
    }
  }
}

// Exact-path dot of one sub-block with x[32] (group sums of 8, then (g0+g1)+(g2+g3)).
template <class T>
inline float iq_sub_dot(int fmt, const uint8_t *blk, int ib, const T *x) {
  float w[32];
  iq_sub_dequant(fmt, blk, ib, w);
  float g[4];
  for (int l = 0; l < 4; ++l) {
    float a = 0.f;
    for (int j = 0; j < 8; ++j) a += w[8 * l + j] * static_cast<float>(x[8 * l + j]);
    g[l] = a;
  }
  return (g[0] + g[1]) + (g[2] + g[3]);
}

// Lane partial of a row: sub-blocks s = it * 16 + lane in iteration order (nb blocks of the row).
template <class T>
inline float iq_row_lane(int fmt, const uint8_t *row, int nb, int lane, const T *x) {
  const int bb = kIqBlockBytes[fmt], nsub = nb * 8;
  float a = 0.f;
  for (int s = lane; s < nsub; s += kIqLanes) a += iq_sub_dot(fmt, row + static_cast<int64_t>(s >> 3) * bb, s & 7, x + static_cast<int64_t>(s) * kIqSub);
  return a;
}

// Host emulation of the xor butterfly over 16 lane partials (all lanes end equal; lane 0 returned).
inline float iq_butterfly16(const float *p) {
  float v[16];
  for (int i = 0; i < 16; ++i) v[i] = p[i];
  for (int off = 8; off >= 1; off >>= 1) {
    float n[16];
    for (int i = 0; i < 16; ++i) n[i] = v[i] + v[i ^ off];
    for (int i = 0; i < 16; ++i) v[i] = n[i];
  }
  return v[0];
}

// The picks of one token are added in ascending expert id (reference MoE loop); ord[0..n) = pick slots sorted by expert id (idx < 0 skipped); returns n.
inline int iq_pick_order(const int *ids, int topk, int *ord) {
  int eid[8], n = 0;
  for (int i = 0; i < topk && i < 8; ++i) {
    const int e = ids[i];
    if (e < 0) continue;
    int p = n++;
    while (p > 0 && eid[p - 1] > e) { eid[p] = eid[p - 1]; ord[p] = ord[p - 1]; --p; }
    eid[p] = e; ord[p] = i;
  }
  return n;
}

// Host reference: exact-path dot of one weight row (nb blocks) with x[nb * 256].
template <class T>
inline float iq_row_dot_ref(int fmt, const uint8_t *row, int nb, const T *x) {
  float p[16];
  for (int l = 0; l < 16; ++l) p[l] = iq_row_lane(fmt, row, nb, l, x);
  return iq_butterfly16(p);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// FAST path ("q8"): activations quantised per 32 values to int8 (+ fp32 scale + int16 sums of each group of 8), integer dots (dp4a on device).
// Quantiser (host == device, no fma): amax = max |x|; d = amax / 127; inv = 127 / amax; q = rne(x * inv) clamped to +-127 (rne by rint / nearbyint, c823; the 1.5*2^23 trick is folded away by the device compiler);
// amax == 0 gives d = 0 and q = 0. Sub-block result (every format): fp32 ops in this order, integer parts exact:
//   IQ1_XS / IQ1_S: t = float(sum grid.q) + delta * float(sum of the 4 group sums); r = (dl * dx) * t
//   IQ1_M:          t1 = float(i0 + i1) + (delta0 * g0 + delta1 * g1); t2 likewise for groups 2,3; r = (dl1 * dx) * t1 + (dl2 * dx) * t2
//   IQ2_XXS:        r = (db * dx) * float(sum signed_grid.q)
// Then the same lane / butterfly structure as the exact path. Results differ from the exact path (activation rounding), by design.
inline int iq_dp4(int32_t a, int32_t b, int32_t c) {
#if defined(IQ_EXP_NODP)
  return c + (a ^ b);
#elif defined(__SYCL_DEVICE_ONLY__)
  return sycl::ext::oneapi::dot_acc(a, b, c);
#else
  for (int i = 0; i < 4; ++i) c += static_cast<int>(static_cast<int8_t>((a >> (8 * i)) & 255)) * static_cast<int>(static_cast<int8_t>((b >> (8 * i)) & 255));
  return c;
#endif
}
// c823: round half to even by the hardware rounding op. The old (v + 1.5*2^23) - 1.5*2^23 is folded to v by the device compiler (c770), i.e. TRUNCATION.
inline float iq_rne(float v) {
#if defined(__SYCL_DEVICE_ONLY__)
  return sycl::rint(v);
#else
  return std::nearbyint(v);
#endif
}

struct IqQ8 { const int8_t *q; const float *d; const int16_t *gs; };  // q [rows][K], d [rows][K/32], gs [rows][K/8]

// Quantise one 32-block. x: 32 floats.
inline void iq_q8_block(const float *x, int8_t *q, float &d, int16_t *gs) {
  float amax = 0.f;
  for (int j = 0; j < 32; ++j) { const float a = x[j] < 0.f ? -x[j] : x[j]; amax = a > amax ? a : amax; }
  if (amax == 0.f) { d = 0.f; for (int j = 0; j < 32; ++j) q[j] = 0; for (int l = 0; l < 4; ++l) gs[l] = 0; return; }
  d = amax / 127.f;
  const float inv = 127.f / amax;
  for (int l = 0; l < 4; ++l) {
    int sum = 0;
    for (int j = 0; j < 8; ++j) {
      int v = static_cast<int>(iq_rne(x[8 * l + j] * inv));
      v = v > 127 ? 127 : (v < -127 ? -127 : v);
      q[8 * l + j] = static_cast<int8_t>(v); sum += v;
    }
    gs[l] = static_cast<int16_t>(sum);
  }
}

// ksigns expanded to byte masks (bit j set -> byte j = 0xFF) for the IQ2_XXS signed grid.
struct IqMask64 { uint64_t v[128]; };
constexpr IqMask64 iq_make_mask64() {
  IqMask64 m{};
  for (int i = 0; i < 128; ++i) { uint64_t r = 0; for (int j = 0; j < 8; ++j) if ((iqtab::ksigns_iq2xs[i] >> j) & 1) r |= 0xFFull << (8 * j); m.v[i] = r; }
  return m;
}
inline constexpr IqMask64 iq_mask64 = iq_make_mask64();

// Grid tables as pointers: host passes the constexpr tables, device kernels pass a copy staged in shared local memory (gathers from SLM are cheaper).
struct IqGrids { const uint64_t *xs, *s, *xxs, *mask; };
inline constexpr int kIqSlmGrid = 1024 + 2048 + 256 + 128;  // u64 entries: xs | s | xxs | mask
inline IqGrids iq_host_grids() { return IqGrids{iqtab::iq1_xs_grid, iqtab::iq1s_grid, iqtab::iq2xxs_grid, iq_mask64.v}; }
// Table entry i of the packed staging order (xs | s | xxs | mask), for copying into SLM.
inline uint64_t iq_grid_entry(int i) {
  if (i < 1024) return iqtab::iq1_xs_grid[i];
  if (i < 3072) return iqtab::iq1s_grid[i - 1024];
  if (i < 3328) return iqtab::iq2xxs_grid[i - 3072];
  return iq_mask64.v[i - 3328];
}
inline IqGrids iq_slm_grids(const uint64_t *base) { return IqGrids{base, base + 1024, base + 3072, base + 3328}; }

// Raw fields of one sub-block packed into 4 dwords (loaded first, so a lane can have several sub-blocks' loads in flight), then decoded.
//   XS : r0 = qs[4]   r1 = qh | nib << 8 | d << 16
//   S  : r0 = qs[4]   r1 = qh16 | d << 16
//   XXS: r0 = grid idx[4]  r1 = signs+scale word  r2 = d
//   M  : r0 = qs[4]   r1 = qh[2] bytes | scale word of the pair << 16   r2 = s0 | s1 << 16   r3 = s2 | s3 << 16
inline void iq_load_raw(int fmt, const uint8_t *blk, int ib, uint32_t *r) {
  switch (fmt) {
    case kIqXs: {
      const uint8_t *qs = blk + 2 + 4 * ib;
      r[0] = iq_u16(qs) | (static_cast<uint32_t>(iq_u16(qs + 2)) << 16);
      const uint32_t nib = (blk[42 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
      r[1] = blk[34 + ib] | (nib << 8) | (static_cast<uint32_t>(iq_u16(blk)) << 16); r[2] = r[3] = 0;
      break;
    }
    case kIqS: {
      const uint8_t *qs = blk + 2 + 4 * ib;
      r[0] = iq_u16(qs) | (static_cast<uint32_t>(iq_u16(qs + 2)) << 16);
      r[1] = iq_u16(blk + 34 + 2 * ib) | (static_cast<uint32_t>(iq_u16(blk)) << 16); r[2] = r[3] = 0;
      break;
    }
    case kIqXxs: {
      const uint8_t *q = blk + 2 + 8 * ib;
      r[0] = iq_u16(q) | (static_cast<uint32_t>(iq_u16(q + 2)) << 16);
      r[1] = iq_u16(q + 4) | (static_cast<uint32_t>(iq_u16(q + 6)) << 16);
      r[2] = iq_u16(blk); r[3] = 0;
      break;
    }
    default: {
      const uint8_t *qs = blk + 4 * ib;
      r[0] = iq_u16(qs) | (static_cast<uint32_t>(iq_u16(qs + 2)) << 16);
      r[1] = iq_u16(blk + 32 + 2 * ib) | (static_cast<uint32_t>(iq_u16(blk + 48 + 2 * (ib >> 1))) << 16);
      r[2] = iq_u16(blk + 48) | (static_cast<uint32_t>(iq_u16(blk + 50)) << 16);
      r[3] = iq_u16(blk + 52) | (static_cast<uint32_t>(iq_u16(blk + 54)) << 16);
      break;
    }
  }
}

// One sub-block (raw words) against 32 int8 activations (xq: 8 packed dwords, dx scale, gs the 4 group sums).
inline float iq_sub_dot_q8_raw(const IqGrids &gr, int fmt, const uint32_t *r, int ib, const uint32_t *xq, float dx, const int16_t *gs) {
  switch (fmt) {
    case kIqXs: case kIqS: {
      float dl, delta; int idx[4];
      const uint32_t w = r[0];
      if (fmt == kIqXs) {
        const uint32_t qh = r[1] & 255, nib = (r[1] >> 8) & 15;
        dl = static_cast<float>(2 * (nib & 7) + 1) * iq_half_to_float(static_cast<uint16_t>(r[1] >> 16)); delta = (nib & 8) ? -kIq1Delta : kIq1Delta;
        for (int l = 0; l < 4; ++l) idx[l] = ((w >> (8 * l)) & 255) | (((qh >> (2 * l)) & 3) << 8);
      } else {
        const uint32_t qh = r[1] & 0xffff;
        dl = iq_half_to_float(static_cast<uint16_t>(r[1] >> 16)) * static_cast<float>(2 * ((qh >> 12) & 7) + 1); delta = (qh & 0x8000) ? -kIq1Delta : kIq1Delta;
        for (int l = 0; l < 4; ++l) idx[l] = ((w >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8);
      }
      int acc = 0;
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = fmt == kIqXs ? gr.xs[idx[l]] : gr.s[idx[l]];
        acc = iq_dp4(static_cast<int32_t>(g & 0xffffffffu), static_cast<int32_t>(xq[2 * l]), acc);
        acc = iq_dp4(static_cast<int32_t>(g >> 32), static_cast<int32_t>(xq[2 * l + 1]), acc);
      }
      const float t = static_cast<float>(acc) + delta * static_cast<float>(gs[0] + gs[1] + gs[2] + gs[3]);
      return (dl * dx) * t;
    }
    case kIqXxs: {
      const uint32_t a1 = r[1];
      const float db = iq_half_to_float(static_cast<uint16_t>(r[2])) * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
      int acc = 0;
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = gr.xxs[(r[0] >> (8 * l)) & 255], m = gr.mask[(a1 >> (7 * l)) & 127];
        const uint64_t sgn = (g ^ m) + (m & 0x0101010101010101ull);  // per byte -g (g >= 8: no carry between bytes)
        acc = iq_dp4(static_cast<int32_t>(sgn & 0xffffffffu), static_cast<int32_t>(xq[2 * l]), acc);
        acc = iq_dp4(static_cast<int32_t>(sgn >> 32), static_cast<int32_t>(xq[2 * l + 1]), acc);
      }
      return (db * dx) * static_cast<float>(acc);
    }
    default: {  // kIqM
      const uint32_t s0 = r[2] & 0xffff, s1 = r[2] >> 16, s2 = r[3] & 0xffff, s3 = r[3] >> 16;
      const float d = iq_half_to_float(static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000)));
      const uint32_t sc = r[1] >> 16;
      const float dl1 = d * static_cast<float>(2 * ((sc >> (6 * (ib & 1) + 0)) & 7) + 1), dl2 = d * static_cast<float>(2 * ((sc >> (6 * (ib & 1) + 3)) & 7) + 1);
      const uint32_t w = r[0], qh0 = r[1] & 255, qh1 = (r[1] >> 8) & 255;
      const int idx[4] = {static_cast<int>((w & 255) | ((qh0 << 8) & 0x700)), static_cast<int>(((w >> 8) & 255) | ((qh0 << 4) & 0x700)),
                          static_cast<int>(((w >> 16) & 255) | ((qh1 << 8) & 0x700)), static_cast<int>((w >> 24) | ((qh1 << 4) & 0x700))};
      const float dlt[4] = {(qh0 & 0x08) ? -kIq1Delta : kIq1Delta, (qh0 & 0x80) ? -kIq1Delta : kIq1Delta, (qh1 & 0x08) ? -kIq1Delta : kIq1Delta, (qh1 & 0x80) ? -kIq1Delta : kIq1Delta};
      int ig[4];
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = gr.s[idx[l]];
        int a = iq_dp4(static_cast<int32_t>(g & 0xffffffffu), static_cast<int32_t>(xq[2 * l]), 0);
        ig[l] = iq_dp4(static_cast<int32_t>(g >> 32), static_cast<int32_t>(xq[2 * l + 1]), a);
      }
      const float t1 = static_cast<float>(ig[0] + ig[1]) + (dlt[0] * static_cast<float>(gs[0]) + dlt[1] * static_cast<float>(gs[1]));
      const float t2 = static_cast<float>(ig[2] + ig[3]) + (dlt[2] * static_cast<float>(gs[2]) + dlt[3] * static_cast<float>(gs[3]));
      return (dl1 * dx) * t1 + (dl2 * dx) * t2;
    }
  }
}
inline float iq_sub_dot_q8(const IqGrids &gr, int fmt, const uint8_t *blk, int ib, const uint32_t *xq, float dx, const int16_t *gs) {
  uint32_t r[4];
  iq_load_raw(fmt, blk, ib, r);
  return iq_sub_dot_q8_raw(gr, fmt, r, ib, xq, dx, gs);
}

// Lane partial (q8 path) of one weight row against activation row (xq int8 [K], xd [K/32], xgs [K/8]).
inline float iq_row_lane_q8(const IqGrids &gr, int fmt, const uint8_t *row, int nb, int lane, const IqQ8 &a) {
  const int bb = kIqBlockBytes[fmt], nsub = nb * 8;
  float acc = 0.f;
  for (int s = lane; s < nsub; s += kIqLanes) {
    uint32_t xw[8];
    std::memcpy(xw, a.q + static_cast<int64_t>(s) * 32, 32);
    acc += iq_sub_dot_q8(gr, fmt, row + static_cast<int64_t>(s >> 3) * bb, s & 7, xw, a.d[s], a.gs + static_cast<int64_t>(s) * 4);
  }
  return acc;
}
// Same sums in the same order as iq_row_lane_q8, but every chunk of CH iterations issues all its loads before any arithmetic (memory-level parallelism).
template <int CH>
inline float iq_row_lane_q8_pl(const IqGrids &gr, int fmt, const uint8_t *row, int nb, int lane, const IqQ8 &a) {
  const int bb = kIqBlockBytes[fmt], nsub = nb * 8;
  float acc = 0.f;
  for (int s0 = lane; s0 < nsub; s0 += kIqLanes * CH) {
    uint32_t r[CH][4], xw[CH][8];
    float xd[CH];
    int16_t gs[CH][4];
#if defined(__clang__)
#pragma unroll
#endif
    for (int c = 0; c < CH; ++c) {
      const int s = s0 + kIqLanes * c;
      if (s < nsub) {
        iq_load_raw(fmt, row + static_cast<int64_t>(s >> 3) * bb, s & 7, r[c]);
        std::memcpy(xw[c], a.q + static_cast<int64_t>(s) * 32, 32);
        xd[c] = a.d[s];
        std::memcpy(gs[c], a.gs + static_cast<int64_t>(s) * 4, 8);
      }
    }
#if defined(__clang__)
#pragma unroll
#endif
    for (int c = 0; c < CH; ++c) {
      const int s = s0 + kIqLanes * c;
      if (s < nsub) acc += iq_sub_dot_q8_raw(gr, fmt, r[c], s & 7, xw[c], xd[c], gs[c]);
    }
  }
  return acc;
}
inline float iq_row_dot_q8_ref(int fmt, const uint8_t *row, int nb, const IqQ8 &a) {
  float p[16];
  const IqGrids gr = iq_host_grids();
  for (int l = 0; l < 16; ++l) p[l] = iq_row_lane_q8(gr, fmt, row, nb, l, a);
  return iq_butterfly16(p);
}

}  // namespace xenithium::kernels::ds41
