// Xenithium · ds41 attention: the DECODE core (c733). Same math, SAME BITS as attn_core_fast (src/arch/ds41/attn_core_fast.hpp), changed for speed at 1 .. 4 rows:
//  1. fma in the score and P V phases, 16 B SLM loads in the scores. EXACT, not an approximation: a bf16 x bf16 product has <= 16 significant bits, so it is exact
//     in fp32 and fma(a, b, s) == s + a * b rounded once, bit for bit (the argument the c509 indexer already relies on). P V needs P bf16-rounded (round_p);
//     with round_p == false the launcher falls back to attn_core_fast.
//  2. softmax max + exp fused with a sub-group max reduce (max is order independent), the ordered r = 0 .. 63 sum kept (lane 0): 2 barriers fewer per tile.
//  3. the K = V tile load issues its row lookups and 16 B loads 4 rows at a time instead of one dependent chain per chunk.
//  4. the merge computes the 32 sincos of the inverse rope once per work-group instead of 16 items doing 32 each in a row (same c, s, same bits).
// Switch: XEN_DS41_ATTN_DEC (default OFF; anything but "" / "0" = on): the forward then runs attn_core_dec (var 7, lb 4), attn_idx_q_dec, attn_idx_key_dec and
// attn_compress_dec on DECODE rows (not prefill, R <= 4). Measured on one B70: tests/ds41_attn_dec_bench.cpp, <home>/...
// Our port on Niluthon's Xenithium (Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#pragma once

#include "attn_core_fast.hpp"

#include <cstdlib>
#include <string>

namespace xenithium::ds41::attn {

// phase 2 with fma: s0[j] = fma(x0[i], ke, s0[j]) in the SAME d-ascending order as fast_core_scores. Both factors are bf16 values, the product is exact.
inline void dec_core_scores(FastCoreSlm &L, int li, float scale) {
  const int hp = li & 7, kg = li >> 3;
  const uint16_t *q0 = L.q + (2 * hp) * kFPad, *q1 = q0 + kFPad, *k0 = L.k + (2 * kg) * kFPad;
  float s0[2] = {0, 0}, s1[2] = {0, 0};
#pragma unroll 1
  for (int dc = 0; dc < kD / 8; ++dc) {
    float x0[8], x1[8];
    for (int i = 0; i < 8; ++i) {
      x0[i] = bf16f(q0[dc * 8 + i]);
      x1[i] = bf16f(q1[dc * 8 + i]);
    }
    for (int j = 0; j < 2; ++j) {
      const uint16_t *kk = k0 + j * kFPad + dc * 8;
      for (int i = 0; i < 8; ++i) {
        const float ke = bf16f(kk[i]);
        s0[j] = sycl::fma(x0[i], ke, s0[j]);
        s1[j] = sycl::fma(x1[i], ke, s1[j]);
      }
    }
  }
  for (int j = 0; j < 2; ++j) {
    const int kb = 2 * kg + j;
    L.s[(2 * hp) * kTile + kb] = L.kval[kb] ? s0[j] * scale : kNegInf;
    L.s[(2 * hp + 1) * kTile + kb] = L.kval[kb] ? s1[j] * scale : kNegInf;
  }
}
// phase 4 with fma (round_p only: p is bf16-rounded, so p * v is exact)
inline void dec_core_pv(const FastCoreSlm &L, FastCoreReg &R, int li) {
  for (int hh = 0; hh < kHG; ++hh) {
    const float al = L.alpha[hh];
    for (int j = 0; j < kFDims; ++j) R.acc[hh][j] *= al;
  }
  for (int r = 0; r < kTile; ++r) {
    const uint16_t *vr = L.k + r * kFPad + 2 * li;
    const float v[2] = {bf16f(vr[0]), bf16f(vr[1])};
    const float *pp = L.pT + r * kHG;
    for (int hh = 0; hh < kHG; ++hh) {
      const float p = pp[hh];
      for (int j = 0; j < kFDims; ++j) R.acc[hh][j] = sycl::fma(p, v[j], R.acc[hh][j]);
    }
  }
}


// ---- vectorised / batched variants (var bits in attn_core_dec: 1 = scores, 2 = P V, 4 = K tile load, 8 = q init). Same arithmetic, same order, same bits.
// 16 B SLM loads (rows are 1040 B apart, the struct is alignas(16)) and one 32-bit V word / float4 P loads instead of 2-byte element loads.
inline float dec_lo(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
inline float dec_hi(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
inline void dec_unpack8(const sycl::uint4 &u, float *x) {
  x[0] = dec_lo(u.x()); x[1] = dec_hi(u.x()); x[2] = dec_lo(u.y()); x[3] = dec_hi(u.y());
  x[4] = dec_lo(u.z()); x[5] = dec_hi(u.z()); x[6] = dec_lo(u.w()); x[7] = dec_hi(u.w());
}
inline void dec_core_scores_vec(FastCoreSlm &L, int li, float scale) {
  const int hp = li & 7, kg = li >> 3;
  constexpr int RS = kFPad / 8;  // uint4 per row
  const sycl::uint4 *q0 = reinterpret_cast<const sycl::uint4 *>(L.q) + (2 * hp) * RS, *q1 = q0 + RS;
  const sycl::uint4 *k0 = reinterpret_cast<const sycl::uint4 *>(L.k) + (2 * kg) * RS, *k1 = k0 + RS;
  float s0[2] = {0, 0}, s1[2] = {0, 0};
#pragma unroll 2
  for (int dc = 0; dc < kD / 8; ++dc) {
    float x0[8], x1[8], ka[8], kb[8];
    dec_unpack8(q0[dc], x0);
    dec_unpack8(q1[dc], x1);
    dec_unpack8(k0[dc], ka);
    dec_unpack8(k1[dc], kb);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s0[0] = sycl::fma(x0[i], ka[i], s0[0]);
      s1[0] = sycl::fma(x1[i], ka[i], s1[0]);
      s0[1] = sycl::fma(x0[i], kb[i], s0[1]);
      s1[1] = sycl::fma(x1[i], kb[i], s1[1]);
    }
  }
  for (int j = 0; j < 2; ++j) {
    const int kb2 = 2 * kg + j;
    L.s[(2 * hp) * kTile + kb2] = L.kval[kb2] ? s0[j] * scale : kNegInf;
    L.s[(2 * hp + 1) * kTile + kb2] = L.kval[kb2] ? s1[j] * scale : kNegInf;
  }
}
// K = V tile load, NB rows' lookups and 16 B loads in flight at a time (item li owns chunk col = li & 63 of rows (li >> 6) + 4 k, k < 16): resolve NB row pointers (cid, then pool row),
// issue the NB loads, then store them. The old loop issued one dependent cid -> pool-row load chain per chunk, 16 times in a row (the card ablation: 22 of 65 us).
// NB = 16 (everything in flight) spilled registers (489 us, c733 card run v3), so the batch is a template parameter. Needs 16 B aligned rows (pools / rings are 1 KiB rows).
template <int NB>
inline void dec_core_load_nb(FastCoreSlm &L, int li, const TokDesc &t, int key0) {
  const int col = li & 63, r0 = li >> 6;
#pragma unroll 1
  for (int k0 = 0; k0 < 16; k0 += NB) {
    const uint16_t *src[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) src[j] = core_key_row(t, key0 + r0 + 4 * (k0 + j));
    sycl::uint4 data[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) data[j] = src[j] ? *reinterpret_cast<const sycl::uint4 *>(src[j] + col * 8) : sycl::uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int r = r0 + 4 * (k0 + j);
      uint16_t *dst = L.k + r * kFPad + col * 8;
      *reinterpret_cast<sycl::uint4 *>(dst) = data[j];  // an empty row is zero-filled
      bool ok = src[j] != nullptr;
      if (!ok && t.poolq) {  // c790: nvfp4 pool row (decoded to bf16 exactly as fast_core_load does)
        const int64_t fq = core_key_q(t, key0 + r);
        if (fq >= 0) {
          core_fp4_chunk(t, fq, col * 8, 8, dst);
          ok = true;
        }
      }
      if (col == 0) L.kval[r] = ok;
    }
  }
}

// merge with the inverse rope spread over the work-group: merge_item's arithmetic statement for statement, but the 32 sincos of the rotation (one item per head did them in a
// row, 16 items x 32) are computed ONCE per work-group, one pair per item (cs[0..31] = cos, cs[32..63] = -sin, the inverse rotation's s), and the 16 x 32 pair rotations are
// spread over the 128 items. Same c, s, same a * c - b * s: same bits. All items of the group must call it (barriers); li >= kWG only take part in them.
// tail: 16 x 64 floats, cs: 64 floats of scratch (SLM).
inline void merge_dec(const sycl::group<1> &grp, int li, int nsplit, const float *po, const float *pm, const float *pl, int po_stride, const float *sink,
                      const float *inv, int64_t pos, const MergeOpts &o, uint16_t *out, float *tail, float *cs) {
  const bool act = li < kWG;
  const int h = li >> 3, d0 = (li & 7) * kSlice;
  float v[kSlice];
  if (act) {
    float M = kNegInf;
    for (int s = 0; s < nsplit; ++s) M = fmax_(M, pm[s * kHG + h]);
    if (M == kNegInf) {
      for (int d = 0; d < kSlice; ++d) v[d] = 0.f;
    } else {
      float Lsum = fexp(sink[h] - M);
      for (int d = 0; d < kSlice; ++d) v[d] = 0.f;
      for (int s = 0; s < nsplit; ++s) {
        const float ms = pm[s * kHG + h];
        if (ms == kNegInf) continue;
        const float w = fexp(ms - M);
        Lsum += w * pl[s * kHG + h];
        const float *a = po + static_cast<int64_t>(s) * po_stride + h * kD + d0;
        for (int d = 0; d < kSlice; ++d) v[d] += w * a[d];
      }
      const float il = 1.f / Lsum;
      for (int d = 0; d < kSlice; ++d) v[d] *= il;
    }
    if (o.round_pre)
      for (int d = 0; d < kSlice; ++d) v[d] = bfround(v[d]);
  }
  if (o.inverse_rope) {
    if (act && (li & 7) == 7)
      for (int d = 0; d < kSlice; ++d) tail[h * kRope + d] = v[d];
    if (li < kRope / 2) {
      float sn, cn;
      fsincos(static_cast<float>(pos) * inv[li], sn, cn);
      cs[li] = cn;
      cs[kRope / 2 + li] = -sn;
    }
    sycl::group_barrier(grp);
    if (act) {
      for (int k = 0; k < 4; ++k) {
        const int z = li + kWG * k, hh = z >> 5, i = z & 31;
        float *tp = tail + hh * kRope + 2 * i;
        const float c = cs[i], sn = cs[kRope / 2 + i], a = tp[0], b = tp[1];
        float x0 = a * c - b * sn, x1 = a * sn + b * c;
        if (o.round_post) { x0 = bfround(x0); x1 = bfround(x1); }
        tp[0] = x0;
        tp[1] = x1;
      }
    }
    sycl::group_barrier(grp);
    if (act && (li & 7) == 7)
      for (int d = 0; d < kSlice; ++d) v[d] = tail[h * kRope + d];
  }
  if (act) {
    if (o.fq_fp8) fq_fp8_block(v, kSlice, 32);
    for (int d = 0; d < kSlice; ++d) out[h * kD + d0 + d] = f2bf(v[d]);
  }
}

}  // namespace xenithium::ds41::attn

namespace xenithium::ds41::core_dec {
// XEN_DS41_ATTN_DEC: unset / "" / "0" = OFF (default), anything else = ON
inline bool enabled() {
  const char *e = std::getenv("XEN_DS41_ATTN_DEC");
  return e && *e && std::string(e) != "0";
}
}  // namespace xenithium::ds41::core_dec
