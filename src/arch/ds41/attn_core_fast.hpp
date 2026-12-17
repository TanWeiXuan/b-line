// Xenithium · ds41 attention: the FAST core (ds-22 port of the c501b harness kernel, src/attn_core_fast.cpp there).
// Same phase-code style as attn_core.hpp: one source for the SYCL kernel (src/kernels/ds41/attn_core_fast.cpp) and the
// host emulation (src/arch/ds41/attn_core_fast_cpu.cpp, core_fast_cpu). The mapping is the c501b fix for the old core's
// register spill: 32 private accumulators per item instead of 64, work-group 256 = 2 output dims x 16 heads per item,
// the 64-key K = V tile loaded ONCE per tile and shared by all 16 heads (rows padded by 8 bf16 = 16 B, conflict-free),
// P stored transposed [key][head] and bf16-rounded once, the softmax split into max / parallel exp / ordered sum so its
// arithmetic and sum order equal core_softmax. No fma and the same key order, which is why c501b measured the output
// bit-identical to the old core (0 differing bf16 words in every config: ctx 4K / 256K, TP1 / TP4, nsplit 5 / 10,
// rows 1 / 4 / 16). The 21x TP4-decode speedup is c501b's measurement on one B70, not re-measured here.
//
// A/B switch: core_fast::enabled() below reads XEN_DS41_CORE_FAST - default ON: the forward (src/arch/ds41/forward.cpp)
// launches attn_core_fast; "0" keeps the old attn_core (src/kernels/ds41/attn_core.cpp) for A/B. Same convention as
// the c509 fast indexer (src/arch/ds41/idx_fast.hpp, XEN_DS41_IDX_FAST). "Not proven on a card" until a B70 window
// runs it; the host twins (attn_cpu.cpp core_cpu vs attn_core_fast_cpu.cpp core_fast_cpu) are the offline proof
// (gate: tests/ds41_core_fast.cpp).
//
// Our port on Niluthon's Xenithium (Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#pragma once

#include "attn_core.hpp"  // TokDesc, core_desc, core_tiles, core_tile_key0, core_key_row, the math wrappers, merge_item

#include <cstdlib>
#include <string>

namespace xenithium::ds41::attn {

// ---- fast-core geometry (c501b src/attn_core_fast.cpp kFW / kPad) -------------------------------------------------------
constexpr int kFWG = 256;   // work-group size of the fast part kernel: 256 items x 2 dims = 512, one item per (2 dims, all 16 heads)
constexpr int kFDims = 2;   // output dims per item (kD / kFWG)
constexpr int kFPad = 520;  // bf16 row stride in SLM (512 + 8): 1040 B = 65 x 16 B, spreads the banks
static_assert(kFWG * kFDims == kD, "256 items x 2 dims = the 512 shared K = V head");
static_assert(kHG * kFDims == 32, "the c501b fix: 32 private accumulators per item (the old core's 64 spilled)");

struct alignas(16) FastCoreSlm {
  uint16_t q[kHG * kFPad];   // this head group's 16 x 512 bf16, rows padded by 8
  uint16_t k[kTile * kFPad]; // the 64-key K = V tile, loaded ONCE per tile, shared by all 16 heads (MQA)
  float pT[kTile * kHG];     // P transposed [key][head], bf16-rounded once when round_p
  float s[kHG * kTile];      // scores then probabilities, as in the old core's SLM
  float m[kHG], l[kHG], alpha[kHG], mn[kHG];
  int kval[kTile];
};
// item-private state: the 32 accumulators (all 16 heads x this item's 2 dims)
struct FastCoreReg {
  float acc[kHG][kFDims];
};

// phase 0: q (this head group's 16 x 512 bf16) to SLM (padded rows), running state reset, the 32 accumulators cleared.
// i runs over the 16 B chunks (8 bf16) of q: chunk i is head i / 64, dims (i % 64) * 8 .. +8 (a chunk never crosses a
// head: 512 dims = 64 chunks). Same SLM bytes as c501b's sycl::uint4 copies.
inline void fast_core_init(FastCoreSlm &L, FastCoreReg &R, int li, const uint16_t *q) {
  for (int i = li; i < kHG * (kD / 8); i += kFWG) {
    const uint16_t *src = q + i * 8;
    uint16_t *dst = L.q + (i / (kD / 8)) * kFPad + (i % (kD / 8)) * 8;
    for (int j = 0; j < 8; ++j) dst[j] = src[j];
  }
  if (li < kHG) {
    L.m[li] = kNegInf;
    L.l[li] = 0.f;
    L.alpha[li] = 1.f;
  }
  for (int hh = 0; hh < kHG; ++hh)
    for (int j = 0; j < kFDims; ++j) R.acc[hh][j] = 0.f;
}
// phase 1: the 64-key K = V tile to SLM ONCE per tile (the old core loads two 32-key sub-tiles and reloads sub 1;
// c501b loads the whole tile once, 16 B chunks, rows padded by 8): invalid rows zero-filled so 0 * stale can never be
// NaN. The tile is shared by all 16 heads (the one shared K = V head).
inline void fast_core_load(FastCoreSlm &L, int li, const TokDesc &t, int key0) {
  for (int c = li; c < kTile * (kD / 8); c += kFWG) {  // c: one 16 B chunk (8 bf16) of the tile; row = c / 64
    const int r = c / (kD / 8), col = c % (kD / 8);
    const uint16_t *src = core_key_row(t, key0 + r);
    const int64_t fq = src ? -1 : core_key_q(t, key0 + r);  // c715: nvfp4 pool row
    uint16_t *dst = L.k + r * kFPad + col * 8;
    if (src) {
      src += col * 8;
      for (int i = 0; i < 8; ++i) dst[i] = src[i];
    } else if (fq >= 0) {
      core_fp4_chunk(t, fq, col * 8, 8, dst);
    } else {
      for (int i = 0; i < 8; ++i) dst[i] = 0;
    }
    if (col == 0) L.kval[r] = src != nullptr || fq >= 0;
  }
}
// phase 2: scores s[h][r] = scale * q_h . k_r for the 64 keys of the tile, -inf on empty rows. Item = (head pair
// hp = li & 7, key pair kg = li >> 3: keys 2 kg, 2 kg + 1), read from the SLM rows in 8-dim chunks. Each score is
// still one sequential fp32 sum over d ascending (mul then add, no fma): the same order and the same values as
// core_scores, so the bits do not depend on the tiling or the work-group mapping.
inline void fast_core_scores(FastCoreSlm &L, int li, float scale) {
  const int hp = li & 7, kg = li >> 3;  // 8 head pairs x 32 key pairs
  const uint16_t *q0 = L.q + (2 * hp) * kFPad, *q1 = q0 + kFPad, *k0 = L.k + (2 * kg) * kFPad;
  float s0[2] = {0, 0}, s1[2] = {0, 0};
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
        s0[j] += x0[i] * ke;
        s1[j] += x1[i] * ke;
      }
    }
  }
  for (int j = 0; j < 2; ++j) {
    const int kb = 2 * kg + j;
    L.s[(2 * hp) * kTile + kb] = L.kval[kb] ? s0[j] * scale : kNegInf;
    L.s[(2 * hp + 1) * kTile + kb] = L.kval[kb] ? s1[j] * scale : kNegInf;
  }
}
// phase 3a: per-head max of the tile, the new running max mn, alpha (the first part of core_softmax; item h < 16).
inline void fast_core_softmax_max(FastCoreSlm &L, int li) {
  if (li >= kHG) return;
  const float *s = L.s + li * kTile;
  float mt = kNegInf;
  for (int r = 0; r < kTile; ++r) mt = fmax_(mt, s[r]);
  const float mn = fmax_(L.m[li], mt);
  L.mn[li] = mn;
  L.alpha[li] = mn == kNegInf ? 1.f : fexp(L.m[li] - mn);
}
// phase 3b: p = exp(s - mn) over the tile's 64 keys, 4 keys per item over all 256 items (hh = li >> 4, keys
// (li & 15) * 4 .. +4); s in place, P^T [key][head] bf16-rounded once when round_p (the old core rounds P per PV
// item: same value, rounded once here). mn == -inf gives p = 0, as core_softmax's empty branch zeroes s.
inline void fast_core_softmax_exp(FastCoreSlm &L, int li, bool round_p) {
  const int hh = li >> 4, r0 = (li & 15) * 4;
  const float mn = L.mn[hh];
  for (int r = r0; r < r0 + 4; ++r) {
    const float p = mn == kNegInf ? 0.f : fexp(L.s[hh * kTile + r] - mn);
    L.s[hh * kTile + r] = p;
    L.pT[r * kHG + hh] = round_p ? bfround(p) : p;
  }
}
// phase 3c: the ordered sum of the tile's probabilities (sum order r = 0 .. 63, as core_softmax), l and m updated.
inline void fast_core_softmax_sum(FastCoreSlm &L, int li) {
  if (li >= kHG || L.mn[li] == kNegInf) return;
  const float *s = L.s + li * kTile;
  float sum = 0.f;
  for (int r = 0; r < kTile; ++r) sum += s[r];
  L.l[li] = L.l[li] * L.alpha[li] + sum;
  L.m[li] = L.mn[li];
}
// phase 4: P V over the 64 keys of the tile (keys in order 0 .. 63, as the old core's sub 0 then sub 1): item = the
// 2 dims 2 li, 2 li + 1 of ALL 16 heads; one 4 B V word per key feeds 32 mul+add (the V tile is shared by the heads:
// MQA). The alpha rescale happens once per tile, before the keys, as core_pv's sub == 0. P was bf16-rounded once in
// the softmax (pT) when round_p, as the reference casts P to bf16 for this GEMM; the sum l stays fp32.
inline void fast_core_pv(const FastCoreSlm &L, FastCoreReg &R, int li) {
  for (int hh = 0; hh < kHG; ++hh) {
    const float al = L.alpha[hh];
    for (int j = 0; j < kFDims; ++j) R.acc[hh][j] *= al;
  }
  for (int r = 0; r < kTile; ++r) {
    const uint16_t *vr = L.k + r * kFPad + 2 * li;  // this item's 2 dims of key r (K = V)
    const float v[2] = {bf16f(vr[0]), bf16f(vr[1])};
    const float *pp = L.pT + r * kHG;
    for (int hh = 0; hh < kHG; ++hh) {
      const float p = pp[hh];
      for (int j = 0; j < kFDims; ++j) R.acc[hh][j] += p * v[j];
    }
  }
}
// final: partial (acc, m, l) of this split to global, the same layout the old core's core_store and merge_item use
// (part_o [16][512] fp32, part_m / part_l [16] fp32 per (token, head group, split)).
inline void fast_core_store(const FastCoreSlm &L, const FastCoreReg &R, int li, float *po /*[16][512]*/, float *pm, float *pl) {
  for (int hh = 0; hh < kHG; ++hh)
    for (int j = 0; j < kFDims; ++j) po[hh * kD + 2 * li + j] = R.acc[hh][j];
  if (li < kHG) {
    pm[li] = L.m[li];
    pl[li] = L.l[li];
  }
}

}  // namespace xenithium::ds41::attn

namespace xenithium::ds41::core_fast {

// ---- the A/B switch (same convention as idx_fast.hpp: XEN_DS41_IDX_FAST) ------------------------------------------------
// XEN_DS41_CORE_FAST: unset / "" = ON (default, the fast core), "0" = OFF (the old attn_core for A/B), anything else = ON.
inline bool enabled() {
  const char *e = std::getenv("XEN_DS41_CORE_FAST");
  return !(e && *e && std::string(e) == "0");
}

}  // namespace xenithium::ds41::core_fast