// c701: expert-grouped multi-row exact IQ routed-expert kernels (XEN_DS41_IQ_MULTIROW=1; R = 1..8 rows: decode and MTP verify).
// The rows of one call that picked the same routed expert share ONE read and decode of every weight block of that expert: a (slot = row*topk+pick)
// is served by the sub-group of the LOWEST slot that picked the expert (the "leader"; the others exit at once), which decodes the weights of its
// output column once and dots them against the activations of every slot of that expert (up to 4 at a time in registers).
// Arithmetic per slot is exactly the c676 kernel's: weights w = dl * (grid + delta) in fp32, p += w[i] * x[i] in k order within a 32-weight unit,
// acc += p per unit, lane u = lane, lane + 16, ..., one xor-free reduce_over_group over the 16 lanes, then the same epilogue / bf16 round / pick sum.
// So a grouped R-row call is bit-identical to R separate R=1 calls of the c676 kernels (moe_iq.hpp). No group table, no build launch.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once
#include <sycl/sycl.hpp>
#include <bit>
#include <cstdint>
#include "iq_decode.hpp"
#include "moe_iq.hpp"

namespace c701 {

struct alignas(16) Bf8 { uint16_t v[8]; };   // 8 bf16 (x of gate/up)
struct alignas(16) F8 { float v[8]; };       // 8 f32 (act of down)

// ---- weight decode, 8 weights at a time (value-identical to iqd::iq1xs_unit / iq2xxs_unit) ----
struct U1 { float dl, delta; const uint8_t *qs; int qh; int neg; };
inline U1 iq1xs_head(const uint8_t *b, int ib) {
  U1 h;
  const float d = iqd::half_to_f(iqd::ld16(b));
  const uint8_t *sc = b + 42;
  const int nib = (sc[ib >> 1] >> (4 * (ib & 1))) & 0xf;
  h.dl = d * static_cast<float>(2 * (nib & 7) + 1);
  h.delta = (nib & 8) ? -0.125f : 0.125f;
  h.neg = (nib & 8) ? 1 : 0;
  h.qs = b + 2 + 4 * ib;
  h.qh = (b + 34)[ib];
  return h;
}
inline void iq1xs_grp(const U1 &h, int l, float *w) {
  const uint64_t g = iqtab::iq1_xs_grid[h.qs[l] | (((h.qh >> (2 * l)) & 3) << 8)];
  for (int j = 0; j < 8; ++j) w[j] = h.dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xff)) + h.delta);
}
// LUT variant: lut1[2][1024][8] f32 = float(int8 grid) + (+0.125 | -0.125), built once per card by iq_lut_build (the same fp32 sum the decode does), so w = dl * lut is bit-identical
struct alignas(32) F8L { float v[8]; };
inline void iq1xs_grp_lut(const U1 &h, int l, const float *lut1, float *w) {
  const int idx = h.qs[l] | (((h.qh >> (2 * l)) & 3) << 8);
  const F8L t = *reinterpret_cast<const F8L *>(lut1 + (static_cast<int64_t>(h.neg) * 1024 + idx) * 8);
  for (int j = 0; j < 8; ++j) w[j] = h.dl * t.v[j];
}
struct U2 { float db; uint32_t a0, a1; };
inline U2 iq2xxs_head(const uint8_t *b, int ib) {
  U2 h;
  const float d = iqd::half_to_f(iqd::ld16(b));
  const uint8_t *q = b + 2 + 8 * ib;
  h.a0 = iqd::ld32(q);
  h.a1 = iqd::ld32(q + 4);
  h.db = d * (0.5f + static_cast<float>(h.a1 >> 28)) * 0.25f;
  return h;
}
inline void iq2xxs_grp(const U2 &h, int l, float *w) {
  const uint64_t g = iqtab::iq2xxs_grid[(h.a0 >> (8 * l)) & 0xff];
  const uint8_t sg = iqtab::ksigns[(h.a1 >> (7 * l)) & 127];
  for (int j = 0; j < 8; ++j) {
    const float v = h.db * static_cast<float>((g >> (8 * j)) & 0xff);
    w[j] = (sg & iqtab::kmask[j]) ? -v : v;
  }
}
inline float bf2f(uint16_t u) { return std::bit_cast<float>(static_cast<uint32_t>(u) << 16); }

// bit mask (bit r = slot r) of the slots that picked expert e: one 16-lane sub-group, np <= 64
inline uint64_t slot_mask(sycl::sub_group sg, int lane, int np, const int *idx, int e) {
  uint64_t m = 0;
  for (int r = lane; r < np; r += 16) m |= (idx[r] == e) ? (1ull << r) : 0ull;
  return sycl::reduce_over_group(sg, m, sycl::bit_or<uint64_t>());
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// gate/up: act[rj][col] = swiglu_clamped_ref(gate_e x[row], up_e x[row], limit, w[rj]); x bf16 bits [R][hidden]
// c794: FMT = the gate/up format of this expert (kIq1xs: the old pack; kIq2xxs: the iq-v2 pack's 12.4 % of experts). The summation order is the same for both.
template <int NB, bool LUT, int FMT = iqd::kIq1xs>
inline void gu_chunk(sycl::sub_group sg, int lane, int nblk, const uint8_t *rg, const uint8_t *ru, const uint16_t *const (&xr)[NB], float limit, const float *w,
                     const int (&sl)[NB], int inter, int col, float *act, const float *lut1) {
  float pg[NB], pu[NB];
  for (int b = 0; b < NB; ++b) pg[b] = 0.f, pu[b] = 0.f;
  for (int u = lane; u < nblk * 8; u += 16) {
    constexpr int bb = FMT == iqd::kIq1xs ? iqd::kBytesIq1xs : iqd::kBytesIq2xxs;
    float ag[NB], au[NB];
    for (int b = 0; b < NB; ++b) ag[b] = 0.f, au[b] = 0.f;
    U1 hg{}, hu{};
    U2 h2g{}, h2u{};
    if constexpr (FMT == iqd::kIq1xs) {
      hg = iq1xs_head(rg + static_cast<int64_t>(u >> 3) * bb, u & 7);
      hu = iq1xs_head(ru + static_cast<int64_t>(u >> 3) * bb, u & 7);
    } else {
      h2g = iq2xxs_head(rg + static_cast<int64_t>(u >> 3) * bb, u & 7);
      h2u = iq2xxs_head(ru + static_cast<int64_t>(u >> 3) * bb, u & 7);
    }
    for (int l = 0; l < 4; ++l) {
      float wg8[8], wu8[8];
      if constexpr (FMT == iqd::kIq2xxs) {
        iq2xxs_grp(h2g, l, wg8);
        iq2xxs_grp(h2u, l, wu8);
      } else if constexpr (LUT) {
        iq1xs_grp_lut(hg, l, lut1, wg8);
        iq1xs_grp_lut(hu, l, lut1, wu8);
      } else {
        iq1xs_grp(hg, l, wg8);
        iq1xs_grp(hu, l, wu8);
      }
      for (int b = 0; b < NB; ++b) {
        const Bf8 xv = *reinterpret_cast<const Bf8 *>(xr[b] + u * 32 + 8 * l);
        for (int j = 0; j < 8; ++j) {
          const float x = bf2f(xv.v[j]);
          ag[b] += wg8[j] * x;
          au[b] += wu8[j] * x;
        }
      }
    }
    for (int b = 0; b < NB; ++b) pg[b] += ag[b], pu[b] += au[b];
  }
  for (int b = 0; b < NB; ++b) {
    const float g = sycl::reduce_over_group(sg, pg[b], sycl::plus<float>());
    const float u = sycl::reduce_over_group(sg, pu[b], sycl::plus<float>());
    if (lane == 0) act[static_cast<int64_t>(sl[b]) * inter + col] = xenithium::kernels::ds41::swiglu_clamped_ref(g, u, limit, w[sl[b]]);
  }
}

// c794: runtime per-expert dispatch (one branch per expert per work-group, uniform across the sub-group)
template <int NB, bool LUT>
inline void gu_chunk_f(int gf, sycl::sub_group sg, int lane, int nblk, const uint8_t *rg, const uint8_t *ru, const uint16_t *const (&xr)[NB], float limit, const float *w,
                       const int (&sl)[NB], int inter, int col, float *act, const float *lut1) {
  if (gf == iqd::kIq1xs) gu_chunk<NB, LUT, iqd::kIq1xs>(sg, lane, nblk, rg, ru, xr, limit, w, sl, inter, col, act, lut1);
  else gu_chunk<NB, LUT, iqd::kIq2xxs>(sg, lane, nblk, rg, ru, xr, limit, w, sl, inter, col, act, lut1);
}

template <int KC, bool LUT> class IqMrGateUpK;
template <int KC, bool LUT = false>
inline sycl::event iq_gate_up_mr(sycl::queue &q, int R, int topk, int hidden, int inter, float limit, const uint16_t *x, const int *idx, const float *w,
                                 const c676::IqTable &t, float *act, const float *lut1 = nullptr) {
  const int nblk = hidden / 256, np = R * topk, colgroups = inter / KC;
  const size_t nwgs = static_cast<size_t>(np) * colgroups;
  return q.parallel_for<IqMrGateUpK<KC, LUT>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int rj = static_cast<int>(wg / colgroups);
    const int col = static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id());
    const int e = idx[rj];
    if (e < 0) {  // c676: idx < 0 -> zeros
      if (lane == 0) act[static_cast<int64_t>(rj) * inter + col] = 0.f;
      return;
    }
    uint64_t m = slot_mask(sg, lane, np, idx, e);
    if (m & ((1ull << rj) - 1ull)) return;  // not the leader: a lower slot of this expert serves it
    const int gf = t.gate_fmt(e);
    const int64_t rowb = static_cast<int64_t>(nblk) * iqd::block_bytes(gf);
    const uint8_t *rg = t.gate[e] + static_cast<int64_t>(col) * rowb, *ru = t.up[e] + static_cast<int64_t>(col) * rowb;
    while (m) {
      int s0 = std::countr_zero(m); m &= m - 1;
      int s1 = m ? std::countr_zero(m) : 0;
      const bool h1 = m != 0; if (h1) m &= m - 1;
      int s2 = m ? std::countr_zero(m) : 0;
      const bool h2 = h1 && m != 0; if (h2) m &= m - 1;
      int s3 = m ? std::countr_zero(m) : 0;
      const bool h3 = h2 && m != 0; if (h3) m &= m - 1;
      const int nb = 1 + (h1 ? 1 : 0) + (h2 ? 1 : 0) + (h3 ? 1 : 0);
      const uint16_t *x0 = x + static_cast<int64_t>(s0 / topk) * hidden, *x1 = x + static_cast<int64_t>(s1 / topk) * hidden;
      const uint16_t *x2 = x + static_cast<int64_t>(s2 / topk) * hidden, *x3 = x + static_cast<int64_t>(s3 / topk) * hidden;
      if (nb == 1) { const uint16_t *xr[1] = {x0}; const int sl[1] = {s0}; gu_chunk_f<1, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, inter, col, act, lut1); }
      else if (nb == 2) { const uint16_t *xr[2] = {x0, x1}; const int sl[2] = {s0, s1}; gu_chunk_f<2, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, inter, col, act, lut1); }
      else if (nb == 3) { const uint16_t *xr[3] = {x0, x1, x2}; const int sl[3] = {s0, s1, s2}; gu_chunk_f<3, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, inter, col, act, lut1); }
      else { const uint16_t *xr[4] = {x0, x1, x2, x3}; const int sl[4] = {s0, s1, s2, s3}; gu_chunk_f<4, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, inter, col, act, lut1); }
    }
  });
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// down: part[rj][col] = bf16 bits of bf16_round(down_e . act[rj]); then y[row][col] = picks added in ascending expert id (c676 iq_down combine)
template <int NB, int FMT, bool LUT>
inline void dn_chunk(sycl::sub_group sg, int lane, int nblk, const uint8_t *row, const float *const (&ar)[NB], const int (&sl)[NB], int hidden, int col, uint16_t *part, const float *lut1) {
  constexpr int bb = FMT == iqd::kIq1xs ? iqd::kBytesIq1xs : iqd::kBytesIq2xxs;
  float acc[NB];
  for (int b = 0; b < NB; ++b) acc[b] = 0.f;
  for (int u = lane; u < nblk * 8; u += 16) {
    const uint8_t *blk = row + static_cast<int64_t>(u >> 3) * bb;
    float p[NB];
    for (int b = 0; b < NB; ++b) p[b] = 0.f;
    if constexpr (FMT == iqd::kIq1xs) {
      const U1 h = iq1xs_head(blk, u & 7);
      for (int l = 0; l < 4; ++l) {
        float w8[8];
        if constexpr (LUT) iq1xs_grp_lut(h, l, lut1, w8); else iq1xs_grp(h, l, w8);
        for (int b = 0; b < NB; ++b) {
          const F8 xv = *reinterpret_cast<const F8 *>(ar[b] + u * 32 + 8 * l);
          for (int j = 0; j < 8; ++j) p[b] += w8[j] * xv.v[j];
        }
      }
    } else {
      const U2 h = iq2xxs_head(blk, u & 7);
      for (int l = 0; l < 4; ++l) {
        float w8[8];
        iq2xxs_grp(h, l, w8);
        for (int b = 0; b < NB; ++b) {
          const F8 xv = *reinterpret_cast<const F8 *>(ar[b] + u * 32 + 8 * l);
          for (int j = 0; j < 8; ++j) p[b] += w8[j] * xv.v[j];
        }
      }
    }
    for (int b = 0; b < NB; ++b) acc[b] += p[b];
  }
  for (int b = 0; b < NB; ++b) {
    const float r = sycl::reduce_over_group(sg, acc[b], sycl::plus<float>());
    if (lane == 0) part[static_cast<int64_t>(sl[b]) * hidden + col] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(r)) >> 16);
  }
}

class IqMrCombineK;
inline sycl::event iq_mr_combine(sycl::queue &q, int R, int topk, int hidden, const int *idx, const uint16_t *part, float *y) {
  return q.parallel_for<IqMrCombineK>(sycl::range<1>(static_cast<size_t>(R) * hidden), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int row = static_cast<int>(i / hidden), col = static_cast<int>(i % hidden);
    int ord[8];
    const int n = xenithium::kernels::ds41::moe_pick_order(idx + static_cast<int64_t>(row) * topk, topk, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) a += c676::bf_bits_to_f(part[(static_cast<int64_t>(row) * topk + ord[k]) * hidden + col]);
    y[i] = a;
  });
}

template <int KC, bool LUT> class IqMrDownK;
template <int KC, bool LUT = false>
inline sycl::event iq_down_mr(sycl::queue &q, int R, int topk, int hidden, int inter, const int *idx, const c676::IqTable &t, const float *act, uint16_t *part, float *y,
                              const float *lut1 = nullptr) {
  const int nblk = inter / 256, np = R * topk, colgroups = hidden / KC;
  const size_t nwgs = static_cast<size_t>(np) * colgroups;
  q.parallel_for<IqMrDownK<KC, LUT>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int rj = static_cast<int>(wg / colgroups);
    const int col = static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id());
    const int e = idx[rj];
    if (e < 0) {  // c676: idx < 0 -> part = 0
      if (lane == 0) part[static_cast<int64_t>(rj) * hidden + col] = 0;
      return;
    }
    uint64_t m = slot_mask(sg, lane, np, idx, e);
    if (m & ((1ull << rj) - 1ull)) return;
    const int fmt = t.dfmt[e];
    const int bb = iqd::block_bytes(fmt);
    const uint8_t *row = t.down[e] + static_cast<int64_t>(col) * nblk * bb;
    while (m) {
      int s0 = std::countr_zero(m); m &= m - 1;
      int s1 = m ? std::countr_zero(m) : 0;
      const bool h1 = m != 0; if (h1) m &= m - 1;
      int s2 = m ? std::countr_zero(m) : 0;
      const bool h2 = h1 && m != 0; if (h2) m &= m - 1;
      int s3 = m ? std::countr_zero(m) : 0;
      const bool h3 = h2 && m != 0; if (h3) m &= m - 1;
      const int nb = 1 + (h1 ? 1 : 0) + (h2 ? 1 : 0) + (h3 ? 1 : 0);
      const float *a0 = act + static_cast<int64_t>(s0) * inter, *a1 = act + static_cast<int64_t>(s1) * inter;
      const float *a2 = act + static_cast<int64_t>(s2) * inter, *a3 = act + static_cast<int64_t>(s3) * inter;
#define C701_DN(NBV, ...)                                                                                                                                       \
  { const float *ar[NBV] = {__VA_ARGS__}; const int sl_[NBV] = {SLV##NBV};                                                                                      \
    if (fmt == iqd::kIq1xs) dn_chunk<NBV, iqd::kIq1xs, LUT>(sg, lane, nblk, row, ar, sl_, hidden, col, part, lut1);                                                       \
    else dn_chunk<NBV, iqd::kIq2xxs, LUT>(sg, lane, nblk, row, ar, sl_, hidden, col, part, lut1); }
#define SLV1 s0
#define SLV2 s0, s1
#define SLV3 s0, s1, s2
#define SLV4 s0, s1, s2, s3
      if (nb == 1) C701_DN(1, a0)
      else if (nb == 2) C701_DN(2, a0, a1)
      else if (nb == 3) C701_DN(3, a0, a1, a2)
      else C701_DN(4, a0, a1, a2, a3)
#undef C701_DN
#undef SLV1
#undef SLV2
#undef SLV3
#undef SLV4
    }
  });
  return iq_mr_combine(q, R, topk, hidden, idx, part, y);
}

class IqLutBuildK;
// lut1[neg][idx][j] = float(int8 grid j of idx) + (neg ? -0.125f : +0.125f): the fp32 sum iqd::iq1xs_unit forms; 2 * 1024 * 8 floats (64 KiB)
inline sycl::event iq_lut_build(sycl::queue &q, float *lut1) {
  return q.parallel_for<IqLutBuildK>(sycl::range<1>(2 * 1024 * 8), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]), j = i & 7, idx = (i >> 3) & 1023, neg = i >> 13;
    const uint64_t g = iqtab::iq1_xs_grid[idx];
    lut1[i] = static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xff)) + (neg ? -0.125f : 0.125f);
  });
}

}  // namespace c701
