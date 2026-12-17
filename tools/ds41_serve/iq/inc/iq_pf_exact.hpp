// c763: EXACT grouped routed-MoE prefill on the TP4 expert slices (request "pf" bit 8 with XEN_DS41_PF_MOE=1). The chunk's (row, pick) pairs are sorted by
// expert into tiles of <= 32 (pf_tp_sort, src/kernels/ds41/iq_pf_tp.hpp); a work-group owns (tile, KC output columns), one sub-group per column, and runs
// c701's exact multi-row bodies (iq_mr.hpp gu_chunk / dn_chunk) over the tile's rows 4 at a time: every weight unit is decoded once per 4 rows instead of
// once per row (c676), and per (row, column) the arithmetic is c676's exactly (same lane stride over 32-weight units, same sequential chain per unit, same
// reduce_over_group, same bf16 rounds, same ascending-expert combine), so the results are BIT-IDENTICAL to the per-row kernels for any chunk.
// Why (c763 window 3b): the DPAS variant (fp32 order inside a dot only, 4e-5 rel per layer) failed the KL-200 gate (top-1 88 %, KL 0.086, next-token hits
// 141 -> 125 of 200): the expert block (bf16 g / u / act rounds, fp8 act round trip, bf16 part) turns any sum-order change into element flips (c770).
// QWEN-MATCH: src/kernels/moe/moe_rows_gu.cpp (rows grouped by expert, one decode per group) with c701 / c676 exact numerics.
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include "iq_mr.hpp"
#include "iq_fast.hpp"  // c784: the same kernels on the tile-repacked slices (XEN_DS41_IQ_FAST=1)
#include "ds41/iq_pf_tp.hpp"

namespace c763 {
template <int NB, int FMT, bool LUT, class ActT>
inline void dn_chunk_t(sycl::sub_group sg, int lane, int nblk, const uint8_t *row, const ActT *const (&ar)[NB], const int (&sl)[NB], int hidden, int col, uint16_t *part,
                       const float *lut1) {
  if constexpr (std::is_same_v<ActT, float>) {
    c701::dn_chunk<NB, FMT, LUT>(sg, lane, nblk, row, ar, sl, hidden, col, part, lut1);
  } else {  // bf16 bits of the same values (the c763 bf16 wire): c701::dn_chunk with the loads widened, the same arithmetic
    constexpr int bb = FMT == iqd::kIq1xs ? iqd::kBytesIq1xs : iqd::kBytesIq2xxs;
    float acc[NB];
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;
    for (int u = lane; u < nblk * 8; u += 16) {
      const uint8_t *blk = row + static_cast<int64_t>(u >> 3) * bb;
      float p[NB];
      for (int b = 0; b < NB; ++b) p[b] = 0.f;
      if constexpr (FMT == iqd::kIq1xs) {
        const c701::U1 h = c701::iq1xs_head(blk, u & 7);
        for (int l = 0; l < 4; ++l) {
          float w8[8];
          if constexpr (LUT) c701::iq1xs_grp_lut(h, l, lut1, w8); else c701::iq1xs_grp(h, l, w8);
          for (int b = 0; b < NB; ++b) {
            const c701::Bf8 xv = *reinterpret_cast<const c701::Bf8 *>(ar[b] + u * 32 + 8 * l);
            for (int j = 0; j < 8; ++j) p[b] += w8[j] * c701::bf2f(xv.v[j]);
          }
        }
      } else {
        const c701::U2 h = c701::iq2xxs_head(blk, u & 7);
        for (int l = 0; l < 4; ++l) {
          float w8[8];
          c701::iq2xxs_grp(h, l, w8);
          for (int b = 0; b < NB; ++b) {
            const c701::Bf8 xv = *reinterpret_cast<const c701::Bf8 *>(ar[b] + u * 32 + 8 * l);
            for (int j = 0; j < 8; ++j) p[b] += w8[j] * c701::bf2f(xv.v[j]);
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
}

template <int NB, bool LUT, class ActT>
inline void dn_rows(sycl::sub_group sg, int lane, int nblk, int fmt, const uint8_t *row, const ActT *const (&ar)[NB], const int (&sl)[NB], int hc, int col, uint16_t *part,
                    const float *lut1) {
  if (fmt == iqd::kIq1xs) dn_chunk_t<NB, iqd::kIq1xs, LUT, ActT>(sg, lane, nblk, row, ar, sl, hc, col, part, lut1);
  else dn_chunk_t<NB, iqd::kIq2xxs, LUT, ActT>(sg, lane, nblk, row, ar, sl, hc, col, part, lut1);
}

template <int KC, bool LUT> class PfExGateUpK;
// act [R*topk][nc] (only pairs with a pick are written), x bf16 [R][hidden]; tiles from pf_tp_sort on the same idx
template <int KC = 8, bool LUT = true>
inline sycl::event pf_exact_gate_up(sycl::queue &q, const xenithium::kernels::ds41::PfTpBufs &b, int R, int topk, int hidden, int nc, float limit, const uint16_t *x,
                                    const float *w, const c676::IqTable &t, float *act, const float *lut1) {
  if (nc % KC || hidden % 256) throw std::runtime_error("c763 pf_exact_gate_up: nc must be a multiple of KC and hidden of 256");
  const int nblk = hidden / 256, colgroups = nc / KC;
  const size_t nwgs = static_cast<size_t>(xenithium::kernels::ds41::pf_tp_max_tiles(R * topk, b.E)) * colgroups;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  return q.parallel_for<PfExGateUpK<KC, LUT>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    const int tl = static_cast<int>(wg / colgroups);
    if (tl >= ntile[0]) return;
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int col = static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id());
    const int e = tiles[tl * 4], s0 = tiles[tl * 4 + 1], nr = tiles[tl * 4 + 2];
    const int gf = t.gate_fmt(e);  // c794: per-expert gate/up format
    const int64_t rowb = static_cast<int64_t>(nblk) * iqd::block_bytes(gf);
    const uint8_t *rg = t.gate[e] + static_cast<int64_t>(col) * rowb, *ru = t.up[e] + static_cast<int64_t>(col) * rowb;
    for (int i = 0; i < nr; i += 4) {
      const int nb = nr - i < 4 ? nr - i : 4;
      const int p0 = src[s0 + i], p1 = nb > 1 ? src[s0 + i + 1] : p0, p2 = nb > 2 ? src[s0 + i + 2] : p0, p3 = nb > 3 ? src[s0 + i + 3] : p0;
      const uint16_t *x0 = x + static_cast<int64_t>(p0 / topk) * hidden, *x1 = x + static_cast<int64_t>(p1 / topk) * hidden;
      const uint16_t *x2 = x + static_cast<int64_t>(p2 / topk) * hidden, *x3 = x + static_cast<int64_t>(p3 / topk) * hidden;
      if (nb == 1) { const uint16_t *xr[1] = {x0}; const int sl[1] = {p0}; c701::gu_chunk_f<1, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, nc, col, act, lut1); }
      else if (nb == 2) { const uint16_t *xr[2] = {x0, x1}; const int sl[2] = {p0, p1}; c701::gu_chunk_f<2, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, nc, col, act, lut1); }
      else if (nb == 3) { const uint16_t *xr[3] = {x0, x1, x2}; const int sl[3] = {p0, p1, p2}; c701::gu_chunk_f<3, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, nc, col, act, lut1); }
      else { const uint16_t *xr[4] = {x0, x1, x2, x3}; const int sl[4] = {p0, p1, p2, p3}; c701::gu_chunk_f<4, LUT>(gf, sg, lane, nblk, rg, ru, xr, limit, w, sl, nc, col, act, lut1); }
    }
  });
}

template <int KC, bool LUT, class ActT> class PfExDownK;
// part [R*topk][hc] bf16 bits, then y [R][hc] (c701 iq_mr_combine = c676's); act [R*topk][inter] float or bf16 bits
template <int KC = 8, bool LUT = true, class ActT = float>
inline sycl::event pf_exact_down(sycl::queue &q, const xenithium::kernels::ds41::PfTpBufs &b, int R, int topk, int hc, int inter, const int *idx, const c676::IqTable &t,
                                 const ActT *act, uint16_t *part, float *y, const float *lut1) {
  if (hc % KC || inter % 256) throw std::runtime_error("c763 pf_exact_down: hc must be a multiple of KC and inter of 256");
  const int nblk = inter / 256, colgroups = hc / KC;
  const size_t nwgs = static_cast<size_t>(xenithium::kernels::ds41::pf_tp_max_tiles(R * topk, b.E)) * colgroups;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  q.parallel_for<PfExDownK<KC, LUT, ActT>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    const int tl = static_cast<int>(wg / colgroups);
    if (tl >= ntile[0]) return;
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int col = static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id());
    const int e = tiles[tl * 4], s0 = tiles[tl * 4 + 1], nr = tiles[tl * 4 + 2];
    const int fmt = t.dfmt[e];
    const uint8_t *row = t.down[e] + static_cast<int64_t>(col) * nblk * iqd::block_bytes(fmt);
    for (int i = 0; i < nr; i += 4) {
      const int nb = nr - i < 4 ? nr - i : 4;
      const int p0 = src[s0 + i], p1 = nb > 1 ? src[s0 + i + 1] : p0, p2 = nb > 2 ? src[s0 + i + 2] : p0, p3 = nb > 3 ? src[s0 + i + 3] : p0;
      const ActT *a0 = act + static_cast<int64_t>(p0) * inter, *a1 = act + static_cast<int64_t>(p1) * inter;
      const ActT *a2 = act + static_cast<int64_t>(p2) * inter, *a3 = act + static_cast<int64_t>(p3) * inter;
if (nb == 1) { const ActT *ar[1] = {a0}; const int sl[1] = {p0}; dn_rows<1, LUT, ActT>(sg, lane, nblk, fmt, row, ar, sl, hc, col, part, lut1); }
      else if (nb == 2) { const ActT *ar[2] = {a0, a1}; const int sl[2] = {p0, p1}; dn_rows<2, LUT, ActT>(sg, lane, nblk, fmt, row, ar, sl, hc, col, part, lut1); }
      else if (nb == 3) { const ActT *ar[3] = {a0, a1, a2}; const int sl[3] = {p0, p1, p2}; dn_rows<3, LUT, ActT>(sg, lane, nblk, fmt, row, ar, sl, hc, col, part, lut1); }
      else { const ActT *ar[4] = {a0, a1, a2, a3}; const int sl[4] = {p0, p1, p2, p3}; dn_rows<4, LUT, ActT>(sg, lane, nblk, fmt, row, ar, sl, hc, col, part, lut1); }
    }
  });
  return c701::iq_mr_combine(q, R, topk, hc, idx, part, y);
}
// ---- c784: the same grouped exact prefill on the tile-repacked slices (t.gate / t.up / t.down hold c784 rows; c784::gu_chunk / dn_chunk are c701's bodies with scheduled loads) ----
template <int KC> class PfExGateUpFastK;
template <int KC = 8>
inline sycl::event pf_exact_gate_up_fast(sycl::queue &q, const xenithium::kernels::ds41::PfTpBufs &b, int R, int topk, int hidden, int nc, float limit, const uint16_t *x,
                                         const float *w, const c676::IqTable &t, float *act, const float *lut1) {
  if (nc % KC || hidden % 256) throw std::runtime_error("c784 pf_exact_gate_up_fast: nc must be a multiple of KC and hidden of 256");
  const int nblk = hidden / 256, colgroups = nc / KC;
  const int64_t rowb = c784::row_pitch(iqd::kIq1xs, nblk);
  const size_t nwgs = static_cast<size_t>(xenithium::kernels::ds41::pf_tp_max_tiles(R * topk, b.E)) * colgroups;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  return q.parallel_for<PfExGateUpFastK<KC>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    const int tl = static_cast<int>(wg / colgroups);
    if (tl >= ntile[0]) return;
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int col = static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id());
    const int e = tiles[tl * 4], s0 = tiles[tl * 4 + 1], nr = tiles[tl * 4 + 2];
    const uint8_t *rg = t.gate[e] + static_cast<int64_t>(col) * rowb, *ru = t.up[e] + static_cast<int64_t>(col) * rowb;
    const c784::RdNone rd{};
    for (int i = 0; i < nr; i += 4) {
      const int nb = nr - i < 4 ? nr - i : 4;
      const int p0 = src[s0 + i], p1 = nb > 1 ? src[s0 + i + 1] : p0, p2 = nb > 2 ? src[s0 + i + 2] : p0, p3 = nb > 3 ? src[s0 + i + 3] : p0;
      const uint16_t *x0 = x + static_cast<int64_t>(p0 / topk) * hidden, *x1 = x + static_cast<int64_t>(p1 / topk) * hidden;
      const uint16_t *x2 = x + static_cast<int64_t>(p2 / topk) * hidden, *x3 = x + static_cast<int64_t>(p3 / topk) * hidden;
      const float *nf[4] = {nullptr, nullptr, nullptr, nullptr};
      if (nb == 1) { const uint16_t *xr[1] = {x0}; const float *xf[1] = {nf[0]}; const int sl[1] = {p0}; c784::gu_chunk<1, 1, 1, 0, 0>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, nc, col, act, lut1, rd); }
      else if (nb == 2) { const uint16_t *xr[2] = {x0, x1}; const float *xf[2] = {nf[0], nf[1]}; const int sl[2] = {p0, p1}; c784::gu_chunk<2, 1, 1, 0, 0>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, nc, col, act, lut1, rd); }
      else if (nb == 3) { const uint16_t *xr[3] = {x0, x1, x2}; const float *xf[3] = {nf[0], nf[1], nf[2]}; const int sl[3] = {p0, p1, p2}; c784::gu_chunk<3, 1, 1, 0, 0>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, nc, col, act, lut1, rd); }
      else { const uint16_t *xr[4] = {x0, x1, x2, x3}; const float *xf[4] = {nf[0], nf[1], nf[2], nf[3]}; const int sl[4] = {p0, p1, p2, p3}; c784::gu_chunk<4, 1, 1, 0, 0>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, nc, col, act, lut1, rd); }
    }
  });
}

template <int NB, class ActT>
inline void dn_rows_fast(sycl::sub_group sg, int lane, int nblk, int fmt, const uint8_t *row, int64_t pitch, const ActT *const (&ar)[NB], const int (&sl)[NB], int hc, int col, uint16_t *part,
                         const float *lut1) {
  const c784::RdNone rd{};
  if (fmt == iqd::kIq1xs) c784::dn_chunk<NB, 1, iqd::kIq1xs, 1, 0, c784::RdNone, ActT>(sg, lane, nblk, row, pitch, ar, sl, hc, col, part, lut1, rd);
  else c784::dn_chunk<NB, 1, iqd::kIq2xxs, 1, 0, c784::RdNone, ActT>(sg, lane, nblk, row, pitch, ar, sl, hc, col, part, lut1, rd);
}
template <int KC, class ActT> class PfExDownFastK;
template <int KC = 8, class ActT = float>
inline sycl::event pf_exact_down_fast(sycl::queue &q, const xenithium::kernels::ds41::PfTpBufs &b, int R, int topk, int hc, int inter, const int *idx, const c676::IqTable &t,
                                      const ActT *act, uint16_t *part, float *y, const float *lut1) {
  if (hc % KC || inter % 256) throw std::runtime_error("c784 pf_exact_down_fast: hc must be a multiple of KC and inter of 256");
  const int nblk = inter / 256, colgroups = hc / KC;
  const size_t nwgs = static_cast<size_t>(xenithium::kernels::ds41::pf_tp_max_tiles(R * topk, b.E)) * colgroups;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  q.parallel_for<PfExDownFastK<KC, ActT>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    const int tl = static_cast<int>(wg / colgroups);
    if (tl >= ntile[0]) return;
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int col = static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id());
    const int e = tiles[tl * 4], s0 = tiles[tl * 4 + 1], nr = tiles[tl * 4 + 2];
    const int fmt = t.dfmt[e];
    const int64_t pitch = c784::row_pitch(fmt, nblk);
    const uint8_t *row = t.down[e] + static_cast<int64_t>(col) * pitch;
    for (int i = 0; i < nr; i += 4) {
      const int nb = nr - i < 4 ? nr - i : 4;
      const int p0 = src[s0 + i], p1 = nb > 1 ? src[s0 + i + 1] : p0, p2 = nb > 2 ? src[s0 + i + 2] : p0, p3 = nb > 3 ? src[s0 + i + 3] : p0;
      const ActT *a0 = act + static_cast<int64_t>(p0) * inter, *a1 = act + static_cast<int64_t>(p1) * inter;
      const ActT *a2 = act + static_cast<int64_t>(p2) * inter, *a3 = act + static_cast<int64_t>(p3) * inter;
      if (nb == 1) { const ActT *ar[1] = {a0}; const int sl[1] = {p0}; dn_rows_fast<1, ActT>(sg, lane, nblk, fmt, row, pitch, ar, sl, hc, col, part, lut1); }
      else if (nb == 2) { const ActT *ar[2] = {a0, a1}; const int sl[2] = {p0, p1}; dn_rows_fast<2, ActT>(sg, lane, nblk, fmt, row, pitch, ar, sl, hc, col, part, lut1); }
      else if (nb == 3) { const ActT *ar[3] = {a0, a1, a2}; const int sl[3] = {p0, p1, p2}; dn_rows_fast<3, ActT>(sg, lane, nblk, fmt, row, pitch, ar, sl, hc, col, part, lut1); }
      else { const ActT *ar[4] = {a0, a1, a2, a3}; const int sl[4] = {p0, p1, p2, p3}; dn_rows_fast<4, ActT>(sg, lane, nblk, fmt, row, pitch, ar, sl, hc, col, part, lut1); }
    }
  });
  return c701::iq_mr_combine(q, R, topk, hc, idx, part, y);
}
}  // namespace c763
