// c711: multi-row routed-expert kernels for the IQ engine process (behind XEN_DS41_IQ_BATCH=3, default off).
// Rows that route to the same expert share ONE decode of every IQ weight unit: a work-group owns (expert slot, 8 output columns), finds all
// (row, pick) entries that use that expert on the device, decodes each group of 8 weights once into registers and applies it to every such row.
// Per row and per output element the arithmetic is exactly c676/c689: same lane stride over 32-weight units, same sequential 32-element chain per
// unit, same per-lane accumulation, same reduce_over_group, same bf16 round, same ascending-expert combine. A row's result therefore does not depend
// on which other rows are in the call (bit-identical to running it alone as R=1).
// Activations are read lane-transposed (xT[((row*nug+k)*32+i)*16+lane] = x[row][(16k+lane)*32+i]) so one load instruction of a sub-group is one
// 64 B line instead of 16 separate lines (the c676/c689 layout made the activation loads the limit, which made R rows cost R times one row).
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <bit>
#include <type_traits>
#include "iq_decode.hpp"
#include "moe_iq.hpp"

namespace c711 {

constexpr int kMaxRowsPerExpert = 8;
inline int units_groups(int k_elems) { return (k_elems / 32 + 15) / 16; }  // 16-unit groups (units = k_elems / 32)

// x [R][K] bf16 bits -> lane-transposed float xT (same float values as c676::bf_bits_to_f).
class IqBf16ToF32TK;
inline sycl::event bf16_to_f32_T_rows(sycl::queue &q, int R, int K, const uint16_t *x, float *xT) {
  const int nug = units_groups(K);
  return q.parallel_for<IqBf16ToF32TK>(sycl::range<1>(static_cast<size_t>(R) * K), [=](sycl::id<1> id) {
    const int64_t g = static_cast<int64_t>(id[0]);
    const int64_t row = g / K;
    const int kk = static_cast<int>(g % K), u = kk >> 5, i = kk & 31;
    xT[((row * nug + (u >> 4)) * 32 + i) * 16 + (u & 15)] = c676::bf_bits_to_f(x[g]);
  });
}
// act [n][K] float -> lane-transposed actT (applied after the fp8 round trip, before the down kernel)
class IqActTK;
inline sycl::event act_to_T_rows(sycl::queue &q, int n, int K, const float *act, float *actT) {
  const int nug = units_groups(K);
  return q.parallel_for<IqActTK>(sycl::range<1>(static_cast<size_t>(n) * K), [=](sycl::id<1> id) {
    const int64_t g = static_cast<int64_t>(id[0]);
    const int64_t row = g / K;
    const int kk = static_cast<int>(g % K), u = kk >> 5, i = kk & 31;
    actT[((row * nug + (u >> 4)) * 32 + i) * 16 + (u & 15)] = act[g];
  });
}
inline size_t xT_floats(int rows, int K) { return static_cast<size_t>(rows) * units_groups(K) * 32 * 16; }

// ---- weight group decode (8 weights), expressions identical to iqd::iq1xs_unit / iq2xxs_unit -------------------------------------------------
// MODE 0: byte loads, global grid tables (c711 v3).  MODE 1: 16-bit loads of the block words, global tables.  MODE 2: 16-bit loads + the grids in SLM.
struct Grids {  // pointers to the lookup tables (global constant arrays or SLM copies)
  const uint64_t *g1, *g2;
};
template <int MODE>
inline uint32_t ld32m(const uint8_t *p) {
  if constexpr (MODE >= 1) return static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(p)) | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(p + 2)) << 16);
  else return iqd::ld32(p);
}
template <int MODE>
inline uint16_t ld16m(const uint8_t *p) {
  if constexpr (MODE >= 1) return *reinterpret_cast<const uint16_t *>(p);
  else return iqd::ld16(p);
}
struct U1 {  // IQ1_XS unit
  uint32_t qsw, qh;
  float dl, delta;
};
template <int MODE>
inline U1 u1_prep(const uint8_t *b, int ib) {
  U1 r;
  const float d = iqd::half_to_f(ld16m<MODE>(b));
  const uint8_t *sc = b + 42;
  const int nib = (sc[ib >> 1] >> (4 * (ib & 1))) & 0xf;
  r.dl = d * static_cast<float>(2 * (nib & 7) + 1);
  r.delta = (nib & 8) ? -0.125f : 0.125f;
  r.qsw = ld32m<MODE>(b + 2 + 4 * ib);  // qs[4*ib .. 4*ib+3]; offset is 2-byte aligned (blocks are 46 B)
  r.qh = b[34 + ib];
  return r;
}
inline void u1_group(const U1 &u, int l, const uint64_t *g1, float *w8) {
  const uint64_t g = g1[((u.qsw >> (8 * l)) & 0xff) | (((u.qh >> (2 * l)) & 3) << 8)];
  for (int j = 0; j < 8; ++j) w8[j] = u.dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xff)) + u.delta);
}
struct U2 {  // IQ2_XXS unit
  uint32_t a0, a1;
  float db;
};
template <int MODE>
inline U2 u2_prep(const uint8_t *b, int ib) {
  U2 r;
  const float d = iqd::half_to_f(ld16m<MODE>(b));
  const uint8_t *q = b + 2 + 8 * ib;
  r.a0 = ld32m<MODE>(q);
  r.a1 = ld32m<MODE>(q + 4);
  r.db = d * (0.5f + static_cast<float>(r.a1 >> 28)) * 0.25f;
  return r;
}
template <int MODE>
inline void u2_group(const U2 &u, int l, const uint64_t *g2, float *w8) {
  const uint64_t g = g2[(u.a0 >> (8 * l)) & 0xff];
  const uint32_t i7 = (u.a1 >> (7 * l)) & 127;
  // ksigns[i7] = i7 with an even-parity bit in bit 7 (checked against the table in the bench); kmask[j] = 1 << j
  const uint32_t sg = (MODE >= 1) ? (i7 | ((static_cast<uint32_t>(sycl::popcount(i7)) & 1u) << 7)) : iqtab::ksigns[i7];
  for (int j = 0; j < 8; ++j) {
    const float v = u.db * static_cast<float>((g >> (8 * j)) & 0xff);
    w8[j] = (sg & (1u << j)) ? -v : v;
  }
}

// ---- gate/up body for NR (row,pick) entries of one expert and one output column; per-lane partial sums ---------------------------------------
template <int NR, int MODE>
inline void gu_lane(int lane, int nblk, int nug, const uint8_t *rg, const uint8_t *ru, const float *xT, const int *rows, const Grids &gr, float *pg, float *pu) {
  const float *xb[NR];
  for (int r = 0; r < NR; ++r) xb[r] = xT + static_cast<int64_t>(rows[r]) * nug * 512 + lane;
  for (int r = 0; r < NR; ++r) { pg[r] = 0.f; pu[r] = 0.f; }
  for (int k = 0; k < nug; ++k) {
    const int u = lane + 16 * k;
    if (u >= nblk * 8) break;
    const U1 ug = u1_prep<MODE>(rg + static_cast<int64_t>(u >> 3) * iqd::kBytesIq1xs, u & 7);
    const U1 uu = u1_prep<MODE>(ru + static_cast<int64_t>(u >> 3) * iqd::kBytesIq1xs, u & 7);
    float a[NR], b[NR];
    for (int r = 0; r < NR; ++r) { a[r] = 0.f; b[r] = 0.f; }
    for (int l = 0; l < 4; ++l) {
      float wg8[8], wu8[8];
      u1_group(ug, l, gr.g1, wg8);
      u1_group(uu, l, gr.g1, wu8);
      for (int j = 0; j < 8; ++j) {
        const int i = 8 * l + j;
        for (int r = 0; r < NR; ++r) {
          const float xv = xb[r][(k * 32 + i) * 16];
          a[r] += wg8[j] * xv;
          b[r] += wu8[j] * xv;
        }
      }
    }
    for (int r = 0; r < NR; ++r) { pg[r] += a[r]; pu[r] += b[r]; }
  }
}

template <int NR, int MODE>
inline void gu_run(sycl::sub_group sg, int lane, int n, int col, int nblk, int nug, int hidden, int inter, int topk, float limit, const uint8_t *rg, const uint8_t *ru,
                   const float *xT, const float *w, const int *rjs_in, const Grids &gr, float *act) {
  int rjs[NR], rows[NR];
  for (int r = 0; r < NR; ++r) { rjs[r] = rjs_in[r < n ? r : 0]; rows[r] = rjs[r] / topk; }  // padding entries repeat entry 0 (computed, never stored)
  float pg[NR], pu[NR];
  gu_lane<NR, MODE>(lane, nblk, nug, rg, ru, xT, rows, gr, pg, pu);
  (void)hidden;
  for (int r = 0; r < NR; ++r) {
    const float g = sycl::reduce_over_group(sg, pg[r], sycl::plus<float>());
    const float u = sycl::reduce_over_group(sg, pu[r], sycl::plus<float>());
    if (lane == 0 && r < n) act[static_cast<int64_t>(rjs[r]) * inter + col] = xenithium::kernels::ds41::swiglu_clamped_ref(g, u, limit, w[rjs[r]]);
  }
}

template <int RMAX, class F>
inline void dispatch_n(int n, F &&f) {  // n in 1..RMAX (RMAX in {1,2,3,4,8}); 5..8 use the 8-row body (padding entries are computed and never stored)
  if (n == 1) { f(std::integral_constant<int, 1>{}); return; }
  if constexpr (RMAX >= 2) if (n == 2) { f(std::integral_constant<int, 2>{}); return; }
  if constexpr (RMAX >= 3) if (n == 3) { f(std::integral_constant<int, 3>{}); return; }
  if constexpr (RMAX >= 4) if (n == 4) { f(std::integral_constant<int, 4>{}); return; }
  if constexpr (RMAX >= 5) f(std::integral_constant<int, 8>{});
}

// act[rj][col] = swiglu_clamped_ref(gate_e x[row], up_e x[row], limit, w[rj]); one launch. xT = lane-transposed activations (bf16_to_f32_T_rows).
// WG = 8 sub-groups (8 columns) for one (slot s = rj of the FIRST use of expert e); later slots with the same expert exit at once.
// RMAX = max rows decoded together (1,2,3,4,8): one kernel per RMAX so the R=1 kernel carries no 8-row register pressure.
template <int RMAX, int MODE> class IqGateUpRowsK;
template <int RMAX, int MODE>
inline sycl::event iq_gate_up_rows_t(sycl::queue &q, int R, int topk, int hidden, int inter, float limit, const float *xT, const int *idx, const float *w,
                                     const c676::IqTable &t, float *act) {
  const int nblk = hidden / 256, nug = units_groups(hidden);
  const int64_t rowb = static_cast<int64_t>(nblk) * iqd::kBytesIq1xs;
  constexpr int kColsPerWg = 8;
  const int colgroups = inter / kColsPerWg;
  const int N = R * topk;
  const size_t nwgs = static_cast<size_t>(N) * colgroups;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint64_t, 1> t1(sycl::range<1>(MODE == 2 ? 1024 : 1), h);
    h.parallel_for<IqGateUpRowsK<RMAX, MODE>>(sycl::nd_range<1>(nwgs * kColsPerWg * 16, kColsPerWg * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      Grids gr{iqtab::iq1_xs_grid, iqtab::iq2xxs_grid};
      if constexpr (MODE == 2) {
        for (int i = static_cast<int>(it.get_local_linear_id()); i < 1024; i += kColsPerWg * 16) t1[i] = iqtab::iq1_xs_grid[i];
        sycl::group_barrier(it.get_group());
        gr.g1 = t1.template get_multi_ptr<sycl::access::decorated::no>().get();
      }
      const int64_t wg = static_cast<int64_t>(it.get_group(0));
      sycl::sub_group sg = it.get_sub_group();
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int sgi = static_cast<int>(sg.get_group_linear_id());
      const int s = static_cast<int>(wg / colgroups);
      const int col = static_cast<int>(wg % colgroups) * kColsPerWg + sgi;
      const int e = idx[s];
      if (e < 0) {
        if (lane == 0) act[static_cast<int64_t>(s) * inter + col] = 0.f;
        return;
      }
      for (int p = 0; p < s; ++p)
        if (idx[p] == e) return;  // handled by the WG of the first slot that uses this expert
      const uint8_t *rg = t.gate[e] + static_cast<int64_t>(col) * rowb, *ru = t.up[e] + static_cast<int64_t>(col) * rowb;
      int p = s;
      while (p < N) {
        int rjs[RMAX];
        int n = 0;
        for (; p < N && n < RMAX; ++p)
          if (idx[p] == e) rjs[n++] = p;
        if (n == 0) break;
        dispatch_n<RMAX>(n, [&](auto nr) { gu_run<decltype(nr)::value, MODE>(sg, lane, n, col, nblk, nug, hidden, inter, topk, limit, rg, ru, xT, w, rjs, gr, act); });
      }
    });
  });
}
template <int MODE = 1>
inline sycl::event iq_gate_up_rows(sycl::queue &q, int R, int topk, int hidden, int inter, float limit, const float *xT, const int *idx, const float *w,
                                   const c676::IqTable &t, float *act) {
  if (R <= 1) return iq_gate_up_rows_t<1, MODE>(q, R, topk, hidden, inter, limit, xT, idx, w, t, act);
  if (R == 2) return iq_gate_up_rows_t<2, MODE>(q, R, topk, hidden, inter, limit, xT, idx, w, t, act);
  if (R == 3) return iq_gate_up_rows_t<3, MODE>(q, R, topk, hidden, inter, limit, xT, idx, w, t, act);
  if (R == 4) return iq_gate_up_rows_t<4, MODE>(q, R, topk, hidden, inter, limit, xT, idx, w, t, act);
  return iq_gate_up_rows_t<8, MODE>(q, R, topk, hidden, inter, limit, xT, idx, w, t, act);
}

// ---- down body ----------------------------------------------------------------------------------------------------------------------------------
template <int NR, int MODE>
inline void dn_run(sycl::sub_group sg, int lane, int n, int col, int nblk, int nug, int hidden, int fmt, const uint8_t *row, const float *actT, const int *rjs_in, const Grids &gr,
                   uint16_t *part) {
  int rjs[NR];
  const float *xb[NR];
  for (int r = 0; r < NR; ++r) { rjs[r] = rjs_in[r < n ? r : 0]; xb[r] = actT + static_cast<int64_t>(rjs[r]) * nug * 512 + lane; }
  float acc[NR];
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;
  const int bb = iqd::block_bytes(fmt);
  for (int k = 0; k < nug; ++k) {
    const int u = lane + 16 * k;
    if (u >= nblk * 8) break;
    const uint8_t *blk = row + static_cast<int64_t>(u >> 3) * bb;
    float p[NR];
    for (int r = 0; r < NR; ++r) p[r] = 0.f;
    if (fmt == iqd::kIq1xs) {
      const U1 uu = u1_prep<MODE>(blk, u & 7);
      for (int l = 0; l < 4; ++l) {
        float w8[8];
        u1_group(uu, l, gr.g1, w8);
        for (int j = 0; j < 8; ++j)
          for (int r = 0; r < NR; ++r) p[r] += w8[j] * xb[r][(k * 32 + 8 * l + j) * 16];
      }
    } else {
      const U2 uu = u2_prep<MODE>(blk, u & 7);
      for (int l = 0; l < 4; ++l) {
        float w8[8];
        u2_group<MODE>(uu, l, gr.g2, w8);
        for (int j = 0; j < 8; ++j)
          for (int r = 0; r < NR; ++r) p[r] += w8[j] * xb[r][(k * 32 + 8 * l + j) * 16];
      }
    }
    for (int r = 0; r < NR; ++r) acc[r] += p[r];
  }
  for (int r = 0; r < NR; ++r) {
    const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
    if (lane == 0 && r < n) part[static_cast<int64_t>(rjs[r]) * hidden + col] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(v)) >> 16);
  }
}

template <int RMAX, int MODE> class IqDownRowsK;
template <int RMAX, int MODE>
inline void iq_down_rows_part_t(sycl::queue &q, int R, int topk, int hidden, int inter, const int *idx, const c676::IqTable &t, const float *actT, uint16_t *part) {
  const int nblk = inter / 256, nug = units_groups(inter);
  constexpr int kColsPerWg = 8;
  const int colgroups = hidden / kColsPerWg;
  const int N = R * topk;
  const size_t nwgs = static_cast<size_t>(N) * colgroups;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint64_t, 1> t1(sycl::range<1>(MODE == 2 ? 1024 : 1), h), t2(sycl::range<1>(MODE == 2 ? 256 : 1), h);
    h.parallel_for<IqDownRowsK<RMAX, MODE>>(sycl::nd_range<1>(nwgs * kColsPerWg * 16, kColsPerWg * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      Grids gr{iqtab::iq1_xs_grid, iqtab::iq2xxs_grid};
      if constexpr (MODE == 2) {
        for (int i = static_cast<int>(it.get_local_linear_id()); i < 1024; i += kColsPerWg * 16) t1[i] = iqtab::iq1_xs_grid[i];
        for (int i = static_cast<int>(it.get_local_linear_id()); i < 256; i += kColsPerWg * 16) t2[i] = iqtab::iq2xxs_grid[i];
        sycl::group_barrier(it.get_group());
        gr.g1 = t1.template get_multi_ptr<sycl::access::decorated::no>().get();
        gr.g2 = t2.template get_multi_ptr<sycl::access::decorated::no>().get();
      }
      const int64_t wg = static_cast<int64_t>(it.get_group(0));
      sycl::sub_group sg = it.get_sub_group();
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int sgi = static_cast<int>(sg.get_group_linear_id());
      const int s = static_cast<int>(wg / colgroups);
      const int col = static_cast<int>(wg % colgroups) * kColsPerWg + sgi;
      const int e = idx[s];
      if (e < 0) {
        if (lane == 0) part[static_cast<int64_t>(s) * hidden + col] = 0;
        return;
      }
      for (int p = 0; p < s; ++p)
        if (idx[p] == e) return;
      const int fmt = t.dfmt[e];
      const uint8_t *row = t.down[e] + static_cast<int64_t>(col) * nblk * iqd::block_bytes(fmt);
      int p = s;
      while (p < N) {
        int rjs[RMAX];
        int n = 0;
        for (; p < N && n < RMAX; ++p)
          if (idx[p] == e) rjs[n++] = p;
        if (n == 0) break;
        dispatch_n<RMAX>(n, [&](auto nr) { dn_run<decltype(nr)::value, MODE>(sg, lane, n, col, nblk, nug, hidden, fmt, row, actT, rjs, gr, part); });
      }
    });
  });
}
class IqCombineRowsK;
inline sycl::event iq_combine_rows(sycl::queue &q, int R, int topk, int hidden, const int *idx, const uint16_t *part, float *y) {
  return q.parallel_for<IqCombineRowsK>(sycl::range<1>(static_cast<size_t>(R) * hidden), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int row = static_cast<int>(i / hidden), col = static_cast<int>(i % hidden);
    int ord[8];
    const int n = xenithium::kernels::ds41::moe_pick_order(idx + static_cast<int64_t>(row) * topk, topk, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) a += c676::bf_bits_to_f(part[(static_cast<int64_t>(row) * topk + ord[k]) * hidden + col]);
    y[i] = a;
  });
}
// y[row][hidden]: transposes act (post fp8 round trip) into actT, then part[rj][col] = bf16 bits of bf16_round(down_e . act[rj]) (zero for idx < 0),
// then picks are added in ascending expert id (3 launches). actT scratch: xT_floats(R * topk, inter) floats.
template <int MODE = 1>
inline sycl::event iq_down_rows(sycl::queue &q, int R, int topk, int hidden, int inter, const int *idx, const c676::IqTable &t, const float *act, float *actT, uint16_t *part,
                                float *y) {
  act_to_T_rows(q, R * topk, inter, act, actT);
  if (R <= 1) iq_down_rows_part_t<1, MODE>(q, R, topk, hidden, inter, idx, t, actT, part);
  else if (R == 2) iq_down_rows_part_t<2, MODE>(q, R, topk, hidden, inter, idx, t, actT, part);
  else if (R == 3) iq_down_rows_part_t<3, MODE>(q, R, topk, hidden, inter, idx, t, actT, part);
  else if (R == 4) iq_down_rows_part_t<4, MODE>(q, R, topk, hidden, inter, idx, t, actT, part);
  else iq_down_rows_part_t<8, MODE>(q, R, topk, hidden, inter, idx, t, actT, part);
  return iq_combine_rows(q, R, topk, hidden, idx, part, y);
}

}  // namespace c711
