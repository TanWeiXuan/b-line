// c784: EXACT multi-row IQ routed-expert kernels, re-scheduled (XEN_DS41_IQ_FAST=1, default off; TP4 sliced path).
// Arithmetic is the c701 mr<KC,LUT> kernels' (iq_mr.hpp), operation for operation: w = dl * lut (fp32, lut = float(int8 grid) + delta), p += w*x in k order inside a
// 32-weight sub-block (no fma), acc += p per sub-block, lane u = lane, lane + 16, ..., reduce_over_group over the 16 lanes, same epilogue / bf16 round / pick sum.
// Only the SCHEDULE changes:
//  (a) tile repack at load time: the bytes of two neighbouring 256-weight blocks (one 16-lane iteration) are regrouped field by field (all qs, all qh, all scale
//      nibbles, both d), so lane l reads its qs as ONE coalesced u32 and the small fields from the same two cache lines (c701: 7 scattered byte/short loads
//      per row and iteration). Same total bytes; rows padded to a multiple of 4 B.
//  (c) software pipelining: the raw words of tile t+1 are loaded before the arithmetic of tile t.
//  half -> float uses the hardware conversion (same value as iqd::half_to_f for every non-NaN half).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once
#include <sycl/sycl.hpp>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "iq_decode.hpp"
#include "moe_iq.hpp"
#include "iq_mr.hpp"

namespace c784 {
using c701::Bf8;
using c701::F8;
using c701::F8L;
using c701::bf2f;
using c701::slot_mask;

inline float h2f(uint16_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(h)); }
inline uint32_t ldw(const uint8_t *p) { return *reinterpret_cast<const uint32_t *>(p); }  // p 4-byte aligned
inline uint16_t ldh(const uint8_t *p) { return *reinterpret_cast<const uint16_t *>(p); }  // p 2-byte aligned

// ---- tile layout -------------------------------------------------------------------------------------------------------------------------------
// A tile = two neighbouring blocks (16 sub-blocks = one iteration of a 16-lane sub-group); a last odd block is a half tile (8 sub-blocks).
//   IQ1_XS (n blocks in the tile, n = 2 or 1): qs[32n] | qh[8n] | scale nibbles [4n] | d[n] (u16)      = 46n bytes
//   IQ2_XXS:                                     {idx u32, scale+signs u32}[8n] | d[n] (u16)             = 66n bytes
// Lane l of the tile reads sub-block l: XS qs at 4l, qh at 32n + l, nibble byte at 40n + l/2 (shift 4*(l&1)), d at 44n + 2*(l/8); XXS record at 8l, d at 64n + 2*(l/8).
inline int64_t row_pitch(int fmt, int nb) { return (static_cast<int64_t>(nb) * iqd::block_bytes(fmt) + 3) & ~3ll; }
inline int tile_stride(int fmt) { return 2 * iqd::block_bytes(fmt); }

inline void repack_row(int fmt, const uint8_t *s, uint8_t *d, int nb) {
  const int bb = iqd::block_bytes(fmt);
  std::memset(d, 0, static_cast<size_t>(row_pitch(fmt, nb)));
  for (int t = 0; 2 * t < nb; ++t) {
    const int n = (2 * t + 1 < nb) ? 2 : 1;
    uint8_t *o = d + static_cast<int64_t>(t) * 2 * bb;
    for (int i = 0; i < n; ++i) {
      const uint8_t *b = s + static_cast<int64_t>(2 * t + i) * bb;
      if (fmt == iqd::kIq1xs) {
        std::memcpy(o + 32 * i, b + 2, 32);
        std::memcpy(o + 32 * n + 8 * i, b + 34, 8);
        std::memcpy(o + 40 * n + 4 * i, b + 42, 4);
        std::memcpy(o + 44 * n + 2 * i, b, 2);
      } else {
        std::memcpy(o + 64 * i, b + 2, 64);
        std::memcpy(o + 64 * n + 2 * i, b, 2);
      }
    }
  }
}
// rows x nb blocks of format fmt (back to back, pitch nb*bb) -> repacked rows (pitch row_pitch)
inline void repack_rows(int fmt, const uint8_t *s, uint8_t *d, int rows, int nb) {
  const int64_t sp = static_cast<int64_t>(nb) * iqd::block_bytes(fmt), dp = row_pitch(fmt, nb);
  for (int r = 0; r < rows; ++r) repack_row(fmt, s + r * sp, d + r * dp, nb);
}

// ---- compact decode tables (TB 1 = global, TB 2 = shared local memory) ---------------------------------------------------------------------------
// The c701 float LUT is 2 x 1024 x 32 B: its gathers move 4 KB of L1 data per 16-lane iteration (gate+up row) and that, not the arithmetic, is what the c741
// ablations were measuring. Here the same table is 8 bytes per entry: byte j = m_j = 8 * grid_j + (neg ? -1 : +1) (int8, |m| <= 9), and the weight is
// w_j = (dl * 0.125) * float(m_j) = dl * (float(grid_j) + delta): all three factors have <= 19 significant bits, so the product is exact and w is bit-identical.
// tab8 buffer layout (uint64 units): [0, 2048) IQ1_XS (neg * 1024 + idx) | [2048, 2304) IQ2_XXS grid | then 128 bytes of ksigns.
inline constexpr int kTab8Entries = 2304;
inline constexpr size_t kTab8Bytes = kTab8Entries * 8 + 128;
class C784Tab8K;
inline sycl::event iq_tab8_build(sycl::queue &q, uint8_t *buf) {
  return q.parallel_for<C784Tab8K>(sycl::range<1>(kTab8Entries + 128), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]);
    if (i < 2048) {
      const int neg = i >> 10, idx = i & 1023;
      const uint64_t g = iqtab::iq1_xs_grid[idx];
      uint64_t r = 0;
      for (int j = 0; j < 8; ++j) {
        const int m = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xff)) * 8 + (neg ? -1 : 1);
        r |= static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(m))) << (8 * j);
      }
      reinterpret_cast<uint64_t *>(buf)[i] = r;
    } else if (i < kTab8Entries) {
      reinterpret_cast<uint64_t *>(buf)[i] = iqtab::iq2xxs_grid[i - 2048];
    } else {
      buf[kTab8Entries * 8 + (i - kTab8Entries)] = iqtab::ksigns[i - kTab8Entries];
    }
  });
}
struct RdNone {};
struct RdGlob {  // global memory
  const uint64_t *p; const uint8_t *s;
  uint64_t g(int i) const { return p[i]; }
  uint8_t sg(int i) const { return s[i]; }
};
struct RdSlm {   // shared local memory copy (staged at kernel start)
  sycl::local_accessor<uint64_t, 1> p; sycl::local_accessor<uint8_t, 1> s;
  uint64_t g(int i) const { return p[i]; }
  uint8_t sg(int i) const { return s[i]; }
};
template <class Rd>
inline void stage_slm(sycl::nd_item<1> it, const uint8_t *tab8, const Rd &rd, int nthreads) {
  if constexpr (std::is_same_v<Rd, RdSlm>) {
    const int tid = static_cast<int>(it.get_local_linear_id());
    const uint64_t *gt = reinterpret_cast<const uint64_t *>(tab8);
    for (int i = tid; i < kTab8Entries; i += nthreads) rd.p[i] = gt[i];
    for (int i = tid; i < 128; i += nthreads) rd.s[i] = tab8[kTab8Entries * 8 + i];
    sycl::group_barrier(it.get_group());
  }
}

// ---- raw words of one sub-block (one lane) ------------------------------------------------------------------------------------------------------
struct RawXs { uint32_t qs; uint32_t qh; uint32_t nb; uint32_t d; };
inline RawXs ld_xs(const uint8_t *tile, int lane, int n) {
  const int ln = lane & (8 * n - 1);
  RawXs r;
  r.qs = ldw(tile + 4 * ln);
  r.qh = tile[32 * n + ln];
  r.nb = tile[40 * n + (ln >> 1)];
  r.d = ldh(tile + 44 * n + 2 * (ln >> 3));
  return r;
}
// PL bit1 = shuffle header: the 14-28 byte tail (qh | nibbles | d) is read as ONE coalesced u32 per lane and each lane picks its bytes with sub-group shuffles
// (3 shuffles instead of 3 separate small 64-bit-addressed load messages)
template <int PL>
inline RawXs ld_hdr(sycl::sub_group sg, const uint8_t *tile, int lane, int n) {
  if constexpr (!(PL & 2)) return ld_xs(tile, lane, n);
  else {
    const int ln = lane & (8 * n - 1);
    RawXs r;
    r.qs = ldw(tile + 4 * ln);
    const uint32_t tw = ldw(tile + 32 * n + 4 * (lane < 4 * n - 1 ? lane : 4 * n - 1));
    const int qhb = ln, nbb = 8 * n + (ln >> 1), db = 12 * n + 2 * (ln >> 3);
    const uint32_t wq = sycl::select_from_group(sg, tw, qhb >> 2), wn = sycl::select_from_group(sg, tw, nbb >> 2), wd = sycl::select_from_group(sg, tw, db >> 2);
    r.qh = (wq >> (8 * (qhb & 3))) & 0xff;
    r.nb = (wn >> (8 * (nbb & 3))) & 0xff;
    r.d = (wd >> (8 * (db & 3))) & 0xffff;
    return r;
  }
}
struct RawXx { uint32_t a0, a1, d; };
inline RawXx ld_xx(const uint8_t *tile, int lane, int n) {
  const int ln = lane & (8 * n - 1);
  RawXx r;
  r.a0 = ldw(tile + 8 * ln);
  r.a1 = ldw(tile + 8 * ln + 4);
  r.d = ldh(tile + 64 * n + 2 * (ln >> 3));
  return r;
}
inline int tile_n(int t, int nblk) { return (2 * t + 1 < nblk) ? 2 : 1; }

// decoded header of an IQ1_XS sub-block
struct HdXs { float dl, dl8; int neg; uint32_t qs, qh; };
inline HdXs dec_xs(const RawXs &r, int lane) {
  HdXs h;
  const int nib = static_cast<int>(r.nb >> (4 * (lane & 1))) & 0xf;
  h.dl = h2f(static_cast<uint16_t>(r.d)) * static_cast<float>(2 * (nib & 7) + 1);
  h.dl8 = h.dl * 0.125f;
  h.neg = (nib & 8) ? 1 : 0;
  h.qs = r.qs; h.qh = r.qh;
  return h;
}
inline void grp_xs(const HdXs &h, int l, const float *lut1, float *w) {
  const int idx = static_cast<int>((h.qs >> (8 * l)) & 0xff) | (((static_cast<int>(h.qh) >> (2 * l)) & 3) << 8);
  const F8L t = *reinterpret_cast<const F8L *>(lut1 + (static_cast<int64_t>(h.neg) * 1024 + idx) * 8);
  for (int j = 0; j < 8; ++j) w[j] = h.dl * t.v[j];
}
struct HdXx { float db; uint32_t a0, a1; };
inline HdXx dec_xx(const RawXx &r) {
  HdXx h;
  h.a0 = r.a0; h.a1 = r.a1;
  h.db = h2f(static_cast<uint16_t>(r.d)) * (0.5f + static_cast<float>(r.a1 >> 28)) * 0.25f;
  return h;
}
inline void grp_xx(const HdXx &h, int l, float *w) {
  const uint64_t g = iqtab::iq2xxs_grid[(h.a0 >> (8 * l)) & 0xff];
  const uint8_t sg = iqtab::ksigns[(h.a1 >> (7 * l)) & 127];
  for (int j = 0; j < 8; ++j) {
    const float v = h.db * static_cast<float>((g >> (8 * j)) & 0xff);
    w[j] = (sg & iqtab::kmask[j]) ? -v : v;
  }
}

// x values of one group (8 consecutive elements at element offset e0 of the row): XC 0 = bf16 as ushort loads (c701), 1 = bf16 as dwords, one shift/and per value,
// 2 = pre-converted fp32 row (xf; the same values, bf16 -> fp32 is exact)
template <int XC>
inline void load_x8(const uint16_t *xb, const float *xf, int64_t e0, float (&x)[8]) {
  if constexpr (XC == 2) {
    const F8 v = *reinterpret_cast<const F8 *>(xf + e0);
    for (int j = 0; j < 8; ++j) x[j] = v.v[j];
  } else if constexpr (XC == 1) {
    const sycl::vec<uint32_t, 4> v = *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(xb + e0);
    for (int i = 0; i < 4; ++i) { x[2 * i] = std::bit_cast<float>(v[i] << 16); x[2 * i + 1] = std::bit_cast<float>(v[i] & 0xffff0000u); }
  } else {
    const Bf8 v = *reinterpret_cast<const Bf8 *>(xb + e0);
    for (int j = 0; j < 8; ++j) x[j] = bf2f(v.v[j]);
  }
}

template <class Rd>
inline void grp_xs8(const HdXs &h, int l, const Rd &rd, float *w) {
  const int idx = static_cast<int>((h.qs >> (8 * l)) & 0xff) | (((static_cast<int>(h.qh) >> (2 * l)) & 3) << 8) | (h.neg << 10);
  const uint64_t g = rd.g(idx);
  int8_t bb[8];
  std::memcpy(bb, &g, 8);
  for (int j = 0; j < 8; ++j) w[j] = h.dl8 * static_cast<float>(bb[j]);
}
template <class Rd>
inline void grp_xx8(const HdXx &h, int l, const Rd &rd, float *w) {
  const uint64_t g = rd.g(2048 + static_cast<int>((h.a0 >> (8 * l)) & 0xff));
  const uint8_t sg = rd.sg(static_cast<int>((h.a1 >> (7 * l)) & 127));
  for (int j = 0; j < 8; ++j) {
    const float v = h.db * static_cast<float>((g >> (8 * j)) & 0xff);
    w[j] = (sg & iqtab::kmask[j]) ? -v : v;
  }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// gate/up chunk: NB slots share the decoded weights; NC columns share the x loads (each column keeps its own accumulator chains: per-chain arithmetic is unchanged).
// PL = 1: next tile's raw words are loaded before this tile's arithmetic.
template <int NB, int NC, int PL, int XC, int TB, class Rd>
inline void gu_chunk(sycl::sub_group sg, int lane, int nblk, const uint8_t *rg0, const uint8_t *ru0, int64_t rowb, const uint16_t *const (&xr)[NB], const float *const (&xf)[NB],
                     float limit, const float *w, const int (&sl)[NB], int inter, int col0, float *act, const float *lut1, const Rd &rd) {
  float pg[NC][NB], pu[NC][NB];
  for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) pg[c][b] = 0.f, pu[c][b] = 0.f;
  const int nsub = nblk * 8, ntile = (nblk + 1) >> 1, ts = tile_stride(iqd::kIq1xs);
  RawXs cg[NC], cu[NC];
  for (int c = 0; c < NC; ++c) { cg[c] = ld_hdr<PL>(sg, rg0 + c * rowb, lane, tile_n(0, nblk)); cu[c] = ld_hdr<PL>(sg, ru0 + c * rowb, lane, tile_n(0, nblk)); }
  for (int t = 0; t < ntile; ++t) {
    const int u = t * 16 + lane;
    RawXs ng[NC], nu[NC];
    for (int c = 0; c < NC; ++c) { ng[c] = cg[c]; nu[c] = cu[c]; }
    const bool more = t + 1 < ntile;
    const int n1 = more ? tile_n(t + 1, nblk) : 1;
    if constexpr (PL & 1) {
      if (more) for (int c = 0; c < NC; ++c) { ng[c] = ld_hdr<PL>(sg, rg0 + c * rowb + static_cast<int64_t>(t + 1) * ts, lane, n1); nu[c] = ld_hdr<PL>(sg, ru0 + c * rowb + static_cast<int64_t>(t + 1) * ts, lane, n1); }
    }
    if (u < nsub) {
      HdXs hg[NC], hu[NC];
      for (int c = 0; c < NC; ++c) { hg[c] = dec_xs(cg[c], lane); hu[c] = dec_xs(cu[c], lane); }
      float ag[NC][NB], au[NC][NB];
      for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) ag[c][b] = 0.f, au[c][b] = 0.f;
      for (int l = 0; l < 4; ++l) {
        float wg8[NC][8], wu8[NC][8];
        for (int c = 0; c < NC; ++c) {
          if constexpr (TB == 0) { grp_xs(hg[c], l, lut1, wg8[c]); grp_xs(hu[c], l, lut1, wu8[c]); }
          else { grp_xs8(hg[c], l, rd, wg8[c]); grp_xs8(hu[c], l, rd, wu8[c]); }
        }
        for (int b = 0; b < NB; ++b) {
          float xv[8];
          load_x8<XC>(xr[b], xf[b], static_cast<int64_t>(u) * 32 + 8 * l, xv);
          for (int c = 0; c < NC; ++c)
            for (int j = 0; j < 8; ++j) {
              ag[c][b] += wg8[c][j] * xv[j];
              au[c][b] += wu8[c][j] * xv[j];
            }
        }
      }
      for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) pg[c][b] += ag[c][b], pu[c][b] += au[c][b];
    }
    if constexpr (!(PL & 1)) {
      if (more) for (int c = 0; c < NC; ++c) { ng[c] = ld_hdr<PL>(sg, rg0 + c * rowb + static_cast<int64_t>(t + 1) * ts, lane, n1); nu[c] = ld_hdr<PL>(sg, ru0 + c * rowb + static_cast<int64_t>(t + 1) * ts, lane, n1); }
    }
    for (int c = 0; c < NC; ++c) { cg[c] = ng[c]; cu[c] = nu[c]; }
  }
  for (int c = 0; c < NC; ++c)
    for (int b = 0; b < NB; ++b) {
      const float g = sycl::reduce_over_group(sg, pg[c][b], sycl::plus<float>());
      const float u = sycl::reduce_over_group(sg, pu[c][b], sycl::plus<float>());
      if (lane == 0) act[static_cast<int64_t>(sl[b]) * inter + col0 + c] = xenithium::kernels::ds41::swiglu_clamped_ref(g, u, limit, w[sl[b]]);
    }
}

template <int KC, int NC, int PL, int XC, int TB> class C784GuK;
template <int TB>
inline auto make_rd(sycl::handler &h, const uint8_t *tab8) {
  if constexpr (TB == 2) return RdSlm{sycl::local_accessor<uint64_t, 1>(sycl::range<1>(kTab8Entries), h), sycl::local_accessor<uint8_t, 1>(sycl::range<1>(128), h)};
  else if constexpr (TB == 1) return RdGlob{reinterpret_cast<const uint64_t *>(tab8), tab8 + kTab8Entries * 8};
  else return RdNone{};
}
// t.gate / t.up point at REPACKED rows (row_pitch(kIq1xs, hidden/256) bytes each). TB 0 reads the c701 float LUT (lut1), TB 1 / 2 the compact table tab8 (global / SLM).
// A sub-group serves NC adjacent columns; a work-group KC sub-groups.
template <int KC, int NC = 1, int PL = 1, int XC = 0, int TB = 0>
inline sycl::event iq_gate_up_fast(sycl::queue &q, int R, int topk, int hidden, int inter, float limit, const uint16_t *x, const float *xfp, const int *idx, const float *w,
                                   const c676::IqTable &t, float *act, const float *lut1, const uint8_t *tab8) {
  const int nblk = hidden / 256, np = R * topk, colgroups = inter / (KC * NC);
  const int64_t rowb = row_pitch(iqd::kIq1xs, nblk);
  const size_t nwgs = static_cast<size_t>(np) * colgroups;
  return q.submit([&](sycl::handler &h) {
    auto rd = make_rd<TB>(h, tab8);
    h.parallel_for<C784GuK<KC, NC, PL, XC, TB>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    stage_slm(it, tab8, rd, KC * 16);
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int rj = static_cast<int>(wg / colgroups);
    const int col = (static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id())) * NC;
    const int e = idx[rj];
    if (e < 0) {
      if (lane == 0) for (int c = 0; c < NC; ++c) act[static_cast<int64_t>(rj) * inter + col + c] = 0.f;
      return;
    }
    uint64_t m = slot_mask(sg, lane, np, idx, e);
    if (m & ((1ull << rj) - 1ull)) return;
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
      const float *f0 = xfp ? xfp + static_cast<int64_t>(s0 / topk) * hidden : nullptr, *f1 = xfp ? xfp + static_cast<int64_t>(s1 / topk) * hidden : nullptr;
      const float *f2 = xfp ? xfp + static_cast<int64_t>(s2 / topk) * hidden : nullptr, *f3 = xfp ? xfp + static_cast<int64_t>(s3 / topk) * hidden : nullptr;
      if (nb == 1) { const uint16_t *xr[1] = {x0}; const float *xf[1] = {f0}; const int sl[1] = {s0}; gu_chunk<1, NC, PL, XC, TB>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, inter, col, act, lut1, rd); }
      else if (nb == 2) { const uint16_t *xr[2] = {x0, x1}; const float *xf[2] = {f0, f1}; const int sl[2] = {s0, s1}; gu_chunk<2, NC, PL, XC, TB>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, inter, col, act, lut1, rd); }
      else if (nb == 3) { const uint16_t *xr[3] = {x0, x1, x2}; const float *xf[3] = {f0, f1, f2}; const int sl[3] = {s0, s1, s2}; gu_chunk<3, NC, PL, XC, TB>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, inter, col, act, lut1, rd); }
      else { const uint16_t *xr[4] = {x0, x1, x2, x3}; const float *xf[4] = {f0, f1, f2, f3}; const int sl[4] = {s0, s1, s2, s3}; gu_chunk<4, NC, PL, XC, TB>(sg, lane, nblk, rg, ru, rowb, xr, xf, limit, w, sl, inter, col, act, lut1, rd); }
    }
    });
  });
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// 8 activation values at ptr[0..8): float, or the bf16 bits of the same values (c763 wire; bf16 -> fp32 is exact)
template <class ActT>
inline void load_act8(const ActT *ptr, float (&x)[8]) {
  if constexpr (std::is_same_v<ActT, float>) { const F8 v = *reinterpret_cast<const F8 *>(ptr); for (int j = 0; j < 8; ++j) x[j] = v.v[j]; }
  else { const Bf8 v = *reinterpret_cast<const Bf8 *>(ptr); for (int j = 0; j < 8; ++j) x[j] = bf2f(v.v[j]); }
}
template <int NB, int NC, int FMT, int PL, int TB, class Rd, class ActT = float>
inline void dn_chunk(sycl::sub_group sg, int lane, int nblk, const uint8_t *row0, int64_t pitch, const ActT *const (&ar)[NB], const int (&sl)[NB], int hidden, int col0, uint16_t *part,
                     const float *lut1, const Rd &rd) {
  constexpr int ts = FMT == iqd::kIq1xs ? 92 : 132;
  float acc[NC][NB];
  for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) acc[c][b] = 0.f;
  const int nsub = nblk * 8, ntile = (nblk + 1) >> 1;
  using Raw = std::conditional_t<FMT == iqd::kIq1xs, RawXs, RawXx>;
  auto ld = [&](int c, int t) -> Raw {
    if constexpr (FMT == iqd::kIq1xs) return ld_hdr<PL>(sg, row0 + c * pitch + static_cast<int64_t>(t) * ts, lane, tile_n(t, nblk));
    else return ld_xx(row0 + c * pitch + static_cast<int64_t>(t) * ts, lane, tile_n(t, nblk));
  };
  Raw cur[NC];
  for (int c = 0; c < NC; ++c) cur[c] = ld(c, 0);
  for (int t = 0; t < ntile; ++t) {
    const int u = t * 16 + lane;
    Raw nxt[NC];
    for (int c = 0; c < NC; ++c) nxt[c] = cur[c];
    const bool more = t + 1 < ntile;
    if constexpr (PL & 1) { if (more) for (int c = 0; c < NC; ++c) nxt[c] = ld(c, t + 1); }
    if (u < nsub) {
      float p[NC][NB];
      for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) p[c][b] = 0.f;
      if constexpr (FMT == iqd::kIq1xs) {
        HdXs h[NC];
        for (int c = 0; c < NC; ++c) h[c] = dec_xs(cur[c], lane);
        for (int l = 0; l < 4; ++l) {
          float w8[NC][8];
          for (int c = 0; c < NC; ++c) { if constexpr (TB == 0) grp_xs(h[c], l, lut1, w8[c]); else grp_xs8(h[c], l, rd, w8[c]); }
          for (int b = 0; b < NB; ++b) {
            float xv[8];
            load_act8<ActT>(ar[b] + u * 32 + 8 * l, xv);
            for (int c = 0; c < NC; ++c)
              for (int j = 0; j < 8; ++j) p[c][b] += w8[c][j] * xv[j];
          }
        }
      } else {
        HdXx h[NC];
        for (int c = 0; c < NC; ++c) h[c] = dec_xx(cur[c]);
        for (int l = 0; l < 4; ++l) {
          float w8[NC][8];
          for (int c = 0; c < NC; ++c) { if constexpr (TB == 0) grp_xx(h[c], l, w8[c]); else grp_xx8(h[c], l, rd, w8[c]); }
          for (int b = 0; b < NB; ++b) {
            float xv[8];
            load_act8<ActT>(ar[b] + u * 32 + 8 * l, xv);
            for (int c = 0; c < NC; ++c)
              for (int j = 0; j < 8; ++j) p[c][b] += w8[c][j] * xv[j];
          }
        }
      }
      for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) acc[c][b] += p[c][b];
    }
    if constexpr (!(PL & 1)) { if (more) for (int c = 0; c < NC; ++c) nxt[c] = ld(c, t + 1); }
    for (int c = 0; c < NC; ++c) cur[c] = nxt[c];
  }
  for (int c = 0; c < NC; ++c)
    for (int b = 0; b < NB; ++b) {
      const float r = sycl::reduce_over_group(sg, acc[c][b], sycl::plus<float>());
      if (lane == 0) part[static_cast<int64_t>(sl[b]) * hidden + col0 + c] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(r)) >> 16);
    }
}

template <int KC, int NC, int PL, int TB> class C784DnK;
// t.down points at REPACKED rows (row_pitch(fmt, inter/256) bytes each); combine is c701's
template <int KC, int NC = 1, int PL = 1, int TB = 0>
inline sycl::event iq_down_fast(sycl::queue &q, int R, int topk, int hidden, int inter, const int *idx, const c676::IqTable &t, const float *act, uint16_t *part, float *y,
                                const float *lut1, const uint8_t *tab8) {
  const int nblk = inter / 256, np = R * topk, colgroups = hidden / (KC * NC);
  const size_t nwgs = static_cast<size_t>(np) * colgroups;
  q.submit([&](sycl::handler &h) {
   auto rd = make_rd<TB>(h, tab8);
   h.parallel_for<C784DnK<KC, NC, PL, TB>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    stage_slm(it, tab8, rd, KC * 16);
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int rj = static_cast<int>(wg / colgroups);
    const int col = (static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id())) * NC;
    const int e = idx[rj];
    if (e < 0) {
      if (lane == 0) for (int c = 0; c < NC; ++c) part[static_cast<int64_t>(rj) * hidden + col + c] = 0;
      return;
    }
    uint64_t m = slot_mask(sg, lane, np, idx, e);
    if (m & ((1ull << rj) - 1ull)) return;
    const int fmt = t.dfmt[e];
    const int64_t pitch = row_pitch(fmt, nblk);
    const uint8_t *row = t.down[e] + static_cast<int64_t>(col) * pitch;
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
#define C784_DN(NBV, ...)                                                                                                                                       \
  { const float *ar[NBV] = {__VA_ARGS__}; const int sl_[NBV] = {SLV##NBV};                                                                                      \
    if (fmt == iqd::kIq1xs) dn_chunk<NBV, NC, iqd::kIq1xs, PL, TB>(sg, lane, nblk, row, pitch, ar, sl_, hidden, col, part, lut1, rd);                            \
    else dn_chunk<NBV, NC, iqd::kIq2xxs, PL, TB>(sg, lane, nblk, row, pitch, ar, sl_, hidden, col, part, lut1, rd); }
#define SLV1 s0
#define SLV2 s0, s1
#define SLV3 s0, s1, s2
#define SLV4 s0, s1, s2, s3
      if (nb == 1) C784_DN(1, a0)
      else if (nb == 2) C784_DN(2, a0, a1)
      else if (nb == 3) C784_DN(3, a0, a1, a2)
      else C784_DN(4, a0, a1, a2, a3)
#undef C784_DN
#undef SLV1
#undef SLV2
#undef SLV3
#undef SLV4
    }
   });
  });
  return c701::iq_mr_combine(q, R, topk, hidden, idx, part, y);
}


// ---------------------------------------------------------------------------------------------------------------------------------------
// c784 round 2: gate AND up of one output column in ONE interleaved row ("pair" layout), so one 12-byte-per-lane load brings both rows' qs, qh and scale nibbles.
// Per tile (two neighbouring blocks, n = 2; a last odd block n = 1): lane l (sub-block l) has {qs_gate, qs_up, meta}  (3 x u32, lane-major, 12 B), meta = qh_g | nib_g << 8 | qh_u << 12 | nib_u << 20;
// then the block scales dg[n], du[n] (u16). 96n + 4n bytes = 100 n (200 B / 100 B) against 2 x 46n = 92 n in the separate layout (+8.7 % for gate+up).
inline int64_t pair_pitch(int nb) { return static_cast<int64_t>(nb / 2) * 200 + ((nb & 1) ? 100 : 0); }
inline void repack_pair_row(const uint8_t *sg, const uint8_t *su, uint8_t *d, int nb) {
  std::memset(d, 0, static_cast<size_t>(pair_pitch(nb)));
  for (int t = 0; 2 * t < nb; ++t) {
    const int n = (2 * t + 1 < nb) ? 2 : 1;
    uint8_t *o = d + static_cast<int64_t>(t) * 200;
    for (int i = 0; i < n; ++i) {
      const uint8_t *bg = sg + static_cast<int64_t>(2 * t + i) * 46, *bu = su + static_cast<int64_t>(2 * t + i) * 46;
      for (int k = 0; k < 8; ++k) {
        const int l = 8 * i + k;
        std::memcpy(o + 12 * l, bg + 2 + 4 * k, 4);
        std::memcpy(o + 12 * l + 4, bu + 2 + 4 * k, 4);
        const uint32_t nbg = (bg[42 + (k >> 1)] >> (4 * (k & 1))) & 15, nbu = (bu[42 + (k >> 1)] >> (4 * (k & 1))) & 15;
        const uint32_t meta = bg[34 + k] | (nbg << 8) | (static_cast<uint32_t>(bu[34 + k]) << 12) | (nbu << 20);
        std::memcpy(o + 12 * l + 8, &meta, 4);
      }
      std::memcpy(o + 96 * n + 2 * i, bg, 2);
      std::memcpy(o + 96 * n + 2 * n + 2 * i, bu, 2);
    }
  }
}
struct RawPair { uint32_t qg, qu, meta, d; };  // d = dg | du << 16
inline RawPair ld_pair(const uint8_t *tile, int lane, int n) {
  const int ln = lane & (8 * n - 1);
  RawPair r;
  r.qg = ldw(tile + 12 * ln); r.qu = ldw(tile + 12 * ln + 4); r.meta = ldw(tile + 12 * ln + 8);
  const int blk = ln >> 3;  // block of this lane inside the tile (0 / 1)
  r.d = static_cast<uint32_t>(ldh(tile + 96 * n + 2 * blk)) | (static_cast<uint32_t>(ldh(tile + 96 * n + 2 * n + 2 * blk)) << 16);
  return r;
}
inline void dec_pair(const RawPair &r, HdXs &hg, HdXs &hu) {
  const int ng = static_cast<int>(r.meta >> 8) & 15, nu = static_cast<int>(r.meta >> 20) & 15;
  hg.dl = h2f(static_cast<uint16_t>(r.d & 0xffff)) * static_cast<float>(2 * (ng & 7) + 1);
  hu.dl = h2f(static_cast<uint16_t>(r.d >> 16)) * static_cast<float>(2 * (nu & 7) + 1);
  hg.dl8 = hg.dl * 0.125f; hu.dl8 = hu.dl * 0.125f;
  hg.neg = (ng & 8) ? 1 : 0; hu.neg = (nu & 8) ? 1 : 0;
  hg.qs = r.qg; hu.qs = r.qu;
  hg.qh = r.meta & 255; hu.qh = (r.meta >> 12) & 255;
}

template <int NB, int NC, int PL, int XC>
inline void gu_chunk_pair(sycl::sub_group sg, int lane, int nblk, const uint8_t *rp0, int64_t pp, const uint16_t *const (&xr)[NB], const float *const (&xf)[NB], float limit, const float *w,
                          const int (&sl)[NB], int inter, int col0, float *act, const float *lut1) {
  float pg[NC][NB], pu[NC][NB];
  for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) pg[c][b] = 0.f, pu[c][b] = 0.f;
  const int nsub = nblk * 8, ntile = (nblk + 1) >> 1;
  RawPair cur[NC];
  for (int c = 0; c < NC; ++c) cur[c] = ld_pair(rp0 + c * pp, lane, tile_n(0, nblk));
  for (int t = 0; t < ntile; ++t) {
    const int u = t * 16 + lane;
    RawPair nxt[NC];
    for (int c = 0; c < NC; ++c) nxt[c] = cur[c];
    const bool more = t + 1 < ntile;
    const int n1 = more ? tile_n(t + 1, nblk) : 1;
    if constexpr (PL & 1) { if (more) for (int c = 0; c < NC; ++c) nxt[c] = ld_pair(rp0 + c * pp + static_cast<int64_t>(t + 1) * 200, lane, n1); }
    if (u < nsub) {
      HdXs hg[NC], hu[NC];
      for (int c = 0; c < NC; ++c) dec_pair(cur[c], hg[c], hu[c]);
      float ag[NC][NB], au[NC][NB];
      for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) ag[c][b] = 0.f, au[c][b] = 0.f;
      for (int l = 0; l < 4; ++l) {
        float wg8[NC][8], wu8[NC][8];
        for (int c = 0; c < NC; ++c) { grp_xs(hg[c], l, lut1, wg8[c]); grp_xs(hu[c], l, lut1, wu8[c]); }
        for (int b = 0; b < NB; ++b) {
          float xv[8];
          load_x8<XC>(xr[b], xf[b], static_cast<int64_t>(u) * 32 + 8 * l, xv);
          for (int c = 0; c < NC; ++c)
            for (int j = 0; j < 8; ++j) { ag[c][b] += wg8[c][j] * xv[j]; au[c][b] += wu8[c][j] * xv[j]; }
        }
      }
      for (int c = 0; c < NC; ++c) for (int b = 0; b < NB; ++b) pg[c][b] += ag[c][b], pu[c][b] += au[c][b];
    }
    if constexpr (!(PL & 1)) { if (more) for (int c = 0; c < NC; ++c) nxt[c] = ld_pair(rp0 + c * pp + static_cast<int64_t>(t + 1) * 200, lane, n1); }
    for (int c = 0; c < NC; ++c) cur[c] = nxt[c];
  }
  for (int c = 0; c < NC; ++c)
    for (int b = 0; b < NB; ++b) {
      const float g = sycl::reduce_over_group(sg, pg[c][b], sycl::plus<float>());
      const float u = sycl::reduce_over_group(sg, pu[c][b], sycl::plus<float>());
      if (lane == 0) act[static_cast<int64_t>(sl[b]) * inter + col0 + c] = xenithium::kernels::ds41::swiglu_clamped_ref(g, u, limit, w[sl[b]]);
    }
}

template <int KC, int NC, int PL, int XC> class C784GuPairK;
// t.gate[e] points at the PAIR rows of expert e (pair_pitch(hidden/256) bytes per column); t.up is not read.
template <int KC, int NC = 1, int PL = 1, int XC = 1>
inline sycl::event iq_gate_up_pair(sycl::queue &q, int R, int topk, int hidden, int inter, float limit, const uint16_t *x, const int *idx, const float *w,
                                   const c676::IqTable &t, float *act, const float *lut1) {
  const int nblk = hidden / 256, np = R * topk, colgroups = inter / (KC * NC);
  const int64_t pp = pair_pitch(nblk);
  const size_t nwgs = static_cast<size_t>(np) * colgroups;
  return q.parallel_for<C784GuPairK<KC, NC, PL, XC>>(sycl::nd_range<1>(nwgs * KC * 16, KC * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int rj = static_cast<int>(wg / colgroups);
    const int col = (static_cast<int>(wg % colgroups) * KC + static_cast<int>(sg.get_group_linear_id())) * NC;
    const int e = idx[rj];
    if (e < 0) {
      if (lane == 0) for (int c = 0; c < NC; ++c) act[static_cast<int64_t>(rj) * inter + col + c] = 0.f;
      return;
    }
    uint64_t m = slot_mask(sg, lane, np, idx, e);
    if (m & ((1ull << rj) - 1ull)) return;
    const uint8_t *rp = t.gate[e] + static_cast<int64_t>(col) * pp;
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
      const float *nf[4] = {nullptr, nullptr, nullptr, nullptr};
      if (nb == 1) { const uint16_t *xr[1] = {x0}; const float *xf[1] = {nf[0]}; const int sl[1] = {s0}; gu_chunk_pair<1, NC, PL, XC>(sg, lane, nblk, rp, pp, xr, xf, limit, w, sl, inter, col, act, lut1); }
      else if (nb == 2) { const uint16_t *xr[2] = {x0, x1}; const float *xf[2] = {nf[0], nf[1]}; const int sl[2] = {s0, s1}; gu_chunk_pair<2, NC, PL, XC>(sg, lane, nblk, rp, pp, xr, xf, limit, w, sl, inter, col, act, lut1); }
      else if (nb == 3) { const uint16_t *xr[3] = {x0, x1, x2}; const float *xf[3] = {nf[0], nf[1], nf[2]}; const int sl[3] = {s0, s1, s2}; gu_chunk_pair<3, NC, PL, XC>(sg, lane, nblk, rp, pp, xr, xf, limit, w, sl, inter, col, act, lut1); }
      else { const uint16_t *xr[4] = {x0, x1, x2, x3}; const float *xf[4] = {nf[0], nf[1], nf[2], nf[3]}; const int sl[4] = {s0, s1, s2, s3}; gu_chunk_pair<4, NC, PL, XC>(sg, lane, nblk, rp, pp, xr, xf, limit, w, sl, inter, col, act, lut1); }
    }
  });
}

}  // namespace c784
