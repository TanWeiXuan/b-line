// c722: faster EXACT multi-row routed-expert decode (every row bit-identical to c711 mode 1 = c689 = c676).
// Same per-row arithmetic as c711 (lane l sums units l, l+16, ...; sequential unmerged mul+add chain per 32-weight unit; same reduce_over_group; same bf16 round;
// same ascending-expert combine). What changes is only HOW the weights reach the ALUs and how many instructions a weight costs:
//  FL bit0 (STAGE): the WG copies the 8 gate rows + 8 up rows (or 8 down rows) of its expert into SLM with coalesced 16 B loads and one barrier; the lanes then read
//                   block words from SLM (no per-lane 2-byte global loads, no dependent global-load -> grid-gather chain per unit). Needs 16 B aligned expert bases.
//  FL bit1 (NEWDEC): cheaper bit-exact decode. IQ1_XS: w = fma(float(grid_j), dl, dl*delta) - one rounding of the same real number dl*(grid+delta) as
//                   dl*(grid+delta) (grid in {-1,0,1}, dl*delta exact), 2 ops/weight instead of 3. IQ2_XXS: signs applied on packed bytes (SWAR xor/add with a
//                   sign-mask table), then cvt + one mul (-(db*g) == db*(-g) exactly).
//  FL bit2 (ILP2):  two independent 32-weight unit chains (k, k+1) are issued interleaved (the chains are independent; accumulation into the lane sum stays in order).
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <bit>
#include <type_traits>
#include <vector>
#include <stdexcept>
#include "iq_rows.hpp"

namespace c722 {
using namespace c711;  // units_groups, xT_floats, bf16_to_f32_T_rows, act_to_T_rows, U1/U2, u1_prep/u2_prep, Grids, dispatch_n, iq_combine_rows

struct Grids {  // c722: c711 tables plus float LUTs (FL bit4): f1[1024][8] IQ1_XS grid as floats, f2[256][8] IQ2_XXS grid as floats, sm[128][8] sign-bit masks (0x80000000 = negative)
  const uint64_t *g1, *g2;
  const float *f1 = nullptr, *f2 = nullptr;
  const uint32_t *sm = nullptr;
};
struct Luts { const float *f1 = nullptr, *f2 = nullptr; const uint32_t *sm = nullptr; };
inline Luts g_luts;  // host-side; captured by value when a kernel is submitted
inline Luts make_luts(sycl::queue &q) {
  std::vector<float> f1(1024 * 8), f2(256 * 8);
  std::vector<uint32_t> sm(128 * 8);
  for (int i = 0; i < 1024; ++i) for (int j = 0; j < 8; ++j) f1[i * 8 + j] = static_cast<float>(static_cast<int8_t>((iqtab::iq1_xs_grid[i] >> (8 * j)) & 0xff));
  for (int i = 0; i < 256; ++i) for (int j = 0; j < 8; ++j) f2[i * 8 + j] = static_cast<float>((iqtab::iq2xxs_grid[i] >> (8 * j)) & 0xff);
  for (int i = 0; i < 128; ++i) { const int sg = i | ((__builtin_popcount(i) & 1) << 7); for (int j = 0; j < 8; ++j) sm[i * 8 + j] = ((sg >> j) & 1) ? 0x80000000u : 0u; }
  Luts l;
  float *d1 = sycl::malloc_device<float>(f1.size(), q), *d2 = sycl::malloc_device<float>(f2.size(), q);
  uint32_t *ds = sycl::malloc_device<uint32_t>(sm.size(), q);
  q.memcpy(d1, f1.data(), f1.size() * 4); q.memcpy(d2, f2.data(), f2.size() * 4); q.memcpy(ds, sm.data(), sm.size() * 4).wait();
  l.f1 = d1; l.f2 = d2; l.sm = ds;
  return l;
}

static constexpr uint64_t kSignMask[128] = {0x0000000000000000ULL,0xff000000000000ffULL,0xff0000000000ff00ULL,0x000000000000ffffULL,0xff00000000ff0000ULL,0x0000000000ff00ffULL,0x0000000000ffff00ULL,0xff00000000ffffffULL,0xff000000ff000000ULL,0x00000000ff0000ffULL,0x00000000ff00ff00ULL,0xff000000ff00ffffULL,0x00000000ffff0000ULL,0xff000000ffff00ffULL,0xff000000ffffff00ULL,0x00000000ffffffffULL,0xff0000ff00000000ULL,0x000000ff000000ffULL,0x000000ff0000ff00ULL,0xff0000ff0000ffffULL,0x000000ff00ff0000ULL,0xff0000ff00ff00ffULL,0xff0000ff00ffff00ULL,0x000000ff00ffffffULL,0x000000ffff000000ULL,0xff0000ffff0000ffULL,0xff0000ffff00ff00ULL,0x000000ffff00ffffULL,0xff0000ffffff0000ULL,0x000000ffffff00ffULL,0x000000ffffffff00ULL,0xff0000ffffffffffULL,0xff00ff0000000000ULL,0x0000ff00000000ffULL,0x0000ff000000ff00ULL,0xff00ff000000ffffULL,0x0000ff0000ff0000ULL,0xff00ff0000ff00ffULL,0xff00ff0000ffff00ULL,0x0000ff0000ffffffULL,0x0000ff00ff000000ULL,0xff00ff00ff0000ffULL,0xff00ff00ff00ff00ULL,0x0000ff00ff00ffffULL,0xff00ff00ffff0000ULL,0x0000ff00ffff00ffULL,0x0000ff00ffffff00ULL,0xff00ff00ffffffffULL,0x0000ffff00000000ULL,0xff00ffff000000ffULL,0xff00ffff0000ff00ULL,0x0000ffff0000ffffULL,0xff00ffff00ff0000ULL,0x0000ffff00ff00ffULL,0x0000ffff00ffff00ULL,0xff00ffff00ffffffULL,0xff00ffffff000000ULL,0x0000ffffff0000ffULL,0x0000ffffff00ff00ULL,0xff00ffffff00ffffULL,0x0000ffffffff0000ULL,0xff00ffffffff00ffULL,0xff00ffffffffff00ULL,0x0000ffffffffffffULL,0xffff000000000000ULL,0x00ff0000000000ffULL,0x00ff00000000ff00ULL,0xffff00000000ffffULL,0x00ff000000ff0000ULL,0xffff000000ff00ffULL,0xffff000000ffff00ULL,0x00ff000000ffffffULL,0x00ff0000ff000000ULL,0xffff0000ff0000ffULL,0xffff0000ff00ff00ULL,0x00ff0000ff00ffffULL,0xffff0000ffff0000ULL,0x00ff0000ffff00ffULL,0x00ff0000ffffff00ULL,0xffff0000ffffffffULL,0x00ff00ff00000000ULL,0xffff00ff000000ffULL,0xffff00ff0000ff00ULL,0x00ff00ff0000ffffULL,0xffff00ff00ff0000ULL,0x00ff00ff00ff00ffULL,0x00ff00ff00ffff00ULL,0xffff00ff00ffffffULL,0xffff00ffff000000ULL,0x00ff00ffff0000ffULL,0x00ff00ffff00ff00ULL,0xffff00ffff00ffffULL,0x00ff00ffffff0000ULL,0xffff00ffffff00ffULL,0xffff00ffffffff00ULL,0x00ff00ffffffffffULL,0x00ffff0000000000ULL,0xffffff00000000ffULL,0xffffff000000ff00ULL,0x00ffff000000ffffULL,0xffffff0000ff0000ULL,0x00ffff0000ff00ffULL,0x00ffff0000ffff00ULL,0xffffff0000ffffffULL,0xffffff00ff000000ULL,0x00ffff00ff0000ffULL,0x00ffff00ff00ff00ULL,0xffffff00ff00ffffULL,0x00ffff00ffff0000ULL,0xffffff00ffff00ffULL,0xffffff00ffffff00ULL,0x00ffff00ffffffffULL,0xffffffff00000000ULL,0x00ffffff000000ffULL,0x00ffffff0000ff00ULL,0xffffffff0000ffffULL,0x00ffffff00ff0000ULL,0xffffffff00ff00ffULL,0xffffffff00ffff00ULL,0x00ffffff00ffffffULL,0x00ffffffff000000ULL,0xffffffffff0000ffULL,0xffffffffff00ff00ULL,0x00ffffffff00ffffULL,0xffffffffffff0000ULL,0x00ffffffffff00ffULL,0x00ffffffffffff00ULL,0xffffffffffffffffULL};

inline void u1_group_n(const U1 &u, int l, const uint64_t *g1, float *w8) {
  const uint64_t g = g1[((u.qsw >> (8 * l)) & 0xff) | (((u.qh >> (2 * l)) & 3) << 8)];
  const uint32_t lo = static_cast<uint32_t>(g), hi = static_cast<uint32_t>(g >> 32);
  const float dld = u.dl * u.delta;  // exact (delta is +-2^-3)
  for (int j = 0; j < 4; ++j) {
    w8[j] = sycl::fma(static_cast<float>(static_cast<int8_t>(lo >> (8 * j))), u.dl, dld);
    w8[4 + j] = sycl::fma(static_cast<float>(static_cast<int8_t>(hi >> (8 * j))), u.dl, dld);
  }
}
inline void u2_group_n(const U2 &u, int l, const uint64_t *g2, float *w8) {
  const uint64_t g = g2[(u.a0 >> (8 * l)) & 0xff];
  const uint32_t i7 = (u.a1 >> (7 * l)) & 127;
  const uint64_t m = kSignMask[i7];
  const uint64_t s = (g ^ m) + (m & 0x0101010101010101ull);  // per-byte +-g (no carries: |g| <= 43)
  const uint32_t lo = static_cast<uint32_t>(s), hi = static_cast<uint32_t>(s >> 32);
  for (int j = 0; j < 4; ++j) {
    w8[j] = u.db * static_cast<float>(static_cast<int8_t>(lo >> (8 * j)));
    w8[4 + j] = u.db * static_cast<float>(static_cast<int8_t>(hi >> (8 * j)));
  }
}

// FL bit3 (VX): activations in chunk layout xT8[(((row*nug + k)*4 + l)*16 + lane)*8 + j] = x[row][(16k+lane)*32 + 8l + j]: one 32 B load per lane per 8-weight group
// (512 B contiguous per sub-group) instead of 8 scalar loads of 4 B each; the next group's chunk is requested before the current one is consumed.
class IqBf16ToF32T8K;
inline sycl::event bf16_to_f32_T8_rows(sycl::queue &q, int R, int K, const uint16_t *x, float *xT) {
  const int nug = units_groups(K);
  return q.parallel_for<IqBf16ToF32T8K>(sycl::range<1>(static_cast<size_t>(R) * K), [=](sycl::id<1> id) {
    const int64_t g = static_cast<int64_t>(id[0]);
    const int64_t row = g / K;
    const int kk = static_cast<int>(g % K), u = kk >> 5, i = kk & 31;
    xT[((((row * nug + (u >> 4)) * 4 + (i >> 3)) * 16 + (u & 15)) * 8) + (i & 7)] = c676::bf_bits_to_f(x[g]);
  });
}
class IqActT8K;
inline sycl::event act_to_T8_rows(sycl::queue &q, int n, int K, const float *act, float *actT) {
  const int nug = units_groups(K);
  return q.parallel_for<IqActT8K>(sycl::range<1>(static_cast<size_t>(n) * K), [=](sycl::id<1> id) {
    const int64_t g = static_cast<int64_t>(id[0]);
    const int64_t row = g / K;
    const int kk = static_cast<int>(g % K), u = kk >> 5, i = kk & 31;
    actT[((((row * nug + (u >> 4)) * 4 + (i >> 3)) * 16 + (u & 15)) * 8) + (i & 7)] = act[g];
  });
}
inline void ldx8(const float *p, float *o) {
  const sycl::float4 a = *reinterpret_cast<const sycl::float4 *>(p), b = *reinterpret_cast<const sycl::float4 *>(p + 4);
  o[0] = a.x(); o[1] = a.y(); o[2] = a.z(); o[3] = a.w(); o[4] = b.x(); o[5] = b.y(); o[6] = b.z(); o[7] = b.w();
}

// tiled-layout readers (FL bit5): same fields, same values as u1_prep / u2_prep; base = tensor base of the tile-contiguous repack (iq_rows_xmxt.hpp), col = output row
inline U1 u1_prep_t(const uint8_t *base, int col, int nblk, int un) {
  const int b = un >> 3, ib = un & 7, c = col & 15;
  const uint8_t *tb = base + (static_cast<int64_t>(col >> 4) * nblk + b) * 736;
  U1 r;
  const float d = iqd::half_to_f(*reinterpret_cast<const uint16_t *>(tb + c * 2));
  const int nib = (tb[672 + c * 4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf;
  r.dl = d * static_cast<float>(2 * (nib & 7) + 1);
  r.delta = (nib & 8) ? -0.125f : 0.125f;
  r.qsw = *reinterpret_cast<const uint32_t *>(tb + 32 + ib * 64 + c * 4);
  r.qh = tb[544 + ib * 16 + c];
  return r;
}
inline U2 u2_prep_t(const uint8_t *base, int col, int nblk, int un) {
  const int b = un >> 3, ib = un & 7, c = col & 15;
  const uint8_t *tb = base + (static_cast<int64_t>(col >> 4) * nblk + b) * 1056;
  U2 r;
  const float d = iqd::half_to_f(*reinterpret_cast<const uint16_t *>(tb + c * 2));
  r.a0 = *reinterpret_cast<const uint32_t *>(tb + 32 + ib * 64 + c * 4);
  r.a1 = *reinterpret_cast<const uint32_t *>(tb + 544 + ib * 64 + c * 4);
  r.db = d * (0.5f + static_cast<float>(r.a1 >> 28)) * 0.25f;
  return r;
}
inline void u1_group_f(const U1 &u, int l, const float *f1, float *w8) {
  float gf[8];
  ldx8(f1 + static_cast<int>(((u.qsw >> (8 * l)) & 0xff) | (((u.qh >> (2 * l)) & 3) << 8)) * 8, gf);
  const float dld = u.dl * u.delta;
  for (int j = 0; j < 8; ++j) w8[j] = sycl::fma(gf[j], u.dl, dld);
}
inline void u2_group_f(const U2 &u, int l, const float *f2, const uint32_t *sm, float *w8) {
  float gf[8];
  ldx8(f2 + static_cast<int>((u.a0 >> (8 * l)) & 0xff) * 8, gf);
  const sycl::uint4 ma = *reinterpret_cast<const sycl::uint4 *>(sm + ((u.a1 >> (7 * l)) & 127) * 8), mb = *reinterpret_cast<const sycl::uint4 *>(sm + ((u.a1 >> (7 * l)) & 127) * 8 + 4);
  const uint32_t m[8] = {ma.x(), ma.y(), ma.z(), ma.w(), mb.x(), mb.y(), mb.z(), mb.w()};
  for (int j = 0; j < 8; ++j) w8[j] = std::bit_cast<float>(std::bit_cast<uint32_t>(u.db * gf[j]) ^ m[j]);
}
template <int FL> inline void u1_g(const U1 &u, int l, const Grids &gr, float *w8) {
  if constexpr (FL & 16) u1_group_f(u, l, gr.f1, w8); else if constexpr (FL & 2) u1_group_n(u, l, gr.g1, w8); else u1_group(u, l, gr.g1, w8);
}
template <int FL> inline void u2_g(const U2 &u, int l, const Grids &gr, float *w8) {
  if constexpr (FL & 16) u2_group_f(u, l, gr.f2, gr.sm, w8); else if constexpr (FL & 2) u2_group_n(u, l, gr.g2, w8); else u2_group<1>(u, l, gr.g2, w8);
}

// ---- gate/up: NU units (1 or 2) of gate and up at once for NR rows --------------------------------------------------------------------------------
template <int NU, int NR, int FL>
inline void gu_units(const U1 *ug, const U1 *uu, const float *const *xb /*[NU*NR] already at unit base*/, float (*a)[NR], float (*b)[NR], const Grids &gr) {
  for (int n = 0; n < NU; ++n)
    for (int r = 0; r < NR; ++r) { a[n][r] = 0.f; b[n][r] = 0.f; }
  float xc[2][NU * NR][8];
  if constexpr (FL & 8) for (int m = 0; m < NU * NR; ++m) ldx8(xb[m], xc[0][m]);
  for (int l = 0; l < 4; ++l) {
    float wg8[NU][8], wu8[NU][8];
    if constexpr (FL & 8) { if (l < 3) for (int m = 0; m < NU * NR; ++m) ldx8(xb[m] + (l + 1) * 128, xc[(l + 1) & 1][m]); }
    for (int n = 0; n < NU; ++n) { u1_g<FL>(ug[n], l, gr, wg8[n]); u1_g<FL>(uu[n], l, gr, wu8[n]); }
    for (int j = 0; j < 8; ++j) {
      const int i = 8 * l + j;
      for (int n = 0; n < NU; ++n)
        for (int r = 0; r < NR; ++r) {
          float xv;
          if constexpr (FL & 8) xv = xc[l & 1][n * NR + r][j]; else xv = xb[n * NR + r][i * 16];
          a[n][r] += wg8[n][j] * xv;
          b[n][r] += wu8[n][j] * xv;
        }
    }
  }
}
template <int NR, int FL>
inline void gu_lane2(int lane, int nblk, int nug, const uint8_t *rg, const uint8_t *ru, const float *xT, const int *rows, const Grids &gr, float *pg, float *pu, int col) {
  auto prepg = [&](const uint8_t *base, int un) { if constexpr (FL & 32) return u1_prep_t(base, col, nblk, un); else return u1_prep<1>(base + static_cast<int64_t>(un >> 3) * iqd::kBytesIq1xs, un & 7); };
  const float *xb[NR];
  for (int r = 0; r < NR; ++r) xb[r] = xT + static_cast<int64_t>(rows[r]) * nug * 512 + ((FL & 8) ? lane * 8 : lane);
  for (int r = 0; r < NR; ++r) { pg[r] = 0.f; pu[r] = 0.f; }
  const int lim = nblk * 8;
  for (int k = 0; k < nug;) {
    const int u = lane + 16 * k;
    if (u >= lim) break;
    if ((FL & 4) && k + 1 < nug && u + 16 < lim) {
      U1 ug[2], uu[2];
      for (int n = 0; n < 2; ++n) {
        const int un = u + 16 * n;
        ug[n] = prepg(rg, un);
        uu[n] = prepg(ru, un);
      }
      const float *xp[2 * NR];
      for (int n = 0; n < 2; ++n) for (int r = 0; r < NR; ++r) xp[n * NR + r] = xb[r] + (k + n) * 512;
      float a[2][NR], b[2][NR];
      gu_units<2, NR, FL>(ug, uu, xp, a, b, gr);
      for (int n = 0; n < 2; ++n) for (int r = 0; r < NR; ++r) { pg[r] += a[n][r]; pu[r] += b[n][r]; }
      k += 2;
    } else {
      U1 ug[1], uu[1];
      ug[0] = prepg(rg, u);
      uu[0] = prepg(ru, u);
      const float *xp[NR];
      for (int r = 0; r < NR; ++r) xp[r] = xb[r] + k * 512;
      float a[1][NR], b[1][NR];
      gu_units<1, NR, FL>(ug, uu, xp, a, b, gr);
      for (int r = 0; r < NR; ++r) { pg[r] += a[0][r]; pu[r] += b[0][r]; }
      k += 1;
    }
  }
}
template <int NR, int FL>
inline void gu_run2(sycl::sub_group sg, int lane, int n, int col, int nblk, int nug, int inter, int topk, float limit, const uint8_t *rg, const uint8_t *ru, const float *xT,
                    const float *w, const int *rjs_in, const Grids &gr, float *act) {
  int rjs[NR], rows[NR];
  for (int r = 0; r < NR; ++r) { rjs[r] = rjs_in[r < n ? r : 0]; rows[r] = rjs[r] / topk; }
  float pg[NR], pu[NR];
  gu_lane2<NR, FL>(lane, nblk, nug, rg, ru, xT, rows, gr, pg, pu, col);
  for (int r = 0; r < NR; ++r) {
    const float g = sycl::reduce_over_group(sg, pg[r], sycl::plus<float>());
    const float u = sycl::reduce_over_group(sg, pu[r], sycl::plus<float>());
    if (lane == 0 && r < n) act[static_cast<int64_t>(rjs[r]) * inter + col] = xenithium::kernels::ds41::swiglu_clamped_ref(g, u, limit, w[rjs[r]]);
  }
}

// gate/up for output columns [0, ncols) of every expert (ncols multiple of 8; ncols = inter for the whole layer, inter/4 for one EP4 card's slice).
template <int RMAX, int FL> class IqGuK2;
template <int RMAX, int FL>
inline sycl::event gate_up(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, float limit, const float *xT, const int *idx, const float *w, const c676::IqTable &t,
                           float *act) {
  const int nblk = hidden / 256, nug = units_groups(hidden);
  const int64_t rowb = static_cast<int64_t>(nblk) * iqd::kBytesIq1xs;
  const int colgroups = ncols / 8, N = R * topk;
  const size_t nwgs = static_cast<size_t>(N) * colgroups;
  const int nvec = static_cast<int>(8 * rowb / 16);  // 16 B vectors per 8 rows (rowb*8 is a multiple of 16 for hidden % 512 == 0)
  const Luts lt = g_luts;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<sycl::uint4, 1> sw(sycl::range<1>((FL & 1) ? 2 * nvec : 1), h);
    h.parallel_for<IqGuK2<RMAX, FL>>(sycl::nd_range<1>(nwgs * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      Grids gr{iqtab::iq1_xs_grid, iqtab::iq2xxs_grid, lt.f1, lt.f2, lt.sm};
      const int64_t wg = static_cast<int64_t>(it.get_group(0));
      sycl::sub_group sg = it.get_sub_group();
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int sgi = static_cast<int>(sg.get_group_linear_id());
      const int s = static_cast<int>(wg / colgroups);
      const int col0 = static_cast<int>(wg % colgroups) * 8, col = col0 + sgi;
      const int e = idx[s];
      if (e < 0) {
        if (lane == 0) act[static_cast<int64_t>(s) * inter + col] = 0.f;
        return;
      }
      for (int p = 0; p < s; ++p)
        if (idx[p] == e) return;
      const uint8_t *rg, *ru;
      if constexpr (FL & 1) {
        const sycl::uint4 *gs4 = reinterpret_cast<const sycl::uint4 *>(t.gate[e] + static_cast<int64_t>(col0) * rowb);
        const sycl::uint4 *us4 = reinterpret_cast<const sycl::uint4 *>(t.up[e] + static_cast<int64_t>(col0) * rowb);
        const int lid = static_cast<int>(it.get_local_linear_id());
        for (int i = lid; i < nvec; i += 128) { sw[i] = gs4[i]; sw[nvec + i] = us4[i]; }
        sycl::group_barrier(it.get_group());
        const uint8_t *base = reinterpret_cast<const uint8_t *>(&sw[0]);
        rg = base + static_cast<int64_t>(sgi) * rowb;
        ru = base + static_cast<int64_t>(nvec) * 16 + static_cast<int64_t>(sgi) * rowb;
      } else if constexpr (FL & 32) {
        rg = t.gate[e];
        ru = t.up[e];
      } else {
        rg = t.gate[e] + static_cast<int64_t>(col) * rowb;
        ru = t.up[e] + static_cast<int64_t>(col) * rowb;
      }
      int p = s;
      while (p < N) {
        int rjs[RMAX];
        int n = 0;
        for (; p < N && n < RMAX; ++p)
          if (idx[p] == e) rjs[n++] = p;
        if (n == 0) break;
        dispatch_n<RMAX>(n, [&](auto nr) { gu_run2<decltype(nr)::value, FL>(sg, lane, n, col, nblk, nug, inter, topk, limit, rg, ru, xT, w, rjs, gr, act); });
      }
    });
  });
}
template <int FL>
inline sycl::event gate_up_R(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, float limit, const float *xT, const int *idx, const float *w, const c676::IqTable &t,
                             float *act) {
  if (topk > 8) throw std::invalid_argument("c722: the combine sorts at most 8 picks (topk <= 8)");
  if (R <= 1) return gate_up<1, FL>(q, R, topk, hidden, inter, ncols, limit, xT, idx, w, t, act);
  if (R == 2) return gate_up<2, FL>(q, R, topk, hidden, inter, ncols, limit, xT, idx, w, t, act);
  if (R == 3) return gate_up<3, FL>(q, R, topk, hidden, inter, ncols, limit, xT, idx, w, t, act);
  return gate_up<4, FL>(q, R, topk, hidden, inter, ncols, limit, xT, idx, w, t, act);
}

// ---- down ---------------------------------------------------------------------------------------------------------------------------------------
template <int NU, int NR, int FL>
inline void dn_units(int fmt, const uint8_t *row, const int *us /*[NU] unit ids*/, const float *const *xb /*[NU*NR]*/, float (*p)[NR], const Grids &gr, int col, int nblk) {
  for (int n = 0; n < NU; ++n) for (int r = 0; r < NR; ++r) p[n][r] = 0.f;
  const int bb = iqd::block_bytes(fmt);
  if (fmt == iqd::kIq1xs) {
    U1 uu[NU];
    for (int n = 0; n < NU; ++n) { if constexpr (FL & 32) uu[n] = u1_prep_t(row, col, nblk, us[n]); else uu[n] = u1_prep<1>(row + static_cast<int64_t>(us[n] >> 3) * bb, us[n] & 7); }
    float xc[2][NU * NR][8];
    if constexpr (FL & 8) for (int m = 0; m < NU * NR; ++m) ldx8(xb[m], xc[0][m]);
    for (int l = 0; l < 4; ++l) {
      float w8[NU][8];
      if constexpr (FL & 8) { if (l < 3) for (int m = 0; m < NU * NR; ++m) ldx8(xb[m] + (l + 1) * 128, xc[(l + 1) & 1][m]); }
      for (int n = 0; n < NU; ++n) u1_g<FL>(uu[n], l, gr, w8[n]);
      for (int j = 0; j < 8; ++j)
        for (int n = 0; n < NU; ++n)
          for (int r = 0; r < NR; ++r) {
            float xv;
            if constexpr (FL & 8) xv = xc[l & 1][n * NR + r][j]; else xv = xb[n * NR + r][(8 * l + j) * 16];
            p[n][r] += w8[n][j] * xv;
          }
    }
  } else {
    U2 uu[NU];
    for (int n = 0; n < NU; ++n) { if constexpr (FL & 32) uu[n] = u2_prep_t(row, col, nblk, us[n]); else uu[n] = u2_prep<1>(row + static_cast<int64_t>(us[n] >> 3) * bb, us[n] & 7); }
    float xc[2][NU * NR][8];
    if constexpr (FL & 8) for (int m = 0; m < NU * NR; ++m) ldx8(xb[m], xc[0][m]);
    for (int l = 0; l < 4; ++l) {
      float w8[NU][8];
      if constexpr (FL & 8) { if (l < 3) for (int m = 0; m < NU * NR; ++m) ldx8(xb[m] + (l + 1) * 128, xc[(l + 1) & 1][m]); }
      for (int n = 0; n < NU; ++n) u2_g<FL>(uu[n], l, gr, w8[n]);
      for (int j = 0; j < 8; ++j)
        for (int n = 0; n < NU; ++n)
          for (int r = 0; r < NR; ++r) {
            float xv;
            if constexpr (FL & 8) xv = xc[l & 1][n * NR + r][j]; else xv = xb[n * NR + r][(8 * l + j) * 16];
            p[n][r] += w8[n][j] * xv;
          }
    }
  }
}
template <int NR, int FL>
inline void dn_run2(sycl::sub_group sg, int lane, int n, int col, int nblk, int nug, int hidden, int fmt, const uint8_t *row, const float *actT, const int *rjs_in, const Grids &gr,
                    uint16_t *part) {
  int rjs[NR];
  const float *xb[NR];
  for (int r = 0; r < NR; ++r) { rjs[r] = rjs_in[r < n ? r : 0]; xb[r] = actT + static_cast<int64_t>(rjs[r]) * nug * 512 + ((FL & 8) ? lane * 8 : lane); }
  float acc[NR];
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;
  const int lim = nblk * 8;
  for (int k = 0; k < nug;) {
    const int u = lane + 16 * k;
    if (u >= lim) break;
    if ((FL & 4) && k + 1 < nug && u + 16 < lim) {
      const int us[2] = {u, u + 16};
      const float *xp[2 * NR];
      for (int m = 0; m < 2; ++m) for (int r = 0; r < NR; ++r) xp[m * NR + r] = xb[r] + (k + m) * 512;
      float p[2][NR];
      dn_units<2, NR, FL>(fmt, row, us, xp, p, gr, col, nblk);
      for (int m = 0; m < 2; ++m) for (int r = 0; r < NR; ++r) acc[r] += p[m][r];
      k += 2;
    } else {
      const int us[1] = {u};
      const float *xp[NR];
      for (int r = 0; r < NR; ++r) xp[r] = xb[r] + k * 512;
      float p[1][NR];
      dn_units<1, NR, FL>(fmt, row, us, xp, p, gr, col, nblk);
      for (int r = 0; r < NR; ++r) acc[r] += p[0][r];
      k += 1;
    }
  }
  for (int r = 0; r < NR; ++r) {
    const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
    if (lane == 0 && r < n) part[static_cast<int64_t>(rjs[r]) * hidden + col] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(v)) >> 16);
  }
}
// down for output columns [0, ncols) (ncols multiple of 8; hidden for the whole layer, hidden/4 = 1280 for one EP4 card's slice); full K (inter) from actT.
template <int RMAX, int FL> class IqDnK2;
template <int RMAX, int FL>
inline void down_part(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, const float *actT, uint16_t *part) {
  const int nblk = inter / 256, nug = units_groups(inter);
  const int colgroups = ncols / 8, N = R * topk;
  const size_t nwgs = static_cast<size_t>(N) * colgroups;
  constexpr int kMaxVec = 4752 / 16;  // 8 rows of IQ2_XXS (9 blocks x 66 B) = 4752 B; IQ1_XS 8 rows = 3312 B
  const Luts lt = g_luts;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<sycl::uint4, 1> sw(sycl::range<1>((FL & 1) ? kMaxVec : 1), h);
    h.parallel_for<IqDnK2<RMAX, FL>>(sycl::nd_range<1>(nwgs * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      Grids gr{iqtab::iq1_xs_grid, iqtab::iq2xxs_grid, lt.f1, lt.f2, lt.sm};
      const int64_t wg = static_cast<int64_t>(it.get_group(0));
      sycl::sub_group sg = it.get_sub_group();
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int sgi = static_cast<int>(sg.get_group_linear_id());
      const int s = static_cast<int>(wg / colgroups);
      const int col0 = static_cast<int>(wg % colgroups) * 8, col = col0 + sgi;
      const int e = idx[s];
      if (e < 0) {
        if (lane == 0) part[static_cast<int64_t>(s) * hidden + col] = 0;
        return;
      }
      for (int p = 0; p < s; ++p)
        if (idx[p] == e) return;
      const int fmt = t.dfmt[e];
      const int64_t rowb = static_cast<int64_t>(nblk) * iqd::block_bytes(fmt);
      const uint8_t *row;
      if constexpr (FL & 1) {
        const int nvec = static_cast<int>(8 * rowb / 16);
        const sycl::uint4 *src = reinterpret_cast<const sycl::uint4 *>(t.down[e] + static_cast<int64_t>(col0) * rowb);
        const int lid = static_cast<int>(it.get_local_linear_id());
        for (int i = lid; i < nvec; i += 128) sw[i] = src[i];
        sycl::group_barrier(it.get_group());
        row = reinterpret_cast<const uint8_t *>(&sw[0]) + static_cast<int64_t>(sgi) * rowb;
      } else if constexpr (FL & 32) {
        row = t.down[e];
      } else {
        row = t.down[e] + static_cast<int64_t>(col) * rowb;
      }
      int p = s;
      while (p < N) {
        int rjs[RMAX];
        int n = 0;
        for (; p < N && n < RMAX; ++p)
          if (idx[p] == e) rjs[n++] = p;
        if (n == 0) break;
        dispatch_n<RMAX>(n, [&](auto nr) { dn_run2<decltype(nr)::value, FL>(sg, lane, n, col, nblk, nug, hidden, fmt, row, actT, rjs, gr, part); });
      }
    });
  });
}
// y[row][hidden] for columns [0, ncols): transposes act, down, combine (combine only over the computed columns).
template <int FL>
inline void down_R(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, const float *actT, uint16_t *part) {
  if (R <= 1) down_part<1, FL>(q, R, topk, hidden, inter, ncols, idx, t, actT, part);
  else if (R == 2) down_part<2, FL>(q, R, topk, hidden, inter, ncols, idx, t, actT, part);
  else if (R == 3) down_part<3, FL>(q, R, topk, hidden, inter, ncols, idx, t, actT, part);
  else down_part<4, FL>(q, R, topk, hidden, inter, ncols, idx, t, actT, part);
}
template <int FL>
inline sycl::event down_rows(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, const float *act, float *actT, uint16_t *part,
                             float *y) {
  if constexpr (FL & 8) act_to_T8_rows(q, R * topk, inter, act, actT); else act_to_T_rows(q, R * topk, inter, act, actT);
  down_R<FL>(q, R, topk, hidden, inter, ncols, idx, t, actT, part);
  return iq_combine_rows(q, R, topk, hidden, idx, part, y);  // ncols == hidden: full combine; for a slice the combine over the slice columns is a trivial elementwise kernel (timed separately)
}
}  // namespace c722
