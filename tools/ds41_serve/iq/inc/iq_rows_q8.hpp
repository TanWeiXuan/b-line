// c722: NON-EXACT fast multi-row routed-expert decode (q8 activations + int8 dot products), behind its own switch (never default).
// Activations are quantised per 32 values to int8 (+ fp32 scale + int sum), the IQ weight grids (int8 {-1,0,1} for IQ1_XS, signed int8 for IQ2_XXS) are used as int8 directly,
// the 32-weight unit dot is 8 dp4a (integer part exact), then fp32 scale/delta combine (same formulas as c677's q8 path in iqk_body.hpp):
//   IQ1_XS : r = (dl * dx) * (float(sum grid*q) + delta * float(sum q))      IQ2_XXS : r = (db * dx) * float(sum signed_grid*q)
// Lane/unit structure, SLM staging, swiglu, bf16 round and ascending-expert combine are the same as the exact kernels (iq_rows2.hpp). NOT bit-identical to the exact path.
#pragma once
#include <sycl/ext/oneapi/dot_product.hpp>
#include "iq_rows2.hpp"
namespace c722q {
using namespace c722;
inline int dp4(int a, int b, int c) { return sycl::ext::oneapi::dot_acc(a, b, c); }
inline float rne_(float v) { return sycl::rint(v); }  // c823: the 1.5*2^23 trick is folded to v (truncation) by the device compiler

// quantise rows of K values (bf16 bits if BF16 else float) -> q[row][K] int8, d[row][K/32], s[row][K/32] (sum of q)

template <class KN, class T>
inline sycl::event quant_rows(sycl::queue &q, int rows, int K, const T *x, int8_t *xq, float *dx, int *xs) {
  const int nu = K / 32;
  return q.parallel_for<KN>(sycl::range<1>(static_cast<size_t>(rows) * nu), [=](sycl::id<1> id) {
    const int64_t g = static_cast<int64_t>(id[0]);
    float v[32];
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) {
      if constexpr (std::is_same_v<T, uint16_t>) v[j] = c676::bf_bits_to_f(x[g * 32 + j]); else v[j] = x[g * 32 + j];
      const float a = v[j] < 0.f ? -v[j] : v[j];
      amax = a > amax ? a : amax;
    }
    int sum = 0;
    if (amax == 0.f) { dx[g] = 0.f; for (int j = 0; j < 32; ++j) xq[g * 32 + j] = 0; xs[g] = 0; return; }
    dx[g] = amax / 127.f;
    const float inv = 127.f / amax;
    for (int j = 0; j < 32; ++j) {
      int qv = static_cast<int>(rne_(v[j] * inv));
      qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
      xq[g * 32 + j] = static_cast<int8_t>(qv);
      sum += qv;
    }
    xs[g] = sum;
  });
}
class Q8QuantBfK; class Q8QuantFK;
inline sycl::event quant_bf16(sycl::queue &q, int rows, int K, const uint16_t *x, int8_t *xq, float *dx, int *xs) { return quant_rows<Q8QuantBfK, uint16_t>(q, rows, K, x, xq, dx, xs); }
inline sycl::event quant_f32(sycl::queue &q, int rows, int K, const float *x, int8_t *xq, float *dx, int *xs) { return quant_rows<Q8QuantFK, float>(q, rows, K, x, xq, dx, xs); }

struct Xq { const int8_t *q; const float *d; const int *s; };

template <int NR>
inline void ld_x(const Xq &x, const int *rows, int nu_per_row, int u, int (*xw)[8], float *dxr, int *xsr) {
  for (int r = 0; r < NR; ++r) {
    const int64_t uu = static_cast<int64_t>(rows[r]) * nu_per_row + u;
    const sycl::uint4 a = *reinterpret_cast<const sycl::uint4 *>(x.q + uu * 32), b = *reinterpret_cast<const sycl::uint4 *>(x.q + uu * 32 + 16);
    xw[r][0] = static_cast<int>(a.x()); xw[r][1] = static_cast<int>(a.y()); xw[r][2] = static_cast<int>(a.z()); xw[r][3] = static_cast<int>(a.w());
    xw[r][4] = static_cast<int>(b.x()); xw[r][5] = static_cast<int>(b.y()); xw[r][6] = static_cast<int>(b.z()); xw[r][7] = static_cast<int>(b.w());
    dxr[r] = x.d[uu]; xsr[r] = x.s[uu];
  }
}

template <int NR>
inline void gu_run_q(sycl::sub_group sg, int lane, int n, int col, int nblk, int nunits, int inter, int topk, float limit, const uint8_t *rg, const uint8_t *ru, const Xq &x,
                     const float *w, const int *rjs_in, const c722::Grids &gr, float *act) {
  int rjs[NR], rows[NR];
  for (int r = 0; r < NR; ++r) { rjs[r] = rjs_in[r < n ? r : 0]; rows[r] = rjs[r] / topk; }
  float pg[NR], pu[NR];
  for (int r = 0; r < NR; ++r) { pg[r] = 0.f; pu[r] = 0.f; }
  const int lim = nblk * 8;
  for (int u = lane; u < lim; u += 16) {
    const U1 ug = u1_prep<1>(rg + static_cast<int64_t>(u >> 3) * iqd::kBytesIq1xs, u & 7);
    const U1 uu = u1_prep<1>(ru + static_cast<int64_t>(u >> 3) * iqd::kBytesIq1xs, u & 7);
    int xw[NR][8], xs[NR];
    float dxr[NR];
    ld_x<NR>(x, rows, nunits, u, xw, dxr, xs);
    int ig[NR], iu[NR];
    for (int r = 0; r < NR; ++r) { ig[r] = 0; iu[r] = 0; }
    for (int l = 0; l < 4; ++l) {
      const uint64_t gg = gr.g1[((ug.qsw >> (8 * l)) & 0xff) | (((ug.qh >> (2 * l)) & 3) << 8)];
      const uint64_t gu = gr.g1[((uu.qsw >> (8 * l)) & 0xff) | (((uu.qh >> (2 * l)) & 3) << 8)];
      const int glo = static_cast<int>(static_cast<uint32_t>(gg)), ghi = static_cast<int>(static_cast<uint32_t>(gg >> 32));
      const int ulo = static_cast<int>(static_cast<uint32_t>(gu)), uhi = static_cast<int>(static_cast<uint32_t>(gu >> 32));
      for (int r = 0; r < NR; ++r) {
        ig[r] = dp4(ghi, xw[r][2 * l + 1], dp4(glo, xw[r][2 * l], ig[r]));
        iu[r] = dp4(uhi, xw[r][2 * l + 1], dp4(ulo, xw[r][2 * l], iu[r]));
      }
    }
    for (int r = 0; r < NR; ++r) {
      pg[r] += (ug.dl * dxr[r]) * (static_cast<float>(ig[r]) + ug.delta * static_cast<float>(xs[r]));
      pu[r] += (uu.dl * dxr[r]) * (static_cast<float>(iu[r]) + uu.delta * static_cast<float>(xs[r]));
    }
  }
  for (int r = 0; r < NR; ++r) {
    const float g = sycl::reduce_over_group(sg, pg[r], sycl::plus<float>());
    const float u = sycl::reduce_over_group(sg, pu[r], sycl::plus<float>());
    if (lane == 0 && r < n) act[static_cast<int64_t>(rjs[r]) * inter + col] = xenithium::kernels::ds41::swiglu_clamped_ref(g, u, limit, w[rjs[r]]);
  }
}
template <int RMAX> class IqGuQK;
template <int RMAX>
inline sycl::event gate_up_q(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, float limit, Xq x, const int *idx, const float *w, const c676::IqTable &t, float *act) {
  const int nblk = hidden / 256, nunits = hidden / 32;
  const int64_t rowb = static_cast<int64_t>(nblk) * iqd::kBytesIq1xs;
  const int colgroups = ncols / 8, N = R * topk;
  const size_t nwgs = static_cast<size_t>(N) * colgroups;
  const int nvec = static_cast<int>(8 * rowb / 16);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<sycl::uint4, 1> sw(sycl::range<1>(2 * nvec), h);
    h.parallel_for<IqGuQK<RMAX>>(sycl::nd_range<1>(nwgs * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      c722::Grids gr{iqtab::iq1_xs_grid, iqtab::iq2xxs_grid};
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
      const sycl::uint4 *gs4 = reinterpret_cast<const sycl::uint4 *>(t.gate[e] + static_cast<int64_t>(col0) * rowb);
      const sycl::uint4 *us4 = reinterpret_cast<const sycl::uint4 *>(t.up[e] + static_cast<int64_t>(col0) * rowb);
      const int lid = static_cast<int>(it.get_local_linear_id());
      for (int i = lid; i < nvec; i += 128) { sw[i] = gs4[i]; sw[nvec + i] = us4[i]; }
      sycl::group_barrier(it.get_group());
      const uint8_t *base = reinterpret_cast<const uint8_t *>(&sw[0]);
      const uint8_t *rg = base + static_cast<int64_t>(sgi) * rowb, *ru = base + static_cast<int64_t>(nvec) * 16 + static_cast<int64_t>(sgi) * rowb;
      int p = s;
      while (p < N) {
        int rjs[RMAX];
        int n = 0;
        for (; p < N && n < RMAX; ++p)
          if (idx[p] == e) rjs[n++] = p;
        if (n == 0) break;
        dispatch_n<RMAX>(n, [&](auto nr) { gu_run_q<decltype(nr)::value>(sg, lane, n, col, nblk, nunits, inter, topk, limit, rg, ru, x, w, rjs, gr, act); });
      }
    });
  });
}
inline sycl::event gate_up_qR(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, float limit, Xq x, const int *idx, const float *w, const c676::IqTable &t, float *act) {
  if (R <= 1) return gate_up_q<1>(q, R, topk, hidden, inter, ncols, limit, x, idx, w, t, act);
  if (R == 2) return gate_up_q<2>(q, R, topk, hidden, inter, ncols, limit, x, idx, w, t, act);
  if (R == 3) return gate_up_q<3>(q, R, topk, hidden, inter, ncols, limit, x, idx, w, t, act);
  return gate_up_q<4>(q, R, topk, hidden, inter, ncols, limit, x, idx, w, t, act);
}

template <int NR>
inline void dn_run_q(sycl::sub_group sg, int lane, int n, int col, int nblk, int nunits, int hidden, int fmt, const uint8_t *row, const Xq &x, const int *rjs_in, const c722::Grids &gr,
                     uint16_t *part) {
  int rjs[NR];
  for (int r = 0; r < NR; ++r) rjs[r] = rjs_in[r < n ? r : 0];
  float acc[NR];
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;
  const int lim = nblk * 8, bb = iqd::block_bytes(fmt);
  for (int u = lane; u < lim; u += 16) {
    int xw[NR][8], xs[NR];
    float dxr[NR];
    ld_x<NR>(x, rjs, nunits, u, xw, dxr, xs);
    int ia[NR];
    for (int r = 0; r < NR; ++r) ia[r] = 0;
    if (fmt == iqd::kIq1xs) {
      const U1 uu = u1_prep<1>(row + static_cast<int64_t>(u >> 3) * bb, u & 7);
      for (int l = 0; l < 4; ++l) {
        const uint64_t gg = gr.g1[((uu.qsw >> (8 * l)) & 0xff) | (((uu.qh >> (2 * l)) & 3) << 8)];
        const int lo = static_cast<int>(static_cast<uint32_t>(gg)), hi = static_cast<int>(static_cast<uint32_t>(gg >> 32));
        for (int r = 0; r < NR; ++r) ia[r] = dp4(hi, xw[r][2 * l + 1], dp4(lo, xw[r][2 * l], ia[r]));
      }
      for (int r = 0; r < NR; ++r) acc[r] += (uu.dl * dxr[r]) * (static_cast<float>(ia[r]) + uu.delta * static_cast<float>(xs[r]));
    } else {
      const U2 uu = u2_prep<1>(row + static_cast<int64_t>(u >> 3) * bb, u & 7);
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = gr.g2[(uu.a0 >> (8 * l)) & 0xff];
        const uint64_t m = kSignMask[(uu.a1 >> (7 * l)) & 127];
        const uint64_t sg8 = (g ^ m) + (m & 0x0101010101010101ull);
        const int lo = static_cast<int>(static_cast<uint32_t>(sg8)), hi = static_cast<int>(static_cast<uint32_t>(sg8 >> 32));
        for (int r = 0; r < NR; ++r) ia[r] = dp4(hi, xw[r][2 * l + 1], dp4(lo, xw[r][2 * l], ia[r]));
      }
      for (int r = 0; r < NR; ++r) acc[r] += (uu.db * dxr[r]) * static_cast<float>(ia[r]);
    }
  }
  for (int r = 0; r < NR; ++r) {
    const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
    if (lane == 0 && r < n) part[static_cast<int64_t>(rjs[r]) * hidden + col] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(v)) >> 16);
  }
}
template <int RMAX> class IqDnQK;
template <int RMAX>
inline void down_q(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, Xq x, uint16_t *part) {
  const int nblk = inter / 256, nunits = inter / 32;
  const int colgroups = ncols / 8, N = R * topk;
  const size_t nwgs = static_cast<size_t>(N) * colgroups;
  constexpr int kMaxVec = 4752 / 16;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<sycl::uint4, 1> sw(sycl::range<1>(kMaxVec), h);
    h.parallel_for<IqDnQK<RMAX>>(sycl::nd_range<1>(nwgs * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      c722::Grids gr{iqtab::iq1_xs_grid, iqtab::iq2xxs_grid};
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
      const int nvec = static_cast<int>(8 * rowb / 16);
      const sycl::uint4 *src = reinterpret_cast<const sycl::uint4 *>(t.down[e] + static_cast<int64_t>(col0) * rowb);
      const int lid = static_cast<int>(it.get_local_linear_id());
      for (int i = lid; i < nvec; i += 128) sw[i] = src[i];
      sycl::group_barrier(it.get_group());
      const uint8_t *row = reinterpret_cast<const uint8_t *>(&sw[0]) + static_cast<int64_t>(sgi) * rowb;
      int p = s;
      while (p < N) {
        int rjs[RMAX];
        int n = 0;
        for (; p < N && n < RMAX; ++p)
          if (idx[p] == e) rjs[n++] = p;
        if (n == 0) break;
        dispatch_n<RMAX>(n, [&](auto nr) { dn_run_q<decltype(nr)::value>(sg, lane, n, col, nblk, nunits, hidden, fmt, row, x, rjs, gr, part); });
      }
    });
  });
}
inline sycl::event down_rows_q(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, const float *act, Xq aq, uint16_t *part, float *y) {
  quant_f32(q, R * topk, inter, act, const_cast<int8_t *>(aq.q), const_cast<float *>(aq.d), const_cast<int *>(aq.s));
  if (R <= 1) down_q<1>(q, R, topk, hidden, inter, ncols, idx, t, aq, part);
  else if (R == 2) down_q<2>(q, R, topk, hidden, inter, ncols, idx, t, aq, part);
  else if (R == 3) down_q<3>(q, R, topk, hidden, inter, ncols, idx, t, aq, part);
  else down_q<4>(q, R, topk, hidden, inter, ncols, idx, t, aq, part);
  return iq_combine_rows(q, R, topk, hidden, idx, part, y);
}
}  // namespace c722q
