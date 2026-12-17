// c722: NON-EXACT decode-time expert kernels on XMX (s8 dpas), the structure of B-Line's Qwen moe_rows (ESIMD, 256 GRF, one item per 16-column tile, the dot product on the matrix
// engine, scales applied after the dot) applied to the IQ formats (decode16 follows c677's iqk_xmx.cpp prefill kernel). Behind its own switch, never default, NOT bit-identical.
// One work-group of KS ESIMD threads = one (expert slot, 16 output columns); the KS threads split the 32-weight sub-blocks (interleaved) and are summed through SLM.
// Rows that route to the same expert (<= 4) are the 8-row A operand (zero padded), so extra rows cost nothing on the matrix engine.
// Sub-block result per column: acc += (dl*dx) * (float(isum) + delta*float(sum q)); IQ2_XXS: delta = 0.  Activations: c722q::quant_* (int8 + scale + sum per 32).
#pragma once
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "iq_rows_q8.hpp"
namespace c722x {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using c722q::Xq;
struct Tabs { const uint64_t *g1 = nullptr, *g2 = nullptr, *sm = nullptr; };
inline Tabs make_tabs(sycl::queue &q) {
  uint64_t *a = sycl::malloc_device<uint64_t>(1024, q), *b = sycl::malloc_device<uint64_t>(256, q), *c = sycl::malloc_device<uint64_t>(128, q);
  q.memcpy(a, iqtab::iq1_xs_grid, 1024 * 8); q.memcpy(b, iqtab::iq2xxs_grid, 256 * 8); q.memcpy(c, c722::kSignMask, 128 * 8).wait();
  return Tabs{a, b, c};
}
inline thread_local Tabs g_tabs;  // c721: one table set per card, and the TP4 stage threads run concurrently (each sets its own before a launch)
constexpr int KS = 8;  // threads per work-group
// The XMX kernels hold at most 4 (row, pick) entries per expert (one 8-row dpas A tile, rows beyond 4 would be dropped) and the combine sorts at most 8 picks: refuse anything else.
inline void check_shape(int R, int topk) {
  if (R < 1 || R > 4 || topk < 1 || topk > 8) throw std::invalid_argument("c722x: XMX decode kernels support 1 <= R <= 4 rows and topk <= 8");
}

template <int FMT>  // 0 = IQ1_XS (46 B), 1 = IQ2_XXS (66 B)
inline void decode16(const uint8_t *W, int64_t rowbytes, int n0, int b, int ib, esimd::simd<uint32_t, 128> &B, esimd::simd<float, 16> &dl, esimd::simd<float, 16> &dlt,
                     const Tabs &tb) SYCL_ESIMD_FUNCTION {
  constexpr int bb = FMT == 0 ? 46 : 66;
  esimd::simd<uint32_t, 16> col(0, 1);
  esimd::simd<uint32_t, 16> base = (col + static_cast<uint32_t>(n0)) * static_cast<uint32_t>(rowbytes) + static_cast<uint32_t>(b * bb);
  auto g16 = [&](int off) { return esimd::simd<uint32_t, 16>(esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(W), base + static_cast<uint32_t>(off))); };
  auto g8 = [&](int off) { return esimd::simd<uint32_t, 16>(esimd::gather<uint8_t, 16>(reinterpret_cast<const uint8_t *>(W), base + static_cast<uint32_t>(off))); };
  esimd::simd<float, 16> d = esimd::simd<float, 16>(esimd::gather<sycl::half, 16>(reinterpret_cast<const sycl::half *>(W), base));
  if constexpr (FMT == 0) {
    esimd::simd<uint32_t, 16> w = g16(2 + 4 * ib) | (g16(4 + 4 * ib) << 16), qh = g8(34 + ib), nib = (g8(42 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
    dl = (esimd::simd<float, 16>(nib & 7) * 2.f + 1.f) * d;
    dlt = esimd::merge(esimd::simd<float, 16>(-0.125f), esimd::simd<float, 16>(0.125f), (nib & 8) != 0);
    for (int l = 0; l < 4; ++l) {
      esimd::simd<uint32_t, 16> idx = ((w >> (8 * l)) & 255) | (((qh >> (2 * l)) & 3) << 8);
      esimd::simd<uint64_t, 16> g = esimd::gather<uint64_t, 16>(tb.g1, idx * 8);
      auto gv = g.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  } else {
    esimd::simd<uint32_t, 16> a0 = g16(2 + 8 * ib) | (g16(4 + 8 * ib) << 16), a1 = g16(6 + 8 * ib) | (g16(8 + 8 * ib) << 16);
    dl = (d * (esimd::simd<float, 16>(a1 >> 28) + 0.5f)) * 0.25f;
    dlt = 0.f;
    for (int l = 0; l < 4; ++l) {
      esimd::simd<uint32_t, 16> gi = (a0 >> (8 * l)) & 255, si = (a1 >> (7 * l)) & 127;
      esimd::simd<uint64_t, 16> g = esimd::gather<uint64_t, 16>(tb.g2, gi * 8), m = esimd::gather<uint64_t, 16>(tb.sm, si * 8);
      esimd::simd<uint64_t, 16> sg = (g ^ m) + (m & 0x0101010101010101ull);
      auto gv = sg.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  }
}

// one sub-block step for one projection: acc[i] += (dl*dx_i) * (float(c_i) + dlt*xs_i), rows i < n
template <int FMT>
inline void step(const uint8_t *W, int64_t rowbytes, int n0, int s, const esimd::simd<int8_t, 256> &A, const Xq &x, const int *xrow, int n, int nunits,
                 esimd::simd<float, 64> &acc, const Tabs &tb) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 128> B;
  esimd::simd<float, 16> dl, dlt;
  decode16<FMT>(W, rowbytes, n0, s >> 3, s & 7, B, dl, dlt, tb);
  esimd::simd<int8_t, 512> Bb = B.template bit_cast_view<int8_t>();
  esimd::simd<int32_t, 128> c(0);
  c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c, Bb, A);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < n) {
      const int64_t u = static_cast<int64_t>(xrow[i]) * nunits + s;
      esimd::simd<float, 16> t = esimd::simd<float, 16>(c.template select<16, 1>(i * 16)) + dlt * static_cast<float>(x.s[u]);
      auto a = acc.template select<16, 1>(i * 16);
      a = a + (dl * x.d[u]) * t;
    }
  }
}
inline esimd::simd<int8_t, 256> build_A(const Xq &x, const int *xrow, int n, int K, int s) SYCL_ESIMD_FUNCTION {
  esimd::simd<int8_t, 256> A(0);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (i < n) A.template select<32, 1>(i * 32) = esimd::block_load<int8_t, 32>(x.q + static_cast<int64_t>(xrow[i]) * K + s * 32);
  return A;
}

template <int G> class XmxGuK;
template <int G> class XmxDnK;
// gate_up -> act[rj][col] (cols [0, ncols))
inline sycl::event gate_up_x(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, float limit, Xq x, const int *idx, const float *w, const c676::IqTable &t, float *act) {
  check_shape(R, topk);
  const int nsub = hidden / 32, ntile = ncols / 16, N = R * topk;
  const int64_t rowb = static_cast<int64_t>(hidden / 256) * 46;
  const size_t items = static_cast<size_t>(N) * ntile;
  const Tabs tb = g_tabs;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<XmxGuK<0>>(sycl::nd_range<1>(items * KS, KS), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                              [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<KS * 128 * 4>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int s = gid / ntile, n0 = (gid % ntile) * 16;
      const int e = idx[s];
      if (e < 0) { if (lid == 0) esimd::block_store<float, 16>(act + static_cast<int64_t>(s) * inter + n0, esimd::simd<float, 16>(0.f)); return; }
      for (int p = 0; p < s; ++p) if (idx[p] == e) return;
      int rjs[4], xrow[4], n = 0;
      for (int p = s; p < N && n < 4; ++p) if (idx[p] == e) { rjs[n] = p; xrow[n] = p / topk; ++n; }
      esimd::simd<float, 64> ag(0.f), au(0.f);
      for (int sb = lid; sb < nsub; sb += KS) {
        const esimd::simd<int8_t, 256> A = build_A(x, xrow, n, hidden, sb);
        step<0>(t.gate[e], rowb, n0, sb, A, x, xrow, n, nsub, ag, tb);
        step<0>(t.up[e], rowb, n0, sb, A, x, xrow, n, nsub, au, tb);
      }
      esimd::slm_block_store<float, 64>(lid * 512, ag);
      esimd::slm_block_store<float, 64>(lid * 512 + 256, au);
      esimd::barrier();
      if (lid == 0) {
        esimd::simd<float, 64> sg(0.f), su(0.f);
        for (int j = 0; j < KS; ++j) { sg += esimd::slm_block_load<float, 64>(j * 512); su += esimd::slm_block_load<float, 64>(j * 512 + 256); }
        for (int i = 0; i < n; ++i)
          for (int l = 0; l < 16; ++l) act[static_cast<int64_t>(rjs[i]) * inter + n0 + l] = xenithium::kernels::ds41::swiglu_clamped_ref(sg[i * 16 + l], su[i * 16 + l], limit, w[rjs[i]]);
      }
    });
  });
}
// down -> part[rj][col] bf16 bits (cols [0, ncols)); aq = q8 of act rows (c722q::quant_f32 over R*topk rows of inter)
inline void down_x(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, Xq aq, uint16_t *part) {
  check_shape(R, topk);
  const int nsub = inter / 32, ntile = ncols / 16, N = R * topk, nblk = inter / 256;
  const size_t items = static_cast<size_t>(N) * ntile;
  const Tabs tb = g_tabs;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<XmxDnK<0>>(sycl::nd_range<1>(items * KS, KS), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                              [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<KS * 64 * 4>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int s = gid / ntile, n0 = (gid % ntile) * 16;
      const int e = idx[s];
      if (e < 0) { if (lid == 0) esimd::block_store<uint16_t, 16>(part + static_cast<int64_t>(s) * hidden + n0, esimd::simd<uint16_t, 16>(0)); return; }
      for (int p = 0; p < s; ++p) if (idx[p] == e) return;
      int rjs[4], n = 0;
      for (int p = s; p < N && n < 4; ++p) if (idx[p] == e) rjs[n++] = p;
      const int fmt = t.dfmt[e];
      esimd::simd<float, 64> ac(0.f);
      for (int sb = lid; sb < nsub; sb += KS) {
        const esimd::simd<int8_t, 256> A = build_A(aq, rjs, n, inter, sb);
        if (fmt == 0) step<0>(t.down[e], static_cast<int64_t>(nblk) * 46, n0, sb, A, aq, rjs, n, nsub, ac, tb);
        else step<1>(t.down[e], static_cast<int64_t>(nblk) * 66, n0, sb, A, aq, rjs, n, nsub, ac, tb);
      }
      esimd::slm_block_store<float, 64>(lid * 256, ac);
      esimd::barrier();
      if (lid == 0) {
        esimd::simd<float, 64> sa(0.f);
        for (int j = 0; j < KS; ++j) sa += esimd::slm_block_load<float, 64>(j * 256);
        for (int i = 0; i < n; ++i)
          for (int l = 0; l < 16; ++l)
            part[static_cast<int64_t>(rjs[i]) * hidden + n0 + l] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(sa[i * 16 + l])) >> 16);
      }
    });
  });
}
inline sycl::event down_rows_x(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, const float *act, Xq aq, uint16_t *part, float *y) {
  c722q::quant_f32(q, R * topk, inter, act, const_cast<int8_t *>(aq.q), const_cast<float *>(aq.d), const_cast<int *>(aq.s));
  down_x(q, R, topk, hidden, inter, ncols, idx, t, aq, part);
  return c722::iq_combine_rows(q, R, topk, hidden, idx, part, y);
}

// ---- fused variants: the q8 quantisation of the activation rows happens inside the matrix kernels (no quant / transpose launches, no activation scratch) -----------------
inline void quant32(esimd::simd<float, 32> v, esimd::simd<int8_t, 32> &q8, float &d, float &sum) SYCL_ESIMD_FUNCTION {
  const float amax = esimd::hmax<float>(esimd::abs(v));
  if (amax == 0.f) { q8 = 0; d = 0.f; sum = 0.f; return; }
  d = amax / 127.f;
  const float inv = 127.f / amax;
  // c770: round with the hardware rnde (as Qwen's w4a8_rows.hpp / moe_rows_gu.cpp do). The old (v*inv + 1.5*2^23) - 1.5*2^23 was folded by the device
  // compiler to v*inv, so int(t) TRUNCATED toward zero (measured c770: VAR0 routed-sum error 4.7e-2 instead of 2.5e-2 per layer, two planes 2.4e-2 instead of 1e-3).
  const esimd::simd<float, 32> t = esimd::rnde<float, 32>(v * inv);
  esimd::simd<int32_t, 32> qi = t;
  qi = esimd::max<int32_t, 32>(esimd::min<int32_t, 32>(qi, 127), -127);
  q8 = qi;
  sum = static_cast<float>(esimd::reduce<int32_t>(qi, std::plus<>()));
}
template <int FMT>
inline void step2(const uint8_t *W, int64_t rowbytes, int n0, int s, const esimd::simd<int8_t, 256> &A, const float *dxv, const float *xsv, int n, esimd::simd<float, 64> &acc,
                  const Tabs &tb) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 128> B;
  esimd::simd<float, 16> dl, dlt;
  decode16<FMT>(W, rowbytes, n0, s >> 3, s & 7, B, dl, dlt, tb);
  esimd::simd<int8_t, 512> Bb = B.template bit_cast_view<int8_t>();
  esimd::simd<int32_t, 128> c(0);
  c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c, Bb, A);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < n) {
      esimd::simd<float, 16> t = esimd::simd<float, 16>(c.template select<16, 1>(i * 16)) + dlt * xsv[i];
      auto a = acc.template select<16, 1>(i * 16);
      a = a + (dl * dxv[i]) * t;
    }
  }
}
template <int G> class XmxGuFK;
template <int G> class XmxDnFK;
inline sycl::event gate_up_xf(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, float limit, const uint16_t *xbf, const int *idx, const float *w, const c676::IqTable &t,
                              float *act) {
  check_shape(R, topk);
  const int nsub = hidden / 32, ntile = ncols / 16, N = R * topk;
  const int64_t rowb = static_cast<int64_t>(hidden / 256) * 46;
  const size_t items = static_cast<size_t>(N) * ntile;
  const Tabs tb = g_tabs;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<XmxGuFK<0>>(sycl::nd_range<1>(items * KS, KS), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                               [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<KS * 128 * 4>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int s = gid / ntile, n0 = (gid % ntile) * 16;
      const int e = idx[s];
      if (e < 0) { if (lid == 0) esimd::block_store<float, 16>(act + static_cast<int64_t>(s) * inter + n0, esimd::simd<float, 16>(0.f)); return; }
      for (int p = 0; p < s; ++p) if (idx[p] == e) return;
      int rjs[4], xrow[4], n = 0;
      for (int p = s; p < N && n < 4; ++p) if (idx[p] == e) { rjs[n] = p; xrow[n] = p / topk; ++n; }
      esimd::simd<float, 64> ag(0.f), au(0.f);
      for (int sb = lid; sb < nsub; sb += KS) {
        esimd::simd<int8_t, 256> A(0);
        float dxv[4] = {0, 0, 0, 0}, xsv[4] = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (i < n) {
            esimd::simd<uint16_t, 32> bits = esimd::block_load<uint16_t, 32>(xbf + static_cast<int64_t>(xrow[i]) * hidden + sb * 32);
            esimd::simd<uint32_t, 32> w32 = esimd::simd<uint32_t, 32>(bits) << 16;
            esimd::simd<int8_t, 32> q8;
            quant32(w32.template bit_cast_view<float>().read(), q8, dxv[i], xsv[i]);
            A.template select<32, 1>(i * 32) = q8;
          }
        step2<0>(t.gate[e], rowb, n0, sb, A, dxv, xsv, n, ag, tb);
        step2<0>(t.up[e], rowb, n0, sb, A, dxv, xsv, n, au, tb);
      }
      esimd::slm_block_store<float, 64>(lid * 512, ag);
      esimd::slm_block_store<float, 64>(lid * 512 + 256, au);
      esimd::barrier();
      if (lid == 0) {
        esimd::simd<float, 64> sg(0.f), su(0.f);
        for (int j = 0; j < KS; ++j) { sg += esimd::slm_block_load<float, 64>(j * 512); su += esimd::slm_block_load<float, 64>(j * 512 + 256); }
        for (int i = 0; i < n; ++i)
          for (int l = 0; l < 16; ++l) act[static_cast<int64_t>(rjs[i]) * inter + n0 + l] = xenithium::kernels::ds41::swiglu_clamped_ref(sg[i * 16 + l], su[i * 16 + l], limit, w[rjs[i]]);
      }
    });
  });
}
inline void down_xf(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const c676::IqTable &t, const float *act, uint16_t *part) {
  check_shape(R, topk);
  const int nsub = inter / 32, ntile = ncols / 16, N = R * topk, nblk = inter / 256;
  const size_t items = static_cast<size_t>(N) * ntile;
  const Tabs tb = g_tabs;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<XmxDnFK<0>>(sycl::nd_range<1>(items * KS, KS), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                               [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<KS * 64 * 4>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int s = gid / ntile, n0 = (gid % ntile) * 16;
      const int e = idx[s];
      if (e < 0) { if (lid == 0) esimd::block_store<uint16_t, 16>(part + static_cast<int64_t>(s) * hidden + n0, esimd::simd<uint16_t, 16>(0)); return; }
      for (int p = 0; p < s; ++p) if (idx[p] == e) return;
      int rjs[4], n = 0;
      for (int p = s; p < N && n < 4; ++p) if (idx[p] == e) rjs[n++] = p;
      const int fmt = t.dfmt[e];
      esimd::simd<float, 64> ac(0.f);
      for (int sb = lid; sb < nsub; sb += KS) {
        esimd::simd<int8_t, 256> A(0);
        float dxv[4] = {0, 0, 0, 0}, xsv[4] = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (i < n) {
            esimd::simd<int8_t, 32> q8;
            quant32(esimd::block_load<float, 32>(act + static_cast<int64_t>(rjs[i]) * inter + sb * 32), q8, dxv[i], xsv[i]);
            A.template select<32, 1>(i * 32) = q8;
          }
        if (fmt == 0) step2<0>(t.down[e], static_cast<int64_t>(nblk) * 46, n0, sb, A, dxv, xsv, n, ac, tb);
        else step2<1>(t.down[e], static_cast<int64_t>(nblk) * 66, n0, sb, A, dxv, xsv, n, ac, tb);
      }
      esimd::slm_block_store<float, 64>(lid * 256, ac);
      esimd::barrier();
      if (lid == 0) {
        esimd::simd<float, 64> sa(0.f);
        for (int j = 0; j < KS; ++j) sa += esimd::slm_block_load<float, 64>(j * 256);
        for (int i = 0; i < n; ++i)
          for (int l = 0; l < 16; ++l)
            part[static_cast<int64_t>(rjs[i]) * hidden + n0 + l] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(sa[i * 16 + l])) >> 16);
      }
    });
  });
}
inline sycl::event layer_xf(sycl::queue &q, int R, int topk, int hidden, int inter, int ncg, int ncd, float limit, const uint16_t *xbf, const int *idx, const float *w, const c676::IqTable &t,
                            float *act, uint16_t *part, float *y) {
  gate_up_xf(q, R, topk, hidden, inter, ncg, limit, xbf, idx, w, t, act);
  down_xf(q, R, topk, hidden, inter, ncd, idx, t, act, part);
  return c722::iq_combine_rows(q, R, topk, hidden, idx, part, y);
}
}  // namespace c722x
