// c722: tile-contiguous repack of the IQ expert tensors + XMX decode kernels that read it with a few large block loads instead of serial per-column gathers.
// Repack (device, once at load; same bytes, only reordered): rows are grouped in tiles of 16 columns; for each (tile, K block) the 16 blocks are stored field-wise:
//   IQ1_XS (736 B = 16 x 46): d[16] half (32 B) | qs: [ib][col] dword (512 B) | qh: [ib][col] byte (128 B) | sc: [col][4] bytes (64 B)
//   IQ2_XXS (1056 B = 16 x 66): d[16] half (32 B) | a0: [ib][col] dword (512 B) | a1: [ib][col] dword (512 B)
// Tile-block (t, b) starts at ((t * nblk) + b) * 16 * block_bytes. Non-exact (q8 activations, s8 dpas), same math as iq_rows_xmx.hpp; one thread owns whole K blocks
// (block b = lid, lid+KS, ...), prefetches its next block's four block loads before decoding the current one, then the KS threads are summed through SLM.
#pragma once
#include <bit>
#include "iq_rows_xmx.hpp"
namespace c722t {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using c722q::Xq;
using c722x::Tabs;

inline int64_t tile_dst(int fmt, int nblk, int row, int b, int j) {
  const int t = row >> 4, c = row & 15, bb = fmt == 0 ? 46 : 66;
  const int64_t base = (static_cast<int64_t>(t) * nblk + b) * 16 * bb;
  int off;
  if (j < 2) off = c * 2 + j;
  else if (fmt == 0) {
    if (j < 34) { const int q = j - 2; off = 32 + (q >> 2) * 64 + c * 4 + (q & 3); }
    else if (j < 42) off = 544 + (j - 34) * 16 + c;
    else off = 672 + c * 4 + (j - 42);
  } else {
    const int q = j - 2, ib = q >> 3, k = q & 7;
    off = k < 4 ? 32 + ib * 64 + c * 4 + k : 544 + ib * 64 + c * 4 + (k - 4);
  }
  return base + off;
}
// Host repack for the loader: reorders the bytes of one expert tensor while it is read from the file, BEFORE upload (no second copy on the card, no temp buffer on the card).
// dst must be a distinct host buffer of the same size (rows*nblk*block bytes); the loader then uploads dst instead of src.
inline void repack_host(int fmt, int rows, int nblk, const uint8_t *src, uint8_t *dst) {
  const int bb = fmt == 0 ? 46 : 66;
  for (int row = 0; row < rows; ++row)
    for (int b = 0; b < nblk; ++b)
      for (int j = 0; j < bb; ++j) dst[tile_dst(fmt, nblk, row, b, j)] = src[(static_cast<int64_t>(row) * nblk + b) * bb + j];
}
class RepackK;
inline sycl::event repack(sycl::queue &q, int fmt, int rows, int nblk, const uint8_t *src, uint8_t *dst) {
  const int bb = fmt == 0 ? 46 : 66;
  return q.parallel_for<RepackK>(sycl::range<1>(static_cast<size_t>(rows) * nblk * bb), [=](sycl::id<1> id) {
    const int64_t g = static_cast<int64_t>(id[0]);
    const int j = static_cast<int>(g % bb);
    const int64_t rb = g / bb;
    const int b = static_cast<int>(rb % nblk), row = static_cast<int>(rb / nblk);
    dst[tile_dst(fmt, nblk, row, b, j)] = src[g];
  });
}

template <int FMT>
struct Raw {
  esimd::simd<float, 16> d;
  esimd::simd<uint32_t, 128> q0, q1;  // IQ1: q1 unused
  esimd::simd<uint8_t, 128> qh;       // IQ1 only
  esimd::simd<uint8_t, 64> sc;        // IQ1 only
};
template <int FMT>
inline void load_raw(const uint8_t *tb, Raw<FMT> &r) SYCL_ESIMD_FUNCTION {
  r.d = esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(tb)));
  r.q0 = esimd::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(tb + 32));
  if constexpr (FMT == 0) {
    r.qh = esimd::block_load<uint8_t, 128>(tb + 544);
    r.sc = esimd::block_load<uint8_t, 64>(tb + 672);
  } else {
    r.q1 = esimd::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(tb + 544));
  }
}
template <int FMT, int IB>
inline void decode_t(Raw<FMT> &r, esimd::simd<uint32_t, 128> &B, esimd::simd<float, 16> &dl, esimd::simd<float, 16> &dlt, const Tabs &tb) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> w = r.q0.template select<16, 1>(IB * 16);
  if constexpr (FMT == 0) {
    esimd::simd<uint32_t, 16> qh = r.qh.template select<16, 1>(IB * 16), nib = (esimd::simd<uint32_t, 16>(r.sc.template select<16, 4>(IB >> 1)) >> (4 * (IB & 1))) & 15;
    dl = (esimd::simd<float, 16>(nib & 7) * 2.f + 1.f) * r.d;
    dlt = esimd::merge(esimd::simd<float, 16>(-0.125f), esimd::simd<float, 16>(0.125f), (nib & 8) != 0);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      esimd::simd<uint32_t, 16> idx = ((w >> (8 * l)) & 255) | (((qh >> (2 * l)) & 3) << 8);
      esimd::simd<uint64_t, 16> g = esimd::gather<uint64_t, 16>(tb.g1, idx * 8);
      auto gv = g.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  } else {
    esimd::simd<uint32_t, 16> a1 = r.q1.template select<16, 1>(IB * 16);
    dl = (r.d * (esimd::simd<float, 16>(a1 >> 28) + 0.5f)) * 0.25f;
    dlt = 0.f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      esimd::simd<uint32_t, 16> gi = (w >> (8 * l)) & 255, si = (a1 >> (7 * l)) & 127;
      esimd::simd<uint64_t, 16> g = esimd::gather<uint64_t, 16>(tb.g2, gi * 8), m = esimd::gather<uint64_t, 16>(tb.sm, si * 8);
      esimd::simd<uint64_t, 16> sg = (g ^ m) + (m & 0x0101010101010101ull);
      auto gv = sg.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  }
}
// c746 VAR: 0 = one scale per 32 (c722 baseline); 1 = TWO int8 planes per 32 (x ~ q1*d1 + q2*d2, d2 = d1/254: error ~2e-5 of the vector, below bf16's 2e-3) = 15-bit activations on the same int8 dpas;
//           2 = one scale per 128 K values (Qwen W4A8 layout, w4a8_rows.hpp), the sums stay per 32.
// c770 VAR 3 = two int8 planes per 32 with POWER-OF-TWO scales: d1 = 2^(e(amax)-6), d2 = d1/128. The activations here are DeepSeek fp8 fake-quant
//           values (e4m3 times a pow2 scale per 32, then bf16), so plane 1 holds the top four binades EXACTLY (e4m3 has 3 mantissa bits) and plane 2 the
//           next seven; scaling by a power of two is exact. Host emulation on real layers (c770_host_emul.cpp): x relL2 2.8e-6 (VAR 1: 2.1e-5),
//           routed sum 5-7e-4 per layer (VAR 1: 1.4-1.7e-3, VAR 0: 1.9-2.5e-2). Same cost as VAR 1 (two dpas per sub-block).
template <int VAR>
struct QA {  // q8 activation tile of one K block for up to 4 rows: 8 sub-blocks x 32 int8, scale and sum per (row, sub-block)
  esimd::simd<int8_t, 256> row[4];
  float dx[4][8], xs[4][8];
  esimd::simd<int8_t, (VAR == 1 || VAR == 3) ? 256 : 32> row2[4];  // second plane (VAR 1 and 3 only)
  float dx2[(VAR == 1 || VAR == 3) ? 4 : 1][8], xs2[(VAR == 1 || VAR == 3) ? 4 : 1][8];
};
template <class F, int... I>
inline void for_ib_(F &&f, std::integer_sequence<int, I...>) SYCL_ESIMD_FUNCTION { (f(std::integral_constant<int, I>{}), ...); }
// MODE 0: read pre-quantised rows (Xq); 1: quantise the bf16 row inside the kernel; 2: quantise a float row inside the kernel
template <int MODE, int VAR>
inline void fill_qa(QA<VAR> &qa, const Xq &x, const uint16_t *xbf, const float *actf, const int *xrow, int n, int K, int nunits, int b) SYCL_ESIMD_FUNCTION {
  static_assert(MODE != 0 || VAR == 0, "c746: the activation variants need in-kernel quantisation (MODE 1 or 2)");
  // K is a multiple of 256 (checked on the host in gate_up_t / down_t), so a 128-wide amax group never reads past the K tail
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < n) {
      if constexpr (MODE == 0) {
        qa.row[i] = esimd::block_load<int8_t, 256>(x.q + static_cast<int64_t>(xrow[i]) * K + b * 256);
        for_ib_([&](auto ib) {
          constexpr int IB = decltype(ib)::value;
          const int64_t u = static_cast<int64_t>(xrow[i]) * nunits + b * 8 + IB;
          qa.dx[i][IB] = x.d[u];
          qa.xs[i][IB] = static_cast<float>(x.s[u]);
        }, std::make_integer_sequence<int, 8>{});
      } else {
        esimd::simd<float, 256> v;
        if constexpr (MODE == 1) {
          esimd::simd<uint16_t, 256> bits = esimd::block_load<uint16_t, 256>(xbf + static_cast<int64_t>(xrow[i]) * K + b * 256);
          esimd::simd<uint32_t, 256> w32 = esimd::simd<uint32_t, 256>(bits) << 16;
          v = w32.template bit_cast_view<float>().read();
        } else {
          v = esimd::block_load<float, 256>(actf + static_cast<int64_t>(xrow[i]) * K + b * 256);
        }
        if constexpr (VAR == 2) {
#pragma unroll
          for (int g = 0; g < 2; ++g) {
            const esimd::simd<float, 128> vg = v.template select<128, 1>(g * 128);
            const float amax = esimd::hmax<float>(esimd::abs(vg));
            const float d = amax / 127.f, inv = amax == 0.f ? 0.f : 127.f / amax;
            for_ib_([&](auto ib) {
              constexpr int IB = decltype(ib)::value;
              const esimd::simd<float, 32> t = esimd::rnde<float, 32>(v.template select<32, 1>((g * 4 + IB) * 32) * inv);  // c770: rnde, not the folded 1.5*2^23 trick
              esimd::simd<int32_t, 32> qi = t;
              qi = esimd::max<int32_t, 32>(esimd::min<int32_t, 32>(qi, 127), -127);
              qa.row[i].template select<32, 1>((g * 4 + IB) * 32) = esimd::simd<int8_t, 32>(qi);
              qa.dx[i][g * 4 + IB] = d;
              qa.xs[i][g * 4 + IB] = static_cast<float>(esimd::reduce<int32_t>(qi, std::plus<>()));
            }, std::make_integer_sequence<int, 4>{});
          }
        } else if constexpr (VAR == 3) {
          for_ib_([&](auto ib) {
            constexpr int IB = decltype(ib)::value;
            const esimd::simd<float, 32> xv = v.template select<32, 1>(IB * 32);
            const float amax = esimd::hmax<float>(esimd::abs(xv));
            int eb = static_cast<int>((std::bit_cast<uint32_t>(amax) >> 23) & 0xFFu);  // biased exponent of amax
            eb = eb < 20 ? 20 : eb;  // amax < 2^-107 (or 0): keep every scale a normal float; such a unit quantises to zeros anyway
            const float d1 = std::bit_cast<float>(static_cast<uint32_t>(eb - 6) << 23), inv1 = std::bit_cast<float>(static_cast<uint32_t>(260 - eb) << 23);
            const float d2 = std::bit_cast<float>(static_cast<uint32_t>(eb - 13) << 23), inv2 = std::bit_cast<float>(static_cast<uint32_t>(267 - eb) << 23);
            const esimd::simd<float, 32> t = esimd::rnde<float, 32>(xv * inv1);  // exact scaling, then round half to even (rnde)
            esimd::simd<int32_t, 32> q1 = t;
            q1 = esimd::max<int32_t, 32>(esimd::min<int32_t, 32>(q1, 127), -127);
            const esimd::simd<float, 32> r = xv - esimd::simd<float, 32>(q1) * d1;  // exact (both on the d2 grid or finer)
            const esimd::simd<float, 32> t2 = esimd::rnde<float, 32>(r * inv2);
            esimd::simd<int32_t, 32> q2 = t2;
            q2 = esimd::max<int32_t, 32>(esimd::min<int32_t, 32>(q2, 127), -127);
            qa.row[i].template select<32, 1>(IB * 32) = esimd::simd<int8_t, 32>(q1);
            qa.row2[i].template select<32, 1>(IB * 32) = esimd::simd<int8_t, 32>(q2);
            qa.dx[i][IB] = d1;
            qa.xs[i][IB] = static_cast<float>(esimd::reduce<int32_t>(q1, std::plus<>()));
            qa.dx2[i][IB] = d2;
            qa.xs2[i][IB] = static_cast<float>(esimd::reduce<int32_t>(q2, std::plus<>()));
          }, std::make_integer_sequence<int, 8>{});
        } else {
          for_ib_([&](auto ib) {
            constexpr int IB = decltype(ib)::value;
            esimd::simd<int8_t, 32> q8;
            esimd::simd<float, 32> xv = v.template select<32, 1>(IB * 32);
            c722x::quant32(xv, q8, qa.dx[i][IB], qa.xs[i][IB]);
            qa.row[i].template select<32, 1>(IB * 32) = q8;
            if constexpr (VAR == 1) {  // residual plane: r = x - q1*d1 (|r| <= d1/2), quantised with d2 = d1/254
              esimd::simd<float, 32> r = xv - esimd::simd<float, 32>(esimd::simd<int32_t, 32>(q8)) * qa.dx[i][IB];
              const float inv2 = qa.dx[i][IB] == 0.f ? 0.f : 254.f / qa.dx[i][IB];
              const esimd::simd<float, 32> t = esimd::rnde<float, 32>(r * inv2);  // c770: rnde (the residual is in [-d1/2, d1/2] only with true rounding)
              esimd::simd<int32_t, 32> qi = t;
              qi = esimd::max<int32_t, 32>(esimd::min<int32_t, 32>(qi, 127), -127);
              qa.row2[i].template select<32, 1>(IB * 32) = esimd::simd<int8_t, 32>(qi);
              qa.dx2[i][IB] = qa.dx[i][IB] / 254.f;
              qa.xs2[i][IB] = static_cast<float>(esimd::reduce<int32_t>(qi, std::plus<>()));
            }
          }, std::make_integer_sequence<int, 8>{});
        }
      }
    }
  }
}
// one sub-block of one projection: acc += scaled dpas
template <int FMT, int IB, int VAR>
inline void sub_t(Raw<FMT> &r, QA<VAR> &qa, int n, esimd::simd<float, 64> &acc, const Tabs &tb) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 128> B;
  esimd::simd<float, 16> dl, dlt;
  decode_t<FMT, IB>(r, B, dl, dlt, tb);
  esimd::simd<int8_t, 256> A(0);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (i < n) A.template select<32, 1>(i * 32) = qa.row[i].template select<32, 1>(IB * 32);
  esimd::simd<int8_t, 512> Bb = B.template bit_cast_view<int8_t>();
  esimd::simd<int32_t, 128> c(0);
  c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c, Bb, A);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < n) {
      esimd::simd<float, 16> t = esimd::simd<float, 16>(c.template select<16, 1>(i * 16)) + dlt * qa.xs[i][IB];
      auto a = acc.template select<16, 1>(i * 16);
      a = a + (dl * qa.dx[i][IB]) * t;
    }
  }
  if constexpr (VAR == 1 || VAR == 3) {  // second (residual) plane on the same decoded weights
    esimd::simd<int8_t, 256> A2(0);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < n) A2.template select<32, 1>(i * 32) = qa.row2[i].template select<32, 1>(IB * 32);
    esimd::simd<int32_t, 128> c2(0);
    c2 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c2, Bb, A2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < n) {
        esimd::simd<float, 16> t = esimd::simd<float, 16>(c2.template select<16, 1>(i * 16)) + dlt * qa.xs2[i][IB];
        auto a = acc.template select<16, 1>(i * 16);
        a = a + (dl * qa.dx2[i][IB]) * t;
      }
    }
  }
}
template <int FMT, class F, int... I>
inline void for_ib(F &&f, std::integer_sequence<int, I...>) SYCL_ESIMD_FUNCTION { (f(std::integral_constant<int, I>{}), ...); }

// loop over this thread's K blocks for one or two projections. Wg/Wu = tiled tensors (Wu null for down)
template <int FMT, bool TWO, int MODE, int VAR>
inline void run_blocks(const uint8_t *Wg, const uint8_t *Wu, int tile, int nblk, int lid, int KS, const Xq &x, const uint16_t *xbf, const float *actf, const int *xrow, int n, int K,
                       int nunits, esimd::simd<float, 64> &ag, esimd::simd<float, 64> &au, const Tabs &tb) SYCL_ESIMD_FUNCTION {
  constexpr int tbb = 16 * (FMT == 0 ? 46 : 66);
  Raw<FMT> cg, cu, ng, nu;
  int b = lid;
  if (b >= nblk) return;
  load_raw<FMT>(Wg + (static_cast<int64_t>(tile) * nblk + b) * tbb, cg);
  if constexpr (TWO) load_raw<FMT>(Wu + (static_cast<int64_t>(tile) * nblk + b) * tbb, cu);
  for (; b < nblk; b += KS) {
    const int bn = b + KS;
    if (bn < nblk) {  // prefetch the next block of this thread
      load_raw<FMT>(Wg + (static_cast<int64_t>(tile) * nblk + bn) * tbb, ng);
      if constexpr (TWO) load_raw<FMT>(Wu + (static_cast<int64_t>(tile) * nblk + bn) * tbb, nu);
    }
    QA<VAR> qa;
    fill_qa<MODE, VAR>(qa, x, xbf, actf, xrow, n, K, nunits, b);
    for_ib<FMT>([&](auto ib) {
      constexpr int IB = decltype(ib)::value;
      sub_t<FMT, IB, VAR>(cg, qa, n, ag, tb);
      if constexpr (TWO) sub_t<FMT, IB, VAR>(cu, qa, n, au, tb);
    }, std::make_integer_sequence<int, 8>{});
    if (bn < nblk) { cg = ng; if constexpr (TWO) cu = nu; }
  }
}

template <int G, int NT, int MODE, int VAR> class XmxtGuK;
template <int G, int NT, int MODE, int VAR> class XmxtDnK;
// gate_up on tiled tensors (IQ1_XS gate/up). KS = 10 threads (20 blocks, 2 each).
template <int GRF, int KS = 10, int MODE = 0, int VAR = 0>
inline sycl::event gate_up_t(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, float limit, Xq x, const uint16_t *xbf, const int *idx, const float *w,
                             const uint8_t *const *tg, const uint8_t *const *tu, float *act) {
  c722x::check_shape(R, topk);
  if (hidden % 256) throw std::invalid_argument("c746: gate_up_t needs hidden % 256 == 0");
  const int nblk = hidden / 256, nunits = hidden / 32, ntile = ncols / 16, N = R * topk;
  const size_t items = static_cast<size_t>(N) * ntile;
  const Tabs tb = c722x::g_tabs;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<XmxtGuK<GRF, KS, MODE, VAR>>(sycl::nd_range<1>(items * KS, KS), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>},
                                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<KS * 128 * 4>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int s = gid / ntile, tile = gid % ntile, n0 = tile * 16;
      const int e = idx[s];
      if (e < 0) { if (lid == 0) esimd::block_store<float, 16>(act + static_cast<int64_t>(s) * inter + n0, esimd::simd<float, 16>(0.f)); return; }
      for (int p = 0; p < s; ++p) if (idx[p] == e) return;
      int rjs[4], xrow[4], n = 0;
      for (int p = s; p < N && n < 4; ++p) if (idx[p] == e) { rjs[n] = p; xrow[n] = p / topk; ++n; }
      esimd::simd<float, 64> ag(0.f), au(0.f);
      run_blocks<0, true, MODE, VAR>(tg[e], tu[e], tile, nblk, lid, KS, x, xbf, nullptr, xrow, n, hidden, nunits, ag, au, tb);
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
// down on tiled tensors; KS = 9 threads (9 blocks, 1 each); fmt per expert.
template <int GRF, int MODE = 0, int VAR = 0>
inline void down_t(sycl::queue &q, int R, int topk, int hidden, int inter, int ncols, const int *idx, const uint8_t *const *td, const uint8_t *dfmt, Xq aq, const float *actf, uint16_t *part) {
  c722x::check_shape(R, topk);
  constexpr int KS = 9;
  if (inter % 256) throw std::invalid_argument("c746: down_t needs inter % 256 == 0");
  const int nblk = inter / 256, nunits = inter / 32, ntile = ncols / 16, N = R * topk;
  const size_t items = static_cast<size_t>(N) * ntile;
  const Tabs tb = c722x::g_tabs;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<XmxtDnK<GRF, 9, MODE, VAR>>(sycl::nd_range<1>(items * KS, KS), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>},
                                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<KS * 64 * 4>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int s = gid / ntile, tile = gid % ntile, n0 = tile * 16;
      const int e = idx[s];
      if (e < 0) { if (lid == 0) esimd::block_store<uint16_t, 16>(part + static_cast<int64_t>(s) * hidden + n0, esimd::simd<uint16_t, 16>(0)); return; }
      for (int p = 0; p < s; ++p) if (idx[p] == e) return;
      int rjs[4], n = 0;
      for (int p = s; p < N && n < 4; ++p) if (idx[p] == e) rjs[n++] = p;
      esimd::simd<float, 64> ac(0.f), dummy(0.f);
      if (dfmt[e] == 0) run_blocks<0, false, MODE, VAR>(td[e], nullptr, tile, nblk, lid, KS, aq, nullptr, actf, rjs, n, inter, nunits, ac, dummy, tb);
      else run_blocks<1, false, MODE, VAR>(td[e], nullptr, tile, nblk, lid, KS, aq, nullptr, actf, rjs, n, inter, nunits, ac, dummy, tb);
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

// c746: runtime choice of the activation layout (VAR 0 per-32 baseline, 1 two int8 planes, 2 per-128 scale, c770: 3 two planes with pow2 scales), same launch arguments
template <int GRF, int KS, class... A>
inline void gate_up_var(int var, A &&...a) {
  if (var == 1) gate_up_t<GRF, KS, 1, 1>(std::forward<A>(a)...);
  else if (var == 2) gate_up_t<GRF, KS, 1, 2>(std::forward<A>(a)...);
  else if (var == 3) gate_up_t<GRF, KS, 1, 3>(std::forward<A>(a)...);
  else gate_up_t<GRF, KS, 1, 0>(std::forward<A>(a)...);
}
template <int GRF, class... A>
inline void down_var(int var, A &&...a) {
  if (var == 1) down_t<GRF, 2, 1>(std::forward<A>(a)...);
  else if (var == 2) down_t<GRF, 2, 2>(std::forward<A>(a)...);
  else if (var == 3) down_t<GRF, 2, 3>(std::forward<A>(a)...);
  else down_t<GRF, 2, 0>(std::forward<A>(a)...);
}
// c746: spill bytes per work-item of the XMX decode kernels (must be 0), printed at load
template <class KN>
inline size_t spill_of(sycl::queue &q) {
  auto id = sycl::get_kernel_id<KN>();
  auto bnd = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()}, {id});
  return bnd.get_kernel(id).template get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(q.get_device());
}
inline void spill_report(sycl::queue &q) {
  std::printf("c746: XMX spill bytes/item gate_up(KS20,KS10) down: v0 %zu,%zu %zu | v1 %zu,%zu %zu | v2 %zu,%zu %zu | v3 %zu,%zu %zu\n", spill_of<XmxtGuK<256, 20, 1, 0>>(q), spill_of<XmxtGuK<256, 10, 1, 0>>(q), spill_of<XmxtDnK<256, 9, 2, 0>>(q),
              spill_of<XmxtGuK<256, 20, 1, 1>>(q), spill_of<XmxtGuK<256, 10, 1, 1>>(q), spill_of<XmxtDnK<256, 9, 2, 1>>(q), spill_of<XmxtGuK<256, 20, 1, 2>>(q), spill_of<XmxtGuK<256, 10, 1, 2>>(q),
              spill_of<XmxtDnK<256, 9, 2, 2>>(q), spill_of<XmxtGuK<256, 20, 1, 3>>(q), spill_of<XmxtGuK<256, 10, 1, 3>>(q), spill_of<XmxtDnK<256, 9, 2, 3>>(q));
}
class CombineColsK;
// y[row][col] for col < ncols only (an EP4 card combines just its own output slice)
inline sycl::event combine_cols(sycl::queue &q, int R, int topk, int hidden, int ncols, const int *idx, const uint16_t *part, float *y) {
  c722x::check_shape(R, topk);
  return q.parallel_for<CombineColsK>(sycl::range<1>(static_cast<size_t>(R) * ncols), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int row = static_cast<int>(i / ncols), col = static_cast<int>(i % ncols);
    int ord[8];
    const int n = xenithium::kernels::ds41::moe_pick_order(idx + static_cast<int64_t>(row) * topk, topk, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) a += c676::bf_bits_to_f(part[(static_cast<int64_t>(row) * topk + ord[k]) * hidden + col]);
    y[static_cast<int64_t>(row) * hidden + col] = a;
  });
}
// whole layer, no separate quant / transpose launches: 3 launches (gate_up with in-kernel bf16 quant, down with in-kernel act quant, combine)
template <int GRF, int KSG = 10>
inline sycl::event layer_t(sycl::queue &q, int R, int topk, int hidden, int inter, int ncg, int ncd, float limit, const uint16_t *xbf, const int *idx, const float *w,
                           const uint8_t *const *tg, const uint8_t *const *tu, const uint8_t *const *td, const uint8_t *dfmt, float *act, uint16_t *part, float *y) {
  gate_up_t<GRF, KSG, 1>(q, R, topk, hidden, inter, ncg, limit, Xq{nullptr, nullptr, nullptr}, xbf, idx, w, tg, tu, act);
  down_t<GRF, 2>(q, R, topk, hidden, inter, ncd, idx, td, dfmt, Xq{nullptr, nullptr, nullptr}, act, part);
  return combine_cols(q, R, topk, hidden, ncd, idx, part, y);
}
}  // namespace c722t
