// Xenithium - ds41 compact-expert prefill GEMM on XMX. See iqk_xmx.hpp. Own TU: needs 256 GRF (-doubleGRF at link). Our port on Xenithium (Niluthon, Apache-2.0).
#include <sycl/ext/intel/esimd.hpp>
#include "ds41/id_range_guard.hpp"
#include <cstdlib>
#include <stdexcept>
#include "ds41/iqk_xmx.hpp"

namespace xenithium::kernels::ds41 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
namespace {
constexpr int kMB = 32;  // activation rows per thread (4 dpas row blocks)
template <int FMT> class IqXmx;

// Decode sub-block ib of block b for the 16 columns n0..n0+15 into the VNNI B tile (dword j of column c at j*16 + c) and the per-column dl / delta.
template <int FMT>
inline void decode16(const uint8_t *W, int64_t rowbytes, int n0, int b, int ib, esimd::simd<uint32_t, 128> &B, esimd::simd<float, 16> &dl, esimd::simd<float, 16> &dlt) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> col(0, 1);
  esimd::simd<uint32_t, 16> base = (col + static_cast<uint32_t>(n0)) * static_cast<uint32_t>(rowbytes) + static_cast<uint32_t>(b * kIqBlockBytes[FMT]);  // byte offsets < 4 GiB per matrix
  // scalar-pointer gathers: byte offsets from W
  auto g16 = [&](int off) {
    esimd::simd<uint32_t, 16> o = base + static_cast<uint32_t>(off);
    return esimd::simd<uint32_t, 16>(esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(W), o));
  };
  auto g8 = [&](int off) {
    esimd::simd<uint32_t, 16> o = base + static_cast<uint32_t>(off);
    return esimd::simd<uint32_t, 16>(esimd::gather<uint8_t, 16>(reinterpret_cast<const uint8_t *>(W), o));
  };
  esimd::simd<uint32_t, 16> idx[4];
  const uint64_t *grid;
  if constexpr (FMT == kIqXs || FMT == kIqS) {
    esimd::simd<uint32_t, 16> w16a = g16(2 + 4 * ib), w16b = g16(4 + 4 * ib), w = w16a | (w16b << 16);
    esimd::simd<float, 16> d = esimd::simd<float, 16>(esimd::gather<sycl::half, 16>(reinterpret_cast<const sycl::half *>(W), base));
    esimd::simd<uint32_t, 16> qh, nib;
    if constexpr (FMT == kIqXs) {
      qh = g8(34 + ib);
      nib = (g8(42 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
      dl = esimd::simd<float, 16>(nib & 7) * 2.f + 1.f;  // (2*(nib&7)+1) exact small int
      dl = dl * d;
      dlt = esimd::merge(esimd::simd<float, 16>(-kIq1Delta), esimd::simd<float, 16>(kIq1Delta), (nib & 8) != 0);
      for (int l = 0; l < 4; ++l) idx[l] = ((w >> (8 * l)) & 255) | (((qh >> (2 * l)) & 3) << 8);
      grid = iqtab::iq1_xs_grid;
    } else {
      qh = g16(34 + 2 * ib);
      esimd::simd<float, 16> sc = esimd::simd<float, 16>(((qh >> 12) & 7) * 2 + 1);
      dl = d * sc;
      dlt = esimd::merge(esimd::simd<float, 16>(-kIq1Delta), esimd::simd<float, 16>(kIq1Delta), (qh & 0x8000) != 0);
      for (int l = 0; l < 4; ++l) idx[l] = ((w >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8);
      grid = iqtab::iq1s_grid;
    }
    for (int l = 0; l < 4; ++l) {
      esimd::simd<uint64_t, 16> g = esimd::gather<uint64_t, 16>(grid, idx[l] * 8);
      auto gv = g.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  } else {  // IQ2_XXS: signed grid
    esimd::simd<uint32_t, 16> p0 = g16(2 + 8 * ib), p1 = g16(4 + 8 * ib), p2 = g16(6 + 8 * ib), p3 = g16(8 + 8 * ib), a0 = p0 | (p1 << 16), a1 = p2 | (p3 << 16);
    esimd::simd<float, 16> d = esimd::simd<float, 16>(esimd::gather<sycl::half, 16>(reinterpret_cast<const sycl::half *>(W), base));
    // db = d * (0.5 + s) * 0.25 (same op order as the scalar code)
    dl = (d * (esimd::simd<float, 16>(a1 >> 28) + 0.5f)) * 0.25f;
    dlt = 0.f;
    for (int l = 0; l < 4; ++l) {
      esimd::simd<uint32_t, 16> gi = (a0 >> (8 * l)) & 255, si = (a1 >> (7 * l)) & 127;
      esimd::simd<uint64_t, 16> g = esimd::gather<uint64_t, 16>(iqtab::iq2xxs_grid, gi * 8);
      esimd::simd<uint64_t, 16> m = esimd::gather<uint64_t, 16>(iq_mask64.v, si * 8);
      esimd::simd<uint64_t, 16> sg = (g ^ m) + (m & 0x0101010101010101ull);
      auto gv = sg.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  }
}
}  // namespace

template <int FMT>
static sycl::event launch(sycl::queue &q, int M, int N, int nb, const IqXP &x, const uint8_t *W, float *y) {
  const int nsub = nb * 8;
  const int64_t rowbytes = static_cast<int64_t>(nb) * kIqBlockBytes[FMT];
  const size_t items = static_cast<size_t>(M / kMB) * (N / 16);
  constexpr int kWg = 4;
  const IqXP xi = x;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<IqXmx<FMT>>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0));
      if (static_cast<size_t>(gid) >= items) return;
      const int ntiles = N / 16;
      const int mt = gid / ntiles, nt = gid % ntiles, m0 = mt * kMB, n0 = nt * 16;
      esimd::simd<float, kMB * 16> acc(0.f);
      for (int s = 0; s < nsub; ++s) {
        esimd::simd<uint32_t, 128> B;
        esimd::simd<float, 16> dl, dlt;
        decode16<FMT>(W, rowbytes, n0, s >> 3, s & 7, B, dl, dlt);
        esimd::simd<int8_t, 512> Bb = B.template bit_cast_view<int8_t>();
        const esimd::simd<float, kMB> dxv = esimd::block_load<float, kMB>(xi.d + static_cast<int64_t>(s) * M + m0);
        esimd::simd<float, kMB> gsv;
        if constexpr (FMT != kIqXxs) gsv = esimd::block_load<float, kMB>(xi.gs + static_cast<int64_t>(s) * M + m0);
#pragma unroll
        for (int r = 0; r < kMB / 8; ++r) {
          const esimd::simd<int8_t, 256> A = esimd::block_load<int8_t, 256>(xi.q + (static_cast<int64_t>(m0 / 8 + r) * nsub + s) * 256);
          esimd::simd<int32_t, 128> c(0);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c, Bb, A);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            esimd::simd<float, 16> t = esimd::simd<float, 16>(c.template select<16, 1>(i * 16));
            if constexpr (FMT != kIqXxs) t = t + dlt * static_cast<float>(gsv[r * 8 + i]);
            auto a = acc.template select<16, 1>((r * 8 + i) * 16);
            a = a + (dl * static_cast<float>(dxv[r * 8 + i])) * t;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kMB; ++r) esimd::block_store<float, 16>(y + static_cast<int64_t>(m0 + r) * N + n0, acc.template select<16, 1>(r * 16));
    });
  });
}

sycl::event iq_gemm_q8_xmx(sycl::queue &q, int fmt, int M, int N, int nb, const IqXP &x, const uint8_t *W, float *y) {
  if (fmt == kIqXs) return launch<kIqXs>(q, M, N, nb, x, W, y);
  if (fmt == kIqS) return launch<kIqS>(q, M, N, nb, x, W, y);
  if (fmt == kIqXxs) return launch<kIqXxs>(q, M, N, nb, x, W, y);
  throw std::runtime_error("iq_gemm_q8_xmx: IQ1_M is not supported (use the decode path)");
}

// ======================================================================================================================================================
// Grouped MoE prefill
// ======================================================================================================================================================
struct IqPrefillBufs {
  sycl::queue *q = nullptr;
  int hidden = 0, inter = 0, topk = 0, E = 0, max_tokens = 0, S = 0, ntile = 0;  // S = max padded slots (multiple of 32)
  int32_t *cnt = nullptr, *off = nullptr, *cursor = nullptr, *src = nullptr, *inv = nullptr, *tile_e = nullptr, *total = nullptr;
  int8_t *xq = nullptr, *aq = nullptr;
  float *xd = nullptr, *xg = nullptr, *ad = nullptr, *ag = nullptr, *yslot = nullptr;
  int64_t bytes = 0;
};
IqPrefillBufs *iq_prefill_create(sycl::queue &q, int hidden, int inter, int topk, int E, int max_tokens) {
  auto *b = new IqPrefillBufs;
  b->q = &q; b->hidden = hidden; b->inter = inter; b->topk = topk; b->E = E; b->max_tokens = max_tokens;
  const int64_t pairs = static_cast<int64_t>(max_tokens) * topk;
  b->S = static_cast<int>((pairs + 32LL * std::min<int64_t>(E, pairs) + 31) / 32 * 32);
  b->ntile = b->S / 32;
  auto dev = [&](auto *&p, int64_t n) { using T = std::remove_reference_t<decltype(*p)>; p = sycl::malloc_device<T>(static_cast<size_t>(n), q); if (!p) throw std::runtime_error("iq_prefill_create: out of device memory"); b->bytes += n * static_cast<int64_t>(sizeof(T)); };
  dev(b->cnt, E); dev(b->off, E); dev(b->cursor, E); dev(b->src, b->S); dev(b->inv, pairs); dev(b->tile_e, b->ntile); dev(b->total, 1);
  dev(b->xq, static_cast<int64_t>(b->S) * hidden); dev(b->xd, static_cast<int64_t>(b->S) * hidden / 32); dev(b->xg, static_cast<int64_t>(b->S) * hidden / 32);
  dev(b->aq, static_cast<int64_t>(b->S) * inter); dev(b->ad, static_cast<int64_t>(b->S) * inter / 32); dev(b->ag, static_cast<int64_t>(b->S) * inter / 32);
  dev(b->yslot, static_cast<int64_t>(b->S) * hidden);
  return b;
}
void iq_prefill_destroy(IqPrefillBufs *b) {
  if (!b) return;
  for (void *p : {(void *)b->cnt, (void *)b->off, (void *)b->cursor, (void *)b->src, (void *)b->inv, (void *)b->tile_e, (void *)b->total, (void *)b->xq, (void *)b->aq, (void *)b->xd, (void *)b->xg, (void *)b->ad, (void *)b->ag, (void *)b->yslot})
    if (p) sycl::free(p, *b->q);
  delete b;
}
int64_t iq_prefill_scratch_bytes(const IqPrefillBufs *b) { return b->bytes; }
IqPrefillDebug iq_prefill_debug(const IqPrefillBufs *b) { return IqPrefillDebug{b->S, b->ntile, b->src, b->inv, b->tile_e, b->cnt, b->off, b->cursor, b->aq, b->ad, b->ag, b->yslot}; }

namespace {
class PfScan; class PfGather; class PfGateUp; class PfDown; class PfCombine;

inline esimd::simd<float, 32> bf16r(esimd::simd<float, 32> f) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 32> u = f.template bit_cast_view<uint32_t>();
  u = u + 0x7fffu + ((u >> 16) & 1u);
  u = u & 0xffff0000u;
  return u.template bit_cast_view<float>();
}
inline esimd::simd<float, 16> bf16r16(esimd::simd<float, 16> f) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> u = f.template bit_cast_view<uint32_t>();
  u = u + 0x7fffu + ((u >> 16) & 1u);
  u = u & 0xffff0000u;
  return u.template bit_cast_view<float>();
}

// accumulate one 16-column tile over all sub-blocks of a K range: acc[32 rows][16] (+= (dl*dx)*(isum + delta*gs)), A from the XP arrays with row stride Mstr
template <int FMT>
inline void tile_acc(const uint8_t *W, int64_t rowbytes, int n0, int nsub, const IqXP &x, int Mstr, int m0, esimd::simd<float, kMB * 16> &acc) SYCL_ESIMD_FUNCTION {
  for (int s = 0; s < nsub; ++s) {
    esimd::simd<uint32_t, 128> B;
    esimd::simd<float, 16> dl, dlt;
    decode16<FMT>(W, rowbytes, n0, s >> 3, s & 7, B, dl, dlt);
    const esimd::simd<int8_t, 512> Bb = B.template bit_cast_view<int8_t>();
    const esimd::simd<float, kMB> dxv = esimd::block_load<float, kMB>(x.d + static_cast<int64_t>(s) * Mstr + m0);
    esimd::simd<float, kMB> gsv;
    if constexpr (FMT != kIqXxs) gsv = esimd::block_load<float, kMB>(x.gs + static_cast<int64_t>(s) * Mstr + m0);
#pragma unroll
    for (int r = 0; r < kMB / 8; ++r) {
      const esimd::simd<int8_t, 256> A = esimd::block_load<int8_t, 256>(x.q + (static_cast<int64_t>(m0 / 8 + r) * nsub + s) * 256);
      esimd::simd<int32_t, 128> c(0);
      c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c, Bb, A);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        esimd::simd<float, 16> t = esimd::simd<float, 16>(c.template select<16, 1>(i * 16));
        if constexpr (FMT != kIqXxs) t = t + dlt * static_cast<float>(gsv[r * 8 + i]);
        auto a = acc.template select<16, 1>((r * 8 + i) * 16);
        a = a + (dl * static_cast<float>(dxv[r * 8 + i])) * t;
      }
    }
  }
}
inline void tile_acc_rt(int fmt, const uint8_t *W, int64_t rowbytes, int n0, int nsub, const IqXP &x, int Mstr, int m0, esimd::simd<float, kMB * 16> &acc) SYCL_ESIMD_FUNCTION {
  if (fmt == kIqXs) tile_acc<kIqXs>(W, rowbytes, n0, nsub, x, Mstr, m0, acc);
  else if (fmt == kIqS) tile_acc<kIqS>(W, rowbytes, n0, nsub, x, Mstr, m0, acc);
  else tile_acc<kIqXxs>(W, rowbytes, n0, nsub, x, Mstr, m0, acc);
}
}  // namespace

sycl::event iq_moe_prefill(sycl::queue &q, IqPrefillBufs *b, int T, const IqQ8 &x, const int *idx, const float *weight, const IqExpertTable &tab, float limit, float *y) {
  if (T < 1 || T > b->max_tokens) throw std::runtime_error("iq_moe_prefill: T outside 1 .. max_tokens");
  const int H = b->hidden, I = b->inter, TK = b->topk, E = b->E, S = b->S;
  const int64_t pairs = static_cast<int64_t>(T) * TK;
  const int nsub_h = H / 32, nsub_i = I / 32;
  IqPrefillBufs bb = *b;  // by value into kernels
  const IqQ8 xin = x;
  q.memset(bb.cnt, 0, E * 4); q.memset(bb.cursor, 0, E * 4); q.memset(bb.src, 0xff, static_cast<size_t>(S) * 4); q.memset(bb.tile_e, 0xff, static_cast<size_t>(b->ntile) * 4);
  // counting sort by expert, serial in one work-item (deterministic slot order; ~12K pairs per 2048-token chunk, a few ms)
  q.single_task<PfScan>([=]() {
    for (int64_t i = 0; i < pairs; ++i) {
      const int e = idx[i];
      if (e >= 0) bb.cnt[e] += 1;
    }
    int run = 0;
    for (int e = 0; e < E; ++e) {
      bb.off[e] = run;
      const int pad = (bb.cnt[e] + 31) / 32 * 32;
      for (int t = run / 32; t < (run + pad) / 32; ++t) bb.tile_e[t] = e;
      run += pad;
    }
    bb.total[0] = run;
    for (int64_t i = 0; i < pairs; ++i) {
      const int e = idx[i];
      if (e < 0) { bb.inv[i] = -1; continue; }
      const int slot = bb.off[e] + bb.cursor[e]++;
      bb.src[slot] = static_cast<int>(i);
      bb.inv[i] = slot;
    }
  });
  // gather the sorted rows into the XP layout (zero rows for padding)
  q.parallel_for<PfGather>(sycl::range<2>(static_cast<size_t>(S), static_cast<size_t>(nsub_h)), [=](sycl::id<2> id) {
    const int slot = static_cast<int>(id[0]), sb = static_cast<int>(id[1]);
    const int i = bb.src[slot];
    int8_t *dq = bb.xq + ((static_cast<int64_t>(slot / 8) * nsub_h + sb) * 8 + (slot % 8)) * 32;
    if (i < 0) {
      for (int j = 0; j < 32; ++j) dq[j] = 0;
      bb.xd[static_cast<int64_t>(sb) * S + slot] = 0.f; bb.xg[static_cast<int64_t>(sb) * S + slot] = 0.f;
      return;
    }
    const int tok = i / TK;
    const int8_t *sq = xin.q + (static_cast<int64_t>(tok) * nsub_h + sb) * 32;
    for (int j = 0; j < 32; ++j) dq[j] = sq[j];
    bb.xd[static_cast<int64_t>(sb) * S + slot] = xin.d[static_cast<int64_t>(tok) * nsub_h + sb];
    const int16_t *g = xin.gs + (static_cast<int64_t>(tok) * nsub_h + sb) * 4;
    bb.xg[static_cast<int64_t>(sb) * S + slot] = static_cast<float>(g[0] + g[1] + g[2] + g[3]);
  });
  // gate_up: thread = (32-row tile, 32 inter columns); epilogue = bf16-rounded SwiGLU product, q8 block of 32 columns into the XP layout of the down input
  {
    const size_t items = static_cast<size_t>(b->ntile) * (I / 32);
    constexpr int kWg = 4;
    q.submit([&](sycl::handler &h) {
      h.parallel_for<PfGateUp>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_id(0));
        if (static_cast<size_t>(gid) >= items) return;
        const int nct = I / 32, mt = gid / nct, ct = gid % nct, m0 = mt * kMB;
        const int e = bb.tile_e[mt];
        if (e < 0) return;
        const int fmt = tab.gu_fmt[e];
        const int64_t rb = static_cast<int64_t>(nsub_h / 8) * kIqBlockBytes[fmt];
        const uint8_t *W = tab.gu[e];
        const IqXP xp{bb.xq, bb.xd, bb.xg};
        esimd::simd<float, kMB * 16> g0(0.f), g1(0.f), u0(0.f), u1(0.f);
        tile_acc_rt(fmt, W, rb, ct * 32, nsub_h, xp, S, m0, g0);
        tile_acc_rt(fmt, W, rb, ct * 32 + 16, nsub_h, xp, S, m0, g1);
        tile_acc_rt(fmt, W + static_cast<int64_t>(I) * rb, rb, ct * 32, nsub_h, xp, S, m0, u0);
        tile_acc_rt(fmt, W + static_cast<int64_t>(I) * rb, rb, ct * 32 + 16, nsub_h, xp, S, m0, u1);
#pragma unroll
        for (int r = 0; r < kMB; ++r) {
          const int slot = m0 + r, i = bb.src[slot];
          esimd::simd<float, 32> g, u;
          g.template select<16, 1>(0) = g0.template select<16, 1>(r * 16); g.template select<16, 1>(16) = g1.template select<16, 1>(r * 16);
          u.template select<16, 1>(0) = u0.template select<16, 1>(r * 16); u.template select<16, 1>(16) = u1.template select<16, 1>(r * 16);
          esimd::simd<float, 32> a(0.f);
          if (i >= 0) {
            g = bf16r(g); u = bf16r(u);
            u = esimd::min(esimd::max(u, -limit), limit);
            g = esimd::min(g, limit);
            const float w = weight[i];
            a = bf16r(g / (esimd::simd<float, 32>(1.f) + esimd::exp(-g)) * u * w);
          }
          // q8 block of the 32 columns
          const float amax = esimd::hmax<float>(esimd::abs(a));
          esimd::simd<int8_t, 32> qv(0);
          float d = 0.f, gs = 0.f;
          if (amax != 0.f) {
            d = amax / 127.f;
            const float inv = 127.f / amax;
            esimd::simd<float, 32> t = esimd::rnde<float, 32>(a * inv);  // c823: rnde (the 1.5*2^23 trick was folded to truncation by the device compiler, c770)
            esimd::simd<float, 32> rr = esimd::min(esimd::max(t, -127.f), 127.f);
            qv = esimd::simd<int8_t, 32>(rr);
            gs = esimd::reduce<float>(rr, std::plus<>());
          }
          esimd::block_store<int8_t, 32>(bb.aq + ((static_cast<int64_t>(slot / 8) * nsub_i + ct) * 8 + (slot % 8)) * 32, qv);
          bb.ad[static_cast<int64_t>(ct) * S + slot] = d;
          bb.ag[static_cast<int64_t>(ct) * S + slot] = gs;
        }
      });
    });
  }
  // down: thread = (32-row tile, 16 hidden columns); expert output rounded to bf16 into yslot
  {
    const size_t items = static_cast<size_t>(b->ntile) * (H / 16);
    constexpr int kWg = 4;
    q.submit([&](sycl::handler &h) {
      h.parallel_for<PfDown>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_id(0));
        if (static_cast<size_t>(gid) >= items) return;
        const int nct = H / 16, mt = gid / nct, ct = gid % nct, m0 = mt * kMB;
        const int e = bb.tile_e[mt];
        if (e < 0) return;
        const int fmt = tab.dn_fmt[e];
        const int64_t rb = static_cast<int64_t>(nsub_i / 8) * kIqBlockBytes[fmt];
        const IqXP xp{bb.aq, bb.ad, bb.ag};
        esimd::simd<float, kMB * 16> acc(0.f);
        tile_acc_rt(fmt, tab.dn[e], rb, ct * 16, nsub_i, xp, S, m0, acc);
#pragma unroll
        for (int r = 0; r < kMB; ++r) esimd::block_store<float, 16>(bb.yslot + static_cast<int64_t>(m0 + r) * H + ct * 16, bf16r16(acc.template select<16, 1>(r * 16)));
      });
    });
  }
  // combine: per token, picks in ascending expert id
  return q.parallel_for<PfCombine>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(H)), [=](sycl::id<2> id) {
    const int t = static_cast<int>(id[0]), c = static_cast<int>(id[1]);
    int ord[8];
    const int n = iq_pick_order(idx + static_cast<int64_t>(t) * TK, TK, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) a += bb.yslot[static_cast<int64_t>(bb.inv[static_cast<int64_t>(t) * TK + ord[k]]) * H + c];
    y[static_cast<int64_t>(t) * H + c] = a;
  });
}

}  // namespace xenithium::kernels::ds41
