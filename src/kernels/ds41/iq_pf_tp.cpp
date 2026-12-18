// Xenithium - ds41 (c763) grouped routed-MoE prefill on the TP4 expert slices. See iq_pf_tp.hpp. Own TU in xenithium_ds41_xl (256 GRF, -doubleGRF).
// Our port on Xenithium (Niluthon, Apache-2.0); IQ block formats and grids: ggml / llama.cpp (MIT), see iq_NOTICE.txt.
#include <sycl/ext/intel/esimd.hpp>
#include "ds41/id_range_guard.hpp"
#include <stdexcept>
#include <string>
#include <bit>
#include <type_traits>
#include "ds41/iq_pf_tp.hpp"
#include "ds41/iqk_body.hpp"
#include "ds41/moe_body.hpp"

namespace xenithium::kernels::ds41 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

PfTpBufs pf_tp_bind(void *block, int topk, int E, int max_rows) {
  PfTpBufs b;
  b.topk = topk;
  b.E = E;
  b.max_rows = max_rows;
  b.max_pairs = max_rows * topk;
  b.max_tiles = pf_tp_max_tiles(b.max_pairs, E);
  int32_t *p = static_cast<int32_t *>(block);
  b.cnt = p; p += E;
  b.off = p; p += E;
  b.cur = p; p += E;
  b.ntile = p; p += 16;
  b.src = p; p += b.max_pairs;
  b.tiles = p; p += 4LL * b.max_tiles;
  b.bytes = (p - static_cast<int32_t *>(block)) * 4;
  if (b.bytes > pf_tp_scratch_bytes(topk, E, max_rows)) throw std::logic_error("pf_tp_bind: scratch size");
  return b;
}

namespace {
class PfTpSortK;
class PfTpGateUpK;
class PfTpActK;
template <bool BF> class PfTpDownK;
template <bool BF> class PfTpCombineK;

// Decode sub-block ib of block b of the 16 weight rows n0 .. n0 + 15 (one 16-column DPAS tile) into two bf16 VNNI B operands (k 0..15, 16..31 of the
// sub-block; dword kp * 16 + c holds k = 2 kp (low half) and 2 kp + 1 of column c) and the per-column sub-block scale dl. The B values are the grid ints
// (IQ1_XS: + the sub-block's delta, i.e. -1.125 .. 1.125 in steps of 1/8; IQ2_XXS: the signed grid byte), all exact in bf16, so the products of the
// exact path (w = dl * (grid + delta), iq_decode.hpp) are dl * (B value) with the same dl expression. Field extraction follows c677 decode16.
template <int FMT>  // 0 = IQ1_XS (46 B / 256), 1 = IQ2_XXS (66 B / 256)
inline void dec16_bf16(const uint8_t *W, uint32_t rowbytes, int n0, int b, int ib, esimd::simd<uint32_t, 128> &B0, esimd::simd<uint32_t, 128> &B1,
                       esimd::simd<float, 16> &dl) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, 16> col(0, 1);
  const esimd::simd<uint32_t, 16> base = (col + static_cast<uint32_t>(n0)) * rowbytes + static_cast<uint32_t>(b * kIqBlockBytes[FMT]);
  auto g16 = [&](int off) SYCL_ESIMD_FUNCTION {
    return esimd::simd<uint32_t, 16>(esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(W), base + static_cast<uint32_t>(off)));
  };
  auto g8 = [&](int off) SYCL_ESIMD_FUNCTION {
    return esimd::simd<uint32_t, 16>(esimd::gather<uint8_t, 16>(W, base + static_cast<uint32_t>(off)));
  };
  const esimd::simd<float, 16> d = esimd::simd<float, 16>(esimd::gather<sycl::half, 16>(reinterpret_cast<const sycl::half *>(W), base));
  esimd::simd<uint64_t, 16> g[4];
  esimd::simd<float, 16> dlt(0.f);
  if constexpr (FMT == 0) {
    const esimd::simd<uint32_t, 16> w = g16(2 + 4 * ib) | (g16(4 + 4 * ib) << 16);
    const esimd::simd<uint32_t, 16> qh = g8(34 + ib);
    const esimd::simd<uint32_t, 16> nib = (g8(42 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
    dl = d * (esimd::simd<float, 16>(nib & 7) * 2.f + 1.f);  // d * float(2 * (nib & 7) + 1), as iqd::iq1xs_unit
    dlt = esimd::merge(esimd::simd<float, 16>(-kIq1Delta), esimd::simd<float, 16>(kIq1Delta), (nib & 8) != 0);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const esimd::simd<uint32_t, 16> idx = ((w >> (8 * l)) & 255) | (((qh >> (2 * l)) & 3) << 8);
      g[l] = esimd::gather<uint64_t, 16>(iqtab::iq1_xs_grid, idx * 8);
    }
  } else {
    const esimd::simd<uint32_t, 16> a0 = g16(2 + 8 * ib) | (g16(4 + 8 * ib) << 16), a1 = g16(6 + 8 * ib) | (g16(8 + 8 * ib) << 16);
    dl = (d * (esimd::simd<float, 16>(a1 >> 28) + 0.5f)) * 0.25f;  // d * (0.5 + s) * 0.25, as iqd::iq2xxs_unit
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const esimd::simd<uint32_t, 16> gi = (a0 >> (8 * l)) & 255, si = (a1 >> (7 * l)) & 127;
      const esimd::simd<uint64_t, 16> gg = esimd::gather<uint64_t, 16>(iqtab::iq2xxs_grid, gi * 8);
      const esimd::simd<uint64_t, 16> m = esimd::gather<uint64_t, 16>(iq_mask64.v, si * 8);
      g[l] = (gg ^ m) + (m & 0x0101010101010101ull);  // per byte: -grid where the sign bit is set (no carry: grid <= 43)
    }
  }
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    esimd::simd<int8_t, 128> i8 = g[l].template bit_cast_view<int8_t>();  // element c * 8 + j = weight k = 8 l + j of column c
    esimd::simd<float, 128> f = i8;
    if constexpr (FMT == 0) f = f + dlt.template replicate_vs_w_hs<16, 1, 8, 0>(0);
    esimd::simd<bf16, 128> h = f;  // exact
    esimd::simd<uint32_t, 64> hv = h.template bit_cast_view<uint32_t>();  // dword c * 4 + m = k 8 l + 2 m, 8 l + 2 m + 1 of column c
    esimd::simd<uint32_t, 128> &Bt = l < 2 ? B0 : B1;
#pragma unroll
    for (int m = 0; m < 4; ++m) Bt.template select<16, 1>((4 * (l & 1) + m) * 16) = hv.template select<16, 4>(m);
  }
}

inline esimd::simd<uint16_t, 16> bf16_bits16(esimd::simd<float, 16> f) SYCL_ESIMD_FUNCTION {  // bf16_round (moe_body.hpp), NaN kept quiet
  esimd::simd<uint32_t, 16> u = f.template bit_cast_view<uint32_t>();
  const esimd::simd<uint32_t, 16> rne = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
  const esimd::simd<uint32_t, 16> nan = (u | 0x00400000u) & 0xffff0000u;
  u = esimd::merge(nan, rne, (u & 0x7fffffffu) > 0x7f800000u);
  return esimd::simd<uint16_t, 16>(u >> 16);
}

// One tile (<= 32 pairs of one expert) x one 16-column tile over K = nb * 256: acc[rr * 16 + c] for tile row rr. LOAD_A(rr, s, a32) fills the 32 bf16
// activation values of k = s * 32 .. s * 32 + 31 of tile row rr (rows past the tile are never read: the row blocks past nr are skipped, and rows
// past nr inside the last block get zeros).
template <int FMT, class LoadA>
inline void tile_mm(const uint8_t *W, uint32_t rowbytes, int n0, int nb, int nr, LoadA load_a, esimd::simd<float, 4 * 128> &acc) SYCL_ESIMD_FUNCTION {
  for (int s = 0; s < nb * 8; ++s) {
    esimd::simd<uint32_t, 128> B0, B1;
    esimd::simd<float, 16> dl;
    dec16_bf16<FMT>(W, rowbytes, n0, s >> 3, s & 7, B0, B1, dl);
    const esimd::simd<bf16, 256> b0 = B0.template bit_cast_view<bf16>(), b1 = B1.template bit_cast_view<bf16>();
    const esimd::simd<float, 128> dlr = dl.template replicate<8>();
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      if (rb * 8 < nr) {
        esimd::simd<bf16, 128> a0, a1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          esimd::simd<bf16, 32> v(0.f);
          if (rb * 8 + r < nr) v = load_a(rb * 8 + r, s);
          a0.template select<16, 1>(r * 16) = v.template select<16, 1>(0);
          a1.template select<16, 1>(r * 16) = v.template select<16, 1>(16);
        }
        esimd::simd<float, 128> c(0.f);
        c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, b0, a0);
        c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, b1, a1);
        auto av = acc.template select<128, 1>(rb * 128);
        av = av + dlr * c;  // sub-blocks added in k order
      }
    }
  }
}
}  // namespace

sycl::event pf_tp_sort(sycl::queue &q, const PfTpBufs &b, int R, const int *idx) {
  if (R < 1 || R > b.max_rows) throw std::runtime_error("pf_tp_sort: rows " + std::to_string(R) + " outside 1 .. " + std::to_string(b.max_rows));
  const int pairs = R * b.topk, E = b.E;
  const PfTpBufs bb = b;
  // one work-item: deterministic (c677 found atomics-based counting mis-bucketed a pick on this stack)
  return q.single_task<PfTpSortK>([=]() {
    for (int e = 0; e < E; ++e) bb.cnt[e] = 0, bb.cur[e] = 0;
    for (int i = 0; i < pairs; ++i) {
      const int e = idx[i];
      if (e >= 0 && e < E) bb.cnt[e] += 1;
    }
    int run = 0, nt = 0;
    for (int e = 0; e < E; ++e) {
      bb.off[e] = run;
      for (int t0 = 0; t0 < bb.cnt[e]; t0 += kPfTpTileRows) {
        bb.tiles[nt * 4] = e;
        bb.tiles[nt * 4 + 1] = run + t0;
        bb.tiles[nt * 4 + 2] = bb.cnt[e] - t0 < kPfTpTileRows ? bb.cnt[e] - t0 : kPfTpTileRows;
        bb.tiles[nt * 4 + 3] = 0;
        ++nt;
      }
      run += bb.cnt[e];
    }
    for (int i = 0; i < pairs; ++i) {
      const int e = idx[i];
      if (e < 0 || e >= E) continue;
      bb.src[bb.off[e] + bb.cur[e]] = i;
      bb.cur[e] += 1;
    }
    bb.ntile[0] = nt;
  });
}

sycl::event pf_tp_gate_up(sycl::queue &q, const PfTpBufs &b, int R, int hidden, int nc, const uint16_t *x, const uint8_t *const *gate,
                          const uint8_t *const *up, float *graw, float *uraw) {
  if (hidden % 256 || nc % 16) throw std::runtime_error("pf_tp_gate_up: hidden % 256 or nc % 16");
  if (R < 1 || R > b.max_rows) throw std::runtime_error("pf_tp_gate_up: rows");
  const int nct = nc / 16, ncol = 2 * nct, nb = hidden / 256, topk = b.topk;
  const uint32_t rowbytes = static_cast<uint32_t>(nb) * kIqBlockBytes[0];
  const int64_t items = static_cast<int64_t>(pf_tp_max_tiles(R * topk, b.E)) * ncol;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  constexpr int kWg = 4;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<PfTpGateUpK>(sycl::nd_range<1>(static_cast<size_t>((items + kWg - 1) / kWg * kWg), kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int64_t gid = static_cast<int64_t>(it.get_global_id(0));
      if (gid >= items) return;
      const int t = static_cast<int>(gid / ncol), cc = static_cast<int>(gid % ncol);
      if (t >= ntile[0]) return;
      const int e = tiles[t * 4], s0 = tiles[t * 4 + 1], nr = tiles[t * 4 + 2];
      const bool isup = cc >= nct;
      const int n0 = (isup ? cc - nct : cc) * 16;
      const uint8_t *W = isup ? up[e] : gate[e];
      float *out = isup ? uraw : graw;
      int pi[kPfTpTileRows];
#pragma unroll
      for (int r = 0; r < kPfTpTileRows; ++r) pi[r] = r < nr ? src[s0 + r] : 0;
      auto load_a = [&](int rr, int s) SYCL_ESIMD_FUNCTION -> esimd::simd<bf16, 32> {
        esimd::simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(x + static_cast<int64_t>(pi[rr] / topk) * hidden + s * 32);
        return v.template bit_cast_view<bf16>();
      };
      esimd::simd<float, 4 * 128> acc(0.f);
      tile_mm<0>(W, rowbytes, n0, nb, nr, load_a, acc);
#pragma unroll
      for (int rr = 0; rr < kPfTpTileRows; ++rr)
        if (rr < nr) esimd::block_store<float, 16>(out + static_cast<int64_t>(pi[rr]) * nc + n0, acc.template select<16, 1>(rr * 16));
    });
  });
}

sycl::event pf_tp_act(sycl::queue &q, int R, int topk, int nc, const int *idx, const float *w, float limit, const float *graw, const float *uraw, float *act) {
  const int64_t n = static_cast<int64_t>(R) * topk * nc;
  return q.parallel_for<PfTpActK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const int64_t k = static_cast<int64_t>(id[0]);
    const int64_t i = k / nc;
    act[k] = idx[i] >= 0 ? swiglu_clamped_ref(graw[k], uraw[k], limit, w[i]) : 0.f;  // the c676 iq_gate_up epilogue
  });
}

namespace {
template <bool BF, class ActT>
sycl::event pf_tp_down_t(sycl::queue &q, const PfTpBufs &b, int R, int inter, int hc, const int *idx, const uint8_t *const *down, const uint8_t *dfmt,
                         const ActT *act, uint16_t *part, float *y) {
  if (inter % 256 || hc % 16) throw std::runtime_error("pf_tp_down: inter % 256 or hc % 16");
  if (R < 1 || R > b.max_rows) throw std::runtime_error("pf_tp_down: rows");
  const int nct = hc / 16, nb = inter / 256, topk = b.topk;
  const int64_t items = static_cast<int64_t>(pf_tp_max_tiles(R * topk, b.E)) * nct;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  constexpr int kWg = 4;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<PfTpDownK<BF>>(sycl::nd_range<1>(static_cast<size_t>((items + kWg - 1) / kWg * kWg), kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int64_t gid = static_cast<int64_t>(it.get_global_id(0));
      if (gid >= items) return;
      const int t = static_cast<int>(gid / nct), n0 = static_cast<int>(gid % nct) * 16;
      if (t >= ntile[0]) return;
      const int e = tiles[t * 4], s0 = tiles[t * 4 + 1], nr = tiles[t * 4 + 2];
      const int fmt = dfmt[e];
      int pi[kPfTpTileRows];
#pragma unroll
      for (int r = 0; r < kPfTpTileRows; ++r) pi[r] = r < nr ? src[s0 + r] : 0;
      auto load_a = [&](int rr, int s) SYCL_ESIMD_FUNCTION -> esimd::simd<bf16, 32> {
        if constexpr (BF) {  // the bf16 wire (c763 XEN_DS41_PF_XCHG): bf16 bits of the same values
          esimd::simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(act + static_cast<int64_t>(pi[rr]) * inter + s * 32);
          return v.template bit_cast_view<bf16>();
        } else {
          const esimd::simd<float, 32> v = esimd::block_load<float, 32>(act + static_cast<int64_t>(pi[rr]) * inter + s * 32);
          return esimd::simd<bf16, 32>(v);  // exact: the fp8 round trip left bf16 values
        }
      };
      esimd::simd<float, 4 * 128> acc(0.f);
      if (fmt == 1) tile_mm<1>(down[e], static_cast<uint32_t>(nb) * kIqBlockBytes[1], n0, nb, nr, load_a, acc);
      else tile_mm<0>(down[e], static_cast<uint32_t>(nb) * kIqBlockBytes[0], n0, nb, nr, load_a, acc);
#pragma unroll
      for (int rr = 0; rr < kPfTpTileRows; ++rr)
        if (rr < nr) esimd::block_store<uint16_t, 16>(part + static_cast<int64_t>(pi[rr]) * hc + n0, bf16_bits16(acc.template select<16, 1>(rr * 16)));
    });
  });
  // the c676 IqCombineK: picks added in ascending expert id (no pick -> skipped; its part is never written)
  return q.parallel_for<PfTpCombineK<BF>>(sycl::range<1>(static_cast<size_t>(R) * hc), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int row = static_cast<int>(i / hc), col = static_cast<int>(i % hc);
    int ord[8];
    const int n = moe_pick_order(idx + static_cast<int64_t>(row) * topk, topk, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) a += sycl::bit_cast<float>(static_cast<uint32_t>(part[(static_cast<int64_t>(row) * topk + ord[k]) * hc + col]) << 16);
    y[i] = a;
  });
}
}  // namespace

sycl::event pf_tp_down(sycl::queue &q, const PfTpBufs &b, int R, int inter, int hc, const int *idx, const uint8_t *const *down, const uint8_t *dfmt,
                       const float *act, uint16_t *part, float *y) {
  return pf_tp_down_t<false>(q, b, R, inter, hc, idx, down, dfmt, act, part, y);
}
sycl::event pf_tp_down_bf16(sycl::queue &q, const PfTpBufs &b, int R, int inter, int hc, const int *idx, const uint8_t *const *down, const uint8_t *dfmt,
                            const uint16_t *act, uint16_t *part, float *y) {
  return pf_tp_down_t<true>(q, b, R, inter, hc, idx, down, dfmt, act, part, y);
}

std::vector<sycl::kernel_id> pf_tp_kernel_ids() { return {sycl::get_kernel_id<PfTpGateUpK>(), sycl::get_kernel_id<PfTpDownK<false>>(), sycl::get_kernel_id<PfTpDownK<true>>()}; }

// ======================================================================================================================================================
// c823: int8 XMX grouped MoE (see iq_pf_tp.hpp). Numerics = c770 VAR 3 (two int8 planes, power-of-two scales, rnde) on the c677 IQ -> int8 B decode.
// ======================================================================================================================================================
int64_t pf_tp_q8_scratch_bytes(int topk, int E, int max_rows, int kmax) {
  const int64_t S = static_cast<int64_t>(pf_tp_max_tiles(max_rows * topk, E)) * kPfTpTileRows;
  return 2 * S * kmax + 4 * (S * (kmax / 32)) * 4 + 512;
}
PfTpQ8 pf_tp_q8_bind(void *block, int topk, int E, int max_rows, int kmax) {
  if (kmax % 256) throw std::runtime_error("pf_tp_q8_bind: kmax % 256");
  PfTpQ8 a;
  a.S = static_cast<int64_t>(pf_tp_max_tiles(max_rows * topk, E)) * kPfTpTileRows;
  a.kmax = kmax;
  uint8_t *p = static_cast<uint8_t *>(block);
  a.q1 = reinterpret_cast<int8_t *>(p); p += a.S * kmax;
  a.q2 = reinterpret_cast<int8_t *>(p); p += a.S * kmax;
  const int64_t sc = a.S * (kmax / 32) * 4;
  a.d1 = reinterpret_cast<float *>(p); p += sc;
  a.d2 = reinterpret_cast<float *>(p); p += sc;
  a.x1 = reinterpret_cast<float *>(p); p += sc;
  a.x2 = reinterpret_cast<float *>(p); p += sc;
  a.bytes = p - static_cast<uint8_t *>(block);
  if (a.bytes > pf_tp_q8_scratch_bytes(topk, E, max_rows, kmax)) throw std::logic_error("pf_tp_q8_bind: scratch size");
  return a;
}

namespace {
template <bool TOK, class In> class PfQ8QuantK;
class PfQ8GateUpK;
class PfQ8DownK;
class PfQ8CombineK;

// B decode of one sub-block for 16 weight rows -> int8 VNNI B (dword j of column c at j * 16 + c = k 4j .. 4j + 3), dl, delta (IQ1_XS: +-1/8, XXS: 0).
// Field extraction as c677 decode16 / dec16_bf16 above.
template <int FMT>
inline void dec16_i8(const uint8_t *W, uint32_t rowbytes, int n0, int b, int ib, esimd::simd<uint32_t, 128> &B, esimd::simd<float, 16> &dl,
                     esimd::simd<float, 16> &dlt) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, 16> col(0, 1);
  const esimd::simd<uint32_t, 16> base = (col + static_cast<uint32_t>(n0)) * rowbytes + static_cast<uint32_t>(b * kIqBlockBytes[FMT]);
  auto g16 = [&](int off) SYCL_ESIMD_FUNCTION {
    return esimd::simd<uint32_t, 16>(esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(W), base + static_cast<uint32_t>(off)));
  };
  auto g8 = [&](int off) SYCL_ESIMD_FUNCTION { return esimd::simd<uint32_t, 16>(esimd::gather<uint8_t, 16>(W, base + static_cast<uint32_t>(off))); };
  const esimd::simd<float, 16> d = esimd::simd<float, 16>(esimd::gather<sycl::half, 16>(reinterpret_cast<const sycl::half *>(W), base));
  dlt = 0.f;
  if constexpr (FMT == 0) {
    const esimd::simd<uint32_t, 16> w = g16(2 + 4 * ib) | (g16(4 + 4 * ib) << 16);
    const esimd::simd<uint32_t, 16> qh = g8(34 + ib);
    const esimd::simd<uint32_t, 16> nib = (g8(42 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
    dl = d * (esimd::simd<float, 16>(nib & 7) * 2.f + 1.f);
    dlt = esimd::merge(esimd::simd<float, 16>(-kIq1Delta), esimd::simd<float, 16>(kIq1Delta), (nib & 8) != 0);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const esimd::simd<uint32_t, 16> idx = ((w >> (8 * l)) & 255) | (((qh >> (2 * l)) & 3) << 8);
      esimd::simd<uint64_t, 16> g = esimd::gather<uint64_t, 16>(iqtab::iq1_xs_grid, idx * 8);
      auto gv = g.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  } else {
    const esimd::simd<uint32_t, 16> a0 = g16(2 + 8 * ib) | (g16(4 + 8 * ib) << 16), a1 = g16(6 + 8 * ib) | (g16(8 + 8 * ib) << 16);
    dl = (d * (esimd::simd<float, 16>(a1 >> 28) + 0.5f)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const esimd::simd<uint32_t, 16> gi = (a0 >> (8 * l)) & 255, si = (a1 >> (7 * l)) & 127;
      const esimd::simd<uint64_t, 16> gg = esimd::gather<uint64_t, 16>(iqtab::iq2xxs_grid, gi * 8);
      const esimd::simd<uint64_t, 16> m = esimd::gather<uint64_t, 16>(iq_mask64.v, si * 8);
      esimd::simd<uint64_t, 16> sg = (gg ^ m) + (m & 0x0101010101010101ull);
      auto gv = sg.template bit_cast_view<uint32_t>();
      B.template select<16, 1>((2 * l) * 16) = gv.template select<16, 2>(0);
      B.template select<16, 1>((2 * l + 1) * 16) = gv.template select<16, 2>(1);
    }
  }
}

// tile t, 16 columns n0 over nb blocks: acc[rb * 128 + i * 16 + c] for tile row rb * 8 + i
template <int FMT>
inline void tile_mm_q8(const uint8_t *W, uint32_t rowbytes, int n0, int nb, int nr, const PfTpQ8 &a, int t, esimd::simd<float, 4 * 128> &acc) SYCL_ESIMD_FUNCTION {
  const int nsub = nb * 8;
  for (int s = 0; s < nsub; ++s) {
    esimd::simd<uint32_t, 128> B;
    esimd::simd<float, 16> dl, dlt;
    dec16_i8<FMT>(W, rowbytes, n0, s >> 3, s & 7, B, dl, dlt);
    const esimd::simd<int8_t, 512> Bb = B.template bit_cast_view<int8_t>();
    const esimd::simd<float, 128> dlr = dl.template replicate<8>();  // [i * 16 + c] = dl[c]
    esimd::simd<float, 128> dltr(0.f);
    if constexpr (FMT == 0) dltr = dlt.template replicate<8>();
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      if (rb * 8 < nr) {
        const int64_t ab = (static_cast<int64_t>(t * 4 + rb) * nsub + s) * 256;
        const int64_t sb = (static_cast<int64_t>(t) * nsub + s) * 32 + rb * 8;
        const esimd::simd<int8_t, 256> A1 = esimd::block_load<int8_t, 256>(a.q1 + ab), A2 = esimd::block_load<int8_t, 256>(a.q2 + ab);
        // per-row scales spread over the 16 columns: [i * 16 + c] = value of row i
        const esimd::simd<float, 8> d1v = esimd::block_load<float, 8>(a.d1 + sb), d2v = esimd::block_load<float, 8>(a.d2 + sb);
        const esimd::simd<float, 128> d1r = d1v.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        const esimd::simd<float, 128> d2r = d2v.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        esimd::simd<int32_t, 128> c1(0), c2(0);
        c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c1, Bb, A1);
        c2 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c2, Bb, A2);
        esimd::simd<float, 128> t1 = esimd::simd<float, 128>(c1), t2 = esimd::simd<float, 128>(c2);
        if constexpr (FMT == 0) {
          const esimd::simd<float, 8> x1v = esimd::block_load<float, 8>(a.x1 + sb), x2v = esimd::block_load<float, 8>(a.x2 + sb);
          t1 = t1 + dltr * x1v.template replicate_vs_w_hs<8, 1, 16, 0>(0);
          t2 = t2 + dltr * x2v.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        }
        auto av = acc.template select<128, 1>(rb * 128);
        av = av + (dlr * d1r) * t1;
        av = av + (dlr * d2r) * t2;
      }
    }
  }
}

template <bool TOK, class In>  // TOK: rows are tokens (pair / topk), else pairs; In = uint16_t (bf16 bits) or float
sycl::event pf_q8_quant_t(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int K, const In *in) {
  if (K % 256 || K > a.kmax) throw std::runtime_error("pf_tp_q8_quant: K");
  if (R < 1 || R > b.max_rows) throw std::runtime_error("pf_tp_q8_quant: rows");
  const int nsub = K / 32, ngrp = nsub / 8, topk = b.topk;  // one work-item = one tile slot x 8 sub-blocks (independent chains: the reductions are latency bound)
  const int64_t items = static_cast<int64_t>(pf_tp_max_tiles(R * topk, b.E)) * kPfTpTileRows * ngrp;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  const PfTpQ8 aa = a;
  constexpr int kWg = 8;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<PfQ8QuantK<TOK, In>>(sycl::nd_range<1>(static_cast<size_t>((items + kWg - 1) / kWg * kWg), kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int64_t gid = static_cast<int64_t>(it.get_global_id(0));
      if (gid >= items) return;
      const int g = static_cast<int>(gid % ngrp);
      const int64_t slot = gid / ngrp;
      const int t = static_cast<int>(slot / kPfTpTileRows), r = static_cast<int>(slot % kPfTpTileRows);
      if (t >= ntile[0]) return;
      const int s0 = tiles[t * 4 + 1], nr = tiles[t * 4 + 2];
      const bool live = r < nr;
      int64_t row = 0;
      if (live) { const int pair = src[s0 + r]; row = TOK ? pair / topk : pair; }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int s = g * 8 + u;
        const int64_t qo = (static_cast<int64_t>(t * 4 + r / 8) * nsub + s) * 256 + (r % 8) * 32;
        const int64_t so = (static_cast<int64_t>(t) * nsub + s) * 32 + r;
        if (!live) {
          esimd::block_store<int8_t, 32>(aa.q1 + qo, esimd::simd<int8_t, 32>(0));
          esimd::block_store<int8_t, 32>(aa.q2 + qo, esimd::simd<int8_t, 32>(0));
          aa.d1[so] = 0.f; aa.d2[so] = 0.f; aa.x1[so] = 0.f; aa.x2[so] = 0.f;
          continue;
        }
        esimd::simd<float, 32> xv;
        if constexpr (std::is_same_v<In, uint16_t>) {
          const esimd::simd<uint16_t, 32> bits = esimd::block_load<uint16_t, 32>(in + row * K + s * 32);
          esimd::simd<uint32_t, 32> w32 = esimd::simd<uint32_t, 32>(bits) << 16;
          xv = w32.template bit_cast_view<float>().read();
        } else {
          xv = esimd::block_load<float, 32>(in + row * K + s * 32);
        }
        const float amax = esimd::hmax<float>(esimd::abs(xv));
        int eb = static_cast<int>((std::bit_cast<uint32_t>(amax) >> 23) & 0xFFu);  // biased exponent of amax
        eb = eb < 20 ? 20 : eb;  // amax < 2^-107 (or 0): keep every scale a normal float; such a unit quantises to zeros anyway
        const float d1 = std::bit_cast<float>(static_cast<uint32_t>(eb - 6) << 23), inv1 = std::bit_cast<float>(static_cast<uint32_t>(260 - eb) << 23);
        const float d2 = std::bit_cast<float>(static_cast<uint32_t>(eb - 13) << 23), inv2 = std::bit_cast<float>(static_cast<uint32_t>(267 - eb) << 23);
        const esimd::simd<float, 32> t1 = esimd::rnde<float, 32>(xv * inv1);  // exact pow2 scaling, then round half to even
        esimd::simd<int32_t, 32> q1 = t1;
        q1 = esimd::max<int32_t, 32>(esimd::min<int32_t, 32>(q1, 127), -127);
        const esimd::simd<float, 32> res = xv - esimd::simd<float, 32>(q1) * d1;  // exact
        const esimd::simd<float, 32> t2 = esimd::rnde<float, 32>(res * inv2);
        esimd::simd<int32_t, 32> q2 = t2;
        q2 = esimd::max<int32_t, 32>(esimd::min<int32_t, 32>(q2, 127), -127);
        esimd::block_store<int8_t, 32>(aa.q1 + qo, esimd::simd<int8_t, 32>(q1));
        esimd::block_store<int8_t, 32>(aa.q2 + qo, esimd::simd<int8_t, 32>(q2));
        aa.d1[so] = d1; aa.d2[so] = d2;
        aa.x1[so] = static_cast<float>(esimd::reduce<int32_t>(q1, std::plus<>()));
        aa.x2[so] = static_cast<float>(esimd::reduce<int32_t>(q2, std::plus<>()));
      }
    });
  });
}
}  // namespace

sycl::event pf_tp_q8_quant_x(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int K, const uint16_t *x) { return pf_q8_quant_t<true, uint16_t>(q, b, a, R, K, x); }
sycl::event pf_tp_q8_quant_act(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int K, const float *act, const uint16_t *act16) {
  if (act16) return pf_q8_quant_t<false, uint16_t>(q, b, a, R, K, act16);
  return pf_q8_quant_t<false, float>(q, b, a, R, K, act);
}

sycl::event pf_tp_gate_up_q8(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int hidden, int nc, const uint8_t *const *gate, const uint8_t *const *up,
                             float *graw, float *uraw) {
  if (hidden % 256 || nc % 16) throw std::runtime_error("pf_tp_gate_up_q8: hidden % 256 or nc % 16");
  if (R < 1 || R > b.max_rows) throw std::runtime_error("pf_tp_gate_up_q8: rows");
  const int nct = nc / 16, ncol = 2 * nct, nb = hidden / 256;
  const uint32_t rowbytes = static_cast<uint32_t>(nb) * kIqBlockBytes[0];
  const int64_t items = static_cast<int64_t>(pf_tp_max_tiles(R * b.topk, b.E)) * ncol;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  const PfTpQ8 aa = a;
  constexpr int kWg = 4;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<PfQ8GateUpK>(sycl::nd_range<1>(static_cast<size_t>((items + kWg - 1) / kWg * kWg), kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int64_t gid = static_cast<int64_t>(it.get_global_id(0));
      if (gid >= items) return;
      const int t = static_cast<int>(gid / ncol), cc = static_cast<int>(gid % ncol);
      if (t >= ntile[0]) return;
      const int e = tiles[t * 4], s0 = tiles[t * 4 + 1], nr = tiles[t * 4 + 2];
      const bool isup = cc >= nct;
      const int n0 = (isup ? cc - nct : cc) * 16;
      const uint8_t *W = isup ? up[e] : gate[e];
      float *out = isup ? uraw : graw;
      esimd::simd<float, 4 * 128> acc(0.f);
      tile_mm_q8<0>(W, rowbytes, n0, nb, nr, aa, t, acc);
#pragma unroll
      for (int rr = 0; rr < kPfTpTileRows; ++rr)
        if (rr < nr) esimd::block_store<float, 16>(out + static_cast<int64_t>(src[s0 + rr]) * nc + n0, acc.template select<16, 1>(rr * 16));
    });
  });
}

sycl::event pf_tp_down_q8(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int inter, int hc, const int *idx, const uint8_t *const *down, const uint8_t *dfmt,
                          uint16_t *part, float *y) {
  if (inter % 256 || hc % 16) throw std::runtime_error("pf_tp_down_q8: inter % 256 or hc % 16");
  if (R < 1 || R > b.max_rows) throw std::runtime_error("pf_tp_down_q8: rows");
  const int nct = hc / 16, nb = inter / 256, topk = b.topk;
  const int64_t items = static_cast<int64_t>(pf_tp_max_tiles(R * topk, b.E)) * nct;
  const int32_t *tiles = b.tiles, *ntile = b.ntile, *src = b.src;
  const PfTpQ8 aa = a;
  constexpr int kWg = 4;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<PfQ8DownK>(sycl::nd_range<1>(static_cast<size_t>((items + kWg - 1) / kWg * kWg), kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int64_t gid = static_cast<int64_t>(it.get_global_id(0));
      if (gid >= items) return;
      const int t = static_cast<int>(gid / nct), n0 = static_cast<int>(gid % nct) * 16;
      if (t >= ntile[0]) return;
      const int e = tiles[t * 4], s0 = tiles[t * 4 + 1], nr = tiles[t * 4 + 2];
      esimd::simd<float, 4 * 128> acc(0.f);
      if (dfmt[e] == 1) tile_mm_q8<1>(down[e], static_cast<uint32_t>(nb) * kIqBlockBytes[1], n0, nb, nr, aa, t, acc);
      else tile_mm_q8<0>(down[e], static_cast<uint32_t>(nb) * kIqBlockBytes[0], n0, nb, nr, aa, t, acc);
#pragma unroll
      for (int rr = 0; rr < kPfTpTileRows; ++rr)
        if (rr < nr) esimd::block_store<uint16_t, 16>(part + static_cast<int64_t>(src[s0 + rr]) * hc + n0, bf16_bits16(acc.template select<16, 1>(rr * 16)));
    });
  });
  return q.parallel_for<PfQ8CombineK>(sycl::range<1>(static_cast<size_t>(R) * hc), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int row = static_cast<int>(i / hc), col = static_cast<int>(i % hc);
    int ord[8];
    const int n = moe_pick_order(idx + static_cast<int64_t>(row) * topk, topk, ord);
    float s = 0.f;
    for (int k = 0; k < n; ++k) s += sycl::bit_cast<float>(static_cast<uint32_t>(part[(static_cast<int64_t>(row) * topk + ord[k]) * hc + col]) << 16);
    y[i] = s;
  });
}

std::vector<sycl::kernel_id> pf_tp_q8_kernel_ids() { return {sycl::get_kernel_id<PfQ8QuantK<true, uint16_t>>(), sycl::get_kernel_id<PfQ8QuantK<false, uint16_t>>(), sycl::get_kernel_id<PfQ8QuantK<false, float>>(), sycl::get_kernel_id<PfQ8GateUpK>(), sycl::get_kernel_id<PfQ8DownK>()}; }

}  // namespace xenithium::kernels::ds41
