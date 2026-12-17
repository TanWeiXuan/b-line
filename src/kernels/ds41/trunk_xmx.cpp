// Xenithium · ds41 dense trunk FP8 GEMMs on XMX (ESIMD, bf16 DPAS on the fly from e4m3 + e8m0 b32 weights). From c691 (branch c691-trunk 9ff9e5d);
// c763: + the c731 wo_tile layout (TILED: 8-byte runs of a row stay contiguous, only the addresses differ) for the TP4 prompt chunks; shared-expert kernels dropped.
// Own TU: needs 256 GRF (-doubleGRF at link), like iqk_xmx.cpp. Our port on Xenithium (Apache-2.0).
#include <sycl/ext/intel/esimd.hpp>
#include "ds41/id_range_guard.hpp"

#include <stdexcept>

#include "ds41/trunk_xmx.hpp"
#include "ds41/trunk_xmx_layout.hpp"

namespace xenithium::kernels::ds41 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
namespace lay = trunk_xmx;

namespace {
constexpr int kMB = lay::kRows;        // 32 rows per work-item
constexpr int kCols = lay::kCols;      // 16 columns
constexpr int kKStep = lay::kKStep;    // 16 k per DPAS call
constexpr int kR = lay::kRowsPerDpas;  // 8 rows per DPAS chain
constexpr int kWg = 4;

template <int KIND, bool TILED>
class TrunkGemmK;

inline esimd::simd<float, 16> bf16r16(esimd::simd<float, 16> f) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> u = f.template bit_cast_view<uint32_t>();
  u = u + 0x7fffu + ((u >> 16) & 1u);
  u = u & 0xffff0000u;
  return u.template bit_cast_view<float>();
}

// Decode two consecutive e4m3 codes (bytes at bit positions SH and SH+8 of V, one word per column) into one
// uint32 of two bf16 values: low half = code SH, high half = code SH+8 (exact; scales 113..121 in this model).
inline esimd::simd<uint32_t, 16> decode_pair(esimd::simd<uint32_t, 16> v, uint32_t sh, esimd::simd<float, 16> sfv) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, 16> c0 = (v >> sh) & 0xffu;
  const esimd::simd<uint32_t, 16> c1 = (v >> (sh + 8u)) & 0xffu;
  esimd::simd<uint32_t, 16> b0 = ((c0 & 0x7fu) << 20) | ((c0 & 0x80u) << 24);
  esimd::simd<uint32_t, 16> b1 = ((c1 & 0x7fu) << 20) | ((c1 & 0x80u) << 24);
  esimd::simd<float, 16> f0 = b0.template bit_cast_view<float>() * sfv;
  esimd::simd<float, 16> f1 = b1.template bit_cast_view<float>() * sfv;
  const esimd::simd<uint32_t, 16> u0 = f0.template bit_cast_view<uint32_t>();
  const esimd::simd<uint32_t, 16> u1 = f1.template bit_cast_view<uint32_t>();
  return (u0 >> 16) | (u1 & 0xffff0000u);
}

// Decode the 16-column x 16-k weight tile at (n0, k0) into the DPAS bf16 B operand (dword kp*16 + c holds
// k = 2*kp and 2*kp+1 of column c, matching src/kernels/pack.cpp dense_offset).
// c763 TILED = the c731 wo_tile layout (src/kernels/ds41/wo_tile.cpp, U = 4): element k of a row sits at byte (k / 512) * 512 + ((k % 128) / 8) * 32 +
// ((k % 512) / 128) * 8 + k % 8, its e8m0 scale at ((n / 32) * (kg / 512) + k / 512) * 16 + ((k % 128) / 32) * 4 + (k % 512) / 128. k0 % 16 == 0, so the
// 16 k of a step are two 8-byte runs (lanes l and l + 1 of the same 128-block) and share one scale.
template <bool TILED>
inline void decode_b_tile(const uint8_t *W, const uint8_t *ws, int kg, int n0, int k0, int sk,
                          esimd::simd<bf16, 256> &Bb) SYCL_ESIMD_FUNCTION {
  const int64_t sidx = TILED ? (static_cast<int64_t>(n0 / lay::kScaleBlock) * (kg / 512) + k0 / 512) * 16 + ((k0 % 128) / 32) * 4 + (k0 % 512) / 128
                             : static_cast<int64_t>(n0 / lay::kScaleBlock) * sk + k0 / lay::kScaleBlock;
  const uint8_t sc = ws[sidx];
  const float sf2 = __builtin_bit_cast(float, (static_cast<uint32_t>(sc) + 120u) << 23u);
  const esimd::simd<float, 16> sfv(sf2);
  const esimd::simd<uint32_t, 16> col(0, 1);
  const uint32_t koff = TILED ? static_cast<uint32_t>((k0 / 512) * 512 + ((k0 % 128) / 8) * 32 + ((k0 % 512) / 128) * 8) : static_cast<uint32_t>(k0);
  const esimd::simd<uint32_t, 16> base = (col + static_cast<uint32_t>(n0)) * static_cast<uint32_t>(kg) + koff;
  const uint32_t *W32 = reinterpret_cast<const uint32_t *>(W);
  esimd::simd<uint32_t, 128> B;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t jo = TILED ? static_cast<uint32_t>((j >> 1) * 32 + (j & 1) * 4) : static_cast<uint32_t>(4 * j);  // tiled: dwords 0,1 = lane l's run, 2,3 = lane l + 1's
    const esimd::simd<uint32_t, 16> v = esimd::gather<uint32_t, 16>(W32, base + jo);
    B.template select<16, 1>((2 * j) * 16) = decode_pair(v, 0u, sfv);
    B.template select<16, 1>((2 * j + 1) * 16) = decode_pair(v, 16u, sfv);
  }
  Bb = B.template bit_cast_view<bf16>();
}

// 8 rows x 16 k of x (bf16 bits), zero for rows >= rows (tail of the last row tile).
inline esimd::simd<bf16, kR * kKStep> load_a(const uint16_t *x, int row0, int rows, int k0, int ldx) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kR * kKStep> at;
  const bf16 *xb = reinterpret_cast<const bf16 *>(x);
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const int row = row0 + r;
    esimd::simd<bf16, kKStep> rv(0);
    if (row < rows) rv = esimd::block_load<bf16, kKStep>(xb + static_cast<int64_t>(row) * ldx + k0);
    at.template select<kKStep, 1>(r * kKStep) = rv;
  }
  return at;
}

// 8 rows x 16 k of x (float storage holding exact bf16 values; conversion to bf16 is exact).
inline esimd::simd<bf16, kR * kKStep> load_a_f32(const float *x, int row0, int rows, int k0, int ldx) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kR * kKStep> at;
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const int row = row0 + r;
    esimd::simd<bf16, kKStep> rv(0);
    if (row < rows) {
      const esimd::simd<float, kKStep> f = esimd::block_load<float, kKStep>(x + static_cast<int64_t>(row) * ldx + k0);
      rv = esimd::simd<bf16, kKStep>(f);
    }
    at.template select<kKStep, 1>(r * kKStep) = rv;
  }
  return at;
}

// KIND: 0 = bf16 bits output (uint16_t*), 1 = float output, 2 = float output rounded to bf16 (wo_b)
template <int KIND, bool TILED = false>
sycl::event launch_gemm(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups,
                        int kg, int ng, void *out) {
  const int ldx = groups * kg, ldy = groups * ng, sk = kg / lay::kScaleBlock;
  const int mtiles = lay::m_tiles(rows), ntiles = lay::n_tiles(ldy);
  const int64_t items = static_cast<int64_t>(mtiles) * ntiles;
  const size_t nwork = static_cast<size_t>((items + kWg - 1) / kWg * kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<TrunkGemmK<KIND, TILED>>(sycl::nd_range<1>(nwork, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0));
      // Tail work-items beyond `items` must still enter every XMX DPAS call with the whole work-group active:
      // clamp them onto the last real tile and suppress their stores instead of returning early.
      const bool valid = static_cast<int64_t>(gid) < items;
      const int gid_safe = valid ? gid : static_cast<int>(items - 1);
      const int mt = gid_safe / ntiles, nt = gid_safe % ntiles;
      const int m0 = mt * kMB;
      const auto gt = lay::group_tile(nt, lay::n_tiles(ng));
      const int n0 = gt.local * kCols;
      const int w_row0 = gt.group * ng + n0;
      const int64_t xgroup_off = static_cast<int64_t>(gt.group) * kg;

      esimd::simd<float, kR * kCols> a0(0.f), a1(0.f), a2(0.f), a3(0.f);
      for (int k0 = 0; k0 < kg; k0 += kKStep) {
        esimd::simd<bf16, 256> B;
        decode_b_tile<TILED>(w, ws, kg, w_row0, k0, sk, B);
        const esimd::simd<bf16, kR * kKStep> x0 = load_a(x + xgroup_off, m0 + 0 * kR, rows, k0, ldx);
        const esimd::simd<bf16, kR * kKStep> x1 = load_a(x + xgroup_off, m0 + 1 * kR, rows, k0, ldx);
        const esimd::simd<bf16, kR * kKStep> x2 = load_a(x + xgroup_off, m0 + 2 * kR, rows, k0, ldx);
        const esimd::simd<bf16, kR * kKStep> x3 = load_a(x + xgroup_off, m0 + 3 * kR, rows, k0, ldx);
        a0 = xmx::dpas<8, kR, float, float, bf16, bf16>(a0, B, x0);
        a1 = xmx::dpas<8, kR, float, float, bf16, bf16>(a1, B, x1);
        a2 = xmx::dpas<8, kR, float, float, bf16, bf16>(a2, B, x2);
        a3 = xmx::dpas<8, kR, float, float, bf16, bf16>(a3, B, x3);
      }
      auto store_row = [&](int row, esimd::simd<float, kCols> v) SYCL_ESIMD_FUNCTION {
        if (!valid || row >= rows) return;
        if constexpr (KIND == 0) {
          esimd::simd<float, kCols> r = bf16r16(v);
          esimd::simd<bf16, kCols> ob = r;
          ob.copy_to(reinterpret_cast<bf16 *>(out) + static_cast<int64_t>(row) * ldy + w_row0);
        } else if constexpr (KIND == 1) {
          esimd::block_store<float, kCols>(reinterpret_cast<float *>(out) + static_cast<int64_t>(row) * ldy + w_row0, v);
        } else {
          esimd::block_store<float, kCols>(reinterpret_cast<float *>(out) + static_cast<int64_t>(row) * ldy + w_row0, bf16r16(v));
        }
      };
#pragma unroll
      for (int r = 0; r < kR; ++r) store_row(m0 + 0 * kR + r, a0.template select<kCols, 1>(r * kCols));
#pragma unroll
      for (int r = 0; r < kR; ++r) store_row(m0 + 1 * kR + r, a1.template select<kCols, 1>(r * kCols));
#pragma unroll
      for (int r = 0; r < kR; ++r) store_row(m0 + 2 * kR + r, a2.template select<kCols, 1>(r * kCols));
#pragma unroll
      for (int r = 0; r < kR; ++r) store_row(m0 + 3 * kR + r, a3.template select<kCols, 1>(r * kCols));
    });
  });
}
}  // namespace

sycl::event fp8_gemm_xmx_u16(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k,
                             uint16_t *out) {
  if (!lay::plain_shape_ok(rows, n, k)) throw std::invalid_argument("fp8_gemm_xmx_u16: unsupported shape");
  return launch_gemm<0>(q, x, w, ws, rows, 1, k, n, out);
}
sycl::event fp8_gemm_xmx_f32(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k,
                             float *out, bool round_out) {
  if (!lay::plain_shape_ok(rows, n, k)) throw std::invalid_argument("fp8_gemm_xmx_f32: unsupported shape");
  return round_out ? launch_gemm<2>(q, x, w, ws, rows, 1, k, n, out) : launch_gemm<1>(q, x, w, ws, rows, 1, k, n, out);
}
sycl::event fp8_gemm_grouped_xmx(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups,
                                 int kg, int ng, uint16_t *out) {
  if (!lay::grouped_shape_ok(rows, groups, kg, ng)) throw std::invalid_argument("fp8_gemm_grouped_xmx: unsupported shape");
  return launch_gemm<0>(q, x, w, ws, rows, groups, kg, ng, out);
}

sycl::event fp8_gemm_xmx_f32_tiled(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k, float *out, bool round_out) {
  if (!lay::plain_shape_ok(rows, n, k) || k % 512) throw std::invalid_argument("fp8_gemm_xmx_f32_tiled: unsupported shape");
  return round_out ? launch_gemm<2, true>(q, x, w, ws, rows, 1, k, n, out) : launch_gemm<1, true>(q, x, w, ws, rows, 1, k, n, out);
}
sycl::event fp8_gemm_grouped_xmx_tiled(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups, int kg, int ng, uint16_t *out) {
  if (!lay::grouped_shape_ok(rows, groups, kg, ng) || kg % 512) throw std::invalid_argument("fp8_gemm_grouped_xmx_tiled: unsupported shape");
  return launch_gemm<0, true>(q, x, w, ws, rows, groups, kg, ng, out);
}

}  // namespace xenithium::kernels::ds41
