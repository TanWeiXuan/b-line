// Xenithium · ds41 dense trunk FP8 GEMMs on XMX (ESIMD, bf16 DPAS on the fly from e4m3 + e8m0 b32 weights). From c691 (branch c691-trunk 9ff9e5d);
// c763: + the c731 wo_tile layout (TILED: 8-byte runs of a row stay contiguous, only the addresses differ) for the TP4 prompt chunks; shared-expert kernels dropped.
//
// c840: the prompt-chunk trunk GEMMs measured ~5-7 TFLOPS (of ~30 achievable on this bf16 DPAS path) in the c691 kernel: a 32-row x 16-column work-item
// with a 16-k step. The c840 one-card bench (tests/ds41_trunk_xmx_bench.cpp, real TP4 per-card shapes, R=512 / 1024) shows the 32-row x 32-column tile
// with a 32-k k-batch at 17-30 TFLOPS: each weight tile is decoded once per 32 rows as before, but two column tiles share every activation load and each
// k batch loads 32 k (one 64-byte run per row) with two DPAS steps per decode. 64 / 96-row tiles (one decode per more rows) and 2 column tiles with
// 16-k batches are kept selectable for the A/B. Every output row keeps its own DPAS chain and the k order (k0, k0+16, ...) is unchanged, so every
// tile / k batch gives the c691 kernel's output BIT FOR BIT (the bench checks all of them).
// The c691 kernel is kept verbatim below as the legacy path: KIND 1 (non-rounded f32) and the forced 32x16 / k-batch-16 A/B (XEN_DS41_TRUNK_MB=32
// XEN_DS41_TRUNK_NC=1 XEN_DS41_TRUNK_KU=1) run it, so an A/B against the shipped kernel compares the same code.
// Own TU: needs 256 GRF (-doubleGRF at link), like iqk_xmx.cpp. Our port on Xenithium (Apache-2.0).
#include <sycl/ext/intel/esimd.hpp>
#include "ds41/id_range_guard.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "ds41/trunk_xmx.hpp"
#include "ds41/trunk_xmx_layout.hpp"

namespace xenithium::kernels::ds41 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
namespace lay = trunk_xmx;

namespace {
constexpr int kMB = lay::kRows;        // 32 rows per work-item (c691 tile)
constexpr int kCols = lay::kCols;      // 16 columns
constexpr int kKStep = lay::kKStep;    // 16 k per DPAS call
constexpr int kR = lay::kRowsPerDpas;  // 8 rows per DPAS chain
constexpr int kWg = 4;

template <int KIND, bool TILED>
class TrunkGemmK;  // the legacy c691 kernel (32 rows x 16 columns, k step 16)
template <int KIND, bool TILED, int NB, int NC, int KU>
class TrunkGemmTileK;  // c840: NB*8 rows x NC*16 columns, k batch KU*16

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

// KK k values (KK = 16 or 32) x 8 rows of x (bf16 bits), zero for rows >= rows (tail of the last row tile).
// KK = 32 reads one 64-byte run per row (c840: half the activation-load instructions of two 32-byte runs).
template <int KK>
inline esimd::simd<bf16, kR * KK> load_a(const uint16_t *x, int row0, int rows, int k0, int ldx) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kR * KK> at;
  const bf16 *xb = reinterpret_cast<const bf16 *>(x);
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const int row = row0 + r;
    esimd::simd<bf16, KK> rv(0);
    if (row < rows) rv = esimd::block_load<bf16, KK>(xb + static_cast<int64_t>(row) * ldx + k0);
    at.template select<KK, 1>(r * KK) = rv;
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

// ---- the legacy c691 kernel (unchanged code; KIND: 0 = bf16 bits out, 1 = float out, 2 = float out rounded to bf16) ----
template <int KIND, bool TILED>
sycl::event launch_gemm_c691(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups,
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
        const esimd::simd<bf16, kR * kKStep> x0 = load_a<kKStep>(x + xgroup_off, m0 + 0 * kR, rows, k0, ldx);
        const esimd::simd<bf16, kR * kKStep> x1 = load_a<kKStep>(x + xgroup_off, m0 + 1 * kR, rows, k0, ldx);
        const esimd::simd<bf16, kR * kKStep> x2 = load_a<kKStep>(x + xgroup_off, m0 + 2 * kR, rows, k0, ldx);
        const esimd::simd<bf16, kR * kKStep> x3 = load_a<kKStep>(x + xgroup_off, m0 + 3 * kR, rows, k0, ldx);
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

// ---- c840 tile kernel: ONE work-item = NB * 8 rows x NC * 16 columns, k batch KU * 16 ----
//   NB = 4 : the c691 row tile (32 rows); NB = 8 / 12: each weight tile decoded once per 64 / 96 rows.
//   NC = 1 : the c691 column tile (16 columns); NC = 2 / 4: each activation row loaded once per 32 / 64 columns.
//   KU = 1 : 16-k step; KU = 2: 32-k batch (one 64-byte activation load per row, two 16-k DPAS steps).
// Every output row keeps its own DPAS chain and the k order (k0, k0+16, ...) is the same for every (NB, NC, KU): the result is bit-identical to c691.
// KIND: 0 = bf16 bits output (uint16_t*), 1 = float output, 2 = float output rounded to bf16 (wo_b)
template <int KIND, bool TILED, int NB, int NC, int KU>
sycl::event launch_gemm_tile(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups,
                             int kg, int ng, void *out) {
  constexpr int kRowsTile = NB * kR;
  constexpr int kColsTile = NC * kCols;
  constexpr int kKBatch = KU * kKStep;
  const int ldx = groups * kg, ldy = groups * ng, sk = kg / lay::kScaleBlock;
  const int mtiles = (rows + kRowsTile - 1) / kRowsTile;
  const int ngt = lay::n_tiles(ng) / NC;  // column tiles per group
  const int ntiles = lay::n_tiles(ldy) / NC;
  const int64_t items = static_cast<int64_t>(mtiles) * ntiles;
  const size_t nwork = static_cast<size_t>((items + kWg - 1) / kWg * kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<TrunkGemmTileK<KIND, TILED, NB, NC, KU>>(sycl::nd_range<1>(nwork, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0));
      // Tail work-items beyond `items` must still enter every XMX DPAS call with the whole work-group active:
      // clamp them onto the last real tile and suppress their stores instead of returning early.
      const bool valid = static_cast<int64_t>(gid) < items;
      const int gid_safe = valid ? gid : static_cast<int>(items - 1);
      const int mt = gid_safe / ntiles, nt = gid_safe % ntiles;
      const int m0 = mt * kRowsTile;
      const auto gt = lay::group_tile(nt, ngt);
      const int w_row0 = gt.group * ng + gt.local * kColsTile;
      const int64_t xgroup_off = static_cast<int64_t>(gt.group) * kg;

      esimd::simd<float, kR * kCols> acc[NB][NC];
#pragma unroll
      for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[b][c] = 0.f;
      for (int k0 = 0; k0 < kg; k0 += kKBatch) {
        esimd::simd<bf16, 256> B[NC][KU];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
          for (int u = 0; u < KU; ++u) decode_b_tile<TILED>(w, ws, kg, w_row0 + c * kCols, k0 + u * kKStep, sk, B[c][u]);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          // one k batch of this 8-row block (one 64-byte load per row for KU=2), then the KU DPAS steps against every column tile
          esimd::simd<bf16, kR * kKBatch> at = load_a<kKBatch>(x + xgroup_off, m0 + b * kR, rows, k0, ldx);
#pragma unroll
          for (int u = 0; u < KU; ++u) {
            esimd::simd<bf16, kR * kKStep> xa;
#pragma unroll
            for (int r = 0; r < kR; ++r) xa.template select<kKStep, 1>(r * kKStep) = at.template select<kKStep, 1>(r * kKBatch + u * kKStep);
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[b][c] = xmx::dpas<8, kR, float, float, bf16, bf16>(acc[b][c], B[c][u], xa);
          }
        }
      }
      auto store_row = [&](int row, int col0, esimd::simd<float, kCols> v) SYCL_ESIMD_FUNCTION {
        if (!valid || row >= rows) return;
        if constexpr (KIND == 0) {
          esimd::simd<float, kCols> r = bf16r16(v);
          esimd::simd<bf16, kCols> ob = r;
          ob.copy_to(reinterpret_cast<bf16 *>(out) + static_cast<int64_t>(row) * ldy + col0);
        } else if constexpr (KIND == 1) {
          esimd::block_store<float, kCols>(reinterpret_cast<float *>(out) + static_cast<int64_t>(row) * ldy + col0, v);
        } else {
          esimd::block_store<float, kCols>(reinterpret_cast<float *>(out) + static_cast<int64_t>(row) * ldy + col0, bf16r16(v));
        }
      };
#pragma unroll
      for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int r = 0; r < kR; ++r)
#pragma unroll
          for (int c = 0; c < NC; ++c) store_row(m0 + b * kR + r, w_row0 + c * kCols, acc[b][c].template select<kCols, 1>(r * kCols));
    });
  });
}

// c840 tile choice (host). Auto = the layout helper: 32 rows x 32 columns with a 32-k batch when the grid still fills the device
// (>= 512 work-items), else the 32 x 16 tile (narrow projections wq_a / wkv). XEN_DS41_TRUNK_MB (32 / 64 / 96), XEN_DS41_TRUNK_NC (1 / 2 / 4) and
// XEN_DS41_TRUNK_KU (1 / 2) force a piece for an A/B; trunk_xmx_set_tile() overrides the env from the bench (0 = auto / env).
int &forced_mb() {
  static int v = 0;
  return v;
}
int &forced_nc() {
  static int v = 0;
  return v;
}
int &forced_ku() {
  static int v = 0;
  return v;
}
struct TileCfg {
  int mb, nc, ku;
};
TileCfg tile_cfg(int rows, int groups, int kg, int ng) {
  static const int env_mb = [] {
    const char *e = std::getenv("XEN_DS41_TRUNK_MB");
    const int v = e ? std::atoi(e) : 0;
    return (v == 32 || v == 64 || v == 96) ? v : 0;
  }();
  static const int env_nc = [] {
    const char *e = std::getenv("XEN_DS41_TRUNK_NC");
    const int v = e ? std::atoi(e) : 0;
    return (v == 1 || v == 2 || v == 4) ? v : 0;
  }();
  static const int env_ku = [] {
    const char *e = std::getenv("XEN_DS41_TRUNK_KU");
    const int v = e ? std::atoi(e) : 0;
    return (v == 1 || v == 2) ? v : 0;
  }();
  const int ntiles = lay::n_tiles(groups * ng);
  const lay::TrunkTile auto_t = lay::trunk_tile(rows, ntiles);
  const int ku = std::min(forced_ku() ? forced_ku() : (env_ku ? env_ku : lay::trunk_tile_ku(kg)), lay::trunk_tile_ku(kg));
  int mb = auto_t.mb, nc = auto_t.nc;
  if (env_mb && rows >= env_mb) mb = env_mb;  // env: only when the tile fits (a bigger tile than the rows is never an auto choice)
  if (env_nc) nc = env_nc;
  if (forced_mb()) mb = forced_mb();  // the bench hook is explicit: it may ask for a tile larger than rows (tail check)
  if (forced_nc()) nc = forced_nc();
  while (nc > 1 && (lay::n_tiles(ng) % nc) != 0) nc /= 2;
  return {mb, nc, ku};
}

template <int KIND, bool TILED>
sycl::event launch_gemm(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups,
                        int kg, int ng, void *out) {
  const TileCfg tc = tile_cfg(rows, groups, kg, ng);
  if constexpr (KIND == 1) return launch_gemm_c691<1, TILED>(q, x, w, ws, rows, groups, kg, ng, out);  // non-rounded f32: the c691 kernel (not a prompt path)
  // (mb, nc, ku) -> instantiated (NB, NC, KU); the c840 bench variants
  if (tc.mb == 32 && tc.nc == 1 && tc.ku == 1) return launch_gemm_c691<KIND, TILED>(q, x, w, ws, rows, groups, kg, ng, out);  // production A/B force: c691 verbatim
  if (tc.mb == 96 && tc.nc == 1) return launch_gemm_tile<KIND, TILED, 12, 1, 2>(q, x, w, ws, rows, groups, kg, ng, out);  // 96 rows x 16 cols
  if (tc.mb == 64 && tc.nc == 1) return launch_gemm_tile<KIND, TILED, 8, 1, 2>(q, x, w, ws, rows, groups, kg, ng, out);   // 64 rows x 16 cols
  if (tc.mb == 32 && tc.nc == 2) return launch_gemm_tile<KIND, TILED, 4, 2, 2>(q, x, w, ws, rows, groups, kg, ng, out);   // 32 rows x 32 cols  (auto)
  if (tc.mb == 16 && tc.nc == 4) return launch_gemm_tile<KIND, TILED, 2, 4, 1>(q, x, w, ws, rows, groups, kg, ng, out);   // 16 rows x 64 cols
  if (tc.ku == 2) return launch_gemm_tile<KIND, TILED, 4, 1, 2>(q, x, w, ws, rows, groups, kg, ng, out);                 // 32 rows x 16 cols, k batch 32
  return launch_gemm_tile<KIND, TILED, 4, 1, 1>(q, x, w, ws, rows, groups, kg, ng, out);
}
}  // namespace

void trunk_xmx_set_tile(int mb, int nc, int ku) {  // bench hook: force the row tile (32 / 64 / 96), column tile (1 / 2 / 4) and k batch (1 / 2); 0 = auto / env
  forced_mb() = (mb == 32 || mb == 64 || mb == 96) ? mb : 0;
  forced_nc() = (nc == 1 || nc == 2 || nc == 4) ? nc : 0;
  forced_ku() = (ku == 1 || ku == 2) ? ku : 0;
}

sycl::event fp8_gemm_xmx_u16(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k,
                             uint16_t *out) {
  if (!lay::plain_shape_ok(rows, n, k)) throw std::invalid_argument("fp8_gemm_xmx_u16: unsupported shape");
  return launch_gemm<0, false>(q, x, w, ws, rows, 1, k, n, out);
}
sycl::event fp8_gemm_xmx_f32(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k,
                             float *out, bool round_out) {
  if (!lay::plain_shape_ok(rows, n, k)) throw std::invalid_argument("fp8_gemm_xmx_f32: unsupported shape");
  return round_out ? launch_gemm<2, false>(q, x, w, ws, rows, 1, k, n, out) : launch_gemm<1, false>(q, x, w, ws, rows, 1, k, n, out);
}
sycl::event fp8_gemm_grouped_xmx(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups,
                                 int kg, int ng, uint16_t *out) {
  if (!lay::grouped_shape_ok(rows, groups, kg, ng)) throw std::invalid_argument("fp8_gemm_grouped_xmx: unsupported shape");
  return launch_gemm<0, false>(q, x, w, ws, rows, groups, kg, ng, out);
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
