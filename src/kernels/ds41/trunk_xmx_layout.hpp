// Xenithium · ds41 dense trunk FP8 GEMM on XMX: shapes, tile layouts and the FP8 -> bf16 decode bit formula.
// Host-only header (no SYCL): shared by forward_ops.cpp (dispatch predicates), the XMX kernel TU and the host test.
// Our port on Xenithium (Apache-2.0); DeepSeek-V4.1 reference (MIT).
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace xenithium::kernels::ds41::trunk_xmx {

// A work-item owns kRows rows x kCols columns; each k step is kKStep (one bf16 DPAS call), and the
// e8m0 weight scale grid is kScaleBlock x kScaleBlock (32 x 32 in this checkpoint, SPEC 1.1 / FORMAT.md).
inline constexpr int kRows = 32;
inline constexpr int kCols = 16;
inline constexpr int kKStep = 16;
inline constexpr int kScaleBlock = 32;
inline constexpr int kRowsPerDpas = 8;
inline constexpr int kRowBlocks = kRows / kRowsPerDpas;  // 4 DPAS chains

// XEN_DS41_TRUNK_XMX: default off; unset / "" / "0" = off, anything else = on. Parsed once per process.
inline bool trunk_xmx_parse(const char *e) { return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0'); }
inline bool trunk_xmx_enabled() {
  static const bool on = trunk_xmx_parse(std::getenv("XEN_DS41_TRUNK_XMX"));
  return on;
}

// Calls with fewer than 32 rows (decode / short prefill) keep the existing kernels.
inline constexpr int kMinRows = 32;

// Device tile-grid count: one work-item per (32-row, 16-col) output tile; must fit the device int gid.
inline bool tile_grid_ok(int rows, int n) {
  if (rows < kMinRows || n <= 0 || n % kCols != 0) return false;
  const int64_t mt = (static_cast<int64_t>(rows) + kRows - 1) / kRows;
  return mt * (n / kCols) <= static_cast<int64_t>(std::numeric_limits<int>::max());
}

// Plain/general GEMM: x [rows][k] bf16 bits, w [n][k] e4m3, ws [ceil(n/32)][ceil(k/32)] e8m0.
// The 16-column tile never crosses a 32-column scale block (n0 is a multiple of 16).
inline bool plain_shape_ok(int rows, int n, int k) {
  // The device B gather uses a 32-bit byte offset into w: n*k bytes must stay in range.
  return rows >= kMinRows && rows <= 1000000 && n > 0 && k > 0 && n % kCols == 0 && k % kScaleBlock == 0 &&
         static_cast<int64_t>(n) * k <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
         tile_grid_ok(rows, n);
}
// Grouped GEMM (wo_a): x [rows][groups][kg], w [groups*ng][kg], out [rows][groups*ng].
inline bool grouped_shape_ok(int rows, int groups, int kg, int ng) {
  if (rows < kMinRows || rows > 1000000 || groups <= 0 || kg <= 0 || ng <= 0 || ng % kScaleBlock != 0 ||
      kg % kScaleBlock != 0)
    return false;
  const int64_t ncols = static_cast<int64_t>(groups) * ng;
  if (ncols > static_cast<int64_t>(std::numeric_limits<int>::max())) return false;
  if (static_cast<int64_t>(groups) * kg > static_cast<int64_t>(std::numeric_limits<int>::max())) return false;
  return ncols * kg <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) && tile_grid_ok(rows, static_cast<int>(ncols));
}
// Shared gate+up: x [rows][hidden], w1/w3 [inter][hidden], out sact [rows][inter].
inline bool shared_gate_up_shape_ok(int rows, int hidden, int inter) {
  return rows >= kMinRows && rows <= 1000000 && hidden > 0 && inter > 0 && hidden % kScaleBlock == 0 &&
         inter % kScaleBlock == 0 &&
         static_cast<int64_t>(inter) * hidden <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
         tile_grid_ok(rows, inter);
}
// Shared down: x sact [rows][inter] (f32, exact bf16 values), w2 [hidden][inter], y [rows][hidden].
inline bool shared_down_shape_ok(int rows, int hidden, int inter) {
  return rows >= kMinRows && rows <= 1000000 && hidden > 0 && inter > 0 && hidden % kCols == 0 &&
         inter % kScaleBlock == 0 &&
         static_cast<int64_t>(hidden) * inter <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
         tile_grid_ok(rows, hidden);
}

// One-time stderr evidence line when the XMX dispatch is actually taken (per family name, process lifetime).
// Only called from the XMX branches, so a default-off process prints nothing.
inline void note_taken(const char *family, int rows, int n, int k) {
  static std::mutex mu;
  static std::vector<std::string> seen;
  const std::lock_guard<std::mutex> lock(mu);
  if (std::find(seen.begin(), seen.end(), family) != seen.end()) return;
  seen.emplace_back(family);
  std::fprintf(stderr, "[c691] XEN_DS41_TRUNK_XMX path taken: %s rows=%d n=%d k=%d\n", family, rows, n, k);
  std::fflush(stderr);
}

inline constexpr int m_tiles(int rows) { return (rows + kRows - 1) / kRows; }
inline constexpr int n_tiles(int n) { return n / kCols; }

// c840: tile of the trunk XMX GEMM (one work-item = mb rows x nc*16 columns; 32 x 16 = the c691 tile). The row tile (mb = 32 / 64 / 96) decodes each
// weight tile once per mb rows instead of once per 32; the column tile (nc = 1 / 2 / 4) loads each activation row once per nc columns instead of once per
// 16 (the activation traffic dominates: every output row is read once per output-column tile). The k batch is 32 k per activation load whenever k permits
// (plain_shape_ok / grouped_shape_ok require k % 32 == 0, so every supported shape does). Every row keeps its own DPAS chain and the k order is the same
// for every tile: the outputs are BIT-IDENTICAL to the c691 kernel. The shape predicates above stay conservative (they check the 32-row grid).
inline constexpr int kTileItems64 = 512;  // work-items at nc = 2 needed for the 32-column tile (wo_a 1024, wo_b 640, wq_b 4096 at R = 512; wq_a 160, wkv 64 stay at nc = 1)
struct TrunkTile {
  int mb, nc;
};
inline TrunkTile trunk_tile(int rows, int ntiles) {
  // c840 one-card bench (R=512 / 1024, the five TP4 shapes): the 32-row x 32-column tile with a 32-k batch wins wherever the grid fills the device;
  // the narrow projections (wq_a n=320 -> 160 items at nc=2, wkv n=128 -> 64) keep the 32 x 16 tile. 64 / 96-row tiles are selectable by env, not auto.
  if (rows >= 32 && ((rows + 31) / 32) * (ntiles / 2) >= kTileItems64) return {32, 2};
  return {32, 1};
}
inline int trunk_tile_ku(int kg) { return (kg % 32 == 0) ? 2 : 1; }

// VNNI / DPAS layouts (same as src/kernels/pack.cpp dense_offset and src/kernels/gemm/dense.cpp):
//   B operand: simd<bf16, 256> = 16 columns x 16 k; bf16 element (k, col) is at (k/2)*32 + col*2 + (k&1);
//              as uint32 dwords, k pair kp = k/2 and column col are at kp*16 + col.
//   A operand: simd<bf16, 128> = 8 rows x 16 k; element (row, k) is at row*16 + k.
//   accumulator: simd<float, 128> = 8 rows x 16 columns; element (row, col) is at row*16 + col.
inline constexpr int b_elem(int k_in_step, int col) { return (k_in_step / 2) * 32 + col * 2 + (k_in_step & 1); }
inline constexpr int b_dword(int k_pair, int col) { return k_pair * 16 + col; }
inline constexpr int a_elem(int row_in_8, int k_in_step) { return row_in_8 * 16 + k_in_step; }
inline constexpr int y_elem(int row_in_8, int col) { return row_in_8 * 16 + col; }

// Weight and scale addresses for a 16-column tile at row n0 and a 16-k step at k0 (n0, k0 multiples of 16;
// scales stride sk = ceil(k / 32) = k / 32 for every supported shape).
inline int64_t w_tile_offset(int n0, int k0, int kg) { return static_cast<int64_t>(n0) * kg + k0; }
inline int64_t scale_tile_offset(int n0, int k0, int sk) {
  return static_cast<int64_t>(n0 / kScaleBlock) * sk + k0 / kScaleBlock;
}

// Grouped mapping: global column tile nt -> (group, local 16-col tile inside ng).
struct GroupTile {
  int group;
  int local;
};
inline constexpr GroupTile group_tile(int nt, int ng_tiles) { return {nt / ng_tiles, nt % ng_tiles}; }
inline int64_t grouped_x_offset(int row, int group, int groups, int kg) {
  return static_cast<int64_t>(row) * groups * kg + static_cast<int64_t>(group) * kg;
}
inline int64_t grouped_y_offset(int row, int group, int anon, int ng) {
  return static_cast<int64_t>(row) * anon * ng + static_cast<int64_t>(group) * ng;
}

// ---- exact e4m3 x e8m0 decode (host reference, same numbers as forward_ops.cpp's e4m3f / e8m0f) ----
inline float pow2i(int e) { return std::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23); }
inline float e4m3_exact(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return __builtin_nanf("");
  const float v = (e == 0) ? static_cast<float>(m) * 0.125f * pow2i(-6)
                           : (1.0f + static_cast<float>(m) * 0.125f) * pow2i(e - 7);
  return (b & 0x80) ? -v : v;
}
inline float e8m0_exact(uint8_t b) {
  if (b == 255) return __builtin_nanf("");
  const int e = static_cast<int>(b) - 127;
  if (e >= -126) return pow2i(e);
  return std::bit_cast<float>(1u << (e + 149));
}
inline uint16_t bf16_bits_exact(float v) {  // exact value -> its bf16 bit pattern (lower 16 bits zero for these products)
  return static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
}
inline uint16_t bf16_bits_rne(float v) {
  uint32_t u = std::bit_cast<uint32_t>(v);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// The device kernel's vector decode: fp32 bits (((code & 0x7f) << 20) | sign) times 2^(scale - 7), then
// the upper 16 bits (bf16). Valid when the product is exactly a bf16 (this checkpoint's e8m0 scale bytes
// are 113..121, observed across all 40 trunk layers) and scale <= 134 (2^(scale-7) is a normal fp32 power of two).
inline uint16_t decode_bf16_fast(uint8_t code, uint8_t scale) {
  const uint32_t raw = (static_cast<uint32_t>(code & 0x7f) << 20) | ((code & 0x80) ? 0x80000000u : 0u);
  const uint32_t sf = (static_cast<uint32_t>(scale) + 120u) << 23;  // 2^(scale - 127) * 2^120 = 2^(scale - 7)
  const float v = std::bit_cast<float>(raw) * std::bit_cast<float>(sf);
  return static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
}

// Decode one 16-col x 16-k weight tile into the B layout (256 bf16 values, b_elem(k, col)).
inline void decode_b_tile_host(const uint8_t *w, const uint8_t *ws, int n0, int k0, int kg, int sk, uint16_t out[256]) {
  const uint8_t scale = ws[scale_tile_offset(n0, k0, sk)];
  for (int col = 0; col < kCols; ++col) {
    const uint8_t *row = w + w_tile_offset(n0 + col, k0, kg);
    for (int k = 0; k < kKStep; ++k) out[b_elem(k, col)] = decode_bf16_fast(row[k], scale);
  }
}

}  // namespace xenithium::kernels::ds41::trunk_xmx
