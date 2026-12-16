// Xenithium · ds41 (c731): tile-contiguous fp8 GEMV for the attention output projections (wo_a grouped, wo_b plain) at R = 1..8 rows.
// Same arithmetic as gemv_fp8 / gemv_fp8_grouped (src/kernels/ds41/gemv.cpp): per output column 16 lane chains (lane l = elements 8l..8l+7 of every
// 128-element block, blocks ascending, mul then add, no fma), xor butterfly 8, 4, 2, 1. Only the memory layout and the issue pattern change, so the
// output is BIT IDENTICAL to today's kernel. Weights are repacked once at load time (wo_tile_repack_*): inside a row, a group of U blocks
// (U * 128 elements) is stored lane-major, so one lane reads U * 8 contiguous bytes (U = 4: one 32 B load) instead of U separate 8 B loads; the e8m0
// scales are stored [rowblock32][group][lane / 4][u] so a lane reads its U scale bytes with one 4 B load. Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::ds41 {

constexpr int kWoTileMaxRows = 16;  // c757: rows per launch (RP instances 1 / 4 / 8 / 16)
constexpr int kWoTileU = 4;  // blocks per lane per load; k must be a multiple of 128 * kWoTileU (wo_a kg 4096, wo_b k 8192: both)

// Bytes of the repacked scale array of a [n][k] Linear (original scales [ceil(n/32)][k/32]): the same count, ceil(n/32) * k / 32.
inline int64_t wo_tile_scale_bytes(int64_t n, int64_t k) { return ((n + 31) / 32) * (k / 32); }

// One launch each; w8 -> w8t (same size n * k) and s8 -> s8t (same size). Out of place (the caller frees the originals).
sycl::event wo_tile_copy(sycl::queue &q, const uint8_t *src, uint8_t *dst, int64_t n);
sycl::event wo_tile_repack_w(sycl::queue &q, const uint8_t *w8, uint8_t *w8t, int64_t n, int k);
sycl::event wo_tile_repack_s(sycl::queue &q, const uint8_t *s8, uint8_t *s8t, int64_t n, int k);

// rows <= 16 (kWoTileMaxRows). x [rows][groups * kg] bf16 bits; out [rows][groups * ng] bf16 bits (u16) or float (round_out: rounded to a bf16 value).
// groups = 1, ng = n, kg = k is the plain GEMV (wo_b); wo_a: groups 8, kg 4096, ng 1024. cols_per_sg 1 or 2 (ng must be a multiple of it).
// w8t / s8t must be 32 B / 4 B aligned (device allocations are).
template <class O>
sycl::event wo_tile_gemv(sycl::queue &q, const uint16_t *x, const uint8_t *w8t, const uint8_t *s8t, int rows, int groups, int kg, int ng, O *out,
                         bool round_out, int cols_per_sg = 2);

}  // namespace xenithium::kernels::ds41
