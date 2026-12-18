// Xenithium · ds41 dense trunk FP8 GEMMs on XMX (from c691; c763 uses them for TP4 prompt chunks under XEN_DS41_PF_TRUNK, default off).
// Our port on Xenithium (Apache-2.0); DeepSeek-V4.1 reference (MIT).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::ds41 {

// Plain FP8 Linear: x [rows][k] bf16 bits, w [n][k] e4m3, ws [ceil(n/32)][ceil(k/32)] e8m0.
// out[r][j] = sum_k x[r][k] * e4m3(w[j][k]) * e8m0(ws[j/32][k/32]); bf16 bits out (RNE).
sycl::event fp8_gemm_xmx_u16(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws,
                             int rows, int n, int k, uint16_t *out);
// Same with float output; round_out rounds the accumulator to bf16 through fp32 (wo_b).
sycl::event fp8_gemm_xmx_f32(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws,
                             int rows, int n, int k, float *out, bool round_out);
// Grouped wo_a: x [rows][groups][kg], w [groups*ng][kg], ws [ceil(groups*ng/32)][ceil(kg/32)], out [rows][groups*ng] bf16.
sycl::event fp8_gemm_grouped_xmx(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws,
                                 int rows, int groups, int kg, int ng, uint16_t *out);

// c763: the same on the c731 wo_tile layout (XEN_DS41_WO_TILE=1 weights; k / kg multiple of 512): wo_b (f32 out, round_out) and grouped wo_a.
sycl::event fp8_gemm_xmx_f32_tiled(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k, float *out, bool round_out);
sycl::event fp8_gemm_grouped_xmx_tiled(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups, int kg, int ng, uint16_t *out);

// c840 test/bench hook: force the row tile (32 / 64 / 96 rows per work-item) and the k batch (1 = 16 k, 2 = 32 k per activation load); 0 = auto / env.
// Results do not depend on either: every row keeps its own DPAS chain and the k order is unchanged (tests/ds41_trunk_xmx_bench.cpp checks bit identity).
// The production default is the auto rule in trunk_xmx_layout.hpp; XEN_DS41_TRUNK_MB / XEN_DS41_TRUNK_KU override it for an A/B run.
void trunk_xmx_set_tile(int mb, int nc, int ku);

}  // namespace xenithium::kernels::ds41
