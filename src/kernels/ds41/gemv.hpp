// Xenithium · ds41 (c542): bandwidth GEMV kernels for the decode / small-rows path. One 16-lane sub-group per pair of output columns, one
// 16-byte weight load per lane per 128-element block, a FIXED per-output summation order (lane partials in element order, then an xor
// butterfly 8, 4, 2, 1) that does not depend on `rows`: the exact arithmetic is written out in src/arch/ds41/gemv_twin.hpp and checked on the host
// by tests/ds41_gemv_test.cpp. Compile-only until a card window. Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "ds41/moe.hpp"

namespace xenithium::kernels::ds41 {

// out[r][j] = sum_k x[r][k] * w[j][k]; same contract as ops::gemm_bf16 (X = uint16_t bf16 bits or float; O = uint16_t -> round to nearest
// even, O = float with round_out -> rounded to a bf16 value). Instantiated for (u16,u16) (u16,float) (float,float).
template <class X, class O>
sycl::event gemv_bf16(sycl::queue &q, const X *x, const uint16_t *w, int rows, int n, int k, O *out, bool round_out);
// same contract as ops::gemm_bf16_grouped (wo_a); bf16 in and out.
sycl::event gemv_bf16_grouped(sycl::queue &q, const uint16_t *x, const uint16_t *w, int rows, int groups, int kg, int ng, uint16_t *out);
// shared_gate_up<bf16, bf16> / shared_down<bf16>: same contracts as moe.hpp, bf16 weights only.
sycl::event shared_gate_up_v2(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const bf16 *w1, const bf16 *w3, float *sact);
sycl::event shared_down_v2(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const bf16 *w2, float *y);

// c542 fp8 trunk: the same four kernels reading the checkpoint's e4m3 codes w8 and e8m0 block scales s8 (32 x 32 blocks, s8 [ceil(n/32)][ceil(k/32)]);
// every weight is decoded to the exact float of its bf16 value and accumulated in the SAME order, so the output is bit identical to the bf16 kernel
// run on the dequantised tensor (tests/ds41_gemv_fp8_test.cpp). Instantiated for the same (X, O) as gemv_bf16.
template <class X, class O>
sycl::event gemv_fp8(sycl::queue &q, const X *x, const uint8_t *w8, const uint8_t *s8, int rows, int n, int k, O *out, bool round_out);
// wo_a: w8 [groups * ng][kg] with s8 [ceil(groups * ng / 32)][ceil(kg / 32)]; ng must be even.
sycl::event gemv_fp8_grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w8, const uint8_t *s8, int rows, int groups, int kg, int ng, uint16_t *out);
// shared expert: w1 / w3 [inter][hidden] and w2 [hidden][inter], each with its own scales [ceil(rows / 32)][ceil(cols / 32)].
sycl::event shared_gate_up_fp8_v2(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const uint8_t *w1, const uint8_t *s1, const uint8_t *w3,
                                  const uint8_t *s3, float *sact);
sycl::event shared_down_fp8_v2(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const uint8_t *w2, const uint8_t *s2, float *y);

}  // namespace xenithium::kernels::ds41
