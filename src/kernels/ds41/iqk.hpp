// Xenithium - ds41 compact-expert launches (IQ1_XS / IQ2_XXS / IQ1_S / IQ1_M experts, FORMATS.md): routed-expert gate_up and down for
// 1 row (decode) and 2-16 rows (verify window), plus a plain GEMV (single weight matrix, R activation rows) for tests and microbenchmarks.
// Dequantisation in registers, fp32 math, exact-path dot contract of iqk_body.hpp (bit-identical to the host reference).
// Our port on Xenithium (Niluthon, Apache-2.0); ggml IQ formats (MIT); kernel-shape ideas credit Maya (no licence, ideas only).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "ds41/iqk_body.hpp"

namespace xenithium::kernels::ds41 {

using bf16 = sycl::ext::oneapi::bfloat16;

struct IqMoeShape {
  int hidden = 5120;
  int inter = 2304;
  int topk = 6;        // <= 8
  float limit = 10.f;  // swiglu_limit
  bool ref_round = true;  // reference roundings, as moe.hpp MoeShape::ref_round (whole-inter launches only)
};

// Per-expert device-accessible byte pointers (hot experts on the card; the existing pointer-table idea) and format codes (kIqXs..kIqM).
// gu: gate rows [inter] then up rows [inter], each row hidden/256 blocks; dn: [hidden] rows of inter/256 blocks.
struct IqExpertTable {
  const uint8_t *const *gu = nullptr;
  const uint8_t *const *dn = nullptr;
  const uint8_t *gu_fmt = nullptr;
  const uint8_t *dn_fmt = nullptr;
};

// act[row * topk + j][inter] = clamped swiglu(gate x, up x) * weight[row][j] for expert idx[row][j] (idx < 0: zeros).
template <class T>
sycl::event iq_moe_gate_up(sycl::queue &q, const IqMoeShape &s, int rows, const T *x, const int *idx, const float *weight, const IqExpertTable &t, float *act);
// y[row][hidden] = sum over picks of w2_e act (ref_round: each expert output rounded to bf16, picks added in ascending expert id; else pick order).
sycl::event iq_moe_down(sycl::queue &q, const IqMoeShape &s, int rows, const int *idx, const IqExpertTable &t, const float *act, float *y);

// y[r][n] = dot(W row n, x[r]) for r < R, n < N. W: N rows of nb blocks of format fmt, back to back. `rows_kernel` = one pass over the weights for all R
// rows (R <= 16); otherwise one launch-equivalent per row (plain). Both give identical bits.
template <class T>
sycl::event iq_gemv(sycl::queue &q, int fmt, int N, int nb, int R, const T *x, const uint8_t *W, float *y, bool rows_kernel);

// ---- FAST path (q8 activations + integer dots, iqk_body.hpp) ----------------------------------------------------------------------------------
struct IqQ8Buf { int8_t *q; float *d; int16_t *gs; };
// Quantise rows x K activations (K % 32 == 0) to the q8 layout: q [rows][K], d [rows][K/32], gs [rows][K/8].
template <class T>
sycl::event iq_quant_rows(sycl::queue &q, int rows, int K, const T *x, const IqQ8Buf &out);
// Same as iq_moe_gate_up but x is already q8, and act comes out q8 too (block of 32 inter columns per work-group), ready for iq_moe_down_q8.
// act8 layout: rows * topk "rows" of length inter.
sycl::event iq_moe_gate_up_q8(sycl::queue &q, const IqMoeShape &s, int rows, const IqQ8 &x, const int *idx, const float *weight, const IqExpertTable &t, const IqQ8Buf &act8);
sycl::event iq_moe_down_q8(sycl::queue &q, const IqMoeShape &s, int rows, const int *idx, const IqExpertTable &t, const IqQ8 &act8, float *y);
sycl::event iq_gemv_q8(sycl::queue &q, int fmt, int N, int nb, int R, const IqQ8 &x, const uint8_t *W, float *y, bool rows_kernel);

}  // namespace xenithium::kernels::ds41
