// Xenithium · muse arch: the B70 (SYCL) kernels of the Muse-Glimmer-1.5-30B GPU path.
// Changed in 2026 by nxtlvltech: new file for the GPU path (not upstream; see NOTICE, CHANGES.md).
//
// Weight layout = the B-Line dense W4 `ct_zp` group-32 layout the `muse-text-w4g32` pack stores (and the engine's
// `src/kernels/gemm/w4a16_rows.cpp` reads, `W4Layout::ct_zp`, `kW4ZpGroup` = 32):
//   .weight_packed      I32 [n][k/8]   word j = columns 8j..8j+7, code i at bits 4i (raw q 0..15)
//   .weight_scale       F16 [n][k/32]  per row, per 32-k group
//   .weight_zero_point  I32 [n/8][k/32]: 8 four-bit zero points per word along n, nibble r%8 = row r
//   dequant: w = bf16_round((q - z) * s)   (the rounding the CPU w4g32 reference does: w4g32 deq -> BF16 -> F32)
// Arithmetic: F32 activations, F32 dot accumulation, F32 KV cache. The reference is the M1 host forward over the
// w4g32 pack (`/mnt/nas/muse/quant/fwd-w4g32`).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::muse::gpu {

struct W4Mat {
  const uint32_t *codes = nullptr;    // [n][k/8]
  const sycl::half *scale = nullptr;  // [n][k/32] (F16 bits)
  const uint32_t *zp = nullptr;       // [n/8][k/32]
  int n = 0, k = 0;
};

// Decode rows per GEMV launch: a work-group keeps up to this many input rows' accumulators so the weights are
// read once per group of rows (prefill); decode uses the 1-row instantiation.
inline constexpr int kGemvRows = 16;

// h = scaleless RMSNorm(embed row `token`, eps), the embedding row dequantised from W4.
void embed_norm(sycl::queue &q, const W4Mat &embed, int32_t token, float eps, float *h);

// y[r][n] = W4[n,k] * x[r][k], r in [0, rows); x row stride k, y row stride n.
void gemv_w4(sycl::queue &q, const W4Mat &w, const float *x, int rows, float *y);

// Per-head scaleless RMSNorm on Q (times qk_scale) and K, RoPE on the local layers only (half-split / NEOX),
// and the KV cache write. rows rows at positions pos0 + r. q_in/q_out: [rows][heads*head_dim]; k_in/v_in:
// [rows][kv_heads*head_dim]; caches: [cap][kv_heads*head_dim]; local layers use the ring slot pos % cap.
// q_in may equal q_out.
void qk_rope_kv(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, float *q_out, float *k_cache, float *v_cache,
                int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim, float qk_scale, float eps, bool local,
                int64_t cap);

// Gated GQA: out[row][h][d] = sigmoid(gate[row][h][d]) * softmax(q.k / sqrt(head_dim)) . v over the causal context
// ([pos - window + 1, pos] on local layers, [0, pos] on global). q: [rows][heads*head_dim]; gate/out:
// [rows][heads*head_dim]; caches [cap][kv_heads*head_dim]. One work-group per (row, head): 128 items = 8
// sub-groups of 16 lanes, each sub-group owns every 8th context position, then the 8 partial softmaxes merge in SLM.
void gated_attn(sycl::queue &q, const float *q_in, const float *k_cache, const float *v_cache, const float *gate, float *out, int rows, int64_t pos0,
                int heads, int kv_heads, int head_dim, bool local, int64_t cap, int64_t window);

// out[row] = rmsnorm(x[row], gain, eps)  (x: [rows][n]).
void rms_norm_rows(sycl::queue &q, const float *x, const float *gain, int n, float eps, int rows, float *out);
// out[row] = resid[row] + rmsnorm(x[row], gain, eps). out may equal resid.
void rms_norm_add_rows(sycl::queue &q, const float *x, const float *gain, int n, float eps, const float *resid, int rows, float *out);
// out[i] = silu(gate[i]) * up[i] over rows*n elements.
void swiglu_rows(sycl::queue &q, const float *gate, const float *up, int n, int rows, float *out);
// logits = cap * tanh(logits * mult / cap) in place over rows*n elements (the head's output multiplier + softcap).
void softcap_rows(sycl::queue &q, float *logits, int n, int rows, float mult, float cap);

}  // namespace xenithium::arch::muse::gpu
