// Xenithium · ds41 mHC + RMS norm + act-quant, one launch per mixer boundary (job c732, decode path, rows < 16).
// Today (hc_fused.hpp + forward_ops): per layer 10 launches = [partial, pre_finish, rmsnorm, fq] + [post_partial, finish4, pre, rmsnorm, fq]
// + [post_round_y]. Here: 2 launches per layer.
//   hc_norm_fused<POST,ROUND>: ONE launch that does, per row,
//     (POST) out = post(y [bf16-rounded if ROUND], res, coef_in)            (the previous block's hc_post, each partial group its own stream slice)
//     partial = the next mix's split-K partial of x (= out when POST)       (nsplit work-groups, the c510 fused partial, same bits)
//     the LAST partial group to arrive (device atomic counter, self-resetting) runs finish4 -> coef_out
//     one extra work-group per row: y = pre(x, coef_in) -> bf16 round -> RMS norm (the as-coded 128-lane reduction order) -> xn (bf16)
//     -> act_quant fp8 fake quant (groups of 32) -> xn_q
//   All arithmetic is the as-coded arithmetic (hc_fused_body.hpp, forward_ops rmsnorm, attn fq_fp8_block): the outputs are bit-identical.
// Switch (default OFF): XEN_DS41_HC_NORM=1 (hc_norm_enabled()); the engine falls back to the c510 launches otherwise or when
// hc_norm_shape_ok() is false.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdlib>
#include <cstring>

#include "ds41/hc_fused.hpp"

namespace xenithium::kernels::ds41 {

inline bool hc_norm_enabled() {
  const char *e = std::getenv("XEN_DS41_HC_NORM");
  return e && *e && std::strcmp(e, "0") != 0;
}

inline constexpr int kHcNormMaxD = 5120;     // SLM row buffer
inline constexpr int kHcNormMaxSplit = 32;   // SLM partial buffer
inline constexpr int kHcNormMaxRows = 15;    // the 1-row-per-group tiling; >= 16 rows use the 4-row c510 launches

inline bool hc_norm_shape_ok(int64_t hidden, int nsplit, int rows) {
  if (!(hc_fused_shape_ok(hidden, nsplit) && hidden <= kHcNormMaxD && hidden % 256 == 0 && nsplit >= 1 && nsplit <= kHcNormMaxSplit && rows >= 1 && rows <= kHcNormMaxRows)) return false;
  // c738 (audit): the partial group covers a chunk of the 4 * hidden mixer inputs with 256 items x 4 tiles (<= 1024), and the POST path needs a chunk not to straddle two streams
  const int64_t K = 4 * hidden, chunk = hc_chunk(K, nsplit);
  return chunk >= 1 && chunk <= 1024 && hidden % chunk == 0;
}

// counter: rows ints, ZERO at first use; each launch leaves it zero again (graph replay needs no reset).
// POST=false: x is the stream (read), y/res/out unused; POST=true: out = post(y, res, coef_in) is written (out != res), x unused.
// ROUND: y is rounded to bf16 first (the FFN output; the attention output is already rounded by its GEMM).
// fn/base/params: the NEXT mix (this block's partial + finish). coef_in: carried pre(+post) coefficients of the previous finish.
// xn/xn_q: bf16 rows x hidden. Y_PRE (the fp32 pre-mix) is NOT written (only the norm reads it); the engine must not tap it.
template <bool POST, bool ROUND>
sycl::event hc_norm_fused(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *y, const hcbf16 *res, const float *coef_in,
                          hcbf16 *out, const float *fn, const float *base, const HcParams &p, float *partial, int *counter, float *coef_out,
                          const float *norm_w, float eps, uint16_t *xn, uint16_t *xn_q);

}  // namespace xenithium::kernels::ds41
