// Xenithium · ds41 hyper-connection (mHC) fused launches: the fast, bit-exact replacements for the launches in hc.cpp.
// See hc_fused_body.hpp for the arithmetic (shared with the host emulation test) and hc.hpp for the as-coded launches.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#pragma once

#include <sycl/sycl.hpp>

#include "ds41/hc.hpp"
#include "ds41/hc_fused_body.hpp"

namespace xenithium::kernels::ds41 {

using hcbf16 = sycl::ext::oneapi::bfloat16;

// The fused partial: the as-coded split-K GEMV with the reduction order the as-coded kernel actually uses (16-lane sub-groups,
// halving trees), re-implemented without reduce_over_group. RB rows per work-group share the fn loads; the per-(row, mix)
// accumulation order is unchanged, so RB = 1 and RB = 4 give the same bits. POST also writes out = post(y, res, coef) and
// consumes the bf16-rounded value as x (out must differ from res: the fused kernel is out of place).
template <int RB, bool POST>
sycl::event hc_partial_t(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *y, const hcbf16 *res, const float *coef,
                         hcbf16 *out, const float *fn, float *partial);

// The plain fused partial (the next block's mix of the stream), rb = 1 or 4 rows per work-group.
sycl::event hc_mix_partial_f(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *fn, float *partial, int rb);

// finish4: one sub-group of 16 lanes per row, lane j owns row j of the 4x4 Sinkhorn matrix; the loop divisions go through
// hc_fdiv (correctly rounded, == IEEE). Bit-identical to hc_mix_finish.
sycl::event hc_finish4(sycl::queue &q, const HcShape &s, int rows, const float *partial, const float *base, const HcParams &p, float *coef);

// hc_pre (with the carried coefficients) and the finish of this block's partial in ONE launch: group 0 of each row runs finish4,
// the remaining groups run hc_pre_elem over the hidden size. Valid because the forward's pre uses the carried coefficients, not
// the ones being finished.
sycl::event hc_pre_finish(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *coef_carry, float *y,
                          const float *partial, const float *base, const HcParams &p, float *coef_out);

// hc_post fused with the next block's mix partial: the 20 partial work-groups each own 1024 of the flat 20480 = one stream, so
// each recomputes its slice of post and uses the bf16-rounded values. out != res (the as-coded hc_post may run in place, this
// cannot): the engine needs one extra stream buffer, rows x 4 x hidden bf16. rb = 0 picks 4 rows per work-group at >= 16 rows, 1 below.
sycl::event hc_post_partial(sycl::queue &q, const HcShape &s, int rows, const float *y, const hcbf16 *res, const float *coef, hcbf16 *out,
                            const float *fn, float *partial, int rb = 0);

}  // namespace xenithium::kernels::ds41
