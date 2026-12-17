// Xenithium · ds41 hyper-connection (mHC) launches for DeepSeek-V4.1-Flash: 4 streams x hidden 5120, Sinkhorn mixing.
// Launch wrappers only; the math is in hc_body.hpp (shared with the host emulation tests). Compile-only until the M2 GPU window.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "ds41/hc_body.hpp"

namespace xenithium::kernels::ds41 {

using bf16 = sycl::ext::oneapi::bfloat16;

struct HcShape {
  int hidden = 5120;   // D
  int nsplit = 20;     // split-K work-groups per row for the flat GEMV (K = 4 * D = 20480 -> 1024 each)
  int64_t flat() const { return static_cast<int64_t>(kHcS) * hidden; }
};

// Step 1: partial[row][split][25] = 24 dots of fn[24][K] with the row's flat streams x[row][K] + sum of squares. fn fp32 (hc_fn).
template <class T>
sycl::event hc_mix_partial(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *fn, float *partial);
// Step 2: coef[row][24] (pre | post | comb) from the partials (RMS, scale, base, sigmoid, 4x4 Sinkhorn x iters). One work-item per row.
sycl::event hc_mix_finish(sycl::queue &q, const HcShape &s, int rows, const float *partial, const float *base, const HcParams &p, float *coef);
// Both, back to back on one queue (in-order).
template <class T>
sycl::event hc_mix(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *fn, const float *base, const HcParams &p, float *partial, float *coef);

// TP4 row-slice mixer: partial[row][split][mcount + 1] for the mix rows of fn_slice (fn_slice = fn + m0 * K), one work-group
// per (row, split) exactly as hc_mix_partial; hc_mix_rows_finish sums the splits in split order into mixes [rows][mcount] and
// ss [rows] (ss is the same on every card). After gathering the per-rank mixes into [rows][24], hc_finish_mixes runs the same
// RMS / scale / Sinkhorn as hc_finish_row. Bit identical to hc_mix_partial + hc_mix_finish.
template <class T>
sycl::event hc_mix_partial_rows(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *fn_slice, int mcount, float *partial);
sycl::event hc_mix_rows_finish(sycl::queue &q, const HcShape &s, int rows, const float *partial, int mcount, float *mixes, float *ss);
sycl::event hc_finish_mixes(sycl::queue &q, const HcShape &s, int rows, const float *mixes, const float *ss, const float *base, const HcParams &p, float *coef);

// hc_pre: y[row][D] (fp32) = sum_h pre[h] x[row][h][D].
template <class T>
sycl::event hc_pre(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *coef, float *y);
// hc_post: out[row][h][D] = post[h] y + sum_j comb[j][h] residual[row][j][D]. out may equal residual (each item reads all four
// streams of its column before it writes them).
template <class T>
sycl::event hc_post(sycl::queue &q, const HcShape &s, int rows, const float *y, const T *residual, const float *coef, T *out);
// c542: hc_post with y rounded to bf16 on read (replaces round_bf16_f32(y) + hc_post when nothing else reads the rounded y)
sycl::event hc_post_round_y(sycl::queue &q, const HcShape &s, int rows, const float *y, const sycl::ext::oneapi::bfloat16 *residual, const float *coef,
                            sycl::ext::oneapi::bfloat16 *out);

}  // namespace xenithium::kernels::ds41
