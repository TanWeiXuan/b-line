// Xenithium · ds41 routed + shared expert launches for DeepSeek-V4.1-Flash: hidden 5120, 384 routed experts of 2304, top-6,
// clamped SwiGLU, int4 g128 experts (weight format v1, see moe_body.hpp), bf16 shared expert. TP slices of the inter dimension
// (inter 2304 / 6 = 384 = 3 groups per card, DESIGN D2) are the [c0, c0 + nc) column range: every launch works on one slice and
// the six slices' y are summed by the (later) 6-card wire. Compile-only until the M2 GPU window.
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek-V4.1 reference (MIT).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "ds41/moe_body.hpp"

namespace xenithium::kernels::ds41 {

using bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kMoeFmtW4 = 0;   // int4 g128 tiles, fp16 scale per 128 k (weight format v1)
inline constexpr int kMoeFmtXF4 = 1;  // DeepSeek's mxfp4 unchanged: E2M1 tiles, e8m0 scale per 32 k (DESIGN D5, lossless)

struct MoeShape {
  int hidden = 5120;
  int inter = 2304;    // full expert width
  int topk = 6;        // <= 8
  float limit = 10.f;  // swiglu_limit
  int c0 = 0;          // this slice's first inter column (multiple of 128)
  int nc = 2304;       // slice width (multiple of 128; 384 at TP6)
  int fmt = kMoeFmtW4; // expert weight format (the table below must carry the matching scales)
  // c220 m5-ffn: the reference's roundings (model.py Expert / MoE): gate and up rounded to bf16 before the clamp / silu, the SwiGLU
  // product (times the route weight) rounded to bf16, and, when this launch covers the whole inter dimension (nc == inter, i.e. no TP
  // slicing), every routed expert output rounded to bf16 and the picks summed in ascending expert id, the shared expert output rounded to
  // bf16 before it is added. false = the first-draft fp32 dataflow (pick order, no roundings).
  bool ref_round = true;
};

// Per-expert pointers (device or pinned-host accessible; hot experts on the card, cold in host RAM, the existing pointer-table idea).
// gu: gate | up concatenated along n (n = 2 * inter, k = hidden): codes [k/128][n/16][1024], scales fp16 [k/128][n].
// dn: n = hidden, k = inter: codes [inter/128][hidden/16][1024], scales fp16 [inter/128][hidden].
struct ExpertTable {
  const uint8_t *const *gu_codes = nullptr;
  const uint16_t *const *gu_scales = nullptr;
  const uint8_t *const *dn_codes = nullptr;
  const uint16_t *const *dn_scales = nullptr;
  // XF4 only (MoeShape::fmt == kMoeFmtXF4): e8m0 bytes, gu [hidden / 32][2 * inter], dn [inter / 32][hidden]; the fp16 pointers stay null.
  const uint8_t *const *gu_s8 = nullptr;
  const uint8_t *const *dn_s8 = nullptr;
};

// act[row * topk + j][nc] = clamped swiglu(w1 x, w3 x) * weight[row][j] for the expert idx[row][j] (idx < 0: zeros).
// c542: ext_sel (optional, device [rows * topk]): a pick with ext_sel >= 0 is computed elsewhere (the CPU) and skipped here (act row zero).
template <class T>
sycl::event moe_gate_up(sycl::queue &q, const MoeShape &s, int rows, const T *x, const int *idx, const float *weight, const ExpertTable &t, float *act,
                        const int *ext_sel = nullptr);
// y[row][hidden] = sum over the picks of w2_e act (the slice's partial). Overwrites y. ref_round with a whole-inter launch: each expert's
// output is rounded to bf16 and the picks are added in ascending expert id (the reference's loop over experts); else pick order, fp32.
// c542: ext_sel / ext (optional, device): a pick with ext_sel[row * topk + j] = k >= 0 takes its expert output from ext[k][hidden] (computed
// on the CPU with the same arithmetic, bf16 values) instead of computing it; the picks are still added in ascending expert id of idx.
sycl::event moe_down(sycl::queue &q, const MoeShape &s, int rows, const int *idx, const ExpertTable &t, const float *act, float *y,
                     const int *ext_sel = nullptr, const float *ext = nullptr);

// ---- c545 expert-grouped prefill (rows > 1, non-CPU path, whole-inter launches): bit-identical to moe_gate_up / moe_down ----------------------
// The per-row kernels launch one work-group per (row * topk + j, tile), so a prefill call re-reads an expert's tile once per pick. These launch one
// work-group per (distinct expert, tile) and loop over the (row, j) slots that picked it: the tile's weights are read from DRAM once per call (the
// slot loop is inside one work-group, so the repeats hit L1 / L2), every slot is computed by the SAME column function and the same k-split / slm sum
// order / epilogue as the per-row kernel. Grouping is done on the device: moe_group_build is a one-work-group counting sort of the picks.
// grp scratch (int32, moe_group_ints(rows, topk, n_routed) entries, any contents): [0] = distinct experts, [4 .. 4 + n) expert ids ascending,
// then start offsets (n + 1), then per-expert cursors (n), then the slot list (rows * topk, slot = row * topk + j). Picks with idx < 0, idx >= n_routed or
// ext_sel >= 0 are not listed. The slot order inside an expert is not deterministic (atomics) and does not matter: every slot is independent.
inline int64_t moe_group_ints(int rows, int topk, int n_routed) { return 4 + 3 * static_cast<int64_t>(n_routed) + 1 + static_cast<int64_t>(rows) * topk; }
sycl::event moe_group_build(sycl::queue &q, int rows, int topk, int n_routed, const int *idx, const int *ext_sel, int *grp);
// Same contract and output as moe_gate_up (act rows of skipped picks are zeroed). Needs grp from moe_group_build of the same idx / ext_sel.
template <class T>
sycl::event moe_gate_up_grouped(sycl::queue &q, const MoeShape &s, int rows, const T *x, const int *idx, const float *weight, const ExpertTable &t, float *act,
                                const int *grp, int n_routed, const int *ext_sel = nullptr);
// Same contract and output as moe_down for a WHOLE-inter launch (ref_round && nc == inter; TP slices keep moe_down). part: scratch,
// rows * topk * hidden uint16 (the bf16 bits of every pick's expert output). ext_sel / ext as in moe_down (applied in the combine).
sycl::event moe_down_grouped(sycl::queue &q, const MoeShape &s, int rows, const int *idx, const ExpertTable &t, const float *act, float *y, const int *grp,
                             int n_routed, uint16_t *part, const int *ext_sel = nullptr, const float *ext = nullptr);

// Shared expert (no gate, no route weight; bf16 or fp32 weights, row-major w1/w3 [inter][hidden], w2 [hidden][inter]).
template <class W, class T>
sycl::event shared_gate_up(sycl::queue &q, const MoeShape &s, int rows, const T *x, const W *w1, const W *w3, float *sact /*[rows][nc]*/);
// y[row][hidden] += w2 sact over the slice (ref_round with a whole-inter launch: the shared output is rounded to bf16 first).
template <class W>
sycl::event shared_down(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const W *w2, float *y);

}  // namespace xenithium::kernels::ds41
