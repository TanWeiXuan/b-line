// Xenithium · ds41 router launches: gate GEMV (384 x 5120), sqrt-softplus scores, bias top-6, normalised weights x route_scale.
// Math in router_body.hpp. Compile-only until the M2 GPU window. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek-V4.1 reference (MIT).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "ds41/router_body.hpp"

namespace xenithium::kernels::ds41 {

using bf16 = sycl::ext::oneapi::bfloat16;

// score[row][e] = sqrt(softplus((gate_w[e] . x[row]) / gate_temp)) in fp32. gate_w [n_experts][hidden] bf16 or fp32 (the gate is a
// trunk tensor, 0.4 MB bf16), x [rows][hidden]. One work-group per (row, 4 experts).
template <class W, class T>
sycl::event router_scores(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, float *score);
// idx[row][topk] (best first) and weight[row][topk] from score + bias[n_experts] (fp32). One work-item per row.
sycl::event router_select(sycl::queue &q, const RouterParams &p, int rows, const float *score, const float *bias, int *idx, float *weight);
// Both; score is the scratch [rows][n_experts].
template <class W, class T>
sycl::event router_route(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, const float *bias, float *score, int *idx, float *weight);

// c734 (default OFF, not used by the engine unless XEN_DS41_ROUTER_FAST=1 is wired in): router with
//  - the gate dot in the SAME per-item order as router_dot (items lid, lid + 128, ... ascending, mul then add, reduce_over_group over 128 items)
//    but with 8 loads in flight (bit identical scores),
//  - the top-k as 6 parallel arg-max rounds (key = ordered score bits, lowest id wins ties; same picks as router_select_row),
//  - fused = the last work-group of a row (atomic counter) does the selection inside the same launch; false = a second launch.
// counter: int[rows] in device memory, zero at first use; the last work-group resets it (replay / graph safe, one in flight per buffer).
// epg = experts per work-group (1, 2, 4 or 8). n_experts <= 512, topk <= kRouterMaxTopk.
// the parallel selection alone (one work-group per row; same contract as router_select).
sycl::event router_select_par(sycl::queue &q, const RouterParams &p, int rows, const float *score, const float *bias, int *idx, float *weight);
template <class W, class T>
sycl::event router_route_fast(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, const float *bias, float *score, int *idx,
                              float *weight, int *counter, int epg, bool fused);

// c738: the score half of router_route_fast alone (bit identical to router_scores); for the TP4 slice (gate rows of this card)
template <class W, class T>
sycl::event router_scores_fast(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, float *score);

}  // namespace xenithium::kernels::ds41
