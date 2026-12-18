// Xenithium · ds41 indexer score on XMX (c707/c727, ported c840; XEN_DS41_IDX_XMX=1, default off). Same outputs as attn_idx_score_fast (score, tile maxima tm,
// pinned tile maxima bm, 8-row block keys bk) for the full-row variant with bf16 or nvfp4 index keys shared by every token. Not bit-identical: the 128-dim dot goes through bf16 DPAS (fp32 accumulate,
// different summation order); the epilogue (relu, bf16-rounded head weight, heads ascending) is the scalar kernel's. Tolerance: tests/ds41_idx_xmx_card_test.cpp.
// The DPAS layout idea (query heads as the M rows, a 16-key tile as N, key rows read as VNNI dwords with no transpose) follows the public description of
// SergiioB/xe-serve (Apache-2.0) dsv41_indexer_score_xmx; the code is our own ESIMD.
#pragma once
#include <sycl/sycl.hpp>

#include "arch/ds41/attn_args.hpp"

namespace xenithium::kernels::ds41 {
bool idx_xmx_enabled();  // XEN_DS41_IDX_XMX == "1" (parsed once)
bool idx_xmx_supported(const xenithium::ds41::attn::IdxScoreArgs &a);
sycl::event attn_idx_score_xmx(sycl::queue &q, const xenithium::ds41::attn::IdxScoreArgs &a, uint32_t *tm, uint32_t *bm, uint32_t *bk);
uint64_t idx_xmx_launch_count();  // c840: launches of the XMX score kernel so far in this process (dispatch proof; logged on the first and every 4096th)
}  // namespace xenithium::kernels::ds41
