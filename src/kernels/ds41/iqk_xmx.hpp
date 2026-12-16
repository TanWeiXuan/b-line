// Xenithium - ds41 compact-expert PREFILL GEMM on XMX (c677, PREFILL.md). Y[m][n] = sum over 32-k sub-blocks in k order of (dl_n * dx_m) * (float(isum) + delta_n * float(gs_m)),
// isum = s8 x s8 -> s32 dpas of the IQ grid ints against int8 activations (the q8 quantiser of iqk_body.hpp). Formats: IQ1_XS, IQ1_S, IQ2_XXS (IQ1_M: use the decode path).
// "q8-xmx" contract: integer part exact (sub-block terms), fp32 combine sequential over sub-blocks (host reference iq_dot_q8_seq), result independent of the tile / chunk shape.
// The device compiler may fuse the multiply-add of the combine (IGC ignores -ffp-contract for vector ops), so the gate checks |dev - ref| <= 4e-7 * sum|terms| (a few fp32 ulps of the accumulation), not bit equality.
#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>
#include "ds41/iqk_body.hpp"
#include "ds41/iqk.hpp"

namespace xenithium::kernels::ds41 {
// Host reference of the q8-xmx contract for one (activation row, weight row).
inline float iq_dot_q8_seq(int fmt, const uint8_t *row, int nb, const IqQ8 &a, float *mag = nullptr) {
  const IqGrids gr = iq_host_grids();
  float acc = 0.f, mg = 0.f;
  for (int s = 0; s < nb * 8; ++s) {
    uint32_t xw[8];
    std::memcpy(xw, a.q + static_cast<int64_t>(s) * 32, 32);
    const float t = iq_sub_dot_q8(gr, fmt, row + static_cast<int64_t>(s >> 3) * kIqBlockBytes[fmt], s & 7, xw, a.d[s], a.gs + static_cast<int64_t>(s) * 4);
    acc += t;
    mg += t < 0.f ? -t : t;
  }
  if (mag) *mag = mg;
  return acc;
}
// Prefill activation layout "XP" (what the XMX kernel reads; a prefill quantiser writes it): q = [M/8][nsub][8 rows][32] int8 (one dpas A operand = 256 contiguous bytes),
// d = [nsub][M] fp32 block scales, gs = [nsub][M] fp32 (sum of the 4 group sums). M multiple of 32.
struct IqXP { const int8_t *q; const float *d; const float *gs; };
inline void iq_xp_from_rows(const IqQ8 &a, int M, int nsub, int8_t *q, float *d, float *gs) {  // host conversion from the row layout (tests)
  for (int m = 0; m < M; ++m)
    for (int s = 0; s < nsub; ++s) {
      std::memcpy(q + ((static_cast<int64_t>(m / 8) * nsub + s) * 8 + (m % 8)) * 32, a.q + (static_cast<int64_t>(m) * nsub + s) * 32, 32);
      d[static_cast<int64_t>(s) * M + m] = a.d[static_cast<int64_t>(m) * nsub + s];
      const int16_t *g = a.gs + (static_cast<int64_t>(m) * nsub + s) * 4;
      gs[static_cast<int64_t>(s) * M + m] = static_cast<float>(g[0] + g[1] + g[2] + g[3]);
    }
}
// y[m][n]; M multiple of 32 (caller pads activation rows), N multiple of 16, W rows of nb blocks.
sycl::event iq_gemm_q8_xmx(sycl::queue &q, int fmt, int M, int N, int nb, const IqXP &x, const uint8_t *W, float *y);

// ---- grouped MoE prefill (c677, PREFILL.md) ---------------------------------------------------------------------------------------------------------
// One chunk of T tokens (T * topk (row, pick) pairs) is sorted by expert into 32-row tiles, run through gate_up and down on XMX, and summed per token in ascending
// expert id (ref_round semantics as the decode path: bf16-rounded SwiGLU product and bf16-rounded expert outputs). Gate/up of one expert must share a format; IQ1_M experts are not
// supported here (decode path only). Results of a token do not depend on the chunk it travels in.
struct IqPrefillBufs;  // owns the scratch; created once per (queue, shape, max_tokens)
IqPrefillBufs *iq_prefill_create(sycl::queue &q, int hidden, int inter, int topk, int n_experts, int max_tokens);
void iq_prefill_destroy(IqPrefillBufs *b);
int64_t iq_prefill_scratch_bytes(const IqPrefillBufs *b);
struct IqPrefillDebug { int S, ntile; const int32_t *src, *inv, *tile_e, *cnt, *off, *cursor; const int8_t *aq; const float *ad, *ag, *yslot; };
IqPrefillDebug iq_prefill_debug(const IqPrefillBufs *b);  // device pointers of the intermediates (tests)
// x: row-layout q8 of the T token rows (iq_quant_rows output), idx/weight [T][topk] (idx < 0 = no pick), tab = the decode API's table (iqk.hpp). y [T][hidden] float.
sycl::event iq_moe_prefill(sycl::queue &q, IqPrefillBufs *b, int T, const IqQ8 &x, const int *idx, const float *weight, const IqExpertTable &tab, float limit, float *y);
}  // namespace xenithium::kernels::ds41
