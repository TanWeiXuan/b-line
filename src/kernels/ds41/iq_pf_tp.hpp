// Xenithium - ds41 (c763) grouped routed-MoE PREFILL on the TP4 expert slices (XEN_DS41_PF_MOE, default off; calls of >= 64 rows).
// Built from B-Line Qwen's chunk-level grouped MoE (src/kernels/moe/moe_rows_gu.cpp, src/arch/qwen38/prefill.cpp: the chunk's (row, pick) pairs sorted by
// expert, ONE weight decode per (expert tile, 16-column tile) shared by every row of the tile, DPAS) and our c677 IQ -> DPAS B-tile decode
// (src/kernels/ds41/iqk_xmx.cpp), cut to the TP4 slices of c686/c693: gate/up = this card's nc = inter / 4 columns, down = this card's hc = hidden / 4
// output rows over the whole (gathered) inter.
// Numerics: the exact c676 path's, not c677's int8 activations: A = the bf16 activations as they are (the fp8-faked layer input; the fp8-round-tripped
// expert activations, exact in bf16), B = the IQ grid value (+ the IQ1 delta) exactly in bf16, one fp32 bf16 DPAS dot per 32-k sub-block times the
// sub-block scale, sub-blocks added in k order; the same bf16 roundings, clamped SwiGLU (swiglu_clamped_ref) and ascending-expert combine as c676.
// Only the fp32 summation order inside a dot differs from the per-row kernels (rel. error ~1e-7 per dot). A pair's result depends only on its own
// row (never on the other rows of the call or the chunk size): deterministic per row.
// Our port on Xenithium (Niluthon, Apache-2.0); IQ block formats and grids: ggml / llama.cpp (MIT), see iq_NOTICE.txt.
#pragma once
#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::ds41 {

inline constexpr int kPfTpTileRows = 32;  // (row, pick) pairs per tile (4 DPAS row blocks of 8)

struct PfTpBufs {      // device scratch of one card, sized for max_rows rows
  int topk = 0, E = 0, max_rows = 0, max_pairs = 0, max_tiles = 0;
  int32_t *cnt = nullptr;    // [E]
  int32_t *off = nullptr;    // [E]
  int32_t *cur = nullptr;    // [E]
  int32_t *src = nullptr;    // [max_pairs] slot -> pair index (row * topk + pick), slots grouped by expert, ascending pair index inside an expert
  int32_t *tiles = nullptr;  // [max_tiles][4]: expert, first slot, rows (<= 32), unused
  int32_t *ntile = nullptr;  // [1]
  int64_t bytes = 0;
};
inline int pf_tp_max_tiles(int max_pairs, int E) { return max_pairs / kPfTpTileRows + (E < max_pairs ? E : max_pairs) + 1; }
// Bytes the caller allocates for PfTpBufs (one block; pf_tp_bind carves it).
inline int64_t pf_tp_scratch_bytes(int topk, int E, int max_rows) {
  const int64_t mp = static_cast<int64_t>(max_rows) * topk;
  return (3LL * E + mp + 4LL * pf_tp_max_tiles(static_cast<int>(mp), E) + 16) * 4 + 256;
}
PfTpBufs pf_tp_bind(void *block, int topk, int E, int max_rows);

// Sort the R * topk pairs of idx [R][topk] (idx < 0 = no pick) by expert into tiles of <= 32 pairs. One work-item, deterministic.
sycl::event pf_tp_sort(sycl::queue &q, const PfTpBufs &b, int R, const int *idx);

// Raw gate / up dots of this card's column slice: graw / uraw [R * topk][nc] fp32 (pairs without a pick are not written).
// x bf16 bits [R][hidden]; gate[e] / up[e] = nc IQ1_XS rows of hidden / 256 blocks each (the c676 slice table).
sycl::event pf_tp_gate_up(sycl::queue &q, const PfTpBufs &b, int R, int hidden, int nc, const uint16_t *x, const uint8_t *const *gate,
                          const uint8_t *const *up, float *graw, float *uraw);
// act [R * topk][nc] = swiglu_clamped_ref(graw, uraw, limit, w) (the c676 epilogue, same code), 0 for no pick.
sycl::event pf_tp_act(sycl::queue &q, int R, int topk, int nc, const int *idx, const float *w, float limit, const float *graw, const float *uraw, float *act);

// Down on this card's output-row slice: part [R * topk][hc] = bf16 bits of bf16_round(down_e . act[pair]) (act [R * topk][inter] fp32, the gathered
// fp8-round-tripped activations), then y [R][hc] = the picks' parts added in ascending expert id (c676 IqCombineK). dfmt[e]: 0 = IQ1_XS, 1 = IQ2_XXS.
sycl::event pf_tp_down(sycl::queue &q, const PfTpBufs &b, int R, int inter, int hc, const int *idx, const uint8_t *const *down, const uint8_t *dfmt,
                       const float *act, uint16_t *part, float *y);

// The same with the activations as bf16 bits [R * topk][inter] (c763 bf16 wire, XEN_DS41_PF_XCHG): the same values, the same results.
sycl::event pf_tp_down_bf16(sycl::queue &q, const PfTpBufs &b, int R, int inter, int hc, const int *idx, const uint8_t *const *down, const uint8_t *dfmt,
                            const uint16_t *act, uint16_t *part, float *y);
// The kernel ids of the ESIMD kernels above (gate/up, down fp32 act, down bf16 act), for a spill report (zeKernelGetProperties) in a bench.
std::vector<sycl::kernel_id> pf_tp_kernel_ids();

// ---- c823: int8 XMX variant of the same grouped MoE (XEN_DS41_PF_MOE_Q8 / request "pf" bit 32; NOT bit-identical, KL-2K gated); c831: >= 256 rows ---
// A = the (fp8-faked) activations as TWO int8 planes with power-of-two scales per 32 values (c770 VAR 3: d1 = 2^(e(amax) - 6), d2 = d1 / 128, q = rnde, residual
// plane exact), B = the IQ grid ints as int8 (the IQ1 delta enters through the plane sums), s8 x s8 -> s32 DPAS per sub-block and plane, fp32 combine
// acc += (dl * d) * (float(isum) + delta * float(plane sum)) in k order over sub-blocks. Per row deterministic (never depends on the other rows / the chunk).
// Rows are quantised in TILE-SLOT order (slot = tile * 32 + row-in-tile) so a tile's A operands are contiguous 256-byte loads. Gate/up FMT 0 (IQ1_XS) only;
// down IQ1_XS or IQ2_XXS. Reads the c676 slice layout (not the IQ_FAST repack).
struct PfTpQ8 {
  int64_t S = 0;       // slots = max_tiles * 32
  int kmax = 0;        // max K (hidden or inter), multiple of 32
  int8_t *q1 = nullptr, *q2 = nullptr;           // [tile][row / 8][nsub][8][32]
  float *d1 = nullptr, *d2 = nullptr, *x1 = nullptr, *x2 = nullptr;  // [tile][nsub][32]: scales and plane sums
  int64_t bytes = 0;
};
int64_t pf_tp_q8_scratch_bytes(int topk, int E, int max_rows, int kmax);
PfTpQ8 pf_tp_q8_bind(void *block, int topk, int E, int max_rows, int kmax);
// x bf16 bits [R][K] (token rows; the pair's token = pair / topk) -> planes of the sorted tiles.
sycl::event pf_tp_q8_quant_x(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int K, const uint16_t *x);
// act [R * topk][K] fp32 (act16 null) or bf16 bits (act16 set) -> planes of the sorted tiles.
sycl::event pf_tp_q8_quant_act(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int K, const float *act, const uint16_t *act16);
sycl::event pf_tp_gate_up_q8(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int hidden, int nc, const uint8_t *const *gate, const uint8_t *const *up,
                             float *graw, float *uraw);
sycl::event pf_tp_down_q8(sycl::queue &q, const PfTpBufs &b, const PfTpQ8 &a, int R, int inter, int hc, const int *idx, const uint8_t *const *down, const uint8_t *dfmt,
                          uint16_t *part, float *y);
std::vector<sycl::kernel_id> pf_tp_q8_kernel_ids();

}  // namespace xenithium::kernels::ds41
