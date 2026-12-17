// Xenithium · ds41 runtime: the per-card VRAM plan of the DeepSeek-V4.1 port, pure arithmetic from the config and the tensor plan.
// Host only: nothing here opens a device (no Level Zero, no SYCL); `xenithium-ds41-run --plan` prints it.
//
// Two plans: "truncated" (M2: layers 0 and 2 + head on ONE card) and "full" (40 layers on 6 cards, DESIGN D2: attention TP4 on cards
// 0-3, MoE / shared / router / head TP6 on all six, KV replicated on the attention cards, weight format v1 = BF16 trunk + int4 g128
// experts). The scratch list is the one forward.cpp allocates, so the plan and the runtime cannot drift apart.
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/layout.hpp"

namespace xenithium::arch::ds41 {

inline constexpr double kGiB = 1073741824.0;

enum class ExpertHome { card, host };  // hot on the cards, or pinned host memory read in place over PCIe

// How the trunk tensors split over cards (DESIGN 1.4)
enum class Split { replicate, rows, cols };
struct TrunkClass {
  bool attention = false;  // lives on the attention cards only (TP4 in the full plan), otherwise on every card
  Split split = Split::replicate;
};
// Class of a trunk tensor from its name relative to the layer ("attn.wq_b.weight", "ffn.gate.weight", ...).
TrunkClass classify_trunk(const std::string &rel_name);

// Device bytes of one trunk tensor in format v1: F8_E4M3 matrices become BF16 (the converter writes the exact product), the
// F8_E8M0 .scale tensors are dropped (returns 0), everything else keeps its dtype.
// bf16 norm weights are widened to F32 on upload (the kernels take F32 norms); bias_vl and the hc scale vectors are not on the card.
int64_t trunk_device_bytes(const deepseek41::Config &c, const std::string &name, int64_t numel, int dtype_bytes, bool is_fp8, bool is_scale);
// Sum of trunk_device_bytes over a layer's tensors (what DeviceWeights::upload_layer puts on the card, replicated, no TP split).
int64_t trunk_layer_bytes(const deepseek41::Config &c, int layer);

// One routed expert as the kernels read it (tile layout, see src/kernels/ds41/moe_body.hpp): gate|up codes + scales, down codes +
// scales (the qzeros are the constant 8 and are not stored on the card).
int64_t expert_device_bytes(const deepseek41::Config &c);

// Work-space buffers of one forward call over `rows` tokens. forward.cpp allocates exactly these names.
struct ScratchBuf {
  std::string name;
  int64_t bytes = 0;
};
// c743: what a TP4 card needs of the work space. ranks > 1: the core attention / q / attn_o hold this card's 1/ranks of the heads, the indexer score buffers exist on rank 0 only
// (the owner; the other ranks never score), the indexer scores idx_tile tokens at a time (0 = the whole call), stream2 only holds the drafter's main-hidden rows, moe_act
// only the drafter's 8 rows (layer_tp4's routed activations live in the IQ buffer).
// c757: the largest number of verify / drafter rows any TP4 call may carry (SeqState::kMaxVerify; forward.cpp static_asserts kMaxVerify <= this). The TP4 pieces that are sized by rows but capped for memory (stream2 with MTP,
// moe_act) are sized from it, not from a hand-picked 8.
inline constexpr int kPlanMaxVerifyRows = 16;
struct ScratchTp4 {
  int ranks = 1;
  int rank = 0;
  int idx_tile = 0;
  bool mtp = false;
  bool idx_shard = false;  // c793 XEN_DS41_IDX_SHARD: every card scores a quarter of a prompt chunk's indexer rows (score / tile buffers and the candidate block ids on every rank)
  bool hc_norm = false;  // c750: XEN_DS41_HC_NORM keeps the whole 4-stream state in stream2 for the rest of the layer (full size)
};
// max_comp_rows = compressed rows an indexer scores per token (ctx / 2 for ratio 2 sources); head_rows = tokens that get logits.
std::vector<ScratchBuf> scratch_layout(const deepseek41::Config &c, int rows, int64_t max_comp_rows, int head_rows = 4, int core_split = 5,
                                       int cand_blocks = 0 /* > 0: XEN_DS41_CAND work space, the carried candidate block ids of layer 20 */,
                                       bool engram = false /* XEN_DS41_ENGRAM work space: the gathered embedding and the wkv output of an Engram layer */,
                                       bool idx_fast = false /* XEN_DS41_IDX_FAST work space: the fast indexer's tile maxima, pinned tile maxima and block keys */,
                                       const ScratchTp4 *tp4 = nullptr /* c743: the TP4 trunk's work space (per-card head slice, indexer on rank 0 only, tiled indexer) */);
int64_t scratch_total(const std::vector<ScratchBuf> &v);
// c715: XEN_DS41_IDX_TILE (tokens per indexer score tile, 0 / unset = off; a value >= rows is also off). Forward and the planners read it here.
int idx_tile_env(int rows);

// Compressed rows an indexer row of the work space must hold: ctx / 2 for ratio-2 sources, ctx when a held kv source has ratio 1 (layer 20).
int64_t index_stride(const deepseek41::Config &c, const std::vector<int> &layers, int64_t ctx);

struct PlanOptions {
  std::string name;
  std::vector<int> layers;         // backbone layers held
  bool head = true;
  bool mtp = false;                // the 3 DSpark layers (trunk + experts)
  int cards = 1;
  int attn_cards = 1;              // attention TP (cards 0 .. attn_cards-1)
  ExpertHome experts = ExpertHome::card;
  deepseek41::KvFormat kv = deepseek41::KvFormat::bf16;
  int64_t ctx = 4096;              // tokens per slot
  int slots = 1;
  int rows = 2048;                 // tokens per forward call (prefill chunk): sizes the work space
  bool embed_on_card = true;       // truncated test: the embedding table on the card; full: host RAM
  double card_gib = 29.8;          // usable VRAM of a B70 (FIT 3: 32 GB card, 29.8 GiB seen)
  double reserve_gib = 1.5;        // free reserve per card
};
PlanOptions truncated_plan_options();
PlanOptions full_plan_options(const deepseek41::Config &c);

struct PlanLine {
  std::string what;
  std::vector<double> gib;  // per card
};
struct Plan {
  PlanOptions o;
  std::vector<PlanLine> lines;       // everything except the routed experts
  std::vector<double> fixed_gib;     // per card, sum of lines
  std::vector<double> room_gib;      // per card, left for experts (card_gib - reserve - fixed)
  double experts_total_gib = 0;      // all routed experts of the held layers, device format
  double experts_on_cards_gib = 0;
  double experts_host_gib = 0;
  int64_t experts = 0;               // routed experts of the held layers
  int64_t expert_bytes = 0;          // one expert's blob on the card
  bool fits = false;                 // fixed parts fit on every card, and (ExpertHome::card) so do the experts
  std::vector<std::string> notes;
};

Plan make_plan(const deepseek41::Config &c, const PlanOptions &o);
std::string format_plan(const Plan &p);

}  // namespace xenithium::arch::ds41
