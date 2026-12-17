// Xenithium · ds41 runtime: the 3-stage pipeline of the full DeepSeek-V4.1-Flash model (M7 host side), FULL-PLAN layout L3: PP3 x TP2.
// Host code, no SYCL: nothing here opens a device.
//
//   plan_stages     which layers run on which stage / pair of cards, and which compressed-KV sources cross a stage border (the replica of
//                   layer 20's cache on stage 3, found from the roles, not hard coded)
//   make_schedule   the wavefront of micro-batches over the stages (every stage busy once the pipe is full)
//   StageKvSpec     bytes of the KV state one stage keeps (window rings of its layers, pools of the sources it owns or replicates)
//   make_pipe_plan  --plan: per-card VRAM, host RAM (cold expert pool, embedding, hand-off buffers) and the expected PCIe bytes per token
//
// Peer traffic: none. A stage hands its hidden state to the next through host-pinned buffers (stage.hpp); inside a pair only the TP2
// partial sums travel (the mailbox the qwen4 pair already uses, outside this module).
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "device_weights.hpp"
#include "runtime_plan.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/layout.hpp"

namespace xenithium::arch::ds41 {

struct PipeOptions {
  int stages = 3;
  int tp = 2;                          // cards per stage (tensor parallel inside the pair)
  std::vector<double> layer_cost;      // measured (or modelled) cost per layer; empty = all layers equal (cost is unmeasured today)
  std::vector<int> first_layers;       // explicit split: first layer of each stage (size == stages, [0] == 0); overrides the cost split
};

struct StageSpec {
  int id = 0;
  int first = 0, last = 0;             // layers [first, last)
  std::vector<int> layers;
  std::vector<int> cards;              // logical card ids id * tp .. id * tp + tp - 1
  std::vector<int> kv_owned;           // kv source layers computed here (this stage writes their pool)
  std::vector<int> kv_replica;         // source layers owned by an EARLIER stage that a layer here reads: a copy is kept here, fed through the hand-off
  bool has_embed = false, has_head = false;
  std::vector<int> engram;             // Engram layers here (the host computes the row ids and uploads the rows to the owning stage)
};

struct StagePlan {
  int tp = 2;
  std::vector<StageSpec> stages;
  // carry[b]: kv source layers whose new rows ride in the hand-off packet from stage b to b + 1 (b = 0 .. stages - 2): every source a later stage
  // replicates and that is owned at or before stage b. A source a stage does not read itself is passed on in the packet unchanged.
  std::vector<std::vector<int>> carry;
  int stage_of(int layer) const;
  std::string text() const;
};

// Generic core: kv_from[l] = source layer whose compressed rows layer l reads (itself for an owner), -1 = window only. Throws when a layer
// reads a source of a LATER stage (sources are computed before they are read).
StagePlan plan_stages(int n_layers, const std::vector<int> &kv_from, const PipeOptions &o);
// From the model config (roles: kv_from).
StagePlan plan_stages(const deepseek41::Config &c, const PipeOptions &o);

// Contiguous split of `cost` over n stages minimising the largest stage cost, then the sum of squares, then the larger first stages
// (uniform cost over 40 layers and 3 stages gives 14 / 13 / 13). Returns the first layer of every stage.
std::vector<int> split_by_cost(const std::vector<double> &cost, int stages);

// ---- micro-batch schedule ------------------------------------------------------------------------------------------------------------
struct SchedItem {
  int tick = 0, stage = 0, micro = 0;
};
// micros pass the stages in order; micro m enters stage 0 at tick m (one new micro per tick). A stage never holds two micros in a tick.
std::vector<SchedItem> make_schedule(int stages, int micros);
int schedule_ticks(int stages, int micros);  // stages + micros - 1

// ---- KV state of a stage -------------------------------------------------------------------------------------------------------------
struct KvPoolSpec {
  int layer = 0;
  bool owner = false;
  int64_t rows = 0, row_bytes = 0, state_bytes = 0;  // rows of ctx; one row = kv + index key; compressor running state (owner, ratio > 1)
  int64_t bytes() const { return rows * row_bytes + state_bytes; }
};
struct StageKvSpec {
  std::vector<int> ring_layers;
  int64_t ring_bytes = 0;  // per layer
  std::vector<KvPoolSpec> pools;
  int64_t bytes_per_slot() const;
};
StageKvSpec make_stage_kv_spec(const deepseek41::Config &c, const StageSpec &s, int64_t ctx, deepseek41::KvFormat kv);

// ---- --plan -------------------------------------------------------------------------------------------------------------------------
struct PipePlanOptions {
  PipeOptions pipe;
  int64_t ctx = 65536;
  int slots = 1;
  int rows = 2048;                      // prefill chunk: sizes the work space
  deepseek41::KvFormat kv = deepseek41::KvFormat::bf16;
  ExpertFmt experts = ExpertFmt::int4;
  double card_gib = 29.8, reserve_gib = 1.5;
  double lru_fraction = 0.25;           // share of the card's expert slots kept as the LRU tail (the rest is the pinned hot set)
  double hit_exponent = 0.41;           // hit = share^exp: FIT's one-point fit, NOT measured on this model (FULL-PLAN 4.2)
  double link_gbs = 10.0;               // sustained host -> card GB/s of one x8 PCIe 4.0 link: an assumption, never measured
  double host_gib = 250.0;              // octo RAM left for the pinned pool (free memory today)
  int handoff_packets = 3;              // hand-off buffer packets per border
  int users = 8;                        // for the aggregate estimate
  std::vector<std::string> card_names = {"83", "87", "8b", "8f", "c7", "cb"};
};
struct StageNumbers {
  int stage = 0, layers = 0;
  int64_t experts = 0, hot_experts = 0, cold_experts = 0;
  double share = 0, hit = 0;
  double misses_per_token = 0;
  double miss_bytes_per_card = 0;      // host -> card per token, one card (its slice of each missed expert)
  double link_ms = 0;                  // that over one link
  double handoff_out_bytes = 0;        // d2h of the hidden state to the host (stage -> next), 0 for the last stage
  double handoff_in_bytes = 0;         // h2d per card
  double carry_bytes = 0;              // kv rows riding the packet, per token
  double pool_gib = 0;                 // cold experts in host RAM, all ranks
  double kv_gib = 0;                   // per card, KV state of the stage
};
struct PipePlan {
  PipePlanOptions o;
  StagePlan stages;
  std::vector<PlanLine> lines;         // per card, as runtime_plan
  std::vector<double> fixed_gib, room_gib;
  std::vector<int64_t> hot_slots;      // expert slice slots per card
  std::vector<StageNumbers> st;
  int64_t slice_bytes = 0;
  double host_pool_gib = 0, host_embed_gib = 0, host_handoff_gib = 0, host_pinned_gib = 0;
  double pcie_h2d_per_token = 0;       // all cards, expert misses + hand-off + carry
  double expert_bytes_total = 0;       // the expert part of that
  double ms_1user = 0, tok_s_1user = 0, tok_s_aggregate = 0, tok_s_per_user = 0;
  bool fits = false;                   // every card has room >= 0 and the pinned host RAM fits
  std::vector<std::string> notes;
};
PipePlan make_pipe_plan(const deepseek41::Config &c, const PipePlanOptions &o);
std::string format_pipe_plan(const PipePlan &p);

// bytes of one hidden state of one token: 4 hyper-connection streams x hidden x bf16 (40 KiB for hidden 5120)
inline int64_t hidden_token_bytes(const deepseek41::Config &c) { return static_cast<int64_t>(c.hc_mult) * c.hidden * 2; }

}  // namespace xenithium::arch::ds41
