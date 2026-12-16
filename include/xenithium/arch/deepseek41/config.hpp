// Xenithium · arch module "deepseek41": DeepSeek-V4.1-Flash (HF model_type deepseek_v41, text_config.model_type
// deepseek_v41_text, DeepseekV41ForCausalLM). Our port on Xenithium (Niluthon, Apache-2.0).
//
// M1 (host only): the typed configuration with its invariants, the per-layer role table, the expected-tensor plan, the
// byte layout, and CPU reference ops. Nothing here touches a card. The facts come from c220 SPEC.md / DESIGN.md and the
// DeepSeek reference (model.py, kernel.py, engram.py, MIT).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"

namespace xenithium::arch::deepseek41 {

struct Config {
  // trunk
  int hidden = 0;
  int layers = 0;      // backbone layers (40)
  int mtp_layers = 0;  // DSpark / nextn layers appended after the backbone (3)
  int64_t vocab = 0;
  int64_t max_positions = 0;
  double norm_eps = 0;  // 1e-20 (kept as a double: it does not survive float)

  // attention: q_lora, ONE shared K = V head of head_dim (448 no-pos + rope_dim), grouped low-rank output
  int heads = 0, kv_heads = 0, head_dim = 0, rope_dim = 0;
  int q_lora = 0, o_lora = 0, o_groups = 0;
  int window = 0;
  // rope: ratio-0 layers use rope_theta and no YaRN; ratio>0 layers use compress_rope_theta and YaRN
  double rope_theta = 0, compress_rope_theta = 0;
  double yarn_factor = 0, yarn_beta_fast = 0, yarn_beta_slow = 0;
  int64_t yarn_original_len = 0;
  std::vector<int> compress_ratios;  // layers + mtp_layers entries: 0 window only, 1 one entry per token, 2 pairs
  std::vector<int> kv_sources;       // layers that run a compressor
  std::vector<int> index_sources;    // layers that run an indexer
  int index_heads = 0, index_dim = 0, index_topk = 0;
  int candidate_source = -1, candidate_blocks = 0, candidate_block_size = 0;

  // hyper-connections
  int hc_mult = 0, hc_iters = 0;
  double hc_eps = 0;

  // MoE (all backbone layers: no dense FFN, no hash routing)
  int n_routed = 0, n_shared = 0, topk = 0, moe_inter = 0;
  std::string scoring;  // "sqrtsoftplus"
  bool norm_topk = false;
  double route_scale = 0;
  double gate_temp = 1.0;  // reference Gate.gate_temp divides the router logits; absent in the real config, only 1 is accepted (the router has no temperature)
  double swiglu_limit = 0;
  std::string hidden_act;

  // Engram (n-gram hash tables, referenced in place)
  std::vector<int> engram_layers;
  std::vector<int64_t> engram_rows;  // table rows per engram layer
  int engram_max_ngram = 0, engram_heads = 0, engram_head_dim = 0;
  int64_t engram_vocab = 0;  // the bucket start the prime search begins at
  int engram_pad = -1;
  int64_t engram_compressed_vocab = 0;

  // DSpark / MTP drafter
  int dspark_block = 0, dspark_markov_rank = 0, dspark_experts = 0, dspark_topk = 0;
  int64_t dspark_noise_token = 0;
  std::vector<int> dspark_targets;

  // checkpoint quantisation (as released): fp8 e4m3 dense with one e8m0 scale per 32 x 32 block, fp4 experts
  int block = 32;

  int64_t bos = -1, eos = -1, pad = -1, image_token = -1;
  bool has_vision = false;

  int total_layers() const { return layers + mtp_layers; }
  int q_dim() const { return heads * head_dim; }
  int hc_mix() const { return (2 + hc_mult) * hc_mult; }  // 24
  int experts_of(int layer) const { return layer < layers ? n_routed : dspark_experts; }
  int topk_of(int layer) const { return layer < layers ? topk : dspark_topk; }
  bool has_engram(int layer) const;
  int engram_index(int layer) const;  // index into engram_layers, -1 when none
  bool is_kv_source(int layer) const;
  bool is_index_source(int layer) const;

  // Throws std::runtime_error ("deepseek41 config: ...") naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &mc);
  // parse() from a text_config-style object plus the root (tests build mutated configs this way).
  static Config parse(const json::Value &root);
  // The invariants alone (parse calls it); throws on the first violation.
  void check() const;
};

// What one layer does, derived from the config exactly as the reference model.py derives it (SPEC 1.1).
struct LayerRole {
  int layer = 0;
  bool mtp = false;
  int ratio = 0;              // compress ratio of this layer (0, 1, 2)
  bool kv_owner = false;      // runs a compressor, writes the compressed KV pool
  int kv_from = -1;           // layer whose compressed KV it reads (itself for an owner); -1 = window only
  bool index_source = false;  // runs an indexer
  bool index_keys = false;    // the indexer owns its keys (wk, k_norm)
  int topk_from = -1;         // layer whose top-k it uses (itself when index_source); -1 = none
  bool candidate_source = false;
  bool uses_candidates = false;  // index layer after the candidate source: scores masked to its blocks
  bool engram = false;
  int engram_slot = -1;
  bool has_gate = false;      // the compressor has a softmax gate (ratio > 1)
};

std::vector<LayerRole> role_table(const Config &c);
std::string role_table_text(const std::vector<LayerRole> &roles);

}  // namespace xenithium::arch::deepseek41
