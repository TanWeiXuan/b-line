#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "xenithium/arch/deepseek41/config.hpp"

namespace xenithium::arch::deepseek41 {

using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("deepseek41 config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

std::vector<int> int_list(const json::Value &obj, std::string_view key) {
  std::vector<int> out;
  const json::Value &v = ModelConfig::need(obj, key);
  if (!v.is_array()) invariant(std::string(key) + " is not a list");
  for (const auto &e : v.arr) {
    if (!e.is_int()) invariant(std::string(key) + " holds a non-integer");
    out.push_back(as_int(static_cast<int64_t>(e.num), std::string(key).c_str()));
  }
  return out;
}

std::vector<int64_t> int64_list(const json::Value &obj, std::string_view key) {
  std::vector<int64_t> out;
  const json::Value &v = ModelConfig::need(obj, key);
  if (!v.is_array()) invariant(std::string(key) + " is not a list");
  for (const auto &e : v.arr) {
    if (!e.is_int()) invariant(std::string(key) + " holds a non-integer");
    out.push_back(static_cast<int64_t>(e.num));
  }
  return out;
}

bool contains(const std::vector<int> &v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

bool Config::has_engram(int layer) const { return engram_index(layer) >= 0; }
int Config::engram_index(int layer) const {
  for (size_t i = 0; i < engram_layers.size(); ++i)
    if (engram_layers[i] == layer) return static_cast<int>(i);
  return -1;
}
bool Config::is_kv_source(int layer) const { return layer < layers && contains(kv_sources, layer); }
bool Config::is_index_source(int layer) const { return layer < layers && contains(index_sources, layer); }

Config Config::parse(const ModelConfig &mc) { return parse(mc.root()); }

Config Config::parse(const json::Value &root) {
  const json::Value *tp = root.get_object("text_config");
  const json::Value &t = tp ? *tp : root;
  Config c;
  const std::string tmt = ModelConfig::str_or(t, "model_type", "");
  if (tmt != "deepseek_v41_text" && ModelConfig::str_or(root, "model_type", "") != "deepseek_v41")
    invariant("model_type '" + tmt + "' (want text_config.model_type deepseek_v41_text)");
  c.hidden = as_int(ModelConfig::need_int(t, "hidden_size"), "hidden_size");
  c.layers = as_int(ModelConfig::need_int(t, "num_hidden_layers"), "num_hidden_layers");
  c.mtp_layers = as_int(ModelConfig::need_int(t, "num_nextn_predict_layers"), "num_nextn_predict_layers");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.max_positions = ModelConfig::need_int(t, "max_position_embeddings");
  c.norm_eps = ModelConfig::need_num(t, "rms_norm_eps");
  if (ModelConfig::need_bool(t, "tie_word_embeddings")) invariant("tied embeddings are not implemented");
  if (const json::Value *b = t.get("attention_bias"); b && b->is_bool() && b->b) invariant("attention_bias true is not implemented");

  c.heads = as_int(ModelConfig::need_int(t, "num_attention_heads"), "num_attention_heads");
  c.kv_heads = as_int(ModelConfig::need_int(t, "num_key_value_heads"), "num_key_value_heads");
  c.head_dim = as_int(ModelConfig::need_int(t, "head_dim"), "head_dim");
  c.rope_dim = as_int(ModelConfig::need_int(t, "qk_rope_head_dim"), "qk_rope_head_dim");
  c.q_lora = as_int(ModelConfig::need_int(t, "q_lora_rank"), "q_lora_rank");
  c.o_lora = as_int(ModelConfig::need_int(t, "o_lora_rank"), "o_lora_rank");
  c.o_groups = as_int(ModelConfig::need_int(t, "o_groups"), "o_groups");
  c.window = as_int(ModelConfig::need_int(t, "sliding_window"), "sliding_window");
  c.rope_theta = ModelConfig::need_num(t, "rope_theta");
  c.compress_rope_theta = ModelConfig::need_num(t, "compress_rope_theta");
  {
    const json::Value &rs = ModelConfig::need(t, "rope_scaling");
    if (!rs.is_object()) invariant("rope_scaling is not an object");
    const std::string ty = ModelConfig::need_str(rs, "rope_type");
    if (ty != "yarn") invariant("rope_scaling.rope_type '" + ty + "' (only yarn)");
    c.yarn_factor = ModelConfig::need_num(rs, "factor");
    c.yarn_beta_fast = ModelConfig::need_num(rs, "beta_fast");
    c.yarn_beta_slow = ModelConfig::need_num(rs, "beta_slow");
    c.yarn_original_len = ModelConfig::need_int(rs, "original_max_position_embeddings");
  }
  c.compress_ratios = int_list(t, "compress_ratios");
  c.kv_sources = int_list(t, "kv_source_layer_ids");
  c.index_sources = int_list(t, "index_source_layer_ids");
  c.index_heads = as_int(ModelConfig::need_int(t, "index_n_heads"), "index_n_heads");
  c.index_dim = as_int(ModelConfig::need_int(t, "index_head_dim"), "index_head_dim");
  c.index_topk = as_int(ModelConfig::need_int(t, "index_topk"), "index_topk");
  c.candidate_source = static_cast<int>(ModelConfig::need_int(t, "candidate_source_layer_id"));
  c.candidate_blocks = as_int(ModelConfig::need_int(t, "candidate_topk_blocks"), "candidate_topk_blocks");
  c.candidate_block_size = as_int(ModelConfig::need_int(t, "candidate_block_size"), "candidate_block_size");

  c.hc_mult = as_int(ModelConfig::need_int(t, "hc_mult"), "hc_mult");
  c.hc_iters = as_int(ModelConfig::need_int(t, "hc_sinkhorn_iters"), "hc_sinkhorn_iters");
  c.hc_eps = ModelConfig::need_num(t, "hc_eps");

  c.n_routed = as_int(ModelConfig::need_int(t, "n_routed_experts"), "n_routed_experts");
  c.n_shared = as_int(ModelConfig::need_int(t, "n_shared_experts"), "n_shared_experts");
  c.topk = as_int(ModelConfig::need_int(t, "num_experts_per_tok"), "num_experts_per_tok");
  c.moe_inter = as_int(ModelConfig::need_int(t, "moe_intermediate_size"), "moe_intermediate_size");
  c.scoring = ModelConfig::need_str(t, "scoring_func");
  c.norm_topk = ModelConfig::need_bool(t, "norm_topk_prob");
  c.route_scale = ModelConfig::need_num(t, "routed_scaling_factor");
  c.gate_temp = ModelConfig::num_or(t, "gate_temp", 1.0);  // read here, refused in validate unless 1 (ref/model.py Gate: scores = logits / gate_temp)
  c.swiglu_limit = ModelConfig::need_num(t, "swiglu_limit");
  c.hidden_act = ModelConfig::need_str(t, "hidden_act");
  if (const std::string tm = ModelConfig::need_str(t, "topk_method"); tm != "noaux_tc") invariant("topk_method '" + tm + "' (only noaux_tc: bias picks, scores weigh)");

  c.engram_layers = int_list(t, "engram_layer_ids");
  c.engram_rows = int64_list(t, "engram_num_embeddings");
  c.engram_max_ngram = as_int(ModelConfig::need_int(t, "engram_max_ngram_size"), "engram_max_ngram_size");
  c.engram_heads = as_int(ModelConfig::need_int(t, "engram_n_heads"), "engram_n_heads");
  c.engram_head_dim = as_int(ModelConfig::need_int(t, "engram_head_dim"), "engram_head_dim");
  c.engram_vocab = ModelConfig::need_int(t, "engram_vocab_size");
  c.engram_pad = as_int(ModelConfig::need_int(t, "engram_pad_token_id"), "engram_pad_token_id");
  c.engram_compressed_vocab = ModelConfig::need_int(t, "engram_compressed_vocab_size");

  c.dspark_block = as_int(ModelConfig::need_int(t, "dspark_block_size"), "dspark_block_size");
  c.dspark_noise_token = ModelConfig::need_int(t, "dspark_noise_token_id");
  c.dspark_targets = int_list(t, "dspark_target_layer_ids");
  c.dspark_markov_rank = as_int(ModelConfig::need_int(t, "dspark_markov_rank"), "dspark_markov_rank");
  c.dspark_experts = as_int(ModelConfig::need_int(t, "dspark_n_routed_experts"), "dspark_n_routed_experts");
  c.dspark_topk = as_int(ModelConfig::need_int(t, "dspark_num_experts_per_tok"), "dspark_num_experts_per_tok");

  // quantisation block (root): fp8 dense, ue8m0 scales on 32 x 32 blocks, fp4 experts
  if (const json::Value *q = root.get_object("quantization_config")) {
    if (ModelConfig::str_or(*q, "quant_method", "") != "fp8") invariant("quantization_config.quant_method is not fp8");
    if (ModelConfig::str_or(*q, "scale_fmt", "") != "ue8m0") invariant("quantization_config.scale_fmt is not ue8m0");
    if (ModelConfig::str_or(*q, "expert_dtype", "") != "fp4") invariant("quantization_config.expert_dtype is not fp4");
    const std::vector<int64_t> wb = ModelConfig::need_ints(*q, "weight_block_size");
    if (wb != std::vector<int64_t>{32, 32}) invariant("quantization_config.weight_block_size is not [32, 32]");
  } else {
    invariant("quantization_config missing: only the released fp8 / fp4 checkpoint is described");
  }

  c.bos = ModelConfig::int_or(root, "bos_token_id", ModelConfig::int_or(t, "bos_token_id", -1));
  c.eos = ModelConfig::int_or(root, "eos_token_id", ModelConfig::int_or(t, "eos_token_id", -1));
  c.pad = ModelConfig::int_or(root, "pad_token_id", ModelConfig::int_or(t, "pad_token_id", -1));
  c.image_token = ModelConfig::int_or(root, "image_token_id", -1);
  c.has_vision = root.get_object("vision_config") != nullptr;

  c.check();
  return c;
}

void Config::check() const {
  // ---- what the shapes, the kernels and the TP plan rely on ----
  if (hidden <= 0 || hidden % 128) invariant("hidden_size " + std::to_string(hidden) + " is not a positive multiple of 128");
  if (layers < 1) invariant("num_hidden_layers < 1");
  if (mtp_layers < 0 || mtp_layers > 8) invariant("num_nextn_predict_layers out of range");
  if (vocab <= 0) invariant("vocab_size <= 0");
  if (hidden_act != "silu") invariant("hidden_act '" + hidden_act + "' (only silu)");
  if (kv_heads != 1) invariant("num_key_value_heads " + std::to_string(kv_heads) + " (the shared K = V head: exactly 1)");
  if (heads <= 0 || heads % 4) invariant("num_attention_heads " + std::to_string(heads) + " does not split over the 4 attention cards (TP4)");
  if (o_groups <= 0 || o_groups % 4) invariant("o_groups " + std::to_string(o_groups) + " does not split over 4 cards");
  if (heads % o_groups) invariant("num_attention_heads is not a multiple of o_groups");
  if (head_dim <= 0 || head_dim % 32) invariant("head_dim " + std::to_string(head_dim) + " is not a multiple of 32 (fp8 / fp4 groups)");
  if (rope_dim <= 0 || rope_dim % 2 || rope_dim > head_dim) invariant("qk_rope_head_dim " + std::to_string(rope_dim) + " (even, <= head_dim)");
  if (q_lora <= 0 || o_lora <= 0) invariant("q_lora_rank / o_lora_rank <= 0");
  if (window < 1) invariant("sliding_window < 1");
  if (norm_eps <= 0) invariant("rms_norm_eps <= 0");
  if (rope_theta <= 1 || compress_rope_theta <= 1) invariant("rope theta <= 1");
  if (yarn_factor < 1 || yarn_original_len <= 0 || yarn_beta_fast <= yarn_beta_slow) invariant("rope_scaling (yarn) values are not sane");
  if (hc_mult != 4) invariant("hc_mult " + std::to_string(hc_mult) + " (the mixer is built for 4 streams, 24 mix values)");
  if (hc_iters < 1 || hc_eps <= 0) invariant("hc_sinkhorn_iters / hc_eps");

  // ---- MoE: all backbone layers, sqrtsoftplus, bias picks, scores weigh, normalised ----
  if (scoring != "sqrtsoftplus") invariant("scoring_func '" + scoring + "' (only sqrtsoftplus)");
  if (!norm_topk) invariant("norm_topk_prob false is not implemented");
  if (n_shared != 1) invariant("n_shared_experts " + std::to_string(n_shared) + " (exactly 1 ungated shared expert)");
  if (topk < 1 || topk > 16 || n_routed < topk || n_routed > 1024) invariant("n_routed_experts / num_experts_per_tok out of the kernels' range");
  if (route_scale <= 0) invariant("routed_scaling_factor <= 0");
  if (!(gate_temp == 1.0)) invariant("gate_temp " + std::to_string(gate_temp) + " (the router divides logits by gate_temp in the reference; only 1.0 is implemented)");
  if (swiglu_limit <= 0) invariant("swiglu_limit <= 0 (the clamp is part of the model)");
  if (moe_inter <= 0 || moe_inter % (6 * 128)) invariant("moe_intermediate_size " + std::to_string(moe_inter) + " does not split into 6 cards x 128");
  if (mtp_layers > 0) {
    if (dspark_experts < 1 || dspark_topk < 1 || dspark_topk > dspark_experts) invariant("dspark expert counts");
    if (dspark_block < 1) invariant("dspark_block_size < 1");
    if (dspark_targets.empty()) invariant("dspark_target_layer_ids is empty");
    for (int l : dspark_targets)
      if (l < 0 || l >= layers) invariant("dspark_target_layer_ids: layer " + std::to_string(l) + " out of range");
  }

  // ---- attention schedule ----
  if (static_cast<int>(compress_ratios.size()) != layers + mtp_layers)
    invariant("compress_ratios has " + std::to_string(compress_ratios.size()) + " entries, want " + std::to_string(layers + mtp_layers) + " (layers + MTP)");
  for (size_t i = 0; i < compress_ratios.size(); ++i) {
    const int r = compress_ratios[i];
    if (r != 0 && r != 1 && r != 2) invariant("compress_ratios[" + std::to_string(i) + "] = " + std::to_string(r) + " (legal: 0, 1, 2)");
    if (static_cast<int>(i) >= layers && r != 0) invariant("an MTP layer has a compress ratio (must be window only)");
  }
  if (kv_sources != std::vector<int>{2, 8, 14, 20}) invariant("kv_source_layer_ids differ from the released {2, 8, 14, 20}");
  if (index_sources != std::vector<int>{2, 8, 14, 20, 24, 28, 32, 36}) invariant("index_source_layer_ids differ from the released {2, 8, 14, 20, 24, 28, 32, 36}");
  for (int l : kv_sources) {
    if (l < 0 || l >= layers) invariant("kv source layer out of range");
    if (compress_ratios[static_cast<size_t>(l)] == 0) invariant("kv source layer " + std::to_string(l) + " has compress ratio 0");
  }
  for (int l : index_sources) {
    if (l < 0 || l >= layers) invariant("index source layer out of range");
    if (compress_ratios[static_cast<size_t>(l)] == 0) invariant("index source layer " + std::to_string(l) + " has compress ratio 0");
  }
  // every compressing layer reads the nearest kv source below it with the same ratio (the reference's one-slot sharing)
  for (int l = 0; l < layers; ++l) {
    const int r = compress_ratios[static_cast<size_t>(l)];
    if (r == 0) continue;
    int src = -1;
    for (int s : kv_sources)
      if (s <= l) src = s;
    if (src < 0 || compress_ratios[static_cast<size_t>(src)] != r)
      invariant("layer " + std::to_string(l) + " (ratio " + std::to_string(r) + ") has no kv source with the same ratio below it");
    int isrc = -1;
    for (int s : index_sources)
      if (s <= l) isrc = s;
    if (isrc < 0) invariant("layer " + std::to_string(l) + " has no index source below it");
  }
  if (index_heads <= 0 || index_dim <= 0 || index_dim % 32 || index_dim < rope_dim) invariant("index_n_heads / index_head_dim");
  if (index_topk < 1) invariant("index_topk < 1");
  if (candidate_source < 0) invariant("candidate_source_layer_id < 0 (the two-level top-k is part of the model)");
  if (!contains(index_sources, candidate_source) || !contains(kv_sources, candidate_source)) invariant("candidate source layer is not a kv + index source");
  if (candidate_blocks < 1 || candidate_block_size < 1) invariant("candidate_topk_blocks / candidate_block_size < 1");
  if (static_cast<int64_t>(candidate_blocks) * candidate_block_size < index_topk) invariant("the candidate blocks hold fewer positions than index_topk");

  // ---- Engram ----
  if (engram_rows.size() != engram_layers.size()) invariant("engram_num_embeddings does not match engram_layer_ids");
  std::set<int> seen;
  for (int l : engram_layers) {
    if (l < 0 || l >= layers) invariant("engram layer " + std::to_string(l) + " out of range");
    if (!seen.insert(l).second) invariant("engram layer repeated");
  }
  if (!engram_layers.empty()) {
    if (engram_max_ngram < 2 || engram_heads < 1 || engram_head_dim < 32 || engram_head_dim % 32) invariant("engram n-gram / head sizes");
    if (engram_vocab < 2 || engram_compressed_vocab < 2) invariant("engram vocab sizes");
    for (int64_t r : engram_rows)
      if (r <= 0) invariant("engram table rows <= 0");
    if (engram_pad < 0 || engram_pad >= vocab) invariant("engram_pad_token_id out of range");
  }
}

std::vector<LayerRole> role_table(const Config &c) {
  std::vector<LayerRole> out;
  for (int l = 0; l < c.total_layers(); ++l) {
    LayerRole r;
    r.layer = l;
    r.mtp = l >= c.layers;
    r.ratio = c.compress_ratios[static_cast<size_t>(l)];
    if (!r.mtp) {
      r.kv_owner = c.is_kv_source(l);
      r.index_source = c.is_index_source(l);
      r.index_keys = r.kv_owner && r.index_source;  // Indexer.owns_k = layer in kv_source_layers
      if (r.ratio > 0) {
        for (int s : c.kv_sources)
          if (s <= l) r.kv_from = s;
        for (int s : c.index_sources)
          if (s <= l) r.topk_from = s;
      }
      r.candidate_source = l == c.candidate_source;
      r.uses_candidates = r.index_source && c.candidate_source >= 0 && c.candidate_source < l;
      r.engram_slot = c.engram_index(l);
      r.engram = r.engram_slot >= 0;
      r.has_gate = r.kv_owner && r.ratio > 1;
    }
    out.push_back(r);
  }
  return out;
}

std::string role_table_text(const std::vector<LayerRole> &roles) {
  std::string s = "layer ratio kv_owner kv_from index topk_from keys cand engram\n";
  char buf[160];
  for (const auto &r : roles) {
    std::snprintf(buf, sizeof buf, "%s%-3d %5d %8s %7d %5s %9d %4s %4s %6s\n", r.mtp ? "m" : " ", r.layer, r.ratio, r.kv_owner ? "yes" : "-", r.kv_from,
                  r.index_source ? "yes" : "-", r.topk_from, r.index_keys ? "yes" : "-", r.candidate_source ? "src" : (r.uses_candidates ? "use" : "-"),
                  r.engram ? "yes" : "-");
    s += buf;
  }
  return s;
}

}  // namespace xenithium::arch::deepseek41
