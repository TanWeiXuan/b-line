// Xenithium · nemo arch config parsing. See config.hpp for the sublayer layout.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/nemo/config.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::nemo {

namespace {

using model::ModelConfig;

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("nemo config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

bool bool_or(const json::Value &obj, std::string_view key, bool fallback) {
  if (const json::Value *v = obj.get(key); v != nullptr && v->is_bool()) return v->b;
  return fallback;
}

// "M-M-M*EMEMEM*..." -> blocks, keeping each block's sublayer positions.
std::vector<Block> parse_pattern(const std::string &pattern) {
  std::vector<Block> out;
  size_t i = 0;
  while (i < pattern.size()) {
    const char m = pattern[i];
    if (m != 'M' && m != '*') invariant(std::string("hybrid_layer_pattern: expected M or * at ") + std::to_string(i) + ", got '" + m + "'");
    Block b;
    b.mixer = m == 'M' ? Mixer::gdp : Mixer::full;
    b.hf_mixer = static_cast<int>(i);
    if (i + 1 < pattern.size()) {
      const char f = pattern[i + 1];
      if (f == '-') {
        b.ffn = Ffn::dense;
        b.hf_ffn = static_cast<int>(i + 1);
        i += 2;
      } else if (f == 'E') {
        // the MoE FFN's tensors live at the mixer's sublayer index
        b.ffn = Ffn::moe;
        b.hf_ffn = static_cast<int>(i);
        i += 2;
      } else {
        b.ffn = Ffn::none;
        i += 1;
      }
    } else {
      i += 1;
    }
    out.push_back(b);
  }
  return out;
}

}  // namespace

Config Config::parse(const std::string &text) {
  json::Value root;
  std::string err;
  if (!json::parse(text, root, &err)) invariant("params.json is not valid JSON: " + err);
  if (!root.is_object()) invariant("params.json is not an object");

  using namespace std::string_literals;
  Config c;
  c.dim = as_int(ModelConfig::need_int(root, "dim"), "dim");
  c.n_sublayers = as_int(ModelConfig::need_int(root, "n_layers"), "n_layers");
  c.head_dim = as_int(ModelConfig::need_int(root, "head_dim"), "head_dim");
  c.n_heads = as_int(ModelConfig::need_int(root, "n_heads"), "n_heads");
  c.n_kv_heads = as_int(ModelConfig::need_int(root, "n_kv_heads"), "n_kv_heads");
  c.vocab = as_int(ModelConfig::need_int(root, "vocab_size"), "vocab_size");
  c.dense_ffn = as_int(ModelConfig::need_int(root, "hidden_dim"), "hidden_dim");
  c.norm_eps = ModelConfig::need_num(root, "norm_eps");
  c.tied_embeddings = ModelConfig::need_bool(root, "tied_embeddings");
  c.unemb_logits_fp32 = bool_or(root, "unemb_logits_in_fp32", true);
  const std::string ffn_type = ModelConfig::need_str(root, "ffn_type");
  if (ffn_type != "squared_relu") invariant("ffn_type '" + ffn_type + "' unsupported (only squared_relu)");
  c.clamp_scale = ModelConfig::need_num(root, "squared_relu_tanh_clamp_scale");

  if (c.dim <= 0 || c.head_dim <= 0 || c.n_heads <= 0 || c.vocab <= 0 || c.dense_ffn <= 0 || c.n_sublayers <= 0)
    invariant("a dimension is not positive");
  if (c.n_kv_heads != 1) invariant("only MQA (n_kv_heads == 1) is supported");
  if (c.tied_embeddings) invariant("tied_embeddings == true is not supported");
  if (c.clamp_scale <= 0.0) invariant("squared_relu_tanh_clamp_scale must be positive");

  // ---- GDP linear attention ----
  {
    const json::Value &g = ModelConfig::need(root, "gdp");
    c.gdp.qk_heads = as_int(ModelConfig::need_int(g, "n_qk_heads"), "gdp.n_qk_heads");
    c.gdp.v_heads = as_int(ModelConfig::need_int(g, "n_v_heads"), "gdp.n_v_heads");
    c.gdp.qk_dim = as_int(ModelConfig::need_int(g, "qk_head_dim"), "gdp.qk_head_dim");
    c.gdp.v_dim = as_int(ModelConfig::need_int(g, "v_head_dim"), "gdp.v_head_dim");
    c.gdp.conv_kernel = as_int(ModelConfig::need_int(g, "conv_kernel_size"), "gdp.conv_kernel_size");
    c.gdp.householder = as_int(ModelConfig::need_int(g, "num_householder"), "gdp.num_householder");
    if (ModelConfig::need_str(g, "output_gate") != "mamba2") invariant("gdp.output_gate must be mamba2");
    const json::Value *decay = g.get("decay");
    if (decay != nullptr) {
      if (const std::string *a = decay->get_string("activation"); a != nullptr && *a != "softplus")
        invariant("gdp.decay.activation must be softplus");
    }
    if (c.gdp.qk_heads != c.gdp.v_heads) invariant("gdp requires n_qk_heads == n_v_heads");
    if (c.gdp.qk_heads <= 0 || c.gdp.qk_dim <= 0 || c.gdp.v_dim <= 0 || c.gdp.v_dim > c.gdp.qk_dim || c.gdp.conv_kernel <= 0)
      invariant("invalid GDP head dimensions");
    if (c.gdp.householder <= 0) invariant("gdp.num_householder must be positive");
    // llama.cpp's delta-net kernel runs the Householder steps on a square d x d state; d = qk_head_dim.
    // (v is zero-padded to d when v_head_dim < qk_head_dim, as the reference graph does.)
  }

  // ---- DSA (sparse MQA) ----
  {
    const json::Value &d = ModelConfig::need(root, "dsa");
    c.dsa.topk = as_int(ModelConfig::need_int(d, "topk"), "dsa.topk");
    c.dsa.heads = as_int(ModelConfig::need_int(d, "n_heads"), "dsa.n_heads");
    c.dsa.head_dim = as_int(ModelConfig::need_int(d, "head_dim"), "dsa.head_dim");
    c.dsa.norm_eps = ModelConfig::num_or(d, "norm_eps", 1e-6);
    c.dsa.fp8_indexer = bool_or(d, "fp8_indexer", true);
    c.dsa.fp8_kv_cache = bool_or(d, "fp8_kv_cache", true);
    if (c.dsa.topk <= 0 || c.dsa.heads <= 0 || c.dsa.head_dim <= 0) invariant("invalid dsa dimensions");
    if (const json::Value *s = d.get("sharing"); s != nullptr && s->is_string()) {
      std::string_view sv = s->str;
      size_t at = 0;
      while (at <= sv.size()) {
        const size_t comma = sv.find(',', at);
        const size_t end = comma == std::string_view::npos ? sv.size() : comma;
        c.dsa.sharing.emplace_back(sv.substr(at, end - at));
        if (comma == std::string_view::npos) break;
        at = comma + 1;
      }
    }
    if (!c.dsa.sharing.empty() && static_cast<int>(c.dsa.sharing.size()) != c.n_sublayers)
      invariant("dsa.sharing length does not equal n_layers");
  }

  // ---- MoE ----
  {
    const json::Value &m = ModelConfig::need(root, "moe");
    c.moe.experts = as_int(ModelConfig::need_int(m, "num_experts"), "moe.num_experts");
    c.moe.topk = as_int(ModelConfig::need_int(m, "num_experts_per_tok"), "moe.num_experts_per_tok");
    c.moe.hidden = as_int(ModelConfig::need_int(m, "expert_hidden_dim"), "moe.expert_hidden_dim");
    c.moe.shared = as_int(ModelConfig::int_or(m, "num_shared_experts", 1), "moe.num_shared_experts");
    c.moe.latent = as_int(ModelConfig::need_int(m, "expert_latent_dim"), "moe.expert_latent_dim");
    c.moe.routed_scale = ModelConfig::num_or(m, "routed_scale", 1.0);
    c.moe.use_bias = bool_or(m, "use_load_balancing_bias", true);
    c.moe.shortcut = bool_or(m, "shortcut_moe_pos1", true);
    const std::string renorm = ModelConfig::str_or(m, "renorm_strategy", "NORMALIZED_SIGMOID");
    if (renorm != "NORMALIZED_SIGMOID" && renorm != "SIGMOID") invariant("unsupported moe.renorm_strategy '" + renorm + "'");
    c.moe.norm_topk = renorm == "NORMALIZED_SIGMOID";
    const std::string space = ModelConfig::str_or(m, "router_bias_space", "score");
    if (space != "score" && space != "logit") invariant("unsupported moe.router_bias_space '" + space + "'");
    c.moe.bias_on_logits = space == "logit";
    if (!bool_or(m, "expert_latent_rms_norm", true)) invariant("expert_latent_rms_norm == false is not supported");
    if (!c.moe.shortcut) invariant("shortcut_moe_pos1 == false is not supported");
    if (c.moe.experts <= 0 || c.moe.topk <= 0 || c.moe.topk > c.moe.experts || c.moe.hidden <= 0 || c.moe.latent <= 0)
      invariant("invalid MoE dimensions");
    if (c.moe.shared != 1) invariant("only one shared expert is supported");
  }

  // ---- wide residual (hyper-connections) ----
  {
    const json::Value &r = ModelConfig::need(root, "residual");
    const json::Value &w = ModelConfig::need(r, "wide_residual");
    c.n_streams = as_int(ModelConfig::need_int(w, "num_residuals"), "residual.wide_residual.num_residuals");
    if (bool_or(w, "wide_embedding", false)) invariant("wide_embedding == true is not supported");
    if (const json::Value *ret = w.get("retention")) {
      c.max_forget = ModelConfig::num_or(*ret, "max_forget", 0.1);
    }
    if (c.n_streams != 3) invariant("only 3 residual streams are supported");
    if (c.max_forget < 0.0 || c.max_forget > 1.0) invariant("max_forget out of range");
  }

  // ---- the layer pattern ----
  const std::string pattern = ModelConfig::need_str(root, "hybrid_layer_pattern");
  if (static_cast<int>(pattern.size()) != c.n_sublayers)
    invariant("hybrid_layer_pattern length " + std::to_string(pattern.size()) + " != n_layers " + std::to_string(c.n_sublayers));
  c.blocks = parse_pattern(pattern);
  for (const Block &b : c.blocks) {
    if (b.mixer == Mixer::gdp) c.n_gdp++;
    else c.n_full++;
    if (b.ffn == Ffn::moe) c.n_moe++;
    else if (b.ffn == Ffn::dense) c.n_dense++;
  }
  if (c.n_full <= 0) invariant("the pattern has no full-attention layer");
  if (c.n_gdp <= 0) invariant("the pattern has no GDP layer");
  return c;
}

Config Config::load(const std::string &model_dir) {
  return parse(model::read_text_file(model_dir + "/params.json"));
}

}  // namespace xenithium::arch::nemo
