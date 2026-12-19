// Xenithium · muse arch: config parsing (config.json -> text_config).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/config.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::muse {

namespace {

using model::ModelConfig;

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("muse config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v <= 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

bool bool_or(const json::Value &obj, std::string_view key, bool fallback) {
  if (const json::Value *v = obj.get(key); v != nullptr && v->is_bool()) return v->b;
  return fallback;
}

}  // namespace

Config Config::parse(const std::string &text) {
  json::Value root;
  std::string err;
  if (!json::parse(text, root, &err)) invariant("config.json is not valid JSON: " + err);
  if (!root.is_object()) invariant("config.json is not an object");
  // Muse-Glimmer checkpoints wrap the language model config in text_config (the multimodal wrapper adds
  // vision_config / image_token_id / etc. at the top level); a text-only export may keep the fields flat.
  const json::Value *t = root.get_object("text_config");
  const json::Value &c0 = t ? *t : root;

  Config c;
  c.hidden = as_int(ModelConfig::need_int(c0, "hidden_size"), "hidden_size");
  c.layers = as_int(ModelConfig::need_int(c0, "num_hidden_layers"), "num_hidden_layers");
  c.heads = as_int(ModelConfig::need_int(c0, "num_attention_heads"), "num_attention_heads");
  const json::Value *kv = c0.get("num_key_value_heads");
  c.kv_heads = kv && kv->is_number() ? as_int(ModelConfig::need_int(c0, "num_key_value_heads"), "num_key_value_heads") : c.heads;
  const json::Value *hd = c0.get("head_dim");
  c.head_dim = hd && hd->is_number() ? as_int(ModelConfig::need_int(c0, "head_dim"), "head_dim") : c.hidden / c.heads;
  c.intermediate = as_int(ModelConfig::need_int(c0, "intermediate_size"), "intermediate_size");
  c.vocab = as_int(ModelConfig::need_int(c0, "vocab_size"), "vocab_size");
  c.sliding_window = as_int(ModelConfig::need_int(c0, "sliding_window"), "sliding_window");
  c.rms_eps = static_cast<float>(ModelConfig::need_num(c0, "rms_norm_eps"));
  c.post_norm_eps = static_cast<float>(ModelConfig::num_or(c0, "post_norm_eps", 1e-8));
  c.qk_scale = static_cast<float>(ModelConfig::need_num(c0, "qk_scale_factor"));
  c.logit_softcap = static_cast<float>(ModelConfig::num_or(c0, "final_logit_softcapping", 0.0));
  c.output_multiplier = static_cast<float>(ModelConfig::num_or(c0, "output_multiplier", 1.0));
  c.tied_embeddings = bool_or(c0, "tie_word_embeddings", false);
  c.bos_token_id = static_cast<int32_t>(ModelConfig::int_or(c0, "bos_token_id", c.bos_token_id));
  const json::Value *eos = c0.get("eos_token_id");
  c.eos_token_id = eos && eos->is_number() ? static_cast<int32_t>(ModelConfig::need_int(c0, "eos_token_id"))
                                           : static_cast<int32_t>(c.eos_token_id);
  c.pad_token_id = static_cast<int32_t>(ModelConfig::int_or(c0, "pad_token_id", c.pad_token_id));

  // RoPE: `rope_parameters.rope_theta` (5.x configs) or `rope_theta` (older layout).
  const json::Value *rp = c0.get_object("rope_parameters");
  if (rp) {
    const json::Value *rt = rp->get("rope_type");
    if (rt && rt->is_string() && rt->str != "default") invariant("rope_type '" + rt->str + "' is not supported (only default)");
    c.rope_theta = static_cast<float>(ModelConfig::num_or(*rp, "rope_theta", 500000.0));
  } else {
    c.rope_theta = static_cast<float>(ModelConfig::num_or(c0, "rope_theta", 500000.0));
  }

  // The attention pattern: `layer_rope_theta` (0 = global NoPE layer, >0 = local layer with RoPE) and/or
  // `layer_types` (sliding_attention / full_attention). Both must agree when both are present.
  std::vector<uint8_t> by_rope, by_type;
  if (const json::Value *arr = c0.get_array("layer_rope_theta")) {
    for (const json::Value &v : arr->arr) {
      if (!v.is_number()) invariant("layer_rope_theta: non-numeric entry");
      by_rope.push_back(v.num != 0.0 ? 1 : 0);
    }
  }
  if (const json::Value *arr = c0.get_array("layer_types")) {
    for (const json::Value &v : arr->arr) {
      if (!v.is_string()) invariant("layer_types: non-string entry");
      if (v.str == "sliding_attention") by_type.push_back(1);
      else if (v.str == "full_attention") by_type.push_back(0);
      else invariant("layer_types: unsupported type '" + v.str + "'");
    }
  }
  if (!by_rope.empty() && !by_type.empty() && by_rope != by_type)
    invariant("layer_rope_theta and layer_types disagree on the local/global pattern");
  c.local = !by_rope.empty() ? by_rope : by_type;
  if (static_cast<int>(c.local.size()) != c.layers)
    invariant("layer pattern length " + std::to_string(c.local.size()) + " != num_hidden_layers " + std::to_string(c.layers));
  for (uint8_t l : c.local) {
    if (l) ++c.n_local;
    else ++c.n_global;
  }

  // The M1 graph implements exactly this architecture; refuse a config that is a different one.
  if (c.hidden <= 0 || c.heads <= 0 || c.kv_heads <= 0 || c.heads % c.kv_heads != 0 || c.head_dim <= 0 || c.intermediate <= 0 ||
      c.vocab <= 0 || c.layers <= 0 || c.sliding_window <= 0)
    invariant("a dimension is not positive or heads are not divisible by kv heads");
  if (c.n_local == 0 || c.n_global == 0) invariant("the pattern needs both local and global layers");
  if (c.logit_softcap <= 0.0f) invariant("final_logit_softcapping must be > 0");
  if (c.qk_scale <= 0.0f) invariant("qk_scale_factor must be > 0");
  if (c.tied_embeddings) invariant("tie_word_embeddings == true is not supported (the checkpoint does not tie them)");
  return c;
}

Config Config::load(const std::string &model_dir) { return parse(model::read_text_file(model_dir + "/config.json")); }

}  // namespace xenithium::arch::muse
