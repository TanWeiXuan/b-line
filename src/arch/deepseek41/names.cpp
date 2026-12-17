#include "xenithium/arch/deepseek41/names.hpp"

namespace xenithium::arch::deepseek41 {

using model::DType;

std::string layer_prefix(const Config &c, int layer) {
  return layer < c.layers ? "layers." + std::to_string(layer) + "." : "mtp." + std::to_string(layer - c.layers) + ".";
}

namespace {

// A block-scaled fp8 Linear [n][k]: weight F8_E4M3, scale F8_E8M0 [ceil(n/32)][ceil(k/32)] (one scale per 32 x 32 block).
void fp8(std::vector<TensorSpec> &o, const Config &c, const std::string &name, int64_t n, int64_t k) {
  const int64_t b = c.block;
  o.push_back({name + ".weight", DType::f8_e4m3, {n, k}, false});
  o.push_back({name + ".scale", DType::f8_e8m0, {(n + b - 1) / b, (k + b - 1) / b}, false});
}

void plain(std::vector<TensorSpec> &o, const std::string &name, DType dt, std::vector<int64_t> shape) { o.push_back({name, dt, std::move(shape), false}); }

}  // namespace

std::vector<TensorSpec> layer_tensors(const Config &c, const std::vector<LayerRole> &roles, int layer) {
  const LayerRole &r = roles.at(static_cast<size_t>(layer));
  const std::string p = layer_prefix(c, layer);
  const int64_t D = c.hidden, H = c.heads, hd = c.head_dim, E = c.experts_of(layer);
  std::vector<TensorSpec> o;
  plain(o, p + "attn_norm.weight", DType::bf16, {D});
  plain(o, p + "ffn_norm.weight", DType::bf16, {D});
  fp8(o, c, p + "attn.wq_a", c.q_lora, D);
  plain(o, p + "attn.q_norm.weight", DType::bf16, {c.q_lora});
  fp8(o, c, p + "attn.wq_b", H * hd, c.q_lora);
  fp8(o, c, p + "attn.wkv", hd, D);
  plain(o, p + "attn.kv_norm.weight", DType::bf16, {hd});
  fp8(o, c, p + "attn.wo_a", static_cast<int64_t>(c.o_groups) * c.o_lora, H * hd / c.o_groups);
  fp8(o, c, p + "attn.wo_b", D, static_cast<int64_t>(c.o_groups) * c.o_lora);
  plain(o, p + "attn.attn_sink", DType::f32, {H});
  if (r.kv_owner) {
    plain(o, p + "attn.compressor.wkv.weight", DType::bf16, {hd, D});
    if (r.has_gate) plain(o, p + "attn.compressor.wgate.weight", DType::bf16, {hd, D});
    plain(o, p + "attn.compressor.norm.weight", DType::bf16, {hd});
  }
  if (r.index_source) {
    fp8(o, c, p + "attn.indexer.wq_b", static_cast<int64_t>(c.index_heads) * c.index_dim, c.q_lora);
    plain(o, p + "attn.indexer.weights_proj.weight", DType::bf16, {c.index_heads, D});
    if (r.index_keys) {
      plain(o, p + "attn.indexer.wk.weight", DType::bf16, {c.index_dim, hd});
      plain(o, p + "attn.indexer.k_norm.weight", DType::bf16, {c.index_dim});
    }
  }
  plain(o, p + "ffn.gate.weight", DType::bf16, {E, D});
  plain(o, p + "ffn.gate.bias", DType::f32, {E});
  plain(o, p + "ffn.gate.bias_vl", DType::f32, {E});
  fp8(o, c, p + "ffn.shared_experts.w1", c.moe_inter, D);
  fp8(o, c, p + "ffn.shared_experts.w2", D, c.moe_inter);
  fp8(o, c, p + "ffn.shared_experts.w3", c.moe_inter, D);
  const int64_t mix = c.hc_mix();
  for (const char *s : {"attn", "ffn"}) {
    plain(o, p + "hc_" + s + "_fn", DType::f32, {mix, c.hc_mult * D});
    plain(o, p + "hc_" + s + "_base", DType::f32, {mix});
    plain(o, p + "hc_" + s + "_scale", DType::f32, {3});
  }
  if (layer >= c.layers) {  // MTP / DSpark extras
    const int stage = layer - c.layers;
    if (stage == 0) {
      fp8(o, c, p + "main_proj", D, D * static_cast<int64_t>(c.dspark_targets.size()));
      plain(o, p + "main_norm.weight", DType::bf16, {D});
    }
    if (stage == c.mtp_layers - 1) {
      plain(o, p + "norm.weight", DType::bf16, {D});
      plain(o, p + "markov_head.embed.weight", DType::bf16, {c.vocab, c.dspark_markov_rank});
      plain(o, p + "markov_head.head.weight", DType::bf16, {c.vocab, c.dspark_markov_rank});
      plain(o, p + "confidence_head.proj.weight", DType::bf16, {1, D + c.dspark_markov_rank});
    }
  }
  return o;
}

std::vector<TensorSpec> expert_tensors(const Config &c, int layer, int expert) {
  const std::string p = layer_prefix(c, layer) + "ffn.experts." + std::to_string(expert) + ".";
  const int64_t D = c.hidden, I = c.moe_inter, g = c.block;
  std::vector<TensorSpec> o;
  // fp4 e2m1, two values per byte (I8), one E8M0 scale per 32 along k
  o.push_back({p + "w1.weight", DType::i8, {I, D / 2}, false});
  o.push_back({p + "w1.scale", DType::f8_e8m0, {I, D / g}, false});
  o.push_back({p + "w2.weight", DType::i8, {D, I / 2}, false});
  o.push_back({p + "w2.scale", DType::f8_e8m0, {D, I / g}, false});
  o.push_back({p + "w3.weight", DType::i8, {I, D / 2}, false});
  o.push_back({p + "w3.scale", DType::f8_e8m0, {I, D / g}, false});
  return o;
}

std::vector<TensorSpec> top_tensors(const Config &c) {
  std::vector<TensorSpec> o;
  plain(o, "embed.weight", DType::bf16, {c.vocab, c.hidden});
  plain(o, "head.weight", DType::bf16, {c.vocab, c.hidden});
  plain(o, "norm.weight", DType::bf16, {c.hidden});
  return o;
}

std::vector<TensorSpec> engram_tensors(const Config &c) {
  std::vector<TensorSpec> o;
  const int64_t cols = static_cast<int64_t>(c.engram_max_ngram - 1) * c.engram_heads;
  for (size_t i = 0; i < c.engram_layers.size(); ++i) {
    const std::string p = "layers." + std::to_string(c.engram_layers[i]) + ".engram.";
    const int64_t row = c.engram_head_dim, in = cols * row, out = static_cast<int64_t>(c.hc_mult + 1) * c.hidden;
    // dtypes: embed is fp8 e4m3 + e8m0 per 32 (row format in SPEC); wkv fp8 + scale; q / k weights not read from shards
    // here (shards 47-48 are not on disk), so their dtype is left unchecked
    o.push_back({p + "embed.weight", DType::f8_e4m3, {c.engram_rows[i], row}, true});
    o.push_back({p + "embed.scale", DType::f8_e8m0, {c.engram_rows[i], row / c.block}, true});
    o.push_back({p + "wkv.weight", DType::f8_e4m3, {out, in}, true});
    o.push_back({p + "wkv.scale", DType::f8_e8m0, {(out + c.block - 1) / c.block, (in + c.block - 1) / c.block}, true});
    o.push_back({p + "q_weight", DType::unknown, {c.hc_mult, c.hidden}, true});
    o.push_back({p + "k_weight", DType::unknown, {c.hc_mult, c.hidden}, true});
  }
  return o;
}

std::vector<TensorSpec> all_tensors(const Config &c, bool with_experts) {
  const std::vector<LayerRole> roles = role_table(c);
  std::vector<TensorSpec> o = top_tensors(c);
  for (int l = 0; l < c.total_layers(); ++l) {
    for (auto &t : layer_tensors(c, roles, l)) o.push_back(std::move(t));
    if (with_experts)
      for (int e = 0; e < c.experts_of(l); ++e)
        for (auto &t : expert_tensors(c, l, e)) o.push_back(std::move(t));
  }
  for (auto &t : engram_tensors(c)) o.push_back(std::move(t));
  return o;
}

}  // namespace xenithium::arch::deepseek41
