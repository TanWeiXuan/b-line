#include "xenithium/arch/deepseek41/arch.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/layout.hpp"
#include "xenithium/arch/deepseek41/names.hpp"

namespace xenithium::arch::deepseek41 {

using model::Component;
using model::DType;
using model::ModelConfig;

bool is_vision_tensor(std::string_view n) {
  auto starts = [&](std::string_view p) { return n.substr(0, p.size()) == p; };
  return starts("vision.") || starts("aligner.") || n == "image_start" || n == "image_end" || n == "image_newline";
}

namespace {

bool eat(std::string_view &s, std::string_view p) {
  if (s.substr(0, p.size()) != p) return false;
  s.remove_prefix(p.size());
  return true;
}

int eat_int(std::string_view &s) {
  int v = 0;
  size_t i = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
  if (i == 0) return -1;
  s.remove_prefix(i);
  return v;
}

std::string fmt(const std::vector<int64_t> &v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}

class DeepseekV41 final : public model::Arch {
 public:
  explicit DeepseekV41(Config c) : c_(std::move(c)), roles_(role_table(c_)) {}

  std::string_view id() const override { return kId; }

  std::string describe() const override {
    int engram = static_cast<int>(c_.engram_layers.size()), r0 = 0, r1 = 0, r2 = 0;
    for (int l = 0; l < c_.layers; ++l) (c_.compress_ratios[static_cast<size_t>(l)] == 0 ? r0 : c_.compress_ratios[static_cast<size_t>(l)] == 1 ? r1 : r2)++;
    std::ostringstream o;
    o << "deepseek41 (DeepSeek-V4.1-Flash, HF deepseek_v41): " << c_.layers << " layers + " << c_.mtp_layers << " MTP, hidden " << c_.hidden << ", vocab " << c_.vocab << ", positions "
      << c_.max_positions << "\n"
      << "  streams: " << c_.hc_mult << " hyper-connection copies, Sinkhorn x" << c_.hc_iters << ", rms eps " << c_.norm_eps << "\n"
      << "  attention: " << c_.heads << " heads x " << c_.head_dim << " on ONE shared K = V head (rope " << c_.rope_dim << " interleaved), q_lora " << c_.q_lora
      << ", o " << c_.o_groups << " groups x " << c_.o_lora << ", window " << c_.window << " + learned sink; ratios: " << r0 << " window-only, " << r2 << " x2, " << r1
      << " x1 (kv sources " << c_.kv_sources.size() << ", index sources " << c_.index_sources.size() << ", candidates from layer " << c_.candidate_source << ")\n"
      << "  indexer: " << c_.index_heads << " heads x " << c_.index_dim << ", top-" << c_.index_topk << " (two-level: " << c_.candidate_blocks << " blocks of "
      << c_.candidate_block_size << ")\n"
      << "  MoE (every layer): " << c_.n_routed << " routed x inter " << c_.moe_inter << ", " << c_.scoring << " top-" << c_.topk << " (bias picks), x" << c_.route_scale
      << ", + " << c_.n_shared << " shared, swiglu clamp " << c_.swiglu_limit << "\n"
      << "  engram: " << engram << " layers, orders 2-" << c_.engram_max_ngram << ", " << c_.engram_heads << " heads x " << c_.engram_head_dim << " (tables in place)\n"
      << "  drafter: DSpark block " << c_.dspark_block << ", " << c_.dspark_experts << " experts top-" << c_.dspark_topk << "\n"
      << "  weights as released: fp8 e4m3 dense (e8m0 per 32 x 32), fp4 e2m1 experts (e8m0 per 32 along k)";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override {
    model::TensorRole r;
    if (is_vision_tensor(name)) return {Component::vision, -1, -1};
    if (name == "embed.weight") return {Component::embedding, -1, -1};
    if (name == "head.weight") return {Component::lm_head, -1, -1};
    if (name == "norm.weight") return {Component::norm, -1, -1};
    std::string_view s = name;
    bool mtp = false;
    if (eat(s, "layers.")) {
    } else if (eat(s, "mtp.")) {
      mtp = true;
    } else {
      return r;
    }
    const int idx = eat_int(s);
    const int limit = mtp ? c_.mtp_layers : c_.layers;
    if (idx < 0 || idx >= limit || !eat(s, ".")) return r;
    r.layer = mtp ? c_.layers + idx : idx;
    if (eat(s, "engram.")) {
      if (mtp || !c_.has_engram(idx)) return {Component::other, -1, -1};
      r.comp = (s.substr(0, 6) == "embed.") ? Component::ple_table : Component::ple;
      return r;
    }
    if (eat(s, "ffn.experts.")) {
      r.expert = eat_int(s);
      r.comp = (r.expert >= 0 && r.expert < c_.experts_of(r.layer)) ? Component::routed_experts : Component::other;
    } else if (eat(s, "ffn.shared_experts.")) {
      r.comp = Component::shared_expert;
    } else if (eat(s, "ffn.gate.")) {
      r.comp = Component::router;
    } else if (eat(s, "attn.")) {
      r.comp = Component::attention;
    } else if (s.substr(0, 3) == "hc_") {
      r.comp = Component::hyper_connection;
    } else if (s == "attn_norm.weight" || s == "ffn_norm.weight") {
      r.comp = Component::norm;
    } else if (mtp && (s.substr(0, 9) == "main_proj" || s.substr(0, 9) == "main_norm" || s.substr(0, 5) == "norm." || s.substr(0, 11) == "markov_head" || s.substr(0, 15) == "confidence_head")) {
      r.comp = Component::mtp;
    }
    if (mtp && r.comp != Component::other) r.comp = Component::mtp;  // the whole drafter is one component for the budget
    return r;
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override {
    std::vector<std::string> bad;
    const std::vector<TensorSpec> want = all_tensors(c_, true);
    std::unordered_set<std::string> expected;
    expected.reserve(want.size() * 2);
    size_t external_missing = 0, external_present = 0;
    for (const auto &t : want) {
      expected.insert(t.name);
      const model::TensorInfo *got = ck.find(t.name);
      if (!got) {
        if (t.external) ++external_missing;
        else bad.push_back("missing " + t.name);
        continue;
      }
      if (t.external) ++external_present;
      const bool dt_bad = t.dtype != DType::unknown && got->dtype != t.dtype;
      if (dt_bad || got->shape != t.shape)
        bad.push_back(t.name + ": " + got->dtype_str + " " + fmt(got->shape) + ", want " + std::string(model::dtype_name(t.dtype)) + " " + fmt(t.shape));
    }
    size_t other = 0;
    std::map<std::string, int> names;
    for (const auto &t : ck.tensors()) {
      if (is_vision_tensor(t.name) || expected.count(t.name)) continue;
      ++other;
      if (names.size() < 8) names[t.name] = 1;
    }
    for (const auto &kv : names) bad.push_back("unexpected tensor " + kv.first);
    if (other > names.size()) bad.push_back("... " + std::to_string(other - names.size()) + " more unexpected tensors");
    if (warnings) {
      if (external_missing)
        warnings->push_back(std::to_string(external_missing) + " Engram tensors are external (not in the shards on disk: shards 47-48); the 2 x 95 GiB tables are read in place from gsq1017-huihui/engram-layers.*");
      if (external_present) warnings->push_back(std::to_string(external_present) + " Engram tensors present and checked");
      warnings->push_back("fp8 e4m3 dense with one e8m0 scale per 32 x 32 block; experts fp4 e2m1 (I8, two per byte) with e8m0 per 32 along k; the nibble order is not yet proved on real bytes");
      warnings->push_back("vision tower / aligner / image delimiters are ignored (text engine)");
    }
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override;

  Config c_;
  std::vector<LayerRole> roles_;
};

model::Budget DeepseekV41::budget(const model::Checkpoint &, const model::DeployParams &p) const {
  // The layout of c220 DESIGN D2: attention TP4 on cards 0-3 (the report is for one of those, the loaded ones), the routed
  // experts and the LM head TP6 over all six, KV replicated on the attention cards (or split by token over the 4).
  if (p.cards != 6) throw std::runtime_error("deepseek41 budget: modelled for 6 cards only (attention TP4 on cards 0-3, MoE TP6), asked " + std::to_string(p.cards));
  if (p.kv_bytes != 1 && p.kv_bytes != 2) throw std::runtime_error("kv_bytes must be 1 (nvfp4) or 2 (bf16)");
  const double A = 4, C = 6;
  const double db = p.dense_bytes;  // 1 = fp8 as released (scales ~0.1% extra, not counted), 2 = bf16
  const double D = c_.hidden, H = c_.heads, hd = c_.head_dim;
  model::Budget b;
  auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };

  if (p.embed_on_host) row("embedding", 0, 0, "pinned host table (bf16), a step gathers its rows over PCIe");
  else row("embedding", static_cast<double>(c_.vocab) * D * 2, 0, "replicated bf16 table");
  {
    const double pad = std::ceil(static_cast<double>(c_.vocab) / (16.0 * C)) * 16.0 * C;
    const double lm = pad * D * 2 / C;
    row("lm_head", lm, lm, "bf16, vocab rows split over 6 cards (padded to a multiple of 96)");
  }
  double attn_layer = 0;
  {
    const double wq_a = c_.q_lora * D, wq_b = H * hd * c_.q_lora / A, wkv = hd * D, wo_a = static_cast<double>(c_.o_groups) * c_.o_lora * (H * hd / c_.o_groups) / A,
                 wo_b = D * c_.o_groups * c_.o_lora / A;
    attn_layer = (wq_a + wq_b + wkv + wo_a + wo_b) * db + (c_.q_lora + hd + 2 * D) * 2 + H * 4;
  }
  double comp_total = 0, idx_total = 0;
  for (const auto &r : roles_) {
    if (r.mtp) continue;
    if (r.kv_owner) comp_total += (hd * D * (r.has_gate ? 2 : 1)) * 2 + hd * 2;  // bf16, replicated
    if (r.index_source) idx_total += (static_cast<double>(c_.index_heads) * c_.index_dim * c_.q_lora / A) * db + c_.index_heads * D * 2 + (r.index_keys ? c_.index_dim * hd * 2.0 + c_.index_dim * 2.0 : 0);
  }
  row("attention x" + std::to_string(c_.layers), attn_layer * c_.layers, attn_layer * c_.layers,
      "wq_b / wo_a / wo_b split over 4 cards, wq_a / wkv replicated; " + std::string(p.dense_bytes == 1 ? "fp8" : "bf16"));
  row("compressors x" + std::to_string(c_.kv_sources.size()), comp_total, comp_total, "bf16, replicated (kv source layers)");
  row("indexers x" + std::to_string(c_.index_sources.size()), idx_total, idx_total, "wq_b split over 4, weights_proj / wk replicated");
  {
    const double router = (c_.n_routed * D * 2 + c_.n_routed * 4 * 2) * c_.layers;
    row("router x" + std::to_string(c_.layers), router, router, "bf16 gate + f32 bias (+ bias_vl), replicated (routing must match on every card)");
  }
  {
    const double per = 3.0 * c_.moe_inter * D * db / C;
    row("shared expert x" + std::to_string(c_.layers), per * c_.layers, per * c_.layers, "split over 6 cards like the routed experts");
  }
  {
    const double per = 2.0 * c_.hc_mix() * c_.hc_mult * D * 4 + 2.0 * (c_.hc_mix() + 3) * 4;
    row("hyper-connection x" + std::to_string(c_.layers), per * c_.layers, per * c_.layers, "f32 mixers (24 x 20480 per site), replicated");
  }
  {
    const double norms = (2.0 * c_.layers + 1) * D * 2;
    row("norms x" + std::to_string(2 * c_.layers + 1), norms, norms, "bf16 vectors, replicated");
  }
  // KV: pools by source (layout.hpp); replicated on the 4 attention cards (heads) or split by token (tokens)
  const KvFormat kf = p.kv_bytes == 1 ? KvFormat::nvfp4 : KvFormat::bf16;
  const double split = p.kv_shard == model::DeployParams::KvShard::tokens ? A : 1.0;
  b.kv_bytes_per_token = kv_bytes_per_token(c_, kf) / split;
  const double ctx = static_cast<double>(p.kv_tokens > 0 ? p.kv_tokens : p.context * p.seqs);
  {
    const double resident = b.kv_bytes_per_token * ctx + (ring_bytes(c_) + compressor_state_bytes(c_)) * p.seqs;
    row("KV (" + std::to_string(static_cast<int64_t>(ctx)) + " tokens)", resident, resident,
        std::string(kf == KvFormat::nvfp4 ? "nvfp4" : "bf16") + " pools shared by source, " + (split > 1 ? "split by token over 4 cards" : "replicated on the 4 attention cards") + ", + window ring");
  }
  if (p.drafter && c_.mtp_layers) {
    const double per = attn_layer + 3.0 * c_.moe_inter * D * db / C;
    row("drafter x" + std::to_string(c_.mtp_layers), per * c_.mtp_layers, per * c_.mtp_layers, "attention + shared expert of the DSpark layers (its 128 experts are in the expert store)");
  }
  // routed experts: v1 = int4 g128 blobs, TP6 slices (every card holds 1/6 of every expert)
  b.expert_bytes = expert_blob_bytes(c_, ExpertFormat::x4) / C;
  b.experts_per_card = static_cast<int64_t>(c_.layers) * c_.n_routed;
  b.unique_experts = p.unique_experts > 0 ? p.unique_experts : c_.n_routed * (1.0 - std::pow(1.0 - static_cast<double>(c_.topk) / c_.n_routed, p.rows * p.seqs));
  b.expert_step_bytes = b.unique_experts * c_.layers * b.expert_bytes;
  double resident = 0, step = 0;
  for (const auto &r : b.rows) {
    resident += r.resident_bytes;
    step += r.step_bytes;
  }
  b.resident_non_expert = resident;
  const double vram = p.vram_gib * (1ull << 30), reserve = p.reserve_gib * (1ull << 30), room = vram - reserve - resident;
  b.hot_experts_fit = room <= 0 ? 0 : std::min<int64_t>(b.experts_per_card, static_cast<int64_t>(room / b.expert_bytes));
  b.floor_ms = (step + b.expert_step_bytes) / (p.bandwidth_gbs * 1e9) * 1e3;
  b.notes.push_back("v1 weight format: experts int4 g128 (" + std::to_string(expert_blob_bytes(c_, ExpertFormat::x4) / 1e6).substr(0, 5) + " MB per expert, 1/6 per card); the all-on-cards fit needs the v3 tiers (c220 DESIGN D6)");
  if (b.hot_experts_fit < b.experts_per_card)
    b.notes.push_back(std::to_string(b.experts_per_card - b.hot_experts_fit) + " expert slices per card do not fit in VRAM (the rest sit in pinned host RAM)");
  b.notes.push_back("report is for an attention card (cards 0-3); cards 4-5 hold no attention, KV or indexer");
  b.notes.push_back("not modelled: Engram (tables in place on the host / NVMe), activation scratch, graphs (covered by the reserve), the PCIe cost of cold experts");
  return b;
}

std::vector<model::DenseSpec> DeepseekV41::dense_plan(const model::Checkpoint &ck, const model::DeployParams &) const {
  // A PLAN for the loader that M2 writes (the engine has no fp8 / e8m0 loader yet): every non-expert tensor of the backbone
  // as the checkpoint names it, with the placement of DESIGN D2. rows / cols apply to the 4 attention cards; the scale tensors
  // ride with the same split; the converter's output (bf16 trunk) will carry the same names without `.scale`.
  using S = model::DenseSpec;
  std::vector<S> out;
  auto add = [&](const std::string &name, S::Split split, Component comp, int layer) {
    if (!ck.find(name)) throw std::runtime_error("deepseek41 dense plan: missing " + name);
    S sp;
    sp.name = name;
    sp.split = split;
    sp.store = S::Store::raw;
    sp.comp = comp;
    sp.layer = layer;
    out.push_back(std::move(sp));
  };
  add("embed.weight", S::Split::host, Component::embedding, -1);
  add("head.weight", S::Split::rows, Component::lm_head, -1);
  add("norm.weight", S::Split::replicate, Component::norm, -1);
  const auto R = S::Split::replicate, Rows = S::Split::rows, Cols = S::Split::cols;
  for (int l = 0; l < c_.layers; ++l) {
    const LayerRole &r = roles_[static_cast<size_t>(l)];
    const std::string p = layer_prefix(c_, l);
    for (const TensorSpec &t : layer_tensors(c_, roles_, l)) {
      const std::string rest = t.name.substr(p.size());
      S::Split sp = R;
      Component comp = Component::attention;
      if (rest.rfind("attn_norm", 0) == 0 || rest.rfind("ffn_norm", 0) == 0) comp = Component::norm;
      else if (rest.rfind("hc_", 0) == 0) comp = Component::hyper_connection;
      else if (rest.rfind("ffn.gate", 0) == 0) comp = Component::router;
      else if (rest.rfind("ffn.shared_experts.", 0) == 0) {
        comp = Component::shared_expert;
        sp = (rest.find(".w2.") != std::string::npos) ? Cols : Rows;  // gate | up by intermediate row, down along k
      } else if (rest.rfind("attn.wq_b", 0) == 0 || rest.rfind("attn.wo_a", 0) == 0 || rest.rfind("attn.indexer.wq_b", 0) == 0) sp = Rows;
      else if (rest.rfind("attn.wo_b", 0) == 0) sp = Cols;
      add(t.name, sp, comp, l);
    }
    (void)r;
  }
  return out;
}

}  // namespace

model::ArchEntry entry() {
  return {
      kId,
      "DeepSeek-V4.1-Flash (deepseek_v41): shared-KV window + compressed sparse attention, 384-expert sqrtsoftplus MoE + shared expert, 4-stream hyper-connections, Engram",
      "DeepSeek-V4.1-Flash",
      "deepseek_v41",
      [](const ModelConfig &mc) {
        if (mc.model_type() == "deepseek_v41") return true;
        if (const json::Value *t = mc.root().get_object("text_config"); t && ModelConfig::str_or(*t, "model_type", "") == "deepseek_v41_text") return true;
        for (const auto &a : mc.architectures())
          if (a == "DeepseekV41ForCausalLM") return true;
        return false;
      },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<DeepseekV41>(Config::parse(mc)); },
  };
}

}  // namespace xenithium::arch::deepseek41
