// deepseek41 host gate: config parse + invariants (8+ mutated configs are refused), the role table equals SPEC 1.1, byte layout
// numbers, the registry route, validate / budget / dense_plan on a sparse checkpoint made from the expected-tensor plan, and
// (when present on this machine) on the real src-1017 headers. No device code.
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>

#include "ds41_common.hpp"
#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/layout.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace d41 = xenithium::arch::deepseek41;
namespace json = xenithium::json;
namespace m = xenithium::model;
using ds41test::Tally;

static std::string src_dir() {
#ifdef XENITHIUM_SOURCE_DIR
  return XENITHIUM_SOURCE_DIR;
#else
  return ".";
#endif
}

static std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

static json::Value load_fixture() {
  json::Value v;
  std::string err;
  if (!json::parse(read_all(src_dir() + "/tests/data/ds41/config.json"), v, &err)) throw std::runtime_error("config.json: " + err);
  return v;
}

static json::Value &text(json::Value &root) { return *root.get("text_config"); }

static std::string parse_error(const json::Value &root) {
  try {
    (void)d41::Config::parse(root);
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

static void mutations(Tally &t) {
  std::printf("[config: the shipped config parses; mutated configs are refused]\n");
  const json::Value base = load_fixture();
  d41::Config c;
  try {
    c = d41::Config::parse(base);
    t.check(true, "released config parses");
  } catch (const std::exception &e) {
    t.check(false, std::string("released config parses: ") + e.what());
    return;
  }
  t.check(c.hidden == 5120 && c.layers == 40 && c.mtp_layers == 3 && c.vocab == 129280 && c.heads == 64 && c.head_dim == 512 && c.rope_dim == 64 && c.q_lora == 1280 &&
              c.o_groups == 8 && c.o_lora == 1024 && c.window == 128 && c.n_routed == 384 && c.topk == 6 && c.moe_inter == 2304 && c.index_topk == 512 && c.index_heads == 32 &&
              c.index_dim == 128 && c.candidate_blocks == 2048 && c.candidate_block_size == 8 && c.hc_mult == 4 && c.hc_iters == 20 && c.max_positions == 1048576,
          "released values (SPEC section 1)");
  t.check(c.norm_eps == 1e-20 && c.route_scale == 1.5 && c.swiglu_limit == 10.0 && c.compress_rope_theta == 160000 && c.rope_theta == 10000 && c.yarn_factor == 16 &&
              c.yarn_original_len == 65536 && c.engram_layers == std::vector<int>({1, 14}) && c.engram_rows == std::vector<int64_t>({384006168, 384016682}) &&
              c.dspark_block == 5 && c.dspark_experts == 128 && c.dspark_topk == 3 && c.dspark_noise_token == 128799 && c.dspark_targets == std::vector<int>({37, 38, 39}),
          "released values (eps, scales, rope, engram, drafter)");
  t.check(c.compress_ratios.size() == 43 && c.engram_pad == 2 && c.engram_compressed_vocab == 99092 && c.has_vision && c.eos == 1 && c.bos == 0, "ratio list length 43, engram pad, tokens");

  struct Mut {
    const char *what, *key, *needle;
    json::Value value;
    bool in_text = true;
  };
  auto ints = [](std::vector<int64_t> v) {
    json::Value a = json::Value::array();
    for (int64_t x : v) a.push(json::Value::integer(x));
    return a;
  };
  std::vector<int64_t> r3, r_short, r_mtp;
  for (const auto &e : base.get_object("text_config")->get_array("compress_ratios")->arr) r3.push_back(static_cast<int64_t>(e.num));
  r_short = r3;
  r_short.pop_back();
  r_mtp = r3;
  r_mtp[41] = 2;
  r3[5] = 3;
  std::vector<Mut> muts = {
      {"compress ratio 3", "compress_ratios", "legal: 0, 1, 2", ints(r3)},
      {"ratio list one short", "compress_ratios", "compress_ratios has", ints(r_short)},
      {"MTP layer with a ratio", "compress_ratios", "MTP layer has a compress ratio", ints(r_mtp)},
      {"wrong kv-source set", "kv_source_layer_ids", "kv_source_layer_ids differ", ints({2, 8, 14})},
      {"wrong index-source set", "index_source_layer_ids", "index_source_layer_ids differ", ints({2, 8, 14, 20, 24, 28, 32})},
      {"heads not divisible by 4", "num_attention_heads", "TP4", json::Value::integer(62)},
      {"o_groups not divisible by 4", "o_groups", "o_groups", json::Value::integer(6)},
      {"two kv heads", "num_key_value_heads", "shared K = V head", json::Value::integer(2)},
      {"moe width not 6 x 128", "moe_intermediate_size", "6 cards", json::Value::integer(2300)},
      {"softmax router", "scoring_func", "only sqrtsoftplus", json::Value::string("softmax")},
      {"hash-style topk method", "topk_method", "noaux_tc", json::Value::string("greedy")},
      {"norm_topk off", "norm_topk_prob", "norm_topk_prob", json::Value::boolean(false)},
      {"gate_temp 2", "gate_temp", "gate_temp", json::Value::real(2.0)},
      {"gate_temp not a number", "gate_temp", "gate_temp", json::Value::string("hot")},
      {"clamp removed", "swiglu_limit", "swiglu_limit", json::Value::real(0.0)},
      {"three streams", "hc_mult", "hc_mult", json::Value::integer(3)},
      {"index_topk 0", "index_topk", "index_topk", json::Value::integer(0)},
      {"candidate source not an index layer", "candidate_source_layer_id", "candidate source", json::Value::integer(21)},
      {"tied embeddings", "tie_word_embeddings", "tied embeddings", json::Value::boolean(true)},
      {"hidden not a multiple of 128", "hidden_size", "multiple of 128", json::Value::integer(5121)},
      {"engram layer out of range", "engram_layer_ids", "engram layer", ints({1, 40})},
      {"linear rope", "rope_scaling", "only yarn", [] {
         json::Value o = json::Value::object();
         o.set("rope_type", json::Value::string("linear"));
         o.set("factor", json::Value::real(2));
         return o;
       }()},
      {"missing key", nullptr, "q_lora_rank", json::Value()},
  };
  int refused = 0;
  for (auto &mu : muts) {
    json::Value root = base;
    if (mu.key == nullptr) {
      text(root).erase("q_lora_rank");
    } else {
      text(root).set(mu.key, mu.value);
    }
    const std::string err = parse_error(root);
    const bool ok = !err.empty() && err.find(mu.needle) != std::string::npos;
    refused += !err.empty();
    std::printf("  %-34s -> %s\n", mu.what, err.empty() ? "ACCEPTED (bad)" : err.substr(0, 96).c_str());
    t.check(ok, std::string("refused: ") + mu.what);
  }
  {  // gate_temp: absent = 1 (the real config), an explicit 1 is accepted, anything else was refused above
    json::Value one = base;
    text(one).set("gate_temp", json::Value::real(1.0));
    t.check(parse_error(one).empty() && c.gate_temp == 1.0, "gate_temp 1.0 (explicit or absent) accepted");
  }
  json::Value q = base;
  q.get("quantization_config")->set("expert_dtype", json::Value::string("fp8"));
  t.check(parse_error(q).find("expert_dtype") != std::string::npos, "refused: experts not fp4");
  std::printf("  %d of %zu mutated configs refused\n", refused, muts.size());
  t.check(refused >= 8, "at least 8 mutated configs are refused");
}

static void roles(Tally &t) {
  std::printf("[roles equal SPEC 1.1]\n");
  const d41::Config c = d41::Config::parse(load_fixture());
  const auto r = d41::role_table(c);
  t.check(r.size() == 43, "43 role rows (40 + 3 MTP)");
  int kv = 0, ix = 0, eg = 0, gate = 0, keys = 0, uc = 0;
  for (const auto &x : r) {
    kv += x.kv_owner, ix += x.index_source, eg += x.engram, gate += x.has_gate, keys += x.index_keys, uc += x.uses_candidates;
  }
  t.check(kv == 4 && ix == 8 && eg == 2 && gate == 3 && keys == 4 && uc == 4, "4 compressors (3 gated), 8 indexers (4 own keys, 4 use candidates), 2 engram layers");
  auto L = [&](int i) { return r[static_cast<size_t>(i)]; };
  t.check(L(0).ratio == 0 && L(0).kv_from == -1 && !L(0).engram, "layer 0: window only");
  t.check(L(1).ratio == 0 && L(1).engram && L(1).engram_slot == 0, "layer 1: window only + Engram");
  t.check(L(2).kv_owner && L(2).index_source && L(2).index_keys && L(2).kv_from == 2 && L(2).topk_from == 2 && L(2).has_gate, "layer 2: owns compressor and indexer keys");
  t.check(!L(3).kv_owner && L(3).kv_from == 2 && L(3).topk_from == 2 && !L(3).index_source, "layer 3 reads layer 2's cache and top-k");
  t.check(L(7).kv_from == 2 && L(8).kv_owner && L(8).kv_from == 8 && L(9).kv_from == 8 && L(9).topk_from == 8, "layers 7 / 8 / 9: sharing switches at the source");
  t.check(L(14).engram && L(14).engram_slot == 1 && L(14).kv_owner, "layer 14: Engram + compressor");
  t.check(L(19).kv_from == 14 && L(19).ratio == 2, "layer 19 reads layer 14");
  t.check(L(20).ratio == 1 && L(20).kv_owner && !L(20).has_gate && L(20).candidate_source && L(20).index_keys && !L(20).uses_candidates, "layer 20: ratio 1 compressor (no gate), candidate source");
  t.check(L(21).kv_from == 20 && L(21).topk_from == 20 && !L(21).index_source, "layer 21 reads layer 20");
  t.check(L(24).index_source && !L(24).index_keys && L(24).uses_candidates && L(24).kv_from == 20 && L(24).topk_from == 24, "layer 24: indexer without keys, masked to the candidates");
  t.check(L(25).topk_from == 24 && L(27).topk_from == 24 && L(28).topk_from == 28 && L(39).topk_from == 36, "top-k read from the nearest index layer below");
  for (int i : {40, 41, 42}) t.check(L(i).mtp && L(i).ratio == 0 && L(i).kv_from == -1 && !L(i).index_source, "MTP layer " + std::to_string(i) + ": window only");
  std::printf("%s", d41::role_table_text(r).c_str());
}

static void layout(Tally &t) {
  std::printf("[byte layout]\n");
  const d41::Config c = d41::Config::parse(load_fixture());
  t.check(d41::kv_rows_per_token(c) == 2.5 && d41::index_rows_per_token(c) == 2.5, "2.5 compressed KV rows and 2.5 index rows per token");
  t.check(d41::kv_bytes_per_token(c, d41::KvFormat::bf16) == 3200.0, "bf16: 3.2 KB per token (DESIGN 1.5)");
  const double gib = static_cast<double>(1ull << 30);
  const double nv = d41::sequence_bytes(c, 1048576, d41::KvFormat::nvfp4) / gib;
  std::printf("  nvfp4, 1M tokens: %.4f GiB per chat (DESIGN 0.874)\n", nv);
  t.check(std::fabs(nv - 0.874) < 0.01, "nvfp4 1M-token chat is about 0.874 GiB");
  t.check(std::fabs(nv * 8 - 7.0) < 0.1, "8 chats x 1M = about 7.0 GiB");
  const double x4 = d41::expert_blob_bytes(c, d41::ExpertFormat::x4), f4 = d41::expert_blob_bytes(c, d41::ExpertFormat::fp4);
  std::printf("  expert blob: x4 %.0f B, fp4 %.0f B; all experts %.1f / %.1f GiB; %.3f / %.3f bits per weight\n", x4, f4, x4 * 40 * 384 / gib, f4 * 40 * 384 / gib,
              d41::expert_bits_per_weight(c, d41::ExpertFormat::x4), d41::expert_bits_per_weight(c, d41::ExpertFormat::fp4));
  t.check(x4 == 18247680.0, "x4 expert blob = 18,247,680 B (18.25 MB)");
  t.check(std::fabs(x4 * 40 * 384 / gib - 261.0) < 0.1 && std::fabs(f4 * 40 * 384 / gib - 268.9) < 0.1, "all experts: 261.0 GiB int4 g128, 268.9 GiB fp4 (FIT)");
}

static void names(Tally &t) {
  std::printf("[expected tensors]\n");
  const d41::Config c = d41::Config::parse(load_fixture());
  const auto roles = d41::role_table(c);
  auto has = [&](int layer, const std::string &n) {
    const std::string p = d41::layer_prefix(c, layer) + n;
    for (const auto &x : d41::layer_tensors(c, roles, layer))
      if (x.name == p) return true;
    return false;
  };
  t.check(has(2, "attn.compressor.wgate.weight") && !has(20, "attn.compressor.wgate.weight") && has(20, "attn.compressor.wkv.weight") && !has(3, "attn.compressor.wkv.weight"),
          "compressor tensors: gate on ratio 2 only, none on non-sources");
  t.check(has(2, "attn.indexer.wk.weight") && has(24, "attn.indexer.wq_b.scale") && !has(24, "attn.indexer.wk.weight") && !has(25, "attn.indexer.wq_b.weight"),
          "indexer tensors: keys on the 4 owners, wq_b on all 8");
  t.check(has(41, "attn.attn_sink") && d41::layer_prefix(c, 41) == "mtp.1." && has(40, "main_proj.weight") && !has(41, "main_proj.weight") && has(42, "markov_head.head.weight") &&
              has(42, "confidence_head.proj.weight") && has(40, "ffn.gate.bias_vl"),
          "MTP tensors under mtp.I., extras on stage 0 / last");
  const auto e = d41::expert_tensors(c, 0, 5);
  t.check(e.size() == 6 && e[0].name == "layers.0.ffn.experts.5.w1.weight" && e[0].shape == std::vector<int64_t>({2304, 2560}) && e[2].shape == std::vector<int64_t>({5120, 1152}) &&
              e[3].shape == std::vector<int64_t>({5120, 72}) && e[0].dtype == m::DType::i8 && e[1].dtype == m::DType::f8_e8m0,
          "routed expert: I8 fp4 weights [2304,2560] / [5120,1152], E8M0 per 32 along k");
  const auto all = d41::all_tensors(c, true);
  size_t ext = 0;
  for (const auto &x : all) ext += x.external;
  std::printf("  expected tensors: %zu (%zu external: Engram)\n", all.size(), ext);
  t.check(ext == 12 && all.size() > 95000 && all.size() < 96085, "about 96k expected tensors (index: 96,085 incl. vision), 12 external");
}

// ---- a sparse safetensors checkpoint made from the plan -----------------------------------------------------------------------
static size_t bytes_of(m::DType d) {
  switch (d) {
    case m::DType::bf16: case m::DType::f16: return 2;
    case m::DType::f32: return 4;
    default: return 1;
  }
}

static void sparse_shard(const fs::path &p, const std::vector<d41::TensorSpec> &ts) {
  std::string h = R"({"__metadata__":{"format":"pt"})";
  uint64_t off = 0;
  for (const auto &t : ts) {
    uint64_t n = bytes_of(t.dtype);
    std::string sh;
    for (size_t i = 0; i < t.shape.size(); ++i) {
      n *= static_cast<uint64_t>(t.shape[i]);
      sh += (i ? "," : "") + std::to_string(t.shape[i]);
    }
    h += ",\"" + t.name + "\":{\"dtype\":\"" + std::string(m::dtype_name(t.dtype)) + "\",\"shape\":[" + sh + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + n) + "]}";
    off += n;
  }
  h += "}";
  while ((h.size() + 8) % 8) h += ' ';
  {
    std::ofstream o(p, std::ios::binary);
    const uint64_t hn = h.size();
    for (int i = 0; i < 8; ++i) o.put(static_cast<char>((hn >> (8 * i)) & 0xff));
    o << h;
  }
  fs::resize_file(p, 8 + h.size() + off);
}

static fs::path temp_dir(const std::string &tag) {
  const char *tmp = std::getenv("TMPDIR");
  const fs::path d = fs::path(tmp ? tmp : "/tmp") / ("xen-test-ds41-" + tag + "-" + std::to_string(::getpid()));
  fs::remove_all(d);
  fs::create_directories(d);
  return d;
}

static bool has_text(const std::vector<std::string> &v, const std::string &needle) {
  for (const auto &s : v)
    if (s.find(needle) != std::string::npos) return true;
  return false;
}

static void registry_and_arch(Tally &t) {
  std::printf("[registry, validate, budget, dense_plan on a sparse checkpoint]\n");
  const json::Value base = load_fixture();
  const d41::Config c = d41::Config::parse(base);
  std::vector<fs::path> cleanup;
  // registry routes: root model_type, architectures, text_config.model_type (deepseek_v41_text)
  struct Route { const char *what; std::function<void(json::Value &)> edit; bool want; };
  const std::vector<Route> routes = {
      {"root model_type deepseek_v41", [](json::Value &) {}, true},
      {"architectures only", [](json::Value &r) { r.set("model_type", json::Value::string("other")); }, true},
      {"text_config.model_type deepseek_v41_text only", [](json::Value &r) { r.set("model_type", json::Value::string("other")); r.erase("architectures"); }, true},
      {"another model", [](json::Value &r) { r.set("model_type", json::Value::string("qwen4_moe")); r.erase("architectures"); text(r).set("model_type", json::Value::string("qwen4_moe_text")); }, false},
  };
  for (const auto &rt : routes) {
    const fs::path d = temp_dir("route");
    cleanup.push_back(d);
    json::Value root = base;
    rt.edit(root);
    std::ofstream(d / "config.json") << json::dump(root);
    std::string id;
    try {
      id = std::string(m::open_arch(m::ModelConfig::load(d.string()))->id());
    } catch (const std::exception &) {
    }
    std::printf("  route %-48s -> %s\n", rt.what, id.empty() ? "(none)" : id.c_str());
    // the architectures-only route still needs a parse: text model_type 'x' is accepted because the root names the arch (parse checks the root too)
    t.check(rt.want ? id == "deepseek41" : id.empty() || id != "deepseek41", std::string("registry: ") + rt.what);
  }
  const fs::path dir = temp_dir("ck");
  cleanup.push_back(dir);
  fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir / "config.json");
  std::vector<d41::TensorSpec> plan = d41::all_tensors(c, true), disk;
  for (const auto &x : plan)
    if (!x.external) disk.push_back(x);
  disk.push_back({"vision.patch_embed.proj.weight", m::DType::bf16, {1024, 588}, false});
  disk.push_back({"image_start", m::DType::bf16, {5120}, false});
  sparse_shard(dir / "model-00001-of-00002.safetensors", std::vector<d41::TensorSpec>(disk.begin(), disk.begin() + 1000));
  sparse_shard(dir / "model-00002-of-00002.safetensors", std::vector<d41::TensorSpec>(disk.begin() + 1000, disk.end()));
  const m::ModelConfig mc = m::ModelConfig::load(dir.string());
  const auto arch = m::open_arch(mc);
  t.check(arch->id() == "deepseek41", "open_arch picks deepseek41 for the shipped config");
  const m::Checkpoint ck = m::Checkpoint::open(dir.string(), false);
  std::vector<std::string> warn;
  const auto bad = arch->validate(ck, &warn);
  for (size_t i = 0; i < std::min<size_t>(bad.size(), 5); ++i) std::printf("    problem: %s\n", bad[i].c_str());
  t.check(bad.empty(), "validate: the plan's own checkpoint is clean (vision ignored)");
  t.check(has_text(warn, "12 Engram tensors are external"), "validate: reports the 12 Engram tensors as external");
  std::printf("%s\n", arch->describe().c_str());

  // classify
  using C = m::Component;
  t.check(arch->classify("layers.5.ffn.experts.17.w2.scale").comp == C::routed_experts && arch->classify("layers.5.ffn.experts.17.w2.scale").expert == 17 &&
              arch->classify("layers.5.ffn.experts.17.w2.scale").layer == 5,
          "classify: routed expert id and layer");
  t.check(arch->classify("layers.2.attn.indexer.wq_b.weight").comp == C::attention && arch->classify("layers.2.ffn.gate.bias").comp == C::router &&
              arch->classify("layers.2.hc_attn_fn").comp == C::hyper_connection && arch->classify("layers.2.ffn.shared_experts.w1.weight").comp == C::shared_expert &&
              arch->classify("layers.2.attn_norm.weight").comp == C::norm && arch->classify("embed.weight").comp == C::embedding && arch->classify("head.weight").comp == C::lm_head &&
              arch->classify("vision.blocks.0.attn.wo.bias").comp == C::vision,
          "classify: attention, router, hc, shared, norms, embed, head, vision");
  t.check(arch->classify("layers.1.engram.embed.weight").comp == C::ple_table && arch->classify("layers.1.engram.wkv.weight").comp == C::ple &&
              arch->classify("layers.2.engram.wkv.weight").comp == C::other && arch->classify("mtp.2.markov_head.head.weight").comp == C::mtp &&
              arch->classify("mtp.2.markov_head.head.weight").layer == 42 && arch->classify("layers.40.attn_norm.weight").comp == C::other,
          "classify: engram table / small, MTP layers numbered 40-42, out of range -> other");

  // negative checkpoint: one wrong shape, one missing, one unexpected
  {
    std::vector<d41::TensorSpec> d2 = disk;
    for (auto &x : d2) {
      if (x.name == "layers.3.attn.wq_b.weight") x.shape = {32768, 1281};
      if (x.name == "layers.7.ffn.gate.bias") x.name = "layers.7.ffn.gate.biasX";
    }
    d2.erase(std::remove_if(d2.begin(), d2.end(), [](const d41::TensorSpec &x) { return x.name == "layers.9.attn.attn_sink"; }), d2.end());
    const fs::path dd = temp_dir("bad");
    cleanup.push_back(dd);
    fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dd / "config.json");
    sparse_shard(dd / "model-00001-of-00001.safetensors", d2);
    const m::Checkpoint ck2 = m::Checkpoint::open(dd.string(), false);
    const auto bad2 = arch->validate(ck2, nullptr);
    t.check(has_text(bad2, "layers.3.attn.wq_b.weight: ") && has_text(bad2, "missing layers.9.attn.attn_sink") && has_text(bad2, "missing layers.7.ffn.gate.bias") &&
                has_text(bad2, "unexpected tensor layers.7.ffn.gate.biasX"),
            "validate: wrong shape, missing and unexpected tensors are all reported");
  }

  // budget: 6 cards only; KV math through DeployParams
  {
    m::DeployParams p;
    p.cards = 6, p.rows = 1, p.context = 1048576, p.seqs = 8, p.dense_bytes = 2, p.kv_bytes = 1;
    const m::Budget b = arch->budget(ck, p);
    double kv = 0;
    for (const auto &r : b.rows)
      if (r.name.rfind("KV", 0) == 0) kv = r.resident_bytes / static_cast<double>(1ull << 30);
    std::printf("  budget (8 x 1M, nvfp4, replicated on 4 attention cards): KV %.2f GiB per card, resident non-expert %.2f GiB, expert slice %.2f MB, hot fit %lld of %lld\n", kv,
                b.resident_non_expert / static_cast<double>(1ull << 30), b.expert_bytes / 1e6, static_cast<long long>(b.hot_experts_fit), static_cast<long long>(b.experts_per_card));
    t.check(std::fabs(kv - 7.0) < 0.15, "budget: 8 x 1M nvfp4 KV is about 7.0 GiB on an attention card");
    t.check(std::fabs(b.expert_bytes - 18247680.0 / 6) < 1, "budget: one expert slice = blob / 6");
    p.kv_shard = m::DeployParams::KvShard::tokens;
    const m::Budget bt = arch->budget(ck, p);
    double kvt = 0;
    for (const auto &r : bt.rows)
      if (r.name.rfind("KV", 0) == 0) kvt = r.resident_bytes / static_cast<double>(1ull << 30);
    t.check(kvt < kv / 3.5, "budget: token-split KV is a quarter per card (plus the ring)");
    p.cards = 2;
    bool threw = false;
    try {
      arch->budget(ck, p);
    } catch (const std::exception &) {
      threw = true;
    }
    t.check(threw, "budget: refuses a card count other than 6");
  }
  // dense plan
  {
    m::DeployParams p;
    p.cards = 6;
    const auto plan = arch->dense_plan(ck, p);
    using S = m::DenseSpec;
    auto find = [&](const std::string &n) -> const S * {
      for (const auto &s : plan)
        if (s.name == n) return &s;
      return nullptr;
    };
    std::printf("  dense plan: %zu tensors\n", plan.size());
    const S *wq = find("layers.0.attn.wq_b.weight"), *wo = find("layers.0.attn.wo_b.weight"), *wa = find("layers.5.attn.wq_a.weight"), *sh = find("layers.3.ffn.shared_experts.w2.weight");
    t.check(wq && wq->split == S::Split::rows && wo && wo->split == S::Split::cols && wa && wa->split == S::Split::replicate && sh && sh->split == S::Split::cols,
            "dense plan: wq_b rows, wo_b cols, wq_a replicated, shared down along k");
    t.check(find("embed.weight")->split == S::Split::host && find("head.weight")->split == S::Split::rows && !find("layers.0.ffn.experts.0.w1.weight"), "dense plan: embed on host, head by rows, no routed experts");
    bool all_exist = true;
    for (const auto &s : plan) all_exist &= ck.find(s.name) != nullptr;
    t.check(all_exist, "dense plan: every planned tensor exists in the checkpoint");
  }
  for (const auto &d : cleanup) fs::remove_all(d);
}

static void real_headers(Tally &t) {
  const char *env = std::getenv("DS41_REAL_DIR");
  const std::string dir = env ? env : "";
  if (dir.empty() || !fs::exists(dir + "/config.json")) {
    std::printf("[real src-1017 headers] SKIP (set DS41_REAL_DIR)\n");
    return;
  }
  std::printf("[real headers: %s]\n", dir.c_str());
  const m::ModelConfig mc = m::ModelConfig::load(dir);
  const auto arch = m::open_arch(mc);
  const m::Checkpoint ck = m::Checkpoint::open(dir, false);
  std::vector<std::string> warn;
  const auto bad = arch->validate(ck, &warn);
  for (size_t i = 0; i < std::min<size_t>(bad.size(), 8); ++i) std::printf("    problem: %s\n", bad[i].c_str());
  for (const auto &w : warn) std::printf("    note: %s\n", w.c_str());
  std::printf("  %zu tensors in %zu shards, %zu problems\n", ck.size(), ck.shards().size(), bad.size());
  t.check(bad.empty(), "real src-1017: validate is clean");
}

int main() {
  Tally t;
  try {
    mutations(t);
    roles(t);
    layout(t);
    names(t);
    registry_and_arch(t);
    real_headers(t);
  } catch (const std::exception &e) {
    std::printf("EXCEPTION %s\n", e.what());
    t.check(false, e.what());
  }
  return t.finish("ds41-config");
}
