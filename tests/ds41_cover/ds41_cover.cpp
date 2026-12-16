// deepseek41 structural coverage (host only, no GPU, no numerics beyond rope / index arithmetic):
//  [layers 20+]    role table of the 20 ratio-1 layers and the 3 MTP layers (SPEC 1.1), written out independently of the code under test
//  [tensor plan]   layer_tensors() for every layer 0..42 against an independent per-role derivation, and against the converter manifest
//                  (tools/ds41/tensor_manifest.json, made from the real safetensors headers): names, dtypes (fp8 -> bf16), shapes
//  [MTP]           main_proj / main_norm / norm / markov / confidence heads, 128 experts, top-3
//  [engram inputs] dims of wkv / embed / q,k weights from the config, the 264-byte table row, table rows = sum of the 24 primes, hash ids of the REAL layout in range
//                  [offset, offset + prime) for every head, dead / early positions -> pad, the gate input sizes
//  [positions]     rope above 2047 up to 1,048,575 vs torch (tests/ds41_cover/data/pos_golden.txt), forward/inverse identity, YaRN band, decode ring above 2047
// Build + run: tests/ds41_cover/run.sh  (g++ only; nice 19; no Level Zero / SYCL).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "../host/ds41_common.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"
#include "xenithium/model/dtype.hpp"
#include "xenithium/util/json.hpp"

namespace d41 = xenithium::arch::deepseek41;
namespace r = xenithium::arch::deepseek41::ref;
namespace json = xenithium::json;
using xenithium::model::DType;
using ds41test::Golden;
using ds41test::Tally;

static std::string src_dir() {
#ifdef XENITHIUM_SOURCE_DIR
  return XENITHIUM_SOURCE_DIR;
#else
  return ".";
#endif
}
static json::Value load_json(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  std::stringstream s;
  s << f.rdbuf();
  json::Value v;
  std::string err;
  if (!json::parse(s.str(), v, &err)) throw std::runtime_error(p + ": " + err);
  return v;
}

static std::set<int> S(std::initializer_list<int> l) { return std::set<int>(l); }

// ---- SPEC 1.1, literal ---------------------------------------------------------------------------------------------------------------
static const std::set<int> KV_OWNERS = S({2, 8, 14, 20}), GATED = S({2, 8, 14}), INDEX_SRC = S({2, 8, 14, 20, 24, 28, 32, 36}), KEY_OWNERS = S({2, 8, 14, 20}), ENGRAM = S({1, 14});
static int ratio_of(int L) { return L < 2 ? 0 : L < 20 ? 2 : L < 40 ? 1 : 0; }
static int kv_from(int L) {  // the nearest kv owner at or below L; window-only layers -1
  if (ratio_of(L) == 0) return -1;
  int best = -1;
  for (int o : KV_OWNERS)
    if (o <= L) best = o;
  return best;
}
static int topk_from(int L) {
  if (ratio_of(L) == 0) return -1;
  int best = -1;
  for (int o : INDEX_SRC)
    if (o <= L) best = o;
  return best;
}

static void roles_20_plus(Tally &t, const d41::Config &c, const std::vector<d41::LayerRole> &roles) {
  std::printf("[layers 20+ and MTP: role table vs SPEC 1.1]\n");
  t.check(roles.size() == 43, "43 roles (40 trunk + 3 MTP)");
  int bad = 0;
  for (int L = 0; L < 43; ++L) {
    const auto &q = roles[L];
    const bool ok = q.layer == L && q.mtp == (L >= 40) && q.ratio == (L >= 40 ? 0 : ratio_of(L)) && q.kv_owner == (KV_OWNERS.count(L) > 0) && q.kv_from == (L >= 40 ? -1 : kv_from(L)) &&
                    q.index_source == (INDEX_SRC.count(L) > 0) && q.index_keys == (KEY_OWNERS.count(L) > 0) && q.topk_from == (L >= 40 ? -1 : topk_from(L)) && q.candidate_source == (L == 20) &&
                    q.uses_candidates == (L > 20 && L < 40 && INDEX_SRC.count(L) > 0) && q.engram == (ENGRAM.count(L) > 0) && q.has_gate == (GATED.count(L) > 0);
    if (!ok) {
      ++bad;
      std::printf("  layer %d role differs from SPEC 1.1\n", L);
    }
  }
  t.check(bad == 0, "all 43 roles equal the literal SPEC 1.1 table");
  // the spec sentences, stated one by one for 20..39
  for (int L = 20; L < 40; ++L) {
    const auto &q = roles[L];
    t.check(q.ratio == 1 && !q.has_gate && !q.engram && q.kv_from == 20, "layer " + std::to_string(L) + ": ratio 1, no gate, no engram, reads the KV of layer 20");
  }
  t.check(roles[20].kv_owner && roles[20].index_source && roles[20].index_keys && roles[20].candidate_source && !roles[20].uses_candidates, "layer 20: owns KV + index keys, is the candidate source (not masked by itself)");
  for (int L : {24, 28, 32, 36})
    t.check(roles[L].index_source && !roles[L].index_keys && roles[L].uses_candidates && roles[L].topk_from == L && !roles[L].kv_owner,
            "layer " + std::to_string(L) + ": level-two index layer (wq_b + weights_proj, keys from 20, masked)");
  for (int L : {21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35, 37, 38, 39})
    t.check(!roles[L].index_source && !roles[L].uses_candidates && roles[L].topk_from == topk_from(L) && roles[L].topk_from >= 20, "layer " + std::to_string(L) + ": reads the nearest index layer below");
  for (int L = 40; L < 43; ++L)
    t.check(roles[L].mtp && roles[L].ratio == 0 && roles[L].kv_from == -1 && roles[L].topk_from == -1 && !roles[L].index_source && !roles[L].engram, "MTP layer " + std::to_string(L) + ": window only, no indexer, no engram");
  t.check(c.candidate_source == 20 && c.candidate_blocks == 2048 && c.candidate_block_size == 8, "config: candidate source 20, 2048 blocks of 8");
  // ratio 1 means one compressed row per token: 2048 blocks of 8 cover 16384 compressed rows; longer contexts are what level one selects from
  t.check(c.candidate_blocks * c.candidate_block_size == 16384 && c.index_topk == 512, "level one covers 16384 compressed rows, level two keeps 512");
}

// ---- tensor plan -----------------------------------------------------------------------------------------------------------------------
struct Want {
  DType dt;
  std::vector<int64_t> shape;
};
static std::map<std::string, Want> expected_layer(int L, const d41::Config &c) {
  std::map<std::string, Want> m;
  const int64_t D = c.hidden, hd = c.head_dim;
  const std::string p = L < 40 ? "layers." + std::to_string(L) + "." : "mtp." + std::to_string(L - 40) + ".";
  const int64_t E = L < 40 ? 384 : 128;
  auto fp8 = [&](const std::string &n, int64_t a, int64_t b) {
    m[p + n + ".weight"] = {DType::f8_e4m3, {a, b}};
    m[p + n + ".scale"] = {DType::f8_e8m0, {(a + 31) / 32, (b + 31) / 32}};
  };
  auto bf = [&](const std::string &n, std::vector<int64_t> s) { m[p + n] = {DType::bf16, s}; };
  auto f32 = [&](const std::string &n, std::vector<int64_t> s) { m[p + n] = {DType::f32, s}; };
  bf("attn_norm.weight", {D});
  bf("ffn_norm.weight", {D});
  fp8("attn.wq_a", 1280, D);
  bf("attn.q_norm.weight", {1280});
  fp8("attn.wq_b", 64 * hd, 1280);
  fp8("attn.wkv", hd, D);
  bf("attn.kv_norm.weight", {hd});
  fp8("attn.wo_a", 8192, 4096);
  fp8("attn.wo_b", D, 8192);
  f32("attn.attn_sink", {64});
  bf("ffn.gate.weight", {E, D});
  f32("ffn.gate.bias", {E});
  f32("ffn.gate.bias_vl", {E});
  fp8("ffn.shared_experts.w1", 2304, D);
  fp8("ffn.shared_experts.w2", D, 2304);
  fp8("ffn.shared_experts.w3", 2304, D);
  for (const char *s : {"attn", "ffn"}) {
    f32(std::string("hc_") + s + "_fn", {24, 4 * D});
    f32(std::string("hc_") + s + "_base", {24});
    f32(std::string("hc_") + s + "_scale", {3});
  }
  if (L < 40) {
    if (KV_OWNERS.count(L)) {
      bf("attn.compressor.wkv.weight", {hd, D});
      bf("attn.compressor.norm.weight", {hd});
      if (GATED.count(L)) bf("attn.compressor.wgate.weight", {hd, D});
    }
    if (INDEX_SRC.count(L)) {
      fp8("attn.indexer.wq_b", 32 * 128, 1280);
      bf("attn.indexer.weights_proj.weight", {32, D});
      if (KEY_OWNERS.count(L)) {
        bf("attn.indexer.wk.weight", {128, hd});
        bf("attn.indexer.k_norm.weight", {128});
      }
    }
  } else {
    if (L == 40) {
      fp8("main_proj", D, 3 * D);
      bf("main_norm.weight", {D});
    }
    if (L == 42) {
      bf("norm.weight", {D});
      bf("markov_head.embed.weight", {c.vocab, 256});
      bf("markov_head.head.weight", {c.vocab, 256});
      bf("confidence_head.proj.weight", {1, D + 256});
    }
  }
  return m;
}

static void plan_vs_spec(Tally &t, const d41::Config &c, const std::vector<d41::LayerRole> &roles) {
  std::printf("[tensor plan: every layer 0..42 vs an independent per-role derivation]\n");
  int bad = 0;
  size_t total = 0;
  for (int L = 0; L < 43; ++L) {
    const auto got = d41::layer_tensors(c, roles, L);
    const auto want = expected_layer(L, c);
    total += got.size();
    std::map<std::string, Want> g;
    for (const auto &s : got) g[s.name] = {s.dtype, s.shape};
    bool ok = g.size() == got.size() && g.size() == want.size();
    for (const auto &kv : want) {
      auto it = g.find(kv.first);
      if (it == g.end() || it->second.dt != kv.second.dt || it->second.shape != kv.second.shape) {
        ok = false;
        std::printf("  layer %d: %s %s\n", L, kv.first.c_str(), it == g.end() ? "missing in plan" : "dtype / shape differs");
      }
    }
    for (const auto &kv : g)
      if (!want.count(kv.first)) {
        ok = false;
        std::printf("  layer %d: extra tensor in plan: %s\n", L, kv.first.c_str());
      }
    bad += !ok;
  }
  t.check(bad == 0, "layer_tensors == derivation for all 43 layers (" + std::to_string(total) + " tensors)");
  auto count = [&](int L) { return d41::layer_tensors(c, roles, L).size(); };
  // base 30 = 8 fp8 matrices x 2 + 14 plain; layer 20 adds compressor wkv + norm (no wgate) and indexer wq_b (w + s), weights_proj, wk, k_norm
  t.check(count(21) == 30 && count(20) == 30 + 2 + 5 && count(24) == 30 + 3 && count(25) == 30 && count(2) == 30 + 3 + 5 && count(3) == 30,
          "tensor counts: 21 = 30, 20 = 30 + 2 + 5 (no wgate), 24 = 30 + 3 (index only), 2 = 30 + 3 + 5, 3 = 30");
  t.check(count(40) == 30 + 3 && count(41) == 30 && count(42) == 30 + 4, "tensor counts: mtp.0 = base + main_proj (w + s) + main_norm, mtp.1 = base, mtp.2 = base + 4 head tensors");
  t.check(d41::expert_tensors(c, 20, 383).size() == 6 && d41::expert_tensors(c, 40, 127).size() == 6, "an expert has 6 tensors (w1/w2/w3 weight + scale): layer 20 expert 383, mtp.0 expert 127");
  t.check(c.experts_of(39) == 384 && c.experts_of(40) == 128 && c.topk_of(39) == 6 && c.topk_of(40) == 3 && c.topk_of(42) == 3, "experts / top-k: trunk 384 / 6, MTP 128 / 3");
  t.check(d41::layer_prefix(c, 39) == "layers.39." && d41::layer_prefix(c, 40) == "mtp.0." && d41::layer_prefix(c, 42) == "mtp.2.", "layer_prefix: trunk vs mtp.N");
  const auto all = d41::all_tensors(c, true);
  std::set<std::string> names;
  for (const auto &s : all) names.insert(s.name);
  t.check(names.size() == all.size(), "all_tensors: no duplicate names (" + std::to_string(all.size()) + " entries)");
  const size_t n_exp = (40u * 384u + 3u * 128u) * 6u;
  size_t n_layer = 0;
  for (int L = 0; L < 43; ++L) n_layer += d41::layer_tensors(c, roles, L).size();
  t.check(all.size() == n_exp + n_layer + d41::top_tensors(c).size() + d41::engram_tensors(c).size(), "all_tensors = experts + layers + top + engram");
}

static void plan_vs_manifest(Tally &t, const d41::Config &c, const std::vector<d41::LayerRole> &roles) {
  std::printf("[tensor plan vs the converter manifest made from the real headers]\n");
  json::Value m;
  try {
    m = load_json(src_dir() + "/tools/ds41/tensor_manifest.json");
  } catch (const std::exception &e) {
    t.check(false, e.what());
    return;
  }
  const json::Value *files = m.get_object("files");
  t.check(files && files->obj.size() == 40 * 2 + 3 * 2 + 2, "manifest: 88 files (40 trunk + 40 experts + 3 + 3 MTP + top + engram-small)");
  if (!files) return;
  auto dtname = [](DType d) -> std::string {
    switch (d) {
      case DType::bf16: return "BF16";
      case DType::f32: return "F32";
      case DType::f8_e4m3: return "BF16";  // the converter dequantises fp8 trunk tensors to bf16
      default: return "?";
    }
  };
  auto shape_of = [](const json::Value &e) {
    std::vector<int64_t> sh;
    for (const auto &d : e.get_array("shape")->arr) sh.push_back(static_cast<int64_t>(d.num));
    return sh;
  };
  int bad = 0, checked = 0;
  for (int L = 0; L < 43; ++L) {
    char fn[64];
    if (L < 40)
      std::snprintf(fn, sizeof fn, "trunk-L%02d.safetensors", L);
    else
      std::snprintf(fn, sizeof fn, "trunk-mtp%d.safetensors", L - 40);
    const json::Value *f = files->get(fn);
    const json::Value *arr = f ? f->get_array("tensors") : nullptr;
    if (!arr) {
      ++bad;
      std::printf("  %s missing\n", fn);
      continue;
    }
    std::map<std::string, std::pair<std::string, std::vector<int64_t>>> man;
    for (const auto &e : arr->arr) man[*e.get_string("name")] = {*e.get_string("dtype"), shape_of(e)};
    std::map<std::string, std::pair<std::string, std::vector<int64_t>>> plan;
    for (const auto &s : d41::layer_tensors(c, roles, L)) {
      if (s.dtype == DType::f8_e8m0) continue;  // block scales are folded into the bf16 weight
      plan[s.name] = {dtname(s.dtype), s.shape};
    }
    ++checked;
    if (man != plan) {
      ++bad;
      std::printf("  layer %d: manifest %zu tensors, plan %zu tensors, they differ\n", L, man.size(), plan.size());
    }
    char en[64];
    if (L < 40)
      std::snprintf(en, sizeof en, "experts-L%02d.safetensors", L);
    else
      std::snprintf(en, sizeof en, "experts-mtp%d.safetensors", L - 40);
    const json::Value *ex = files->get(en);
    const json::Value *ne = ex ? ex->get("experts") : nullptr;
    if (!ne || static_cast<int>(ne->num) != c.experts_of(L)) {
      ++bad;
      std::printf("  layer %d: expert count in manifest differs from config\n", L);
    }
  }
  t.check(bad == 0 && checked == 43, "manifest trunk files == plan (scales folded, fp8 -> bf16): all 43 layers incl 20-39 and mtp.0-2, expert counts 384 / 128");
  const json::Value *eg = files->get("engram-small.safetensors");
  std::map<std::string, std::vector<int64_t>> em;
  if (eg)
    for (const auto &e : eg->get_array("tensors")->arr) em[*e.get_string("name")] = shape_of(e);
  int eok = 0;
  for (const auto &s : d41::engram_tensors(c))
    if (s.name.find(".wkv.weight") != std::string::npos || s.name.find("q_weight") != std::string::npos || s.name.find("k_weight") != std::string::npos) eok += em.count(s.name) && em[s.name] == s.shape;
  t.check(em.size() == 6 && eok == 6, "engram-small manifest (wkv 25600 x 6144, q / k 4 x 5120, both layers) == the plan's engram shapes");
}

// ---- engram inputs ---------------------------------------------------------------------------------------------------------------------
static void engram_inputs(Tally &t, const d41::Config &c, const std::vector<d41::LayerRole> &roles) {
  std::printf("[engram forward inputs, real layout]\n");
  const int64_t cols = static_cast<int64_t>(c.engram_max_ngram - 1) * c.engram_heads;  // 24 hash heads
  t.check(c.engram_layers == std::vector<int>({1, 14}) && roles[1].engram && roles[14].engram && roles[1].engram_slot == 0 && roles[14].engram_slot == 1, "engram sits before layers 1 and 14 only (slots 0, 1)");
  int engram_count = 0;
  for (const auto &q : roles) engram_count += q.engram;
  t.check(engram_count == 2, "no other layer (20+ and MTP included) has an engram");
  t.check(cols == 24 && c.engram_head_dim == 256, "24 table lookups (3 orders x 8 heads) of 256 values each");
  const int64_t in = cols * c.engram_head_dim, out = (c.hc_mult + 1) * static_cast<int64_t>(c.hidden);
  t.check(in == 6144 && out == 25600, "wkv input 6144 = 24 x 256, output 25600 = (4 + 1) x 5120 (key per stream | value)");
  const auto tens = d41::engram_tensors(c);
  std::map<std::string, d41::TensorSpec> by;
  for (const auto &s : tens) by[s.name] = s;
  for (size_t i = 0; i < 2; ++i) {
    const std::string p = "layers." + std::to_string(c.engram_layers[i]) + ".engram.";
    t.check(by[p + "wkv.weight"].shape == std::vector<int64_t>({out, in}) && by[p + "embed.weight"].shape == std::vector<int64_t>({c.engram_rows[i], 256}) &&
                by[p + "embed.scale"].shape == std::vector<int64_t>({c.engram_rows[i], 8}) && by[p + "q_weight"].shape == std::vector<int64_t>({4, 5120}) &&
                by[p + "k_weight"].shape == std::vector<int64_t>({4, 5120}) && by[p + "embed.weight"].external && by[p + "embed.scale"].external,
            p + " shapes (embed rows from config, scale 256 / 32 = 8 per row, q / k [hc][D]) and external flags");
  }
  t.check(256 + 256 / 32 == 264, "table row = 256 fp8 bytes + 8 e8m0 scale bytes = 264 (GGUF encoding e4m3_e8m0_32_row264)");
  const double gib0 = static_cast<double>(c.engram_rows[0]) * 264 / (1ull << 30), gib1 = static_cast<double>(c.engram_rows[1]) * 264 / (1ull << 30);
  std::printf("  tables: %.1f + %.1f GiB at 264 bytes per row\n", gib0, gib1);
  t.check(gib0 > 94 && gib0 < 96 && gib1 > 94 && gib1 < 96, "each table is about 95 GiB (SPEC)");

  const auto primes = r::engram_primes(2, c.engram_max_ngram, c.engram_heads, c.engram_vocab);
  const auto offs = r::engram_offsets(primes);
  int64_t prev = c.engram_vocab - 1;
  for (int l = 0; l < 2; ++l) {
    int64_t sum = 0;
    bool inc = true, allp = true;
    for (const auto &pn : primes[l])
      for (int64_t p : pn) {
        sum += p;
        inc = inc && p > prev;
        prev = p;
        allp = allp && r::is_prime(static_cast<uint64_t>(p));
      }
    t.check(sum == c.engram_rows[l] && inc && allp, "layer slot " + std::to_string(l) + ": 24 strictly increasing primes sum to the config rows");
    t.check(offs[l].size() == 24 && offs[l][0] == 0 && offs[l][23] + primes[l][2][7] == c.engram_rows[l], "layer slot " + std::to_string(l) + ": offsets are exclusive prefix sums ending at rows");
  }
  const int64_t vmax = c.engram_compressed_vocab - 1, bound = ((INT64_MAX / c.engram_compressed_vocab) / 2) * 2 + 1;
  std::vector<int64_t> mult = {1000003, 998244353, 1234567891, bound - 2 * 1000};
  t.check(r::engram_check_multipliers(mult.data(), 4, vmax).empty(), "four sane odd multipliers pass the load-time guard at the real max token id 99091");
  std::vector<int64_t> toks;
  uint64_t x = 88172645463325252ull;
  for (int i = 0; i < 64; ++i) {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    toks.push_back(i % 11 == 5 ? -1 : static_cast<int64_t>(x % c.engram_compressed_vocab));  // dead tokens sprinkled in
  }
  int range_bad = 0;
  for (int l = 0; l < 2; ++l)
    for (int64_t pos = 0; pos < 64; ++pos) {
      std::vector<int64_t> o(24);
      r::engram_hash_ids(toks.data(), pos, 4, 8, mult.data(), primes[l], offs[l], c.engram_pad, o.data());
      for (int i = 0; i < 24; ++i) {
        const int64_t lo = offs[l][i], hi = lo + primes[l][i / 8][i % 8];
        range_bad += !(o[i] >= lo && o[i] < hi);
      }
    }
  t.check(range_bad == 0, "real layout: all 24 ids of 64 positions x 2 layers lie in their own [offset, offset + prime)");
  auto wrap_mul = [](int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b)); };
  {
    std::vector<int64_t> a(24), t0 = {777, 5, 9};
    r::engram_hash_ids(t0.data(), 0, 4, 8, mult.data(), primes[0], offs[0], c.engram_pad, a.data());
    int64_t rolling = wrap_mul(777, mult[0]);
    bool ok = true;
    for (int i = 1; i < 4; ++i) {
      rolling ^= wrap_mul(c.engram_pad, mult[i]);
      for (int h = 0; h < 8; ++h) ok = ok && a[(i - 1) * 8 + h] == rolling % primes[0][i - 1][h] + offs[0][(i - 1) * 8 + h];
    }
    t.check(ok, "position 0: older slots are pad (independent recomputation of the rolling xor hash)");
    std::vector<int64_t> dead = {5, -1, 7, 9};  // pos 3: slot 0 = 9, slot 1 = 7, then the dead token at pos 1 blocks slot 2 and 3 to pad
    r::engram_hash_ids(dead.data(), 3, 4, 8, mult.data(), primes[0], offs[0], c.engram_pad, a.data());
    int64_t rl = wrap_mul(9, mult[0]);
    ok = true;
    const int64_t seq[3] = {7, c.engram_pad, c.engram_pad};
    for (int i = 1; i < 4; ++i) {
      rl ^= wrap_mul(seq[i - 1], mult[i]);
      for (int h = 0; h < 8; ++h) ok = ok && a[(i - 1) * 8 + h] == rl % primes[0][i - 1][h] + offs[0][(i - 1) * 8 + h];
    }
    t.check(ok, "a dead token (-1) turns every older slot into pad");
  }
}

// ---- positions above 2047 ------------------------------------------------------------------------------------------------------------
static void positions(Tally &t, const d41::Config &c, const Golden &g) {
  std::printf("[rope and ring above position 2047, up to 1M]\n");
  struct V {
    const char *tag;
    int64_t orig;
    double base;
  };
  for (V v : {V{"plain", 0, 10000.0}, V{"yarn", 65536, 160000.0}}) {
    const std::string p = std::string("pos.") + v.tag;
    const auto f = r::rope_inv_freqs(c.rope_dim, v.base, v.orig, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
    const auto pos = g.l(p + ".pos");
    const auto x = g.f(p + ".x"), wf = g.f(p + ".fwd"), wi = g.f(p + ".invout"), wc = g.f(p + ".cos"), ws = g.f(p + ".sin");
    double max_f = 0, max_i = 0, max_cs = 0, max_norm = 0, max_rt = 0;
    int above = 0;
    int64_t pmax = 0;
    for (size_t k = 0; k < pos.size(); ++k) {
      above += pos[k] >= 2047;
      pmax = std::max(pmax, pos[k]);
      std::vector<float> a(x.begin() + k * 64, x.begin() + (k + 1) * 64), b = a, rt = a;
      r::rope_apply(a.data(), 64, f.data(), pos[k], false);
      r::rope_apply(b.data(), 64, f.data(), pos[k], true);
      r::rope_apply(rt.data(), 64, f.data(), pos[k], false);
      r::rope_apply(rt.data(), 64, f.data(), pos[k], true);
      for (int i = 0; i < 64; ++i) {
        max_f = std::max(max_f, std::fabs(static_cast<double>(a[i]) - wf[k * 64 + i]));
        max_i = std::max(max_i, std::fabs(static_cast<double>(b[i]) - wi[k * 64 + i]));
        max_rt = std::max(max_rt, std::fabs(static_cast<double>(rt[i]) - x[k * 64 + i]));
      }
      for (int i = 0; i < 32; ++i) {
        const float ang = static_cast<float>(pos[k]) * f[i];
        max_cs = std::max({max_cs, std::fabs(std::cos(static_cast<double>(ang)) - wc[k * 32 + i]), std::fabs(std::sin(static_cast<double>(ang)) - ws[k * 32 + i])});
        const double n0 = std::hypot(x[k * 64 + 2 * i], x[k * 64 + 2 * i + 1]), n1 = std::hypot(a[2 * i], a[2 * i + 1]);
        max_norm = std::max(max_norm, std::fabs(n1 - n0) / std::max(n0, 1e-9));
      }
    }
    std::printf("  %-5s %zu positions (%d >= 2047, max %lld): cos/sin %.1e, forward %.1e, inverse %.1e, fwd+inv roundtrip %.1e, pair norm %.1e\n", v.tag, pos.size(), above,
                static_cast<long long>(pmax), max_cs, max_f, max_i, max_rt, max_norm);
    t.check(pos.size() == 64 && above == 64 && pmax == 1048575, p + ": 64 positions, all >= 2047, up to 1,048,575");
    t.check(max_cs < 3e-7, p + " cos / sin vs torch table < 3e-7");
    t.check(max_f < 2e-6 && max_i < 2e-6, p + " forward and inverse rotation vs torch apply_rotary_emb < 2e-6");
    t.check(max_rt < 1e-6, p + " inverse undoes forward at the same position (same float32 angle, two roundings) < 1e-6");
    t.check(max_norm < 2e-6, p + " rotation keeps each pair's norm < 2e-6");
  }
  const auto plain = r::rope_inv_freqs(64, 10000.0, 0, 16, 32, 1), cp = r::rope_inv_freqs(64, c.compress_rope_theta, 0, 16, 32, 1), yarn = r::rope_inv_freqs(64, c.compress_rope_theta, 65536, 16, 32, 1);
  t.check(yarn.size() == 32 && yarn[0] == cp[0], "YaRN keeps the highest frequency (dim 0) unchanged");
  t.check(std::fabs(yarn[31] * 16.0 / cp[31] - 1.0) < 1e-6, "YaRN divides the lowest frequency by factor 16");
  bool mono = true;
  for (int i = 1; i < 32; ++i) mono = mono && yarn[i] <= yarn[i - 1] && plain[i] < plain[i - 1];
  t.check(mono, "frequencies fall with the dimension (plain and YaRN)");
  const float a1m = 1048575.0f * plain[0];
  t.check(std::nextafter(a1m, 1e30f) - a1m >= 0.0625f, "float32 angle spacing at 1M, dim 0 is >= 0.0625 rad (why rope must stay float32 to match torch)");

  const auto sp = g.l("win.sp");
  const auto idx = g.i("win.idx");
  int ring_bad = 0;
  for (size_t k = 0; k < sp.size(); ++k) {
    std::vector<int> out(c.window);
    r::window_topk_decode(c.window, sp[k], out.data());
    std::vector<int> want(idx.begin() + k * c.window, idx.begin() + (k + 1) * c.window);
    ring_bad += out != want;
  }
  t.check(ring_bad == 0 && sp.size() == 14 && sp.back() == 1048575, "decode window ring == torch get_window_topk_idxs at 14 start positions (2047, 2048, 5000, 65536, 1M ...)");
  std::vector<int> out(c.window);
  r::window_topk_decode(c.window, 1048575, out.data());
  std::vector<int> srt = out;
  std::sort(srt.begin(), srt.end());
  bool perm = true;
  for (int i = 0; i < c.window; ++i) perm = perm && srt[i] == i;
  t.check(perm, "ring at position 1,048,575: slots 0..127 each exactly once");
  {
    r::Compressor comp(2, 4);
    std::vector<float> kv(4, 1.f), sc(4, 0.f), pooled(4);
    int done = 0;
    for (int64_t pos : {int64_t(2046), int64_t(2047), int64_t(1048574), int64_t(1048575)}) {
      const bool d = comp.push(pos, kv.data(), sc.data(), pooled.data());
      done += d;
      t.check(d == ((pos + 1) % 2 == 0), "ratio 2 compressor: group completes exactly when (pos + 1) % 2 == 0 at position " + std::to_string(pos));
    }
    t.check(done == 2, "two groups completed over the four positions");
  }
  {
    const auto f = r::rope_inv_freqs(64, c.compress_rope_theta, 65536, 16, 32, 1);
    std::vector<float> latent(512), wk(128 * 512), kn(128, 1.f), key(128), key2(128);
    uint64_t s = 12345;
    auto rnd = [&]() {
      s = s * 6364136223846793005ull + 1442695040888963407ull;
      return static_cast<float>(static_cast<int64_t>(s >> 40) - (1 << 23)) / (1 << 23);
    };
    for (auto &v : latent) v = rnd();
    for (auto &v : wk) v = rnd() / 22.f;
    r::indexer_key(latent.data(), 512, wk.data(), kn.data(), 128, 64, f.data(), 1048574, 1e-20, key.data());
    r::indexer_key(latent.data(), 512, wk.data(), kn.data(), 128, 64, f.data(), 0, 1e-20, key2.data());
    bool nopos_same = true, finite = true, rope_differs = false;
    for (int i = 0; i < 64; ++i) nopos_same = nopos_same && key[i] == key2[i];
    for (float v : key) finite = finite && std::isfinite(v);
    for (int i = 64; i < 128; ++i) rope_differs = rope_differs || key[i] != key2[i];
    t.check(nopos_same && finite && rope_differs, "indexer key at position 1048574: finite, no-pos dims unchanged, rope dims rotated");
  }
}

int main() {
  Tally t;
  try {
    const json::Value cfg = load_json(src_dir() + "/tests/data/ds41/config.json");
    const d41::Config c = d41::Config::parse(cfg);
    const auto roles = d41::role_table(c);
    roles_20_plus(t, c, roles);
    plan_vs_spec(t, c, roles);
    plan_vs_manifest(t, c, roles);
    engram_inputs(t, c, roles);
    Golden g(src_dir() + "/tests/ds41_cover/data/pos_golden.txt");
    positions(t, c, g);
  } catch (const std::exception &e) {
    std::printf("EXCEPTION %s\n", e.what());
    t.check(false, e.what());
  }
  return t.finish("ds41-cover");
}
