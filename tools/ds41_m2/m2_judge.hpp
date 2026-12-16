// Xenithium · ds41 M2 runner: the comparison of the forward's taps with the torch golden. Host code, header only.
// What it does per tap: map the tap name to the golden tensor, convert, compare (max / mean abs, rel_l2, cosine), judge against the bars
// of m2prep/RESULT.md finding 5 and m3prep/E2E (boundaries gated, inner ops flagged by size and, with a host TSV, by factor over the host run).
// For the logits: top-1 over every position, top-5 set, the greedy next token of the last position.
// m6: fine taps (Forward with fine_taps): per-op taps inside a layer, named after golden tensors (a few derived from one, see TAPS.md); each row
// carries layer / group / op / seq so a failing op is named exactly. Fine rows are information (ok / WARN against 3 x the host run), never FAIL.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT.
#pragma once

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "ds41_e2e_io.hpp"  // St (mmap safetensors), compare() -> Stat (tests/, header only)
#include "m2_common.hpp"

namespace m2 {

inline float bf16_to_f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float round_bf16(float x) {  // round to nearest even, back to float
  if (!std::isfinite(x)) return x;
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// The golden name of a tap the forward emits ("embed" -> "embed/out", "layers.2.attn_norm" -> "layers.2.attn_norm/out"); "" when the golden has none.
inline std::string golden_name(const e2e::St &g, const std::string &tap) {
  if (g.has(tap)) return tap;
  if (g.has(tap + "/out")) return tap + "/out";
  return "";
}
inline int layer_of(const std::string &name) {
  if (name.compare(0, 7, "layers.") != 0) return -1;
  return std::atoi(name.c_str() + 7);
}

// The names Forward::run taps for the given layers (forward.cpp), with the columns each has per row.
struct TapSpec {
  std::string name;
  int64_t cols;
};
inline std::vector<TapSpec> expected_taps(const std::vector<int> &layers, int hidden, int hc, int64_t vocab) {
  std::vector<TapSpec> v;
  v.push_back({"embed", static_cast<int64_t>(hc) * hidden});
  for (int L : layers) {
    const std::string p = "layers." + std::to_string(L);
    v.push_back({p + "/in_h", static_cast<int64_t>(hc) * hidden});
    v.push_back({p + ".attn_norm", hidden});
    v.push_back({p + ".attn/out", hidden});
    v.push_back({p + ".ffn_norm", hidden});
    v.push_back({p + ".ffn/out", hidden});
    v.push_back({p + "/out_h", static_cast<int64_t>(hc) * hidden});
  }
  v.push_back({"final/hc_pre", hidden});
  v.push_back({"final/norm", hidden});
  v.push_back({"final/logits", vocab});
  return v;
}

// ---- m6: what an op is called in the report -----------------------------------------------------------------------------------------------
struct OpInfo {
  int layer = -1;           // -1: not inside a layer (embed, final/...)
  std::string group, op;    // group: attn | moe | hc | head ; op: short plain name
  bool fine = false;        // true for the per-op taps (ForwardOptions::fine_taps), false for the 16 boundary taps
};
inline bool ends_with_(const std::string &s, const char *suf) {
  const size_t n = std::strlen(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}
// golden-style name -> group / op. The table is also the list of fine taps (fine = true), in the order the forward emits them.
inline OpInfo op_info(const std::string &name) {
  struct E { const char *suffix, *group, *op; bool fine; };
  static const E tab[] = {
      {"/in_h", "hc", "layer in (4 streams)", false},
      {".attn_norm/out", "attn", "attn norm", false},
      {".attn_norm", "attn", "attn norm", false},
      {".attn.wq_a/out", "attn", "q_lora proj (wq_a)", true},
      {".attn.q_norm/out", "attn", "q_lora out (q_norm)", true},
      {".attn.wq_b/out", "attn", "q proj (wq_b)", true},
      {".attn/sparse_attn.q", "attn", "q out (head norm + rope)", true},
      {".attn/rope.out", "attn", "rope out of q (derived)", true},
      {".attn.wkv/out", "attn", "kv proj (wkv)", true},
      {".attn/sparse_attn.kv", "attn", "kv out (norm + rope + fp8)", true},
      {".attn/rope.out#1", "attn", "rope out of kv (derived)", true},
      {".attn.compressor.wkv/out", "attn", "compressor proj kv", true},
      {".attn.compressor.wgate/out", "attn", "compressor proj gate", true},
      {".attn.compressor.norm/out", "attn", "compressor out (normed latent)", true},
      {".attn/fakequant_fp4_b16.out", "attn", "compressor out (stored rows)", true},
      {".attn/rope.out#2", "attn", "rope out of compressor (derived)", true},
      {".attn.indexer.wq_b/out", "attn", "indexer q proj", true},
      {".attn.indexer.weights_proj/out", "attn", "indexer weights", true},
      {".attn.indexer/fakequant_fp4_b32.out#1", "attn", "indexer q (rope + rotate + fp4)", true},
      {".attn.indexer/fakequant_fp4_b32.out", "attn", "indexer keys (stored)", true},
      {".attn.indexer/topk.in", "attn", "indexer scores", true},
      {".attn.indexer/out", "attn", "indexer select (top-k ids)", true},
      {".attn/fakequant_fp8.out#1", "attn", "core out (inverse rope + fp8)", true},
      {".attn/rope_inv.out", "attn", "core out rope part (derived)", true},
      {".attn/einsum_wo_a", "attn", "wo_a out", true},
      {".attn/out", "attn", "o_proj out (wo_b = attn out)", false},
      {".ffn_norm/out", "moe", "ffn norm", false},
      {".ffn_norm", "moe", "ffn norm", false},
      {".ffn.gate/score", "moe", "router score (derived golden)", true},
      {".ffn.gate/topk.in", "moe", "router score + bias", true},
      {".ffn.gate/out.1", "moe", "top-k ids", true},
      {".ffn.gate/out.0", "moe", "top-k weights", true},
      {".ffn/routed_sum", "moe", "routed experts sum (derived golden)", true},
      {".ffn.shared_experts/out", "moe", "shared expert out", true},
      {".ffn/out", "moe", "ffn out (routed + shared)", false},
      {"/out_h", "hc", "layer out (hc_post)", false},
  };
  OpInfo o;
  o.layer = layer_of(name);
  size_t p = 7;
  while (o.layer >= 0 && p < name.size() && std::isdigit(static_cast<unsigned char>(name[p]))) ++p;
  const std::string rest = o.layer >= 0 ? name.substr(p) : name;  // what follows "layers.N"
  for (const E &e : tab)
    if (rest == e.suffix) {
      o.group = e.group;
      o.op = e.op;
      o.fine = e.fine;
      return o;
    }
  if (name == "embed") { o.group = "hc"; o.op = "embedding (4 streams)"; }
  else if (name.rfind("final/", 0) == 0) { o.group = "head"; o.op = name.substr(6); }
  return o;
}

// The fine taps a Forward with fine_taps emits for one layer (names relative to "layers.N"), in emit order. dtype as the tap carries it.
struct LayerShape {
  bool kv_owner = false, has_gate = false, index_keys = false, index_source = false;  // from the role table
  bool prefill = true;                                                               // kv_lin exists only in a prefill call
};
struct FineSpec {
  std::string suffix;
  const char *dtype;
};
inline std::vector<FineSpec> fine_specs(const LayerShape &s) {
  std::vector<FineSpec> v = {{".attn.wq_a/out", "bf16"}, {".attn.q_norm/out", "bf16"}, {".attn.wq_b/out", "bf16"}, {".attn/sparse_attn.q", "bf16"}, {".attn.wkv/out", "bf16"}};
  if (s.prefill) v.push_back({".attn/sparse_attn.kv", "bf16"});
  if (s.kv_owner) {
    v.push_back({".attn.compressor.wkv/out", "f32"});
    if (s.has_gate) v.push_back({".attn.compressor.wgate/out", "f32"});
    v.push_back({".attn.compressor.norm/out", "bf16"});
    v.push_back({".attn/fakequant_fp4_b16.out", "bf16"});
    if (s.index_keys) v.push_back({".attn.indexer/fakequant_fp4_b32.out", "bf16"});
  }
  if (s.index_source) {
    v.push_back({".attn.indexer.wq_b/out", "bf16"});
    v.push_back({".attn.indexer.weights_proj/out", "bf16"});
    v.push_back({".attn.indexer/fakequant_fp4_b32.out#1", "bf16"});
    v.push_back({".attn.indexer/topk.in", "f32"});
    v.push_back({".attn.indexer/out", "i32"});
  }
  for (const FineSpec &f : std::vector<FineSpec>{{".attn/fakequant_fp8.out#1", "bf16"}, {".attn/einsum_wo_a", "bf16"}, {".ffn.gate/score", "f32"}, {".ffn.gate/topk.in", "f32"}, {".ffn.gate/out.1", "i32"},
                                                 {".ffn.gate/out.0", "f32"}, {".ffn/routed_sum", "f32"}, {".ffn.shared_experts/out", "f32"}})
    v.push_back(f);
  return v;
}
// derived rows the judge adds behind a parent tap: (parent suffix, derived golden suffix, parent row width in elements per 512-wide head slice)
struct Derived {
  const char *parent, *child;
  bool pre_quant;  // the golden slice is taken before the fp8 / fp4 round trip (the real run measured it): comparable only with fake quant off
};
inline const std::vector<Derived> &derived_rows() {
  static const std::vector<Derived> d = {{".attn/sparse_attn.q", ".attn/rope.out", false}, {".attn/sparse_attn.kv", ".attn/rope.out#1", true}, {".attn/fakequant_fp4_b16.out", ".attn/rope.out#2", true}, {".attn/fakequant_fp8.out#1", ".attn/rope_inv.out", true}};
  return d;
}

struct Row {
  std::string tag, tensor, status;  // PASS FAIL ok WARN n/a
  e2e::Stat s;
  double limit = -1, host = -1;     // gate (rel_l2), the host run's rel_l2 when a TSV is loaded
  int layer = -1, seq = 0;          // m6: layer of the op (-1: none), order of arrival in the call (execution order)
  std::string group, op, note;      // m6: attn | moe | hc | head, plain op name, why a row is n/a / how the number is defined
  bool fine = false;
};

struct RunSummary {
  std::string tag;
  int pass = 0, fail = 0, warn = 0, taps = 0;
  int npos = 0, top1 = 0, top5set = 0;
  int ours_tok = -1, gold_tok = -1;
  double last_rel = 0, last_cos = 1, margin = 0;
  bool ok = true;
  std::string first_bad;  // the first row in execution order that failed or warned
  std::string first_bad_op;  // m6: the same row as "L<layer> <group>: <op>"
  int na = 0;                // rows that could not be compared (no golden tensor / not derivable)
};

class Judge {
 public:
  Judge(const Options &o, int64_t vocab, int first_layer) : o_(o), vocab_(vocab), first_layer_(first_layer) {
    if (!o.host_tsv.empty()) load_host(o.host_tsv);
  }
  const std::vector<Row> &rows() const { return rows_; }
  const std::vector<RunSummary> &runs() const { return runs_; }

  // one golden file (one forward call): `tag` like "p0/prefill/fq1", n tokens
  void begin(const std::string &tag, const std::string &host_prefix, const e2e::St *g, int n) {
    tag_ = tag;
    host_prefix_ = host_prefix;
    g_ = g;
    n_ = n;
    cur_ = RunSummary();
    cur_.tag = tag;
    seq_ = 0;
    ours_ids_.clear();
    fq1_ = tag.size() >= 4 && tag.compare(tag.size() - 4, 4, "/fq1") == 0;
  }
  void end() {
    if (g_ && cur_.taps == 0) {
      cur_.ok = false;
      cur_.first_bad = cur_.first_bad.empty() ? "no tap arrived" : cur_.first_bad;
    }
    cur_.ok = cur_.ok && cur_.fail == 0 && cur_.ours_tok >= 0 && (cur_.ours_tok == cur_.gold_tok || cur_.margin <= o_.thin_margin);
    runs_.push_back(cur_);
    g_ = nullptr;
  }

  void on_tap(const std::string &name, const void *host, const char *dtype, int64_t rows, int64_t cols) {
    ++cur_.taps;
    if (std::strcmp(dtype, "i32") == 0) return ids_tap(name, static_cast<const int32_t *>(host), rows, cols);
    const bool f32 = std::strcmp(dtype, "f32") == 0;
    std::vector<float> ours(static_cast<size_t>(rows * cols));
    if (f32) std::memcpy(ours.data(), host, ours.size() * 4);
    else {
      const uint16_t *h = static_cast<const uint16_t *>(host);
      for (size_t i = 0; i < ours.size(); ++i) ours[i] = bf16_to_f(h[i]);
    }
    const int L = layer_of(name);
    const std::string pre = "layers." + std::to_string(L);
    // fine taps whose golden is not one stored tensor
    if (L >= 0 && ends_with_(name, ".ffn.gate/score")) {  // golden: sqrt(softplus(router_logits)), the same function the router kernel runs (gate_temp is 1)
      const std::string lg = pre + ".ffn.gate/router_logits";
      if (!g_->has(lg)) return push_na(name, "golden has no router_logits");
      std::vector<float> gold = g_->f32(lg);
      for (float &x : gold) x = static_cast<float>(std::sqrt(x > 20.0f ? static_cast<double>(x) : std::log1p(std::exp(static_cast<double>(x)))));
      return judge_float(name, name, ours, f32, rows, cols, &gold, lg);
    }
    if (L >= 0 && ends_with_(name, ".ffn/routed_sum")) {  // golden: the per-expert outputs of the call summed in ascending expert id (the reference's y accumulation)
      std::vector<float> gold;
      std::string why;
      if (!routed_golden(L, rows, gold, why)) return push_na(name, why);
      return judge_float(name, name, ours, f32, rows, cols, &gold, pre + ".ffn/out");
    }
    if (L >= 0 && ends_with_(name, ".ffn.gate/out.0")) return weights_tap(name, ours, rows, cols);
    const std::string gn = golden_name(*g_, name);
    if (gn.empty()) {
      if (op_info(name).fine) return push_na(name, "no golden tensor in this call");
      push(name, e2e::Stat(), -1, "FAIL");
      note_bad(name + ": no golden tensor");
      return;
    }
    judge_float(name, gn, ours, f32, rows, cols, nullptr, "");
    if (L >= 0)
      for (const Derived &d : derived_rows())
        if (ends_with_(name, d.parent)) {  // the rope slice (last 64 of every 512) of the parent tap against its own golden tensor
          const std::string dn = pre + d.child;
          if (!g_->has(dn)) continue;
          if (d.pre_quant && fq1_) { push_na(dn, "golden rope slice is pre round trip: use the fq0 run"); continue; }
          const int64_t blocks = cols / 512;
          std::vector<float> sl(static_cast<size_t>(rows * blocks * 64));
          for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < blocks; ++b)
              for (int i = 0; i < 64; ++i) sl[static_cast<size_t>((r * blocks + b) * 64 + i)] = ours[static_cast<size_t>(r * cols + b * 512 + 448 + i)];
          judge_float(dn, dn, sl, false, rows, blocks * 64, nullptr, "");
        }
  }

  // test hook: the same as on_tap for a logits tap
  void logits(const std::string &gn, const std::vector<float> &ours, int rows) {
    const std::vector<float> gold = g_->f32(gn);
    const int npos = static_cast<int>(gold.size() / static_cast<size_t>(vocab_));
    if (npos < 1 || npos > rows || gold.size() != static_cast<size_t>(npos) * static_cast<size_t>(vocab_)) {
      push(gn, e2e::Stat(), -1, "FAIL");
      note_bad("final/logits: shape (ours rows " + std::to_string(rows) + ", golden positions " + std::to_string(npos) + ")");
      return;
    }
    const float *a0 = ours.data() + static_cast<size_t>(rows - npos) * static_cast<size_t>(vocab_);  // the last npos rows
    cur_.npos = npos;
    for (int p = 0; p < npos; ++p) {
      const float *a = a0 + static_cast<size_t>(p) * vocab_, *b = gold.data() + static_cast<size_t>(p) * vocab_;
      const std::vector<int> ta = topk(a, 5), tb = topk(b, 5);
      cur_.top1 += ta[0] == tb[0];
      cur_.top5set += std::set<int>(ta.begin(), ta.end()) == std::set<int>(tb.begin(), tb.end());
      if (p == npos - 1) {
        const e2e::Stat s = e2e::compare(a, b, vocab_);
        cur_.last_rel = s.rel_l2;
        cur_.last_cos = s.cosine;
        cur_.ours_tok = ta[0];
        cur_.gold_tok = tb[0];
        cur_.margin = b[tb[0]] - b[tb[1]];
        const double hl = host_rel(gn + "[last pos]");
        const bool hm = hl >= 0 && !host_.empty();
        const double lgate = hm ? std::max(o_.logits_gate, o_.logits_factor * hl) : o_.logits_gate;
        const double cgate = hm ? 1.0 - 0.5 * lgate * lgate : o_.logits_cos;  // rel error r gives cos about 1 - r^2/2
        const bool ok = s.rel_l2 <= lgate && s.cosine >= cgate && s.n_nonfinite_mismatch == 0;
        push(gn + "[last pos]", s, lgate, ok ? "PASS" : "FAIL", hl);
        if (!ok) note_bad(gn + "[last pos]");
        const bool thin = ta[0] != tb[0] && cur_.margin <= o_.thin_margin;  // a miss at a thin margin is a finding, not a failure
        push(gn + "[greedy token]", e2e::Stat(), 0, ta[0] == tb[0] ? "PASS" : (thin ? "WARN" : "FAIL"), -1, "ours " + std::to_string(ta[0]) + " golden " + std::to_string(tb[0]) + " margin " + fmt(cur_.margin));
        if (ta[0] != tb[0]) note_bad(thin ? "greedy token differs (thin margin)" : "greedy token differs");
      }
    }
    if (npos > 1) push(gn + "[all " + std::to_string(npos) + " pos]", e2e::compare(a0, gold.data(), static_cast<int64_t>(npos) * vocab_), -1, "ok", -1, "top1 " + std::to_string(cur_.top1) + "/" + std::to_string(npos) + " top5set " + std::to_string(cur_.top5set) + "/" + std::to_string(npos));
  }

  // The comparison of one float tensor with its golden (or a golden the judge built). `host_name`: the tensor whose host-run error stands in when
  // `gn` has no host row (derived goldens).
  void judge_float(const std::string &name, const std::string &gn, std::vector<float> &ours, bool f32, int64_t rows, int64_t cols, const std::vector<float> *gold, const std::string &host_name) {
    if (name == "final/logits") return logits(gn, ours, static_cast<int>(rows));
    std::vector<float> gv = gold ? *gold : g_->f32(gn);
    const bool fine = op_info(name).fine;
    // the golden has the embedding once ([n][H]); the forward fans it out to the 4 hyper-connection streams ([n][4][H]): expand the golden the same way
    if (name == "embed" && gv.size() * 4 == ours.size()) {
      const size_t H = gv.size() / static_cast<size_t>(rows);
      std::vector<float> ex(ours.size());
      for (int64_t t = 0; t < rows; ++t)
        for (int k = 0; k < 4; ++k) std::copy(gv.begin() + static_cast<long>(t * H), gv.begin() + static_cast<long>((t + 1) * H), ex.begin() + static_cast<long>((t * 4 + k) * H));
      gv.swap(ex);
    }
    if (gv.size() > ours.size() && cols > 0 && gv.size() % static_cast<size_t>(cols) == 0 && ours.size() % static_cast<size_t>(cols) == 0) {
      if (ends_with_(gn, "/sparse_attn.kv")) gv.resize(ours.size());  // m6: window rows come first, the compressed rows after them: compare the first rows
      else gv.erase(gv.begin(), gv.begin() + static_cast<long>(gv.size() - ours.size()));  // the forward emits only the last head_rows rows of final/hc_pre and final/norm
    }
    if (gv.size() != ours.size()) {
      const std::string why = "size " + std::to_string(ours.size()) + " vs golden " + std::to_string(gv.size());
      if (fine) {  // a fine tap never fails the call; the size is a finding about the tap, named as such
        push(gn, e2e::Stat(), -1, "WARN", -1, why);
        note_bad(gn + ": " + why);
        return;
      }
      push(gn, e2e::Stat(), -1, "FAIL");
      note_bad(gn + ": " + why);
      return;
    }
    // the reference's activations are bf16: an fp32 tap is rounded the way the reference stores it before the compare
    if (f32 && !gold && g_->info(gn).dtype == xenithium::model::DType::bf16)
      for (float &x : ours) x = round_bf16(x);
    const e2e::Stat s = e2e::compare(ours.data(), gv.data(), static_cast<int64_t>(gv.size()));
    double limit = -1;
    const int L = layer_of(name);
    const bool longp = n_ > 256;
    const double host_v = host_rel(host_name.empty() ? gn : host_name);
    const bool host_mode = !host_.empty();
    const bool gated_tap = e2e::ends_with(name, "/out_h") || e2e::ends_with(name, ".attn/out") || e2e::ends_with(name, ".ffn/out") || name == "final/hc_pre" || name == "final/norm";
    if (name == "embed" || (name.size() > 5 && L == first_layer_ && e2e::ends_with(name, "/in_h"))) limit = 0;  // exact
    else if (host_mode) {
      if (gated_tap && host_v >= 0) limit = std::max(o_.host_factor * host_v, o_.gate_floor);  // m5: gate = host error x factor
    } else if (e2e::ends_with(name, "/out_h")) limit = L == 0 ? (longp ? 1e-2 : 5e-3) : (longp ? 4e-2 : 3e-2);
    std::string st;
    if (limit >= 0) st = (s.rel_l2 <= limit && s.n_nonfinite_mismatch == 0) ? "PASS" : "FAIL";
    else {
      st = "ok";
      if (host_v >= 0) {  // m6: with a host row the window rule is the whole test (a chained layer-2 op is 3e-2 off torch on the host too)
        if (s.n_nonfinite_mismatch || (s.rel_l2 > o_.host_factor * host_v && s.rel_l2 > 1e-4)) st = "WARN";
      } else if (s.n_nonfinite_mismatch || s.rel_l2 > o_.warn_rel_l2) st = "WARN";
    }
    push(gn, s, limit, st, host_v, gold && !host_name.empty() ? "golden derived; host column = " + host_name : "");
    if (st == "FAIL" || st == "WARN") note_bad(gn);
  }

  // int32 taps: the router's top-k ids and the indexer's selected rows, compared as sets (the order of a tie is not a numeric error)
  void ids_tap(const std::string &name, const int32_t *p, int64_t rows, int64_t cols) {
    const int L = layer_of(name);
    if (L < 0 || !g_->has(name)) return push_na(name, "no golden tensor in this call");
    const std::string pre = "layers." + std::to_string(L);
    const bool gate = ends_with_(name, ".ffn.gate/out.1");
    std::vector<int64_t> gold = g_->i64(name);
    const int64_t gcols = rows > 0 ? static_cast<int64_t>(gold.size()) / rows : 0;
    if (rows < 1 || gcols < 1 || gold.size() != static_cast<size_t>(rows * gcols)) return push_na(name, "golden shape " + std::to_string(gold.size()) + " does not fit " + std::to_string(rows) + " rows");
    int64_t offset = 0;
    if (!gate) {  // the golden's indexer ids sit behind the window rows of the sparse-attention kv: its first compressed row is id `offset`
      const std::string kvn = pre + ".attn/sparse_attn.kv", tkn = pre + ".attn.indexer/topk.in";
      if (!g_->has(kvn) || !g_->has(tkn)) return push_na(name, "cannot place the golden ids (no sparse_attn.kv / topk.in)");
      offset = g_->info(kvn).shape.at(1) - g_->info(tkn).shape.back();
    }
    if (gate) ours_ids_.assign(p, p + rows * cols), ours_ids_cols_ = cols;
    int64_t n_diff = 0, bad_rows = 0, pos_diff = 0, total = 0;
    for (int64_t t = 0; t < rows; ++t) {
      std::set<int64_t> a, b;
      for (int64_t j = 0; j < cols; ++j)
        if (p[t * cols + j] >= 0) a.insert(p[t * cols + j]);
      for (int64_t j = 0; j < gcols; ++j) {
        const int64_t v = gold[static_cast<size_t>(t * gcols + j)];
        if (v >= 0) b.insert(v - offset);
      }
      int64_t x = 0;
      for (int64_t v : a) x += !b.count(v);
      for (int64_t v : b) x += !a.count(v);
      n_diff += x;
      bad_rows += x > 0;
      total += static_cast<int64_t>(a.size() + b.size());
      if (gate)
        for (int64_t j = 0; j < std::min(cols, gcols); ++j) pos_diff += p[t * cols + j] != gold[static_cast<size_t>(t * gcols + j)];
    }
    e2e::Stat s;
    s.n = total;
    s.n_diff = n_diff;
    s.max_abs = static_cast<double>(bad_rows);  // rows whose set differs
    s.mean_abs = gate ? static_cast<double>(pos_diff) / static_cast<double>(rows * gcols) : 0;  // gate: fraction of positions that differ (order included)
    s.rel_l2 = total ? static_cast<double>(n_diff) / static_cast<double>(total) : 0;  // fraction of ids that differ between the two sets
    s.cosine = 1;
    double host_v = -1;
    if (gate) host_v = host_rel(pre + ".ffn.gate/top6_set_mismatch_fraction");
    else host_v = host_rel(pre + ".attn.indexer/topk.in");
    double lim = gate ? (host_v >= 0 ? std::max(o_.host_factor * 0.5 * host_v, host_v + 2.0 / static_cast<double>(std::max<int64_t>(total, 1))) : 0.0)  // the host's own mismatch plus a couple of ids
                      : (host_v >= 0 ? std::max(0.02, o_.host_factor * host_v) : 0.02);
    // the gate row of the host TSV is a fraction of ids already (top6_set_mismatch_fraction), the indexer has the score error as its stand-in
    std::string note = gate ? "rel_l2 column = fraction of ids not in the golden row's set; mean_abs = positions that differ (order); max_abs = rows with a differing set"
                            : "rel_l2 column = |A xor B| / (|A| + |B|) over the selected row sets (golden ids minus " + std::to_string(offset) + "); host column = indexer scores";
    push(name, s, -1, s.rel_l2 > lim ? "WARN" : "ok", host_v, note);
    if (s.rel_l2 > lim) note_bad(name);
  }

  // router weights: compared id by id (the slot order of a tie is not an error); tokens whose id set differs are left out and counted
  void weights_tap(const std::string &name, const std::vector<float> &ours, int64_t rows, int64_t cols) {
    const int L = layer_of(name);
    const std::string pre = "layers." + std::to_string(L), idn = pre + ".ffn.gate/out.1";
    if (!g_->has(name) || !g_->has(idn)) return push_na(name, "no golden tensor in this call");
    const std::vector<float> gw = g_->f32(name);
    const std::vector<int64_t> gid = g_->i64(idn);
    if (gw.size() != static_cast<size_t>(rows * cols) || gid.size() != gw.size() || ours_ids_.size() != gw.size() || ours_ids_cols_ != cols) return push_na(name, "shape mismatch with the ids");
    double sd = 0, sg = 0;
    int64_t skipped = 0, used = 0;
    for (int64_t t = 0; t < rows; ++t) {
      bool same = true;
      std::vector<std::pair<float, float>> pr;
      for (int64_t j = 0; j < cols; ++j) {
        const int64_t id = ours_ids_[static_cast<size_t>(t * cols + j)];
        int64_t k = -1;
        for (int64_t m = 0; m < cols; ++m)
          if (gid[static_cast<size_t>(t * cols + m)] == id) k = m;
        if (k < 0) { same = false; break; }
        pr.push_back({ours[static_cast<size_t>(t * cols + j)], gw[static_cast<size_t>(t * cols + k)]});
      }
      if (!same) { ++skipped; continue; }
      for (const auto &q : pr) {
        const double d = static_cast<double>(q.first) - q.second;
        sd += d * d;
        sg += static_cast<double>(q.second) * q.second;
        ++used;
      }
    }
    e2e::Stat s;
    s.n = used;
    s.n_diff = skipped;  // tokens left out (id set differs)
    s.rel_l2 = sg > 0 ? std::sqrt(sd / sg) : 0;
    s.cosine = 1;
    const double host_v = host_rel(pre + ".ffn.gate/topk.in");  // stand-in: the host's error of the scores the weights come from
    const double lim = std::max(1e-3, o_.host_factor * (host_v > 0 ? host_v : 0));
    push(name, s, -1, s.rel_l2 > lim ? "WARN" : "ok", host_v, "rel_l2 over id-matched weights; n_diff = tokens left out (id set differs); host column = topk.in");
    if (s.rel_l2 > lim) note_bad(name);
  }

  // Golden of the routed sum: per-expert outputs (route weight already applied) added in ascending expert id into an fp32 row. False + why when the
  // golden does not hold every expert the call used (the long prompt keeps a few probes only).
  bool routed_golden(int L, int64_t rows, std::vector<float> &out, std::string &why) const {
    const std::string pre = "layers." + std::to_string(L);
    if (!g_->has(pre + ".ffn.gate/out.1") || !g_->has(pre + ".ffn/out")) { why = "golden has no gate ids / ffn out"; return false; }
    const std::vector<int64_t> ids = g_->i64(pre + ".ffn.gate/out.1");
    const int64_t H = g_->numel(pre + ".ffn/out") / rows;
    if (rows < 1 || ids.size() % static_cast<size_t>(rows) != 0 || H < 1) { why = "golden shapes do not fit the call"; return false; }
    const int64_t k = static_cast<int64_t>(ids.size()) / rows;
    std::map<int64_t, int64_t> count;
    for (int64_t id : ids) ++count[id];
    std::map<int64_t, std::vector<float>> eo;
    for (const auto &kv : count) {
      const std::string en = pre + ".ffn.experts." + std::to_string(kv.first) + "/out";
      if (!g_->has(en)) { why = "golden holds only some experts (n/a, e.g. the long prompt)"; return false; }
      if (g_->numel(en) != kv.second * H) { why = "expert out shape does not fit the gate ids"; return false; }
      eo[kv.first] = g_->f32(en);
    }
    out.assign(static_cast<size_t>(rows * H), 0.0f);
    for (auto &kv : eo) {  // ascending id (std::map order); inside an expert the tokens are in ascending order, as torch.where gives them
      int64_t r = 0;
      for (int64_t t = 0; t < rows; ++t)
        for (int64_t j = 0; j < k; ++j)
          if (ids[static_cast<size_t>(t * k + j)] == kv.first) {
            for (int64_t d = 0; d < H; ++d) out[static_cast<size_t>(t * H + d)] += kv.second[static_cast<size_t>(r * H + d)];
            ++r;
          }
    }
    return true;
  }

  void print_summary(FILE *f) const {
    std::fprintf(f, "\n== summary (one line per forward call) ==\n");
    std::fprintf(f, "%-6s %-26s %5s %5s %5s %12s %10s %9s %9s %s\n", "result", "run", "pass", "fail", "warn", "last rel_l2", "last cos", "top1", "greedy", "first bad op (tensor)");
    for (const auto &r : runs_) {
      char g[64];
      std::snprintf(g, sizeof g, "%d/%d", r.ours_tok == r.gold_tok ? 1 : 0, 1);
      char t1[32];
      std::snprintf(t1, sizeof t1, "%d/%d", r.top1, r.npos);
      std::fprintf(f, "%-6s %-26s %5d %5d %5d %12.4e %10.6f %9s %9s %s\n", r.ok ? "PASS" : "FAIL", r.tag.c_str(), r.pass, r.fail, r.warn, r.last_rel, r.last_cos, t1, g, r.first_bad.empty() ? "-" : (r.first_bad_op.empty() ? r.first_bad : r.first_bad_op + " (" + r.first_bad + ")").c_str());
    }
  }
  // m6: for every call that has fine rows, the ops in execution order with their numbers: the first line that is not ok names the op
  void print_ops(FILE *f) const {
    std::string tag;
    bool any = false;
    for (size_t i = 0; i < rows_.size(); ++i) {
      if (rows_[i].tag != tag) {
        tag = rows_[i].tag;
        any = false;
        for (size_t k = i; k < rows_.size() && rows_[k].tag == tag; ++k) any = any || rows_[k].fine;
        if (!any) continue;
        std::fprintf(f, "\n== ops of %s, execution order (rel_l2 vs golden; host column = the host run of the same call; WARN = above %.0f x host) ==\n", tag.c_str(), o_.host_factor);
        std::fprintf(f, "%3s %-3s %-5s %-38s %-5s %11s %11s %7s  %s\n", "seq", "L", "grp", "op", "stat", "rel_l2", "host", "x host", "tensor");
      }
      if (!any) continue;
      const Row &r = rows_[i];
      char host[16] = "-", xh[16] = "-", rl[16] = "-";
      if (r.host >= 0) std::snprintf(host, sizeof host, "%.2e", r.host);
      if (r.host > 0 && r.status != "n/a") std::snprintf(xh, sizeof xh, "%.1f", r.s.rel_l2 / r.host);
      if (r.status != "n/a") std::snprintf(rl, sizeof rl, "%.3e", r.s.rel_l2);
      std::fprintf(f, "%3d %-3s %-5s %-38s %-5s %11s %11s %7s  %s%s\n", r.seq, r.layer >= 0 ? std::to_string(r.layer).c_str() : "-", r.group.c_str(), r.op.c_str(), r.status.c_str(), rl, host, xh, r.tensor.c_str(), r.status == "n/a" ? ("  (" + r.note + ")").c_str() : "");
    }
  }
  bool all_ok() const {
    for (const auto &r : runs_)
      if (!r.ok) return false;
    return !runs_.empty();
  }
  void write_tsv(const std::string &path) const {
    FILE *f = std::fopen(path.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "tag\ttensor\tstatus\tn\tmax_abs\tmean_abs\trel_l2\tcosine\tn_diff\tnonfinite_mismatch\tgate\thost_rel_l2\tlayer\tgroup\top\tseq\tfine\tnote\n");
    for (const auto &r : rows_)
      std::fprintf(f, "%s\t%s\t%s\t%lld\t%.6g\t%.6g\t%.6g\t%.8f\t%lld\t%lld\t%g\t%g\t%d\t%s\t%s\t%d\t%d\t%s\n", r.tag.c_str(), r.tensor.c_str(), r.status.c_str(), static_cast<long long>(r.s.n), r.s.max_abs, r.s.mean_abs, r.s.rel_l2, r.s.cosine,
                   static_cast<long long>(r.s.n_diff), static_cast<long long>(r.s.n_nonfinite_mismatch), r.limit, r.host, r.layer, r.group.c_str(), r.op.c_str(), r.seq, r.fine ? 1 : 0, r.note.c_str());
    std::fclose(f);
  }

 private:
  static std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", v);
    return b;
  }
  std::vector<int> topk(const float *v, int k) const {  // lowest id wins ties (same rule as the host e2e)
    std::vector<int> id(static_cast<size_t>(vocab_));
    for (int64_t i = 0; i < vocab_; ++i) id[static_cast<size_t>(i)] = static_cast<int>(i);
    std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
    id.resize(static_cast<size_t>(k));
    return id;
  }
  double host_rel(const std::string &tensor) const {
    auto it = host_.find(host_prefix_ + host_tag_suffix_ + "\t" + tensor);
    return it == host_.end() ? -1.0 : it->second;
  }
  void load_host(const std::string &path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
      std::vector<std::string> c;
      std::stringstream ss(line);
      std::string x;
      while (std::getline(ss, x, '\t')) c.push_back(x);
      if (c.size() >= 6) host_[c[0] + "\t" + c[1]] = std::atof(c[5].c_str());
    }
    host_tag_suffix_ = o_.host_tag;
  }
  void note_bad(const std::string &what) {
    if (!cur_.first_bad.empty()) return;
    cur_.first_bad = what;
    const std::string tn = what.substr(0, what.find(':'));  // "<tensor>: why" or a bare tensor name
    const OpInfo oi = op_info(tn);
    if (!oi.op.empty()) cur_.first_bad_op = (oi.layer >= 0 ? "L" + std::to_string(oi.layer) + " " : std::string()) + oi.group + ": " + oi.op;
  }
  // a tap that cannot be compared (the golden of this call lacks it, or it cannot be derived): a visible row, never a failure
  void push_na(const std::string &name, const std::string &why) {
    ++cur_.na;
    push(name, e2e::Stat(), -1, "n/a", -1, why);
  }
  void push(const std::string &tensor, const e2e::Stat &s, double limit, const std::string &status, double host = -1, const std::string &extra = "") {
    Row r;
    r.tag = tag_;
    r.tensor = tensor;
    r.s = s;
    r.limit = limit;
    r.status = status;
    r.host = host;
    const OpInfo oi = op_info(tensor);
    r.layer = oi.layer;
    r.group = oi.group;
    r.op = oi.op;
    r.fine = oi.fine;
    r.seq = ++seq_;
    r.note = extra;
    rows_.push_back(r);
    if (status == "PASS") ++cur_.pass;
    else if (status == "FAIL") ++cur_.fail;
    else if (status == "WARN") ++cur_.warn;
    if (o_.quiet_rows) return;
    char hb[48] = "";
    if (host >= 0) std::snprintf(hb, sizeof hb, " host %.2e x%.1f", host, host > 0 ? s.rel_l2 / host : 0.0);
    const std::string opl = oi.op.empty() ? std::string() : "  [" + (oi.layer >= 0 ? "L" + std::to_string(oi.layer) + " " : std::string()) + oi.group + ": " + oi.op + "]";
    if (status == "n/a") std::printf("%-4s %-18s %-44s %s%s\n", status.c_str(), tag_.c_str(), tensor.c_str(), extra.c_str(), opl.c_str());
    else std::printf("%-4s %-18s %-44s max %.3e mean %.3e rel_l2 %.3e cos %.6f%s%s%s%s\n", status.c_str(), tag_.c_str(), tensor.c_str(), s.max_abs, s.mean_abs, s.rel_l2, s.cosine, hb, opl.c_str(), extra.empty() ? "" : "  ", extra.c_str());
    std::fflush(stdout);
  }

  Options o_;
  int64_t vocab_;
  int first_layer_;
  std::string tag_, host_prefix_, host_tag_suffix_;
  const e2e::St *g_ = nullptr;
  int n_ = 0;
  RunSummary cur_;
  std::vector<Row> rows_;
  std::vector<RunSummary> runs_;
  std::map<std::string, double> host_;
  bool fq1_ = false;               // the call runs with fake quant on (tag ends /fq1)
  int seq_ = 0;                    // order of arrival of the rows of the current call
  std::vector<int32_t> ours_ids_;  // the router ids of the current call (the weights are compared by id)
  int64_t ours_ids_cols_ = 0;
};

}  // namespace m2
