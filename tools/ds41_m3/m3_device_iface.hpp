// Xenithium · ds41 M3 whole-model runner: the DEVICE-side interfaces, their stubs, and the comparison math of the device loop.
//
// WHAT THIS HEADER IS
//   tools/ds41_m3/m3_device.cpp (the SYCL device loop, icpx only) and m3_nodevice.cpp (the host-only stand-in) both include it.
//   Everything here is `inline` and holds NO device code: no SYCL, no Level Zero, nothing that can open a card. That matters for two
//   reasons: the host build (g++, --dry-run / --selftest) can compile and run the same comparison code without a card, and no extra
//   .cpp has to be added to tools/ds41_m3/build.sh (which this sub-task does not own) for the symbols to be found.
//
//   The M3 runner needs pieces that later jobs add. Until then the device loop calls them through the interfaces below and gets a
//   STUB: it logs what it skipped, returns an empty result, and records that the run was a stub run, so the runner can never report a
//   PASS it did not measure. Each job replaces its stub with the real implementation and keeps the interface (ds-07 wires them):
//     ds-04 stream loader        IStreamLoader   - the experts of a stage into the pinned host pool
//     ds-05 transport            ITransport      - the stage hand-off (hidden state + kv rows) and prefill expert staging
//     ds-06 stage model          IStageModel     - what the model does on one stage (embed, layers, head, taps)
//     ds-07 runner wiring        IStageJoin      - the join of the stages of one token (the pipeline)
//     ds-12 cpu expert pool      ICpuExperts     - the host pool that computes the cold experts (--cpu-experts, --cpu-threads)
//     ds-13 cpu device launches  (same ICpuExperts: the route / hand-off / wait / merge launches the card issues)
//   A job that wants to inject its real object calls m3_set_*() once at start-up; nothing in m3_device.cpp changes.
//
// OWNERSHIP: this header belongs to the device sub-task of ds-03. Host-only policy lives in m3_common.hpp / m3_host.cpp, not here.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT, see tools/ds41_m2/NOTICE.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// The shared host declarations come from the host sub-task's m3_common.hpp. When it is not there yet (this job builds alone) the
// minimal fallback below is used instead; the .cpp files define M3_HAVE_COMMON_HPP when the real header was included.
#ifndef M3_HAVE_COMMON_HPP
namespace m3 {
// FALLBACK ONLY: the fields the device loop reads, named as in tools/ds41_m2/m2_common.hpp plus the M3 CLI of the window script
// (--stages --tp --pci --model --golden --host-tsv --experts --ctx --slots --card-gib --forbid-in-place --prompt --tokens --out
//  --cpu-experts --cpu-threads). Reconcile with the real m3_common.hpp when it lands: m3_device.cpp reads Options in ONE place
// (cfg_of), so a renamed field is a one-line fix there.
struct Options {
  std::string pci;                  // stage order, comma separated BDFs: "0000:8b:00.0,0000:8f:00.0"
  std::string model;                // the converted model dir (full-xf4)
  std::string golden;               // golden dir (golden-full40)
  std::string host_tsv;             // host-all.tsv of the host run of the same call (the gate source)
  std::string out_dir;              // run output dir (under DS_WORK)
  std::string pause_file;           // $HOME/octo-watch/PAUSE-DS
  std::string prompt = "p0";
  std::string experts = "xf4";
  std::string cpu_experts = "auto";  // off | auto | avx2
  int stages = 1;                    // number of stage cards
  int tp = 1;
  int slots = 1;
  int tokens = 8;                    // greedy tokens to generate
  int threads = 12;                  // host repack threads (octo rule: at most 16)
  int cpu_threads = 24;              // --cpu-threads
  int64_t max_ctx = 2047;
  double card_gib = 28.3;            // per-card allocation budget
  bool forbid_in_place = false;
};
}  // namespace m3
#endif

namespace m3 {

// ---- stage order -----------------------------------------------------------------------------------
struct StageCard {
  int index = -1;  // position in the stage order = the card's index in the ZE mask
  std::string bdf;
};

// Splits "--pci 0000:8b:00.0,0000:8f:00.0" (commas and/or spaces) into the stage order. Empty pieces are dropped, so a trailing
// comma is not a refusal; a list that is empty after that IS (the caller refuses: no card was named).
inline std::vector<std::string> split_bdfs(const std::string &pci) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : pci) {
    if (c == ',' || c == ' ' || c == '\t') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

// The stage order of a run: --pci in order. --stages must equal the number of BDFs (the window script passes both from one table).
// Empty + err when the list is empty or --stages does not match it.
inline std::vector<StageCard> stage_order(const std::string &pci, int stages, std::string &err) {
  const std::vector<std::string> bdfs = split_bdfs(pci);
  if (bdfs.empty()) {
    err = "--pci names no card: the stage order is empty";
    return {};
  }
  if (stages <= 0) {
    err = "--stages must be >= 1 (got " + std::to_string(stages) + ")";
    return {};
  }
  if (stages != static_cast<int>(bdfs.size())) {
    err = "--stages " + std::to_string(stages) + " does not match the " + std::to_string(bdfs.size()) + " BDFs of --pci";
    return {};
  }
  std::vector<StageCard> out;
  out.reserve(bdfs.size());
  for (size_t i = 0; i < bdfs.size(); ++i) out.push_back(StageCard{static_cast<int>(i), bdfs[i]});
  return out;
}

// Overload for the shared Options (m3_common.hpp), where --pci already is a vector<string>: the same checks, no rejoin.
// (ds-03 sub-4: m3_nodevice.cpp:20 and m3_device.cpp:73 pass o.pci, a vector, to the string version today — that does not compile.)
inline std::vector<StageCard> stage_order(const std::vector<std::string> &bdfs, int stages, std::string &err) {
  if (bdfs.empty()) {
    err = "--pci names no card: the stage order is empty";
    return {};
  }
  if (stages <= 0) {
    err = "--stages must be >= 1 (got " + std::to_string(stages) + ")";
    return {};
  }
  if (stages != static_cast<int>(bdfs.size())) {
    err = "--stages " + std::to_string(stages) + " does not match the " + std::to_string(bdfs.size()) + " BDFs of --pci";
    return {};
  }
  std::vector<StageCard> out;
  out.reserve(bdfs.size());
  for (size_t i = 0; i < bdfs.size(); ++i) out.push_back(StageCard{static_cast<int>(i), bdfs[i]});
  return out;
}

// ---- the greedy-token comparison (golden top10 vs what the cards produced) ------------------------
// A greedy token that differs from the golden one is only a FAIL when the golden was decisive: with a small top1-top2 logit margin
// the two answers are inside the numerics noise of this port, so the row is a WARN (information) and does not fail the run.
constexpr double kGreedyMarginWarn = 0.05;  // margin < this -> WARN, margin >= this -> FAIL

enum class Verdict { Pass = 0, Warn = 1, Fail = 2 };

inline const char *verdict_name(Verdict v) {
  switch (v) {
    case Verdict::Pass: return "PASS";
    case Verdict::Warn: return "WARN";
    case Verdict::Fail: return "FAIL";
  }
  return "?";
}

struct GreedyRow {
  int step = -1;         // 0-based generated token
  int got = -1;          // token the cards picked
  int golden = -1;       // golden top-1 token
  double margin = 0.0;   // golden top1 - top2 logit
  std::string golden_text;
  Verdict verdict = Verdict::Pass;
};

// Pure: the verdict of one generated token. A tie (margin <= 0) is never a FAIL.
inline GreedyRow greedy_row(int step, int got, int golden, double top1, double top2, const std::string &golden_text) {
  GreedyRow r;
  r.step = step;
  r.got = got;
  r.golden = golden;
  r.margin = top1 - top2;
  r.golden_text = golden_text;
  if (got == golden) {
    r.verdict = Verdict::Pass;
  } else {
    r.verdict = (r.margin < kGreedyMarginWarn) ? Verdict::Warn : Verdict::Fail;
  }
  return r;
}

// c542 (lead decision, 10 Dec 2026): the margin rule. A first-token flip against the golden is a FAIL only when the golden top1-top2 margin
// exceeds BOTH the warn margin (--margin, 0.05) AND the reference's own spread across CPU settings: how far that same top1-top2 margin moves
// when the CPU reference is re-run with another thread count (measured per prompt, tools/ds41_golden/ref_spread.py -> ref-spread.tsv).
// Otherwise the flip is a WARN: the card's choice is inside the reference's own noise. A token equal to the golden is always a PASS.
inline Verdict flip_verdict(double golden_margin, double warn_margin, double ref_spread) {
  return (golden_margin > warn_margin && golden_margin > ref_spread) ? Verdict::Fail : Verdict::Warn;
}

// c542: ref-spread.tsv: a header line, then "prompt <TAB> spread [<TAB> anything]" per prompt; '#' lines are comments. false + err when the file
// cannot be read or a row is malformed (a negative or non-numeric spread). Later rows of the same prompt replace earlier ones.
inline bool load_ref_spread(const std::string &path, std::vector<std::pair<std::string, double>> &out, std::string &err) {
  out.clear();
  std::FILE *f = std::fopen(path.c_str(), "r");
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  char buf[4096];
  bool header = true;
  int line = 0;
  while (std::fgets(buf, sizeof buf, f)) {
    ++line;
    std::string l(buf);
    while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
    if (l.empty() || l[0] == '#') continue;
    if (header) {  // the first non-comment line names the columns
      header = false;
      if (l.compare(0, 7, "prompt\t") != 0) {
        std::fclose(f);
        err = path + ": the first line must be the header \"prompt<TAB>spread...\"";
        return false;
      }
      continue;
    }
    const size_t t1 = l.find('\t');
    if (t1 == std::string::npos || t1 == 0) {
      std::fclose(f);
      err = path + ":" + std::to_string(line) + ": no prompt / spread";
      return false;
    }
    const size_t t2 = l.find('\t', t1 + 1);
    const std::string num = l.substr(t1 + 1, t2 == std::string::npos ? std::string::npos : t2 - t1 - 1);
    char *end = nullptr;
    const double v = std::strtod(num.c_str(), &end);
    if (num.empty() || !end || *end != 0 || !(v >= 0) || !std::isfinite(v)) {
      std::fclose(f);
      err = path + ":" + std::to_string(line) + ": spread \"" + num + "\" is not a number >= 0";
      return false;
    }
    const std::string pr = l.substr(0, t1);
    bool found = false;
    for (auto &kv : out)
      if (kv.first == pr) kv.second = v, found = true;
    if (!found) out.emplace_back(pr, v);
  }
  std::fclose(f);
  return true;
}
inline double ref_spread_of(const std::vector<std::pair<std::string, double>> &s, const std::string &prompt, double floor_v) {
  for (const auto &kv : s)
    if (kv.first == prompt) return kv.second;
  return floor_v;
}

// ---- the tap comparison (per-stage taps vs the host run of the same call) -------------------------
// rel_l2 of one tensor row, and the gate the host run sets: gate = max(host_factor x host rel_l2, gate_floor). The same formula as
// the host twin's (m2: host factor 3, floor 1e-3); ds-07 may replace this with the shared one.
constexpr double kHostFactor = 3.0;
constexpr double kGateFloor = 1e-3;

inline double rel_l2(const float *got, const float *ref, size_t n) {
  if (!got || !ref || n == 0) return 0.0;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    num += d * d;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  if (den <= 0.0) return num > 0.0 ? 1.0 : 0.0;  // a zero reference row: any difference is total, no difference is exact
  return std::sqrt(num / den);
}

inline double gate_for(double host_rel_l2, double host_factor = kHostFactor, double floor_ = kGateFloor) {
  const double g = host_factor * (host_rel_l2 > 0.0 ? host_rel_l2 : 0.0);
  return g > floor_ ? g : floor_;
}

struct HostGateRow {
  std::string tag;     // "p0/prefill/T/g1/fp4/mref"
  std::string tensor;  // "layers.0/in_h"
  double rel_l2 = 0;
  double gate = 0;
  int pass = 0;
};

// Reads a host-all.tsv-style file (header: tag tensor n max_abs mean_abs rel_l2 cosine n_diff nonfinite_mismatch gate pass).
// Unreadable or header-less file -> false + err; the caller then treats every tap as information only, like m2 does without --host-tsv.
inline bool load_host_tsv(const std::string &path, std::vector<HostGateRow> &rows, std::string &err) {
  std::FILE *f = std::fopen(path.c_str(), "r");
  if (!f) {
    err = "cannot open the host TSV " + path;
    return false;
  }
  char line[4096];
  bool first = true;
  while (std::fgets(line, static_cast<int>(sizeof(line)), f)) {
    if (first) {  // the header: remember where rel_l2 / gate / pass are
      first = false;
      continue;
    }
    if (line[0] == '\n' || line[0] == '\r' || line[0] == '#') continue;
    HostGateRow r;
    char *p = line;
    auto next = [&]() -> std::string {
      while (*p == ' ' || *p == '\t') ++p;
      char *s = p;
      while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
      std::string v(s, p - s);
      if (*p) ++p;
      return v;
    };
    r.tag = next();
    r.tensor = next();
    (void)next();  // n
    (void)next();  // max_abs
    (void)next();  // mean_abs
    r.rel_l2 = std::atof(next().c_str());
    (void)next();  // cosine
    (void)next();  // n_diff
    (void)next();  // nonfinite_mismatch
    r.gate = std::atof(next().c_str());
    r.pass = std::atoi(next().c_str());
    if (!r.tag.empty() && !r.tensor.empty()) rows.push_back(r);
  }
  std::fclose(f);
  if (rows.empty()) {
    err = "no data rows in " + path;
    return false;
  }
  return true;
}

inline const HostGateRow *find_host_row(const std::vector<HostGateRow> &rows, const std::string &tag, const std::string &tensor) {
  for (const HostGateRow &r : rows)
    if (r.tag == tag && r.tensor == tensor) return &r;
  return nullptr;
}

struct DevTapRow {
  int stage = -1;
  int layer = -1;
  std::string name;
  double rel_l2 = 0;
  double gate = 0;
  bool has_host = false;  // false = no host row for this tap: information only, never a FAIL
  Verdict verdict = Verdict::Pass;
};

// One row per tap, the device side's own file (the host twin writes m3-report.tsv from the host run; the two are joined by ds-07).
inline bool write_taps_tsv(const std::string &path, const std::vector<DevTapRow> &rows, std::string &err) {
  std::FILE *f = std::fopen(path.c_str(), "w");
  if (!f) {
    err = "cannot write " + path;
    return false;
  }
  std::fprintf(f, "stage\tlayer\tname\trel_l2\tgate\thas_host\tpass\n");
  for (const DevTapRow &r : rows)
    std::fprintf(f, "%d\t%d\t%s\t%.6g\t%.6g\t%d\t%s\n", r.stage, r.layer, r.name.c_str(), r.rel_l2, r.gate, r.has_host ? 1 : 0,
                 verdict_name(r.verdict));
  std::fclose(f);
  return true;
}

// ---- the golden prompt file (golden-full40/full40-hi.json: {"p0": {"prompt": [...], "top10": [[id, logit, "text"], ...]}}) ---------
struct DevGoldenTop {
  int id = -1;
  double logit = 0;
  std::string text;
};
struct GoldenPrompt {
  std::string name;
  std::vector<DevGoldenTop> top10;
};

// Small purpose-built reader (there is no JSON library in the tree): finds the "<prompt>" object and its "top10" array.
// false + err when the file, the prompt or the array is absent. Only the shape above is accepted; anything else is an error, not a
// silent empty golden (an empty golden would turn every token into a PASS).
inline bool load_golden_top10(const std::string &path, const std::string &prompt, GoldenPrompt &out, std::string &err) {
  std::FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = "cannot open the golden file " + path;
    return false;
  }
  std::string s;
  char buf[8192];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
  std::fclose(f);

  const std::string key = "\"" + prompt + "\"";
  size_t pos = s.find(key);
  if (pos == std::string::npos) {
    err = "golden file " + path + " has no prompt \"" + prompt + "\"";
    return false;
  }
  const size_t t10 = s.find("\"top10\"", pos);
  if (t10 == std::string::npos) {
    err = "golden prompt \"" + prompt + "\" in " + path + " has no top10";
    return false;
  }
  const size_t open = s.find('[', t10);
  if (open == std::string::npos) {
    err = "top10 of \"" + prompt + "\" in " + path + " is not an array";
    return false;
  }
  // the matching ']' by nesting depth: the file is pretty-printed, so the first ']' closes the first candidate, not the array
  size_t close = std::string::npos;
  {
    int depth = 0;
    bool in_str = false;
    for (size_t i = open; i < s.size(); ++i) {
      const char ch = s[i];
      if (in_str && ch == '\\') {  // c537: an escaped character inside a string (p3's top10 holds "\"" and "'"): skip it
        ++i;
        continue;
      }
      if (ch == '"') in_str = !in_str;
      if (in_str) continue;
      if (ch == '[') ++depth;
      else if (ch == ']') {
        if (--depth == 0) {
          close = i;
          break;
        }
      }
    }
  }
  if (close == std::string::npos) {
    err = "top10 of \"" + prompt + "\" in " + path + " is not an array";
    return false;
  }
  out.name = prompt;
  out.top10.clear();
  const std::string body = s.substr(open + 1, close - open - 1);
  // c537: the end of one [id, logit, "text"] item, honouring strings and escapes (a ']' or '\"' inside the text must not end it)
  auto item_end = [&](size_t ob) -> size_t {
    bool in = false;
    for (size_t k = ob + 1; k < body.size(); ++k) {
      const char ch = body[k];
      if (in && ch == '\\') {
        ++k;
        continue;
      }
      if (ch == '"') in = !in;
      else if (!in && ch == ']') return k;
    }
    return std::string::npos;
  };
  size_t i = 0;
  while (i < body.size()) {
    const size_t ob = body.find('[', i);
    if (ob == std::string::npos) break;
    const size_t cb = item_end(ob);
    if (cb == std::string::npos) break;
    const std::string item = body.substr(ob + 1, cb - ob - 1);
    DevGoldenTop t;
    // [id, logit, "text"]: split on commas outside the quotes (escapes honoured)
    std::vector<std::string> fields;
    std::string cur;
    bool in_str = false;
    for (size_t k = 0; k < item.size(); ++k) {
      const char c = item[k];
      if (in_str && c == '\\' && k + 1 < item.size()) {
        cur.push_back(c);
        cur.push_back(item[++k]);
        continue;
      }
      if (c == '"') in_str = !in_str;
      if (c == ',' && !in_str) {
        fields.push_back(cur);
        cur.clear();
      } else {
        cur.push_back(c);
      }
    }
    fields.push_back(cur);
    if (fields.size() >= 2) {
      t.id = std::atoi(fields[0].c_str());
      t.logit = std::atof(fields[1].c_str());
      if (fields.size() >= 3) {
        std::string txt = fields[2];
        size_t a = txt.find('"');
        size_t b = txt.rfind('"');
        if (a != std::string::npos && b > a) txt = txt.substr(a + 1, b - a - 1);
        std::string un;  // c537: unescape \" and \\ (other escapes kept as written)
        for (size_t k = 0; k < txt.size(); ++k) {
          if (txt[k] == '\\' && k + 1 < txt.size() && (txt[k + 1] == '"' || txt[k + 1] == '\\')) ++k;
          un.push_back(txt[k]);
        }
        t.text = un;
      }
      out.top10.push_back(t);
    }
    i = cb + 1;
  }
  if (out.top10.empty()) {
    err = "top10 of \"" + prompt + "\" in " + path + " parsed to 0 entries";
    return false;
  }
  return true;
}

// ---- c537: the stage split and the golden json choice (pure, host-tested in m3_selftest_iface.cpp) --------
// The backbone layers over n stages. A stage may only START at a kv-source layer (DeepSeek: 2, 8, 14, 20): every layer reads the
// compressed KV pool and the top-k of the latest kv / index source at or below it (config role_table kv_from / topk_from), and both
// live in the Forward / SeqState of the stage that runs the source. The LAST stage starts at the largest kv source (20, also the
// candidate source whose carry feeds 24..36). The other cuts are the kv sources below it that make the largest of the first n-1
// stages smallest (ties: the earlier cut list). n == 1: everything on one card. Empty when n stages cannot be cut that way.
inline std::vector<std::vector<int>> stage_layers(int n, int layers, const std::vector<int> &kv_sources) {
  std::vector<std::vector<int>> out;
  if (n <= 0 || layers <= 0) return out;
  if (n == 1) {
    out.assign(1, {});
    for (int l = 0; l < layers; ++l) out[0].push_back(l);
    return out;
  }
  int last = -1;
  std::vector<int> cand;
  for (int s : kv_sources)
    if (s > 0 && s < layers) last = s > last ? s : last;
  if (last <= 0) return out;
  for (int s : kv_sources)
    if (s > 0 && s < last) cand.push_back(s);
  std::sort(cand.begin(), cand.end());
  const int need = n - 2;  // cuts below `last`
  if (need > static_cast<int>(cand.size())) return out;
  std::vector<int> best;
  int best_max = 1 << 30;
  std::vector<int> pick;
  // all subsets of `need` cuts from cand (tiny: at most a handful of kv sources)
  const int m = static_cast<int>(cand.size());
  for (int mask = 0; mask < (1 << m); ++mask) {
    if (__builtin_popcount(static_cast<unsigned>(mask)) != need) continue;
    pick.clear();
    for (int b = 0; b < m; ++b)
      if (mask & (1 << b)) pick.push_back(cand[static_cast<size_t>(b)]);
    int prev = 0, mx = 0;
    for (int cpt : pick) {
      mx = cpt - prev > mx ? cpt - prev : mx;
      prev = cpt;
    }
    mx = last - prev > mx ? last - prev : mx;
    if (mx < best_max) best_max = mx, best = pick;
  }
  std::vector<int> starts = {0};
  for (int cpt : best) starts.push_back(cpt);
  starts.push_back(last);
  out.assign(static_cast<size_t>(n), {});
  for (int i = 0; i < n; ++i) {
    const int a = starts[static_cast<size_t>(i)], b = i + 1 < n ? starts[static_cast<size_t>(i) + 1] : layers;
    for (int l = a; l < b; ++l) out[static_cast<size_t>(i)].push_back(l);
  }
  return out;
}

// c542: balanced stages with the side hand-off. A stage may start at a kv source (2, 8, 14, 20) or at an index source after the
// candidate source (24, 28, 32, 36) when the stage just before it holds the candidate source (it then hands layer 20's kv rows and the
// candidate carry over every call). Cost of a stage = its layers + `edge` for the embedding (first) / head (last) it also holds (about
// four layers of bf16 trunk each); the split minimising the largest cost wins (ties: the earlier cuts). Empty when n stages cannot be cut.
inline std::vector<std::vector<int>> stage_layers_balanced(int n, int layers, const std::vector<int> &kv_sources, const std::vector<int> &index_sources,
                                                           int cand_source, int edge = 4) {
  std::vector<std::vector<int>> out;
  if (n <= 0 || layers <= 0) return out;
  std::vector<int> cand;
  for (int s : kv_sources)
    if (s > 0 && s < layers) cand.push_back(s);
  for (int s : index_sources)
    if (cand_source >= 0 && s > cand_source && s < layers && std::find(cand.begin(), cand.end(), s) == cand.end()) cand.push_back(s);
  std::sort(cand.begin(), cand.end());
  const int m = static_cast<int>(cand.size()), need = n - 1;
  if (need > m || m > 20) return n == 1 ? stage_layers(1, layers, kv_sources) : out;
  std::vector<int> best;
  int best_max = 1 << 30;
  for (int mask = 0; mask < (1 << m); ++mask) {
    if (__builtin_popcount(static_cast<unsigned>(mask)) != need) continue;
    std::vector<int> starts = {0};
    for (int b = 0; b < m; ++b)
      if (mask & (1 << b)) starts.push_back(cand[static_cast<size_t>(b)]);
    bool ok = true;
    int mx = 0;
    for (int i = 0; i < n && ok; ++i) {
      const int a = starts[static_cast<size_t>(i)], b = i + 1 < n ? starts[static_cast<size_t>(i) + 1] : layers;
      if (cand_source >= 0 && a > cand_source && std::find(kv_sources.begin(), kv_sources.end(), a) == kv_sources.end()) {
        const int pa = i > 0 ? starts[static_cast<size_t>(i) - 1] : 0;  // the stage before must hold the candidate source
        ok = pa <= cand_source && cand_source < a;
      }
      const int cost = (b - a) + (i == 0 ? edge : 0) + (i + 1 == n ? edge : 0);
      mx = cost > mx ? cost : mx;
    }
    if (ok && mx < best_max) best_max = mx, best = starts;
  }
  if (best.empty()) return out;
  out.assign(static_cast<size_t>(n), {});
  for (int i = 0; i < n; ++i) {
    const int a = best[static_cast<size_t>(i)], b = i + 1 < n ? best[static_cast<size_t>(i) + 1] : layers;
    for (int l = a; l < b; ++l) out[static_cast<size_t>(i)].push_back(l);
  }
  return out;
}

// The golden top10 file of a golden dir. full40-lo.json is the RIGHT nibble order (p0 top1 "Paris" 39.72); full40-hi.json is the
// wrong-nibble run (FINDINGS.md section 1: p0 top1 " in", garbage). -lo always wins; -hi only when it is alone, and then `wrong` is set
// so the caller warns that the verdict means nothing (c522: the old order picked -hi first). "" + err when neither exists.
inline std::string golden_json_path(const std::string &dir, bool &wrong, std::string &err) {
  wrong = false;
  for (const char *name : {"full40-lo.json", "full40-hi.json"}) {
    const std::string p = dir + "/" + name;
    if (std::FILE *f = std::fopen(p.c_str(), "rb")) {
      std::fclose(f);
      wrong = std::string(name) == "full40-hi.json";
      return p;
    }
  }
  err = "no golden json (full40-lo.json / full40-hi.json) in " + dir;
  return {};
}

// ---- the DS_WORK output rule -----------------------------------------------------------------------
// Every run writes under DS_WORK (default /mnt/kvssd/ds41/windows), never the root disk (90 % full). Empty env value = the default.
inline std::string ds_work_root(const std::string &env_ds_work) {
  return env_ds_work.empty() ? std::string("/mnt/kvssd/ds41/windows") : env_ds_work;
}

inline bool under(const std::string &path, const std::string &root) {
  if (root.empty()) return true;
  if (path.size() < root.size()) return false;
  if (path.compare(0, root.size(), root) != 0) return false;
  return path.size() == root.size() || path[root.size()] == '/';
}

// ---- ds-12 / ds-13: the CPU-expert interface -------------------------------------------------------
enum class CpuExpertsMode { Off = 0, Auto = 1, Avx2 = 2 };

// "off" | "auto" | "avx2"; anything else -> Off with ok = false (the caller refuses: a typo must not silently disable the path).
inline CpuExpertsMode parse_cpu_experts(const std::string &want, bool &ok) {
  ok = true;
  if (want == "off") return CpuExpertsMode::Off;
  if (want == "auto") return CpuExpertsMode::Auto;
  if (want == "avx2") return CpuExpertsMode::Avx2;
  ok = false;
  return CpuExpertsMode::Off;
}

struct CpuExpertConfig {
  CpuExpertsMode mode = CpuExpertsMode::Auto;
  int threads = 24;           // --cpu-threads (the window pins the process; this is the pool's own thread count)
  std::string isa = "none";   // what this binary would run: "avx2", "avx512bf16" or "none"
  bool active = false;        // false = the cold experts stay on the cards (the streaming path, ds-05)
  std::string why;            // the reason, for the log line
};

// Resolves --cpu-experts off|auto|avx2 and --cpu-threads N. "auto" takes the best ISA this CPU has, "avx2" that one or none,
// "off" never uses the pool. The ISA is detected with cpuid (host code, no card involved).
inline CpuExpertConfig cpu_expert_config(const std::string &want, int threads) {
  CpuExpertConfig c;
  bool ok = true;
  c.mode = parse_cpu_experts(want, ok);
  if (!ok) {
    c.why = "--cpu-experts must be off, auto or avx2 (got '" + want + "')";
    return c;
  }
  c.threads = threads;
#if defined(__x86_64__) || defined(__i386__)
  const bool avx2 = __builtin_cpu_supports("avx2") != 0;
  const bool avx512bf16 = __builtin_cpu_supports("avx512bf16") != 0;
  c.isa = avx512bf16 ? "avx512bf16" : (avx2 ? "avx2" : "none");
#else
  c.isa = "none";  // not x86: the AVX2/AVX512 path of ds-12 does not exist here
#endif
  if (c.mode == CpuExpertsMode::Off) {
    c.active = false;
    c.why = "--cpu-experts off: the cold experts stay on the cards (streaming path, ds-05)";
    return c;
  }
  if (c.mode == CpuExpertsMode::Avx2 && c.isa != "avx2" && c.isa != "avx512bf16") {
    c.active = false;
    c.why = "--cpu-experts avx2 but this CPU has no avx2 (detected " + c.isa + "): the pool stays off";
    return c;
  }
  if (c.threads <= 0) {
    c.active = false;
    c.why = "--cpu-threads must be >= 1 (got " + std::to_string(c.threads) + ")";
    return c;
  }
  c.active = true;
  c.why = std::string("--cpu-experts ") + want + ": pool would run " + c.isa + " on " + std::to_string(c.threads) +
           " threads (ds-12/ds-13 are stubs in this build)";
  return c;
}

// ds-12 (pool) + ds-13 (the card's route / hand-off / wait / merge launches) behind ONE interface, so the device loop does not
// change when they land. A step hands its cold experts over and waits for the pool's rows.
class ICpuExperts {
 public:
  virtual ~ICpuExperts() = default;
  virtual bool ready() const = 0;                                            // the pool is up and the mailbox is mapped
  virtual void route(int layer, int rows, const uint32_t *expert_mask) = 0;  // ds-13: card -> pool
  virtual void wait_and_merge(int layer, int timeout_ms) = 0;                // ds-13: poll done, copy y into the partials
  virtual uint64_t served_steps() const = 0;
  virtual uint64_t timeouts() const = 0;
};

// ---- ds-04 / ds-05 / ds-06 / ds-07 -----------------------------------------------------------------
struct StageSpec {
  int stage = -1;
  std::string bdf;
  int layer0 = 0;  // first layer of this stage in the 40-layer model
  int layer1 = 0;  // last layer (inclusive)
  int slots = 1;
  int64_t max_ctx = 2047;
  int card_index = -1;  // index in the ZE mask
};

struct StageLoad {  // what ds-04's stream loader put in the pinned host pool for one stage
  bool ok = false;
  int layers = 0;
  uint64_t bytes = 0;
  double seconds = 0;
  std::string note = "stub";
};

class IStreamLoader {  // ds-04
 public:
  virtual ~IStreamLoader() = default;
  virtual StageLoad load_stage(const StageSpec &s) = 0;
};

class ITransport {  // ds-05: the stage hand-off and the prefill expert staging
 public:
  virtual ~ITransport() = default;
  virtual bool handoff(int from_stage, int to_stage, int64_t rows) = 0;
  virtual uint64_t bytes() const = 0;
};

class IStageModel {  // ds-06: what the model does on one stage
 public:
  virtual ~IStageModel() = default;
  virtual bool embed(int stage, const int32_t *ids, int n) = 0;
  virtual bool run_layers(const StageSpec &s) = 0;
  virtual bool head(int stage, std::vector<float> &logits) = 0;  // the model knows its own vocab (ds-06 reads the config)
  virtual void taps(const std::vector<DevTapRow> &in, std::vector<DevTapRow> &out) = 0;  // the taps this stage produced
};

class IStageJoin {  // ds-07: the join of the stages of one token
 public:
  virtual ~IStageJoin() = default;
  virtual bool joined(int stages) = 0;
};

// ---- the stubs -------------------------------------------------------------------------------------
// Each one logs what it skipped the first time it is used and reports an empty result. `stub_names()` lists the job ids still on a
// stub; m3_device.cpp prints that list and exits 5 rather than report a PASS it did not measure.
namespace stubs {

inline void note(const char *job, const std::string &what) {
  static std::mutex m;
  static std::vector<std::string> seen;
  std::lock_guard<std::mutex> g(m);
  for (const std::string &s : seen)
    if (s == job) return;
  seen.push_back(job);
  std::printf("[stub %s] %s: not written yet, this step did NOTHING (no weights read, no card work)\n", job, what.c_str());
  std::fflush(stdout);
}

// One slot per job: the factory returns the stub until a job injects its real object (m3_set_*); `replaced` is what stubs_active() asks.
struct Slot {
  const char *job;
  void *obj = nullptr;  // the object in use (stub or the injected real one)
  bool replaced = false;
};
inline Slot &slot(const char *job) {
  static std::vector<Slot> slots = {{"ds-04"}, {"ds-05"}, {"ds-06"}, {"ds-07"}, {"ds-12"}, {"ds-13"}};
  for (Slot &s : slots)
    if (std::string(s.job) == job) return s;
  return slots.front();
}

class StreamLoader : public IStreamLoader {
 public:
  StageLoad load_stage(const StageSpec &s) override {
    note("ds-04", "stream loader (stage " + std::to_string(s.stage) + ", layers " + std::to_string(s.layer0) + ".." +
                      std::to_string(s.layer1) + ")");
    StageLoad l;
    l.ok = false;
    l.layers = 0;
    l.bytes = 0;
    l.note = "ds-04 stub: no expert was streamed into the pinned pool";
    return l;
  }
};

class Transport : public ITransport {
 public:
  bool handoff(int from_stage, int to_stage, int64_t rows) override {
    note("ds-05", "stage hand-off " + std::to_string(from_stage) + "->" + std::to_string(to_stage));
    return false;  // no hidden state moved: the stages are not joined
  }
  uint64_t bytes() const override { return 0; }
};

class StageModel : public IStageModel {
 public:
  bool embed(int, const int32_t *, int) override {
    note("ds-06", "stage model embed");
    return false;
  }
  bool run_layers(const StageSpec &) override {
    note("ds-06", "stage model run_layers");
    return false;
  }
  bool head(int, std::vector<float> &) override {
    note("ds-06", "stage model head");
    return false;
  }
  void taps(const std::vector<DevTapRow> &in, std::vector<DevTapRow> &out) override {
    note("ds-06", "stage taps");
    out = in;  // nothing was produced: pass the (empty) input through
  }
};

class StageJoin : public IStageJoin {
 public:
  bool joined(int stages) override {
    note("ds-07", "runner wiring / stage join (" + std::to_string(stages) + " stages)");
    return false;
  }
};

class CpuExperts : public ICpuExperts {
 public:
  explicit CpuExperts(CpuExpertConfig c) : cfg_(std::move(c)) {}
  bool ready() const override {
    note("ds-12", "cpu expert pool (" + cfg_.isa + ", " + std::to_string(cfg_.threads) + " threads)");
    return false;
  }
  void route(int, int, const uint32_t *) override { note("ds-13", "cpu expert route launch"); }
  void wait_and_merge(int, int) override { note("ds-13", "cpu expert wait/merge launch"); }
  uint64_t served_steps() const override { return 0; }
  uint64_t timeouts() const override { return 0; }

 private:
  CpuExpertConfig cfg_;
};

}  // namespace stubs

inline bool stubs_active() {
  for (const stubs::Slot &s : {stubs::slot("ds-04"), stubs::slot("ds-05"), stubs::slot("ds-06"), stubs::slot("ds-07"), stubs::slot("ds-12")})
    if (!s.replaced) return true;
  return false;
}

inline std::string stub_names() {
  std::string s;
  for (const stubs::Slot &j : {stubs::slot("ds-04"), stubs::slot("ds-05"), stubs::slot("ds-06"), stubs::slot("ds-07"), stubs::slot("ds-12")})
    if (!j.replaced) {
      if (!s.empty()) s += ",";
      s += j.job;
    }
  return s;
}

// The factories: each returns the stub unless a job injected its real object through m3_set_* (then that object is returned).
inline IStreamLoader *m3_stream_loader() {
  static stubs::StreamLoader stub;
  stubs::Slot &s = stubs::slot("ds-04");
  if (!s.obj) s.obj = &stub;
  return static_cast<IStreamLoader *>(s.obj);
}
inline ITransport *m3_transport() {
  static stubs::Transport stub;
  stubs::Slot &s = stubs::slot("ds-05");
  if (!s.obj) s.obj = &stub;
  return static_cast<ITransport *>(s.obj);
}
inline IStageModel *m3_stage_model() {
  static stubs::StageModel stub;
  stubs::Slot &s = stubs::slot("ds-06");
  if (!s.obj) s.obj = &stub;
  return static_cast<IStageModel *>(s.obj);
}
inline IStageJoin *m3_stage_join() {
  static stubs::StageJoin stub;
  stubs::Slot &s = stubs::slot("ds-07");
  if (!s.obj) s.obj = &stub;
  return static_cast<IStageJoin *>(s.obj);
}
inline ICpuExperts *m3_cpu_experts(const CpuExpertConfig &c) {
  static std::unique_ptr<stubs::CpuExperts> stub;
  stubs::Slot &s = stubs::slot("ds-12");
  if (!s.obj) {
    if (!stub) stub.reset(new stubs::CpuExperts(c));
    s.obj = stub.get();
  }
  return static_cast<ICpuExperts *>(s.obj);
}

inline void m3_set_stream_loader(IStreamLoader *p) {
  if (p) {
    m3_stream_loader();
    stubs::slot("ds-04").obj = p;
    stubs::slot("ds-04").replaced = true;
  }
}
inline void m3_set_transport(ITransport *p) {
  if (p) {
    m3_transport();
    stubs::slot("ds-05").obj = p;
    stubs::slot("ds-05").replaced = true;
  }
}
inline void m3_set_stage_model(IStageModel *p) {
  if (p) {
    m3_stage_model();
    stubs::slot("ds-06").obj = p;
    stubs::slot("ds-06").replaced = true;
  }
}
inline void m3_set_stage_join(IStageJoin *p) {
  if (p) {
    m3_stage_join();
    stubs::slot("ds-07").obj = p;
    stubs::slot("ds-07").replaced = true;
  }
}
inline void m3_set_cpu_experts(ICpuExperts *p) {
  if (p) {
    stubs::slot("ds-12").obj = p;
    stubs::slot("ds-12").replaced = true;
    stubs::slot("ds-13").obj = p;  // ds-13's launches ride on the same object
    stubs::slot("ds-13").replaced = true;
  }
}

// ---- the heartbeat ---------------------------------------------------------------------------------
// Prints "<step> still running, N s" every 15 s until destroyed (the window rule: no output for 120 s = kill). Header-only so the
// host build and the device build share one implementation; the thread is joined in the destructor.
class Heartbeat {
 public:
  explicit Heartbeat(std::string step) : step_(std::move(step)), t0_(std::chrono::steady_clock::now()), th_([this] { loop(); }) {}
  ~Heartbeat() {
    {
      std::lock_guard<std::mutex> g(m_);
      done_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    std::printf("[done] %s: %.1f s\n", step_.c_str(), secs());
    std::fflush(stdout);
  }
  Heartbeat(const Heartbeat &) = delete;
  Heartbeat &operator=(const Heartbeat &) = delete;

 private:
  double secs() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count(); }
  void loop() {
    std::unique_lock<std::mutex> lk(m_);
    while (!cv_.wait_for(lk, std::chrono::seconds(15), [this] { return done_; })) {
      std::printf("[heartbeat] %s: %.0f s\n", step_.c_str(), secs());
      std::fflush(stdout);
    }
  }
  std::string step_;
  std::chrono::steady_clock::time_point t0_;
  std::mutex m_;
  std::condition_variable cv_;
  bool done_ = false;
  std::thread th_;
};

}  // namespace m3