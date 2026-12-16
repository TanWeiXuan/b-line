// Xenithium · ds41 M3 whole-model runner: argument parsing, the environment refusals, the --plan print (the xenithium-ds41-pipe --plan
// numbers), the golden loader, the gate math (gate = max(host_factor x host error, gate_floor) from the host run of the same call) and the
// m3-report.tsv writer. HOST code only: no SYCL, no Level Zero, never opens a device. The device loop is m3_device.cpp.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT, see NOTICE.
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <vector>

#include "device_weights.hpp"  // ExpertFmt, parse_expert_fmt
#include "ds41_e2e_io.hpp"     // e2e::St: the memory-mapped golden reader
#include "m3_common.hpp"
#include "pipeline.hpp"        // make_pipe_plan / format_pipe_plan: the same numbers as xenithium-ds41-pipe --plan
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace d = xenithium::arch::deepseek41;
namespace r = xenithium::arch::ds41;

namespace m3 {

// ---- small helpers -------------------------------------------------------------------------------------------------------------
namespace {
std::string stamp_utc() {
  std::time_t t = std::time(nullptr);
  struct tm tm{};
  gmtime_r(&t, &tm);
  char b[32];
  std::strftime(b, sizeof b, "%Y%m%dT%H%M%SZ", &tm);
  return b;
}
bool read_file(const std::string &p, std::string &out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}
uint64_t file_size(const std::string &p) {
  struct stat sb;
  return ::stat(p.c_str(), &sb) == 0 ? static_cast<uint64_t>(sb.st_size) : 0;
}
std::vector<std::string> split_csv(const std::string &s) {
  std::vector<std::string> o;
  size_t a = 0;
  while (a <= s.size()) {
    const size_t b = s.find(',', a);
    if (b != a) o.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
    if (b == std::string::npos) break;
    a = b + 1;
  }
  return o;
}
// lexical normalisation: no symlink resolution (the path may not exist yet), "." and ".." and trailing slashes removed
std::string norm_path(const std::string &p) {
  if (p.empty()) return p;
  std::vector<std::string> parts;
  size_t a = 0;
  while (a < p.size()) {
    size_t b = p.find('/', a);
    if (b == std::string::npos) b = p.size();
    const std::string s = p.substr(a, b - a);
    if (!s.empty() && s != ".") parts.push_back(s);
    if (s == ".." && !parts.empty() && parts.back() != "..") parts.pop_back();
    a = b + 1;
  }
  const bool abs = p[0] == '/';
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out += "/";
    out += parts[i];
  }
  if (abs) out = "/" + out;
  return out.empty() && abs ? "/" : out;
}
struct Checks {
  int ok = 0, bad = 0;
  void check(bool c, const std::string &what) {
    std::printf("  [%s] %s\n", c ? "ok" : "BAD", what.c_str());
    std::fflush(stdout);
    (c ? ok : bad)++;
  }
};
}  // namespace

const char *cpu_experts_name(CpuExperts e) {
  switch (e) {
    case CpuExperts::Off: return "off";
    case CpuExperts::Auto: return "auto";
    case CpuExperts::Avx2: return "avx2";
  }
  return "?";
}

bool parse_cpu_experts(const std::string &s, CpuExperts &e, std::string &err) {
  if (s == "off") e = CpuExperts::Off;
  else if (s == "auto") e = CpuExperts::Auto;
  else if (s == "avx2") e = CpuExperts::Avx2;
  else { err = "--cpu-experts off|auto|avx2"; return false; }
  return true;
}

std::vector<std::string> default_pci() { return {"0000:8b:00.0", "0000:8f:00.0", "0000:87:00.0", "0000:83:00.0"}; }  // group A stage order

std::string ds_work_root() {
  const char *w = std::getenv("DS_WORK");
  return (w && *w) ? std::string(w) : std::string("/mnt/kvssd/ds41/windows");
}

bool under_root(const std::string &p, const std::string &root) {
  if (p.empty() || root.empty()) return false;
  const std::string a = norm_path(p), b = norm_path(root);
  return a == b || (a.size() > b.size() && a.compare(0, b.size(), b) == 0 && a[b.size()] == '/');
}

std::string usage_text() {
  return "usage: xenithium-ds41-m3 [--dry-run] [--selftest] --stages N --tp 1 --pci BDF[,BDF...]\n"
         "         --model DIR --golden DIR --host-tsv FILE [--experts xf4|int4] [--ctx 2047] [--slots 1] [--card-gib 28.3]\n"
         "         [--reserve-gib 1.5] [--forbid-in-place] [--prompt p0] [--tokens 8] [--out DIR]\n"
         "         [--cpu-experts off|auto|avx2] [--cpu-threads 24] [--host-tag /C/g1/fp4/mref] [--host-factor 3] [--gate-floor 1e-3] [--margin 0.05]\n"
         "         [--pause-file FILE] [--rows 2048] [--host-gib 300] [--pool-gib 96] [--fill-threads 12] [--repeat 1] [--teacher DIR]\n"
         "         [--decode-taps] [--profile] [--trace-picks] [--split a-b,...] [--ref-spread FILE] [--ref-spread-floor 0]\n"
         "  --stages N      pipeline stages; --pci lists one BDF per stage, IN STAGE ORDER (the first stage runs on the first card)\n"
         "  --model DIR     the converted whole model: config.json, trunk-Lxx.safetensors, experts-xf4-Lxx.safetensors, top.safetensors\n"
         "  --golden DIR    golden-full40 (full40-*.json: the top10 of a prompt) and/or golden/<variant>/<prompt>/*.safetensors (per-layer taps)\n"
         "  --host-tsv FILE host-all.tsv of the host run of the same call; gate = max(3 x host error, 1e-3) per tap. A tap with no host row gets\n"
         "                 gate -1: information only, it never fails a run\n"
         "  --forbid-in-place  the expert pool may never read host RAM in place: a miss with no free slot is exit 4, never a silent PCIe read\n"
         "  --cpu-experts   off | auto | avx2 (default auto): the CPU expert path of ds-12/ds-13; --cpu-threads its thread count (default 24)\n"
         "  --out DIR       every run writes here; the default is $DS_WORK/run-<stamp> (DS_WORK defaults to /mnt/kvssd/ds41/windows). A run\n"
         "                 refuses when --out is not under DS_WORK: the root disk is 90 %% full\n"
         "  --host-gib X    the host RAM the plan prices the pinned cold-expert pool against (default 300: what windows/ds-windows.sh requires\n"
         "                 free before an m3 run; xenithium-ds41-pipe --plan itself defaults to 250)\n"
         "  --pool-gib X    c537: cap of the LAZY pinned host expert pool, all stages (default 96): an expert is read from the model on its first pick\n"
         "                  and kept; past the cap the run stops with exit 4 (no in-place reads ever)\n"
         "  --fill-threads N  threads that read + repack experts into that pool (default 12, at most 16)\n"
         "  --repeat N      run the prompt list N times (pass 2+ finds its experts in the pool: the pool-warm speed)\n"
         "  --teacher DIR   diagnostic: each later stage's prefill starts from the CPU reference state in DIR/full40-taps-<p>.safetensors\n"
         "                  (ds41_full40_taps.py) instead of the previous card's hand-off: a teacher-forced check of that stage's layers\n"
         "  --decode-taps   c542: the per-layer taps also on decode steps (each is a host copy + a queue wait; default: prefill only)\n"
         "  --profile       c542: the last --repeat pass times every phase of its decode steps (adds a queue wait per phase: breakdown only)\n"
         "  --trace-picks   c542: write the router picks of every layer call to <out>/m3-picks.tsv\n"
         "  --cpu-promote N c542: with --cpu-experts, copy CPU-served experts into the slab in the background, at most N copies in flight\n"
         "                  per stage (default 0 = never; they are hits once the copy landed)\n"
         "  --cpu-promote-min K  c542: promote an expert to the slab only on its K-th CPU-served miss (default 2; 1 = every miss)\n"
         "  --cpu-check N   c542 diagnostic: the first N CPU-served experts are also computed on the card (a copy of the slot in VRAM) and\n"
         "                  the two outputs compared bit for bit (grep CPUCHECK)\n"
         "  --env XEN_DS41_X=V  c542: set a ds41 switch for this run (repeatable), e.g. XEN_DS41_GEMV=0 for an A/B\n"
         "  --split a-b,..  c542: the stage layers (default: cuts at kv sources only). A stage may also start at an index-source layer in\n"
         "                  24..36: it then keeps a replica of layer 20's compressed kv / index keys, handed over every call with the candidate carry\n"
         "  --ref-spread F  c542: the reference's own top1-top2 margin spread per prompt (tsv: prompt, spread, ...; default <golden>/ref-spread.tsv).\n"
         "                  A token-0 flip is a FAIL only when the golden margin exceeds BOTH --margin and that spread; otherwise a WARN\n"
         "  --ref-spread-floor X  c542: the spread used for a prompt the file does not list (default 0: the --margin rule alone)\n"
         "  --dry-run       everything except opening a device: the plan, the model and golden file checks, the gates, the output directory\n"
         "  --selftest      the host self-test on synthetic data (a temp dir only, no device)\n"
         "exit 0 pass, 1 a numerics miss (the hardware is clean), 2 usage, 3 refused, 4 SLM too small or the pool refused, 5 error.\n"
         "A GPU run needs ZE_AFFINITY_MASK and ONEAPI_DEVICE_SELECTOR=level_zero:... for the pinned cards and ~/octo-watch/PAUSE-DS, and it\n"
         "refuses when PEER or LI_REMOTE is set or when the visible devices are not --pci in order. No peer access, ever.\n";
}

bool valid_pci(const std::string &p) {  // dddd:bb:dd.f
  if (p.size() != 12 || p[4] != ':' || p[7] != ':' || p[10] != '.') return false;
  for (size_t i = 0; i < p.size(); ++i)
    if (i != 4 && i != 7 && i != 10 && !std::isxdigit(static_cast<unsigned char>(p[i]))) return false;
  return true;
}

int parse_args(int argc, char **argv, Options &o, std::string &err) {
  const char *h = std::getenv("HOME");
  const std::string home = h ? h : "";
  const std::string X = home + "/octoserver-tests/xenithium-upgrades";
  o.model = X + "/xen-ds41-data/full-xf4";
  o.golden = X + "/xen-ds41-data/golden-full40";
  o.host_tsv = X + "/xen-ds41-m5prep-e2e/gate/host-all.tsv";
  o.pause_file = home + "/octo-watch/PAUSE-DS";
  o.pci = default_pci();
  o.out_dir = ds_work_root() + "/run-" + stamp_utc();
  bool pci_set = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { err = a + " needs a value"; return ""; }
      return argv[++i];
    };
    if (a == "--dry-run") o.dry_run = true;
    else if (a == "--selftest") o.selftest = true;
    else if (a == "--forbid-in-place") o.forbid_in_place = true;
    else if (a == "--stages") o.stages = std::atoi(val().c_str());
    else if (a == "--tp") o.tp = std::atoi(val().c_str());
    else if (a == "--pci") { o.pci = split_csv(val()); pci_set = true; }
    else if (a == "--model") o.model = val();
    else if (a == "--golden") o.golden = val();
    else if (a == "--host-tsv") o.host_tsv = val();
    else if (a == "--experts") { o.experts = val(); o.experts_set = true; }
    else if (a == "--ctx") o.ctx = std::atoll(val().c_str());
    else if (a == "--slots") o.slots = std::atoi(val().c_str());
    else if (a == "--card-gib") o.card_gib = std::atof(val().c_str());
    else if (a == "--reserve-gib") o.reserve_gib = std::atof(val().c_str());
    else if (a == "--prompt") o.prompt = val();
    else if (a == "--tokens") o.tokens = std::atoi(val().c_str());
    else if (a == "--out") o.out_dir = val();
    else if (a == "--cpu-experts") {
      CpuExperts e;
      if (!parse_cpu_experts(val(), e, err)) return 2;
      o.cpu_experts = e;
    } else if (a == "--cpu-threads") o.cpu_threads = std::atoi(val().c_str());
    else if (a == "--host-tag") { o.host_tag = val(); o.host_tag_set = true; }
    else if (a == "--host-factor") o.host_factor = std::atof(val().c_str());
    else if (a == "--gate-floor") o.gate_floor = std::atof(val().c_str());
    else if (a == "--margin") o.margin_warn = std::atof(val().c_str());
    else if (a == "--pause-file") o.pause_file = val();
    else if (a == "--rows") o.rows = std::atoi(val().c_str());
    else if (a == "--host-gib") o.host_gib = std::atof(val().c_str());
    else if (a == "--pool-gib") o.pool_gib = std::atof(val().c_str());
    else if (a == "--fill-threads") o.fill_threads = std::atoi(val().c_str());
    else if (a == "--repeat") o.repeat = std::atoi(val().c_str());
    else if (a == "--teacher") o.teacher = val();
    else if (a == "--decode-taps") o.decode_taps = true;
    else if (a == "--profile") o.profile = true;
    else if (a == "--trace-picks") o.trace_picks = true;
    else if (a == "--ref-spread") o.ref_spread = val();
    else if (a == "--split") o.split = val();
    else if (a == "--cpu-promote") o.cpu_promote = std::atoi(val().c_str());
    else if (a == "--cpu-check") o.cpu_check = std::atoi(val().c_str());
    else if (a == "--cpu-promote-min") o.cpu_promote_min = std::atoi(val().c_str());
    else if (a == "--env") {
      const std::string kv = val();
      const bool ok_name = kv.rfind("XEN_DS41_", 0) == 0 || kv.rfind("DS41_TRUNK=", 0) == 0 || kv.rfind("UR_L0_", 0) == 0;  // c542: + Level Zero runtime knobs
      if (!ok_name || kv.find('=') == std::string::npos) {
        err = "--env takes XEN_DS41_NAME=VALUE, DS41_TRUNK=bf16|fp8 or UR_L0_NAME=VALUE (the ds41 switches and the Level Zero runtime knobs)";
        return 2;
      }
      o.env.push_back(kv);
    }
    else if (a == "--ref-spread-floor") o.ref_spread_floor = std::atof(val().c_str());
    else if (a == "--help" || a == "-h") { err = ""; return 2; }
    else err = "unknown argument " + a;
    if (!err.empty()) return 2;
  }
  r::ExpertFmt fmt;
  if (!r::parse_expert_fmt(o.experts, fmt)) { err = "--experts int4|xf4"; return 2; }
  if (!o.host_tag_set) o.host_tag = fmt == r::ExpertFmt::xf4 ? "/C/g1/fp4/mref" : "/C/g1/int4/mref";
  if (o.stages < 1 || o.stages > 8) { err = "--stages 1..8"; return 2; }
  if (o.tp < 1 || o.tp > 8) { err = "--tp 1..8"; return 2; }
  if (o.pci.empty()) { err = "--pci needs at least one BDF"; return 2; }
  for (const std::string &p : o.pci)
    if (!valid_pci(p)) { err = "--pci must look like 0000:8b:00.0 (got " + p + ")"; return 2; }
  {
    std::set<std::string> seen;
    for (const std::string &p : o.pci)
      if (!seen.insert(p).second) { err = "--pci repeats " + p + ": one card per stage, in stage order"; return 2; }
  }
  if (!pci_set) {  // the default group A order, truncated to --stages
    if (static_cast<size_t>(o.stages) > default_pci().size()) {
      err = "--stages " + std::to_string(o.stages) + " needs " + std::to_string(o.stages) + " cards, the default group A order has 4: pass --pci";
      return 2;
    }
    o.pci.resize(static_cast<size_t>(o.stages));
  } else if (o.pci.size() != static_cast<size_t>(o.stages)) {
    err = "--pci lists " + std::to_string(o.pci.size()) + " cards, --stages is " + std::to_string(o.stages) + " (one BDF per stage, in stage order)";
    return 2;
  }
  if (o.model.empty()) { err = "--model DIR"; return 2; }
  if (o.golden.empty()) { err = "--golden DIR"; return 2; }
  if (o.ctx < 2 || o.ctx > 8192) { err = "--ctx 2..8192"; return 2; }
  if (o.slots < 1 || o.slots > 64) { err = "--slots 1..64"; return 2; }
  if (!(o.card_gib > 0) || o.card_gib > 29.8) { err = "--card-gib 0..29.8"; return 2; }
  if (!(o.reserve_gib >= 0) || o.reserve_gib >= o.card_gib) { err = "--reserve-gib must be >= 0 and below --card-gib"; return 2; }
  if (o.tokens < 1 || o.tokens > 4096) { err = "--tokens 1..4096"; return 2; }
  if (o.cpu_threads < 1 || o.cpu_threads > 128) { err = "--cpu-threads 1..128"; return 2; }
  if (!(o.pool_gib > 0) || o.pool_gib > 400) { err = "--pool-gib 0..400 (the lazy pinned expert pool cap)"; return 2; }
  if (o.fill_threads < 1 || o.fill_threads > 16) { err = "--fill-threads 1..16 (octo rule)"; return 2; }
  if (o.repeat < 1 || o.repeat > 8) { err = "--repeat 1..8"; return 2; }
  if (o.rows < 1) { err = "--rows >= 1"; return 2; }
  if (o.host_factor <= 0) { err = "--host-factor > 0"; return 2; }
  if (!(o.gate_floor > 0) || o.gate_floor >= 1) { err = "--gate-floor 0..1"; return 2; }
  if (!(o.margin_warn >= 0) || o.margin_warn > 1) { err = "--margin 0..1"; return 2; }
  if (!(o.ref_spread_floor >= 0) || o.ref_spread_floor > 5) { err = "--ref-spread-floor 0..5"; return 2; }
  if (o.cpu_promote < 0 || o.cpu_promote > 64) { err = "--cpu-promote 0..64"; return 2; }
  if (o.prompt.empty()) { err = "--prompt p0.."; return 2; }
  if (o.pause_file.empty()) { err = "--pause-file FILE"; return 2; }
  o.out_dir = norm_path(o.out_dir);
  if (o.out_dir.empty() || o.out_dir[0] != '/') { err = "--out must be an absolute path (DS_WORK, never the root disk)"; return 2; }
  return 0;
}

// ---- the refusals -------------------------------------------------------------------------------------------------------------
Guard guard_env(const Options &o) {
  Guard g;
  const char *peer = std::getenv("PEER"), *li = std::getenv("LI_REMOTE");
  if (peer && *peer) { g.ok = false; g.why = "PEER is set (\"" + std::string(peer) + "\"): this runner never uses peer access"; return g; }
  if (li && *li) { g.ok = false; g.why = "LI_REMOTE is set (\"" + std::string(li) + "\"): a remote Level Zero device is not this card"; return g; }
  if (!fs::exists(o.pause_file)) { g.ok = false; g.why = o.pause_file + " is absent: the watchdog would restart DeepSeek on these cards"; return g; }
  const char *am = std::getenv("ZE_AFFINITY_MASK"), *ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
  if (!am || !*am) { g.ok = false; g.why = "ZE_AFFINITY_MASK is not set (pin the cards of the window, see windows/PLAN.md)"; return g; }
  if (!ds || std::string(ds).rfind("level_zero:", 0) != 0) { g.ok = false; g.why = "ONEAPI_DEVICE_SELECTOR must be level_zero:<index>, sycl-ls style"; return g; }
  const std::vector<std::string> idx = split_csv(am);
  const size_t want = static_cast<size_t>(o.stages) * static_cast<size_t>(o.tp);
  if (idx.size() != want) {
    g.ok = false;
    g.why = "ZE_AFFINITY_MASK has " + std::to_string(idx.size()) + " entries, --stages " + std::to_string(o.stages) + " x --tp " + std::to_string(o.tp) + " needs " + std::to_string(want);
    return g;
  }
  return g;  // the device twin compares the BDFs against the devices Level Zero reports, in order (m2_device.cpp:103-107)
}

// ---- golden ----------------------------------------------------------------------------------------------------------------------
namespace {
// the golden files of one prompt: <golden>/<prompt>/<file>.safetensors, or under a variant directory (fq1 / fq0)
std::vector<std::string> golden_candidates(const Options &o) {
  std::vector<std::string> out;
  static const char *files[] = {"prefill", "prefill_part", "decode0", "decode1", "decode2"};
  std::vector<std::string> dirs = {o.golden};
  std::error_code ec;
  if (fs::is_directory(o.golden, ec))
    for (const auto &e : fs::directory_iterator(o.golden, ec))
      if (e.is_directory()) dirs.push_back(e.path().string());
  for (const std::string &dir : dirs)
    for (const char *f : files) {
      const std::string p = dir + "/" + o.prompt + "/" + f + ".safetensors";
      if (fs::exists(p)) out.push_back(p);
    }
  const std::string flat = o.golden + "/" + o.prompt + ".safetensors";
  if (fs::exists(flat)) out.push_back(flat);
  return out;
}
}  // namespace

Golden load_golden(const Options &o) {
  Golden G;
  // (a) the per-layer taps of one forward call
  const std::vector<std::string> cands = golden_candidates(o);
  if (cands.empty()) G.why_st = "no <golden>/" + o.prompt + "/*.safetensors (the per-layer taps)";
  else {
    G.st_path = cands.front();
    try {
      e2e::St g = e2e::St::open(G.st_path);
      G.have_st = true;
      G.n_tokens = static_cast<int>(g.numel("embed/ids"));
      std::set<int> layers;
      for (const auto &kv : g.tensors()) {
        const std::string &n = kv.first;
        if (n.rfind("layers.", 0) == 0) {
          const size_t dot = n.find('.');
          const size_t slash = n.find('/', dot + 1);
          if (slash != std::string::npos) layers.insert(std::atoi(n.substr(dot + 1, slash - dot - 1).c_str()));
        }
      }
      for (int L : layers) G.layers.push_back(L);
      std::sort(G.layers.begin(), G.layers.end());
      for (const char *t : {"embed/ids", "final/hc_pre", "final/norm", "final/logits"})
        if (g.has(t)) G.tensors.push_back(t);
    } catch (const std::exception &e) {
      G.why_st = G.st_path + ": " + e.what();
      G.have_st = false;
    }
  }
  // (b) golden-full40: the top10 of the prompt (the greedy reference and its logit margin)
  std::vector<std::string> jsons;
  std::error_code ec;
  if (fs::is_directory(o.golden, ec))
    for (const auto &e : fs::directory_iterator(o.golden, ec))
      if (e.is_regular_file() && e.path().filename().string().rfind("full40", 0) == 0 && e.path().extension() == ".json") jsons.push_back(e.path().string());
  std::sort(jsons.begin(), jsons.end());
  for (const std::string &p : jsons) {  // the "lo" nibble run is the order the card uses, so it wins when both are present
    std::string txt;
    if (!read_file(p, txt)) continue;
    xenithium::json::Value v;
    std::string jerr;
    if (!xenithium::json::parse(txt, v, &jerr)) { G.why_json = p + ": " + jerr; continue; }
    const xenithium::json::Value *pr = v.get_object(o.prompt);
    if (!pr) { G.why_json = p + ": no prompt " + o.prompt; continue; }
    const xenithium::json::Value *t10 = pr->get_array("top10");
    if (!t10) { G.why_json = p + ": no top10 for " + o.prompt; continue; }
    G.have_json = true;
    G.json_path = p;
    G.top.clear();
    for (const xenithium::json::Value &e : t10->arr) {
      GoldenTop t;
      if (e.arr.size() >= 2 && e.arr[0].is_number() && e.arr[1].is_number()) {
        t.id = static_cast<int>(e.arr[0].num);
        t.logit = e.arr[1].num;
        if (e.arr.size() >= 3 && e.arr[2].is_string()) t.text = e.arr[2].str;
      }
      G.top.push_back(t);
    }
    if (p.find("-lo") != std::string::npos) break;
  }
  G.ok = G.have_st || G.have_json;
  if (!G.ok) G.why = G.why_st.empty() ? G.why_json : (G.why_json.empty() ? G.why_st : G.why_st + "; " + G.why_json);
  return G;
}

// ---- gates ---------------------------------------------------------------------------------------------------------------------------------
bool HostGates::has(const std::string &tag, const std::string &tensor) const { return rel.count({tag, tensor}) != 0; }
double HostGates::at(const std::string &tag, const std::string &tensor) const {
  auto it = rel.find({tag, tensor});
  return it == rel.end() ? 0.0 : it->second;
}
size_t HostGates::tags() const {
  std::set<std::string> s;
  for (const auto &kv : rel) s.insert(kv.first.first);
  return s.size();
}

std::string host_tag_for(const Options &o, const std::string &file) { return o.prompt + "/" + file + o.host_tag; }

bool load_host_gates(const std::string &path, HostGates &g, std::string &err) {
  HostGates h;
  h.path = path;
  std::ifstream f(path);
  if (!f) { err = "cannot read " + path; return false; }
  std::string line;
  bool header = true;
  size_t skipped = 0;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    if (header) {
      header = false;
      if (line.compare(0, 4, "tag\t") == 0) continue;  // the e2e report header
    }
    std::vector<std::string> c;
    size_t a = 0;
    while (a <= line.size()) {
      const size_t b = line.find('\t', a);
      c.push_back(line.substr(a, b == std::string::npos ? std::string::npos : b - a));
      if (b == std::string::npos) break;
      a = b + 1;
    }
    if (c.size() < 6) { ++skipped; continue; }
    const double x = std::atof(c[5].c_str());  // rel_l2 is the 6th column of an e2e report
    if (!h.rel.count({c[0], c[1]})) h.rel.emplace(std::make_pair(c[0], c[1]), x);
    ++h.rows;
  }
  h.loaded = true;
  g = h;
  if (skipped) err = std::to_string(skipped) + " short lines skipped in " + path;
  return true;
}

double gate_of(bool have_host, double host_rel_l2, double host_factor, double gate_floor) {
  if (!have_host) return -1;  // no host row: information only, it never fails a run (m2's limit < 0)
  return std::max(host_factor * host_rel_l2, gate_floor);
}

// ---- report --------------------------------------------------------------------------------------------------------------------------
std::string report_path(const std::string &out_dir) { return out_dir + "/m3-report.tsv"; }

int write_report(const std::string &out_dir, const std::vector<TapRow> &rows, int &pass, int &fail, int &info, std::string &err) {
  pass = fail = info = 0;
  std::error_code ec;
  fs::create_directories(out_dir, ec);
  if (ec) { err = "cannot create " + out_dir + ": " + ec.message(); return 5; }
  const std::string p = report_path(out_dir);
  std::FILE *f = std::fopen(p.c_str(), "w");
  if (!f) { err = "cannot write " + p; return 5; }
  std::fprintf(f, "layer\tname\trel_l2\tgate\tpass\n");
  for (const TapRow &t : rows) {
    std::fprintf(f, "%d\t%s\t%.6g\t%.6g\t%d\n", t.layer, t.name.c_str(), t.rel_l2, t.gate, t.pass ? 1 : 0);
    if (t.gate < 0) ++info;
    else if (t.pass) ++pass;
    else ++fail;
  }
  std::fclose(f);
  return 0;
}

int token_verdict(bool equal, double golden_margin, double warn_margin) {
  if (equal) return 0;
  return golden_margin <= warn_margin ? 1 : 2;  // a near-tie flip is expected (w3 saw one); a wide-margin miss is a real divergence
}

// ---- dry run -----------------------------------------------------------------------------------------------------------------------
int dry_run(const Options &o) {
  Checks ck;
  std::printf("xenithium-ds41-m3 --dry-run: the host twin. Nothing below opens Level Zero or SYCL (device build: %s)\n", device_build() ? "linked, not used" : "no device code in this binary");
  std::printf("stages    %d x tp %d, cards in stage order: ", o.stages, o.tp);
  for (const std::string &p : o.pci) std::printf("%s ", p.c_str());
  std::printf("\nmodel     %s\n", o.model.c_str());
  std::printf("golden    %s\n", o.golden.c_str());
  std::printf("host tsv  %s\n", o.host_tsv.c_str());
  std::printf("experts   %s, host tag %s, ctx %lld, slots %d, card %.1f GiB (reserve %.1f), forbid-in-place %s\n", o.experts.c_str(), o.host_tag.c_str(),
              static_cast<long long>(o.ctx), o.slots, o.card_gib, o.reserve_gib, o.forbid_in_place ? "ON (a miss with no free slot is exit 4)" : "off");
  std::printf("prompt    %s, %d greedy tokens, warn margin %.2g\n", o.prompt.c_str(), o.tokens, o.margin_warn);
  std::printf("cpu       experts %s, %d threads\n", cpu_experts_name(o.cpu_experts), o.cpu_threads);
  std::printf("out       %s (DS_WORK %s)\n", o.out_dir.c_str(), ds_work_root().c_str());

  std::printf("\n[1] environment and refusals (a real run exits 3 on any of these; a dry run opens nothing)\n");
  const char *peer = std::getenv("PEER"), *li = std::getenv("LI_REMOTE"), *am = std::getenv("ZE_AFFINITY_MASK"), *ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
  std::printf("  PEER=%s LI_REMOTE=%s ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s\n", peer && *peer ? peer : "(unset)", li && *li ? li : "(unset)", am ? am : "(unset)", ds ? ds : "(unset)");
  std::printf("  PAUSE-DS %s: %s\n", o.pause_file.c_str(), fs::exists(o.pause_file) ? "present" : "absent");
  const Guard g = guard_env(o);
  std::printf("  guard_env: %s%s\n", g.ok ? "would pass" : "would REFUSE", g.ok ? "" : (": " + g.why).c_str());
  ck.check(true, "device section skipped (dry run): a GPU run refuses on the lines above and then compares the BDFs against the visible devices");

  d::Config c;
  bool have_cfg = false;
  try {
    c = d::Config::parse(xenithium::model::ModelConfig::load(o.model));
    have_cfg = true;
  } catch (const std::exception &e) {
    ck.check(false, std::string("model config: ") + e.what());
  }
  if (have_cfg) {
    std::printf("\n[2] model files\n");
    ck.check(c.hidden == 5120 && c.vocab == 129280 && c.hc_mult == 4,
             "config: hidden 5120, vocab 129280, hc_mult 4 (got " + std::to_string(c.hidden) + ", " + std::to_string(c.vocab) + ", " + std::to_string(c.hc_mult) + ")");
    ck.check(c.layers == 40, "config: 40 backbone layers (got " + std::to_string(c.layers) + "), " + std::to_string(c.mtp_layers) + " MTP");
    r::ExpertFmt fmt;
    r::parse_expert_fmt(o.experts, fmt);
    int missing = 0;
    uint64_t total = 0;
    for (int L = 0; L < c.layers; ++L) {
      char nm[64];
      std::snprintf(nm, sizeof nm, "trunk-L%02d.safetensors", L);
      const uint64_t s1 = file_size(o.model + "/" + nm);
      total += s1;
      if (!s1) ++missing;
      std::snprintf(nm, sizeof nm, "%s-L%02d.safetensors", fmt == r::ExpertFmt::xf4 ? "experts-xf4" : "experts", L);
      const uint64_t s2 = file_size(o.model + "/" + nm);
      total += s2;
      if (!s2) ++missing;
    }
    const uint64_t top = file_size(o.model + "/top.safetensors");
    total += top;
    if (!top) ++missing;
    char gi[32];
    std::snprintf(gi, sizeof gi, "%.6g", static_cast<double>(total) / 1073741824.0);
    ck.check(missing == 0, std::to_string(2 * c.layers + 1) + " model files (trunk + " + o.experts + " experts of all 40 layers + top): " +
                               (missing ? std::to_string(missing) + " MISSING" : "all present") + ", about " + gi + " GiB");
    ck.check(file_size(o.model + "/config.json") > 0 && file_size(o.model + "/tokenizer.json") > 0, "config.json and tokenizer.json in the model dir");
  }

  std::printf("\n[3] plan (the xenithium-ds41-pipe --plan numbers: --stages %d --tp %d --ctx %lld --slots %d --card-gib %.1f --experts %s)\n", o.stages, o.tp,
              static_cast<long long>(o.ctx), o.slots, o.card_gib, o.experts.c_str());
  if (have_cfg) {
    try {
      r::PipePlanOptions po;
      po.pipe.stages = o.stages;
      po.pipe.tp = o.tp;
      po.ctx = o.ctx;
      po.slots = o.slots;
      po.rows = o.rows;
      po.card_gib = o.card_gib;
      po.reserve_gib = o.reserve_gib;
      po.host_gib = o.host_gib;
      r::parse_expert_fmt(o.experts, po.experts);
      for (const std::string &p : o.pci) po.card_names.push_back(p.substr(5, 2));
      const r::PipePlan plan = r::make_pipe_plan(c, po);
      std::fputs(r::format_pipe_plan(plan).c_str(), stdout);
      std::fputc('\n', stdout);
      ck.check(plan.fits, "the plan fits: every card has room and the pinned host pool fits in " + std::to_string(o.host_gib).substr(0, 5) + " GiB");
      ck.check(plan.stages.stages.size() == static_cast<size_t>(o.stages),
               std::to_string(plan.stages.stages.size()) + " stages planned, --stages is " + std::to_string(o.stages));
    } catch (const std::exception &e) {
      ck.check(false, std::string("plan: ") + e.what());
    }
  } else {
    ck.check(false, "no plan: the model config did not load");
  }

  std::printf("\n[4] golden files\n");
  const Golden G = load_golden(o);
  if (G.have_st) {
    char n[16];
    std::snprintf(n, sizeof n, "%d", G.n_tokens);
    ck.check(true, G.st_path + ": " + n + " tokens, taps of " + std::to_string(G.layers.size()) + " layers (" +
                       (G.layers.empty() ? std::string("-") : std::to_string(G.layers.front()) + ".." + std::to_string(G.layers.back())) + "), " +
                       std::to_string(G.tensors.size()) + " of the 4 compared tensors present");
  } else {
    ck.check(false, "no per-layer golden: " + G.why_st);
  }
  if (G.have_json) {
    const double margin = G.top.size() >= 2 ? G.top[0].logit - G.top[1].logit : 0;
    char m[32];
    std::snprintf(m, sizeof m, "%.6g", margin);
    ck.check(!G.top.empty(), G.json_path + ": top10 of " + o.prompt + ", golden token " + std::to_string(G.top.empty() ? -1 : G.top[0].id) + " (" +
                                 (G.top.empty() ? std::string("-") : G.top[0].text) + "), margin " + m +
                                 (margin <= o.margin_warn ? " (inside the warn margin: a flip here is a WARN)" : " (above the warn margin: a flip here is a FAIL)"));
  } else {
    ck.check(false, "no golden top10: " + G.why_json);
  }
  if (!G.ok) ck.check(false, "golden: " + G.why);

  std::printf("\n[5] gates (host-all.tsv: gate = max(%.1f x host error, %.1g))\n", o.host_factor, o.gate_floor);
  if (o.host_tsv.empty()) {
    ck.check(false, "--host-tsv is empty: every tap would be information only");
  } else {
    HostGates hg;
    std::string err;
    if (!load_host_gates(o.host_tsv, hg, err)) {
      ck.check(false, err);
    } else {
      const std::string tag = host_tag_for(o, "prefill");
      size_t in_tag = 0, nonzero = 0;
      double worst = 0;
      std::string worst_name;
      for (const auto &kv : hg.rel) {
        if (kv.second > 0) ++nonzero;
        if (kv.first.first == tag) {
          ++in_tag;
          if (kv.second > worst) { worst = kv.second; worst_name = kv.first.second; }
        }
      }
      ck.check(in_tag > 0, tag + ": " + std::to_string(in_tag) + " host rows of " + std::to_string(hg.rows) + " (" + std::to_string(hg.tags()) + " tags, " +
                               std::to_string(nonzero) + " with a non-zero host error)");
      char w[32], gw[32];
      std::snprintf(w, sizeof w, "%.3g", worst);
      std::snprintf(gw, sizeof gw, "%.3g", o.host_factor * worst);
      std::printf("  worst host error of that call: %s (%s) -> its gate is %s\n", w, worst_name.c_str(), gw);
      ck.check(worst > 0, "the host rows carry a real error (a gate of exactly " + std::to_string(o.gate_floor) + " everywhere would mean the host run did nothing)");
    }
  }

  std::printf("\n[6] output directory (a run writes here; the root disk is 90 %% full)\n");
  const std::string root = ds_work_root();
  const bool ok_out = under_root(o.out_dir, root);
  std::printf("  DS_WORK %s, out %s: %s\n", root.c_str(), o.out_dir.c_str(), ok_out ? "under DS_WORK" : "NOT under DS_WORK");
  ck.check(ok_out, "the run's output is under DS_WORK (a real run refuses otherwise, exit 3; a dry run writes nothing)");

  std::printf("\n[7] what a GPU run does, in order\n");
  std::printf("  S0 the refusals of [1], then the devices Level Zero reports must be --pci in stage order, and the card's local memory must hold the\n"
              "     attention core's SLM tile (else exit 4)\n");
  std::printf("  S1 upload: the stage's trunk + experts (%s) through the budgeted allocator (a heartbeat line every 15 s), the cold experts pinned in host RAM%s\n",
              o.experts.c_str(), o.forbid_in_place ? ", in-place host reads forbidden" : "");
  std::printf("  S2 the forward over %d stages, every tap compared as it arrives against the golden and gated by the host run of the same call\n", o.stages);
  std::printf("  S3 %d greedy tokens vs the golden top10 (a miss at a margin <= %.2g is a WARN, above it a FAIL), then %s and the exit code\n", o.tokens,
              o.margin_warn, report_path(o.out_dir).c_str());
  std::printf("  exit 0 only when every gated row and every greedy token passes\n");

  std::printf("\ndry-run: %d ok, %d bad -> %s\n", ck.ok, ck.bad, ck.bad ? "NOT READY" : "READY (host side)");
  std::fflush(stdout);
  return ck.bad ? 1 : 0;
}

// ---- self test ---------------------------------------------------------------------------------------------------------------------
// WEAK: the build sub-task may add its own selftest translation unit and override this one without a duplicate symbol.
__attribute__((weak)) int selftest() {
  Checks ck;
  const fs::path tmp = fs::temp_directory_path() / ("ds41-m3-selftest-" + std::to_string(static_cast<unsigned>(::getpid())));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);
  auto put = [&](const std::string &name, const std::string &text) {
    std::ofstream f(tmp / name, std::ios::binary);
    f << text;
  };
  // a host-all.tsv of the shape the m5prep gate writes
  put("host-all.tsv",
      "tag\ttensor\tn\tmax_abs\tmean_abs\trel_l2\tcosine\tn_diff\tnonfinite_mismatch\tgate\tpass\n"
      "p0/prefill/C/g1/fp4/mref\tembed/out\t10\t0\t0\t0\t1.00000000\t0\t0\t1e-09\t1\n"
      "p0/prefill/C/g1/fp4/mref\tlayers.0/out_h\t10\t0.1\t0.01\t0.004\t0.99900000\t3\t0\t0.012\t1\n"
      "p0/prefill/C/g1/fp4/mref\tlayers.2/out_h\t10\t0.5\t0.05\t0.02\t0.99000000\t9\t0\t0.06\t1\n"
      "p0/decode0/C/g1/fp4/mref\tlayers.0/out_h\t2\t0.2\t0.02\t0.01\t0.99900000\t1\t0\t0.03\t1\n");
  put("full40-lo.json", "{\"p0\":{\"prompt\":[{\"role\":\"user\",\"content\":\"x\"}],\"top10\":[[51119,39.717,\"Paris\"],[671,25.24,\"The\"],[51725,23.8,\"France\"]]}}");
  // a golden safetensors of one forward call: 2 tokens, taps of layers 0 and 2, the final logits
  {
    struct T { const char *name; const char *dt; int64_t n; int bytes; };
    const T ts[] = {{"embed/ids", "I64", 2, 16}, {"layers.0/out_h", "F32", 2, 8}, {"layers.2/out_h", "F32", 2, 8}, {"final/logits", "F32", 2, 8}};
    std::string hdr = "{";
    int64_t off = 0, total = 0;
    for (const T &t : ts) {
      if (off) hdr += ",";
      hdr += std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dt + "\",\"shape\":[2],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes) + "]}";
      off += t.bytes;
      total += t.bytes;
    }
    hdr += "}";
    const uint64_t hn = hdr.size();
    std::string file;
    char b[8];
    std::memcpy(b, &hn, 8);
    file.append(b, 8);
    file += hdr;
    file += std::string(static_cast<size_t>(total), 'x');
    std::ofstream f(tmp / "golden.safetensors", std::ios::binary);
    f << file;
    f.close();  // before the copy below: an unflushed ofstream would copy a short file
    fs::create_directories(tmp / "p0", ec);
    fs::copy_file(tmp / "golden.safetensors", tmp / "p0" / "prefill.safetensors", fs::copy_options::overwrite_existing, ec);
  }

  // ---- 1. parsing and the defaults ---------------------------------------------------------------
  {
    std::vector<std::string> s = {"m3", "--stages", "1", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv"};
    std::vector<char *> av;
    for (auto &x : s) av.push_back(const_cast<char *>(x.c_str()));
    Options o;
    std::string err;
    ck.check(parse_args(static_cast<int>(av.size()), av.data(), o, err) == 0 && err.empty(), "defaults parse (--stages 1)");
    ck.check(o.tp == 1 && o.ctx == 2047 && o.slots == 1 && o.card_gib == 28.3 && o.prompt == "p0" && o.tokens == 8, "defaults: tp 1, ctx 2047, slots 1, card-gib 28.3, prompt p0, tokens 8");
    ck.check(o.cpu_experts == CpuExperts::Auto && o.cpu_threads == 24, "revision-9 defaults: --cpu-experts auto, --cpu-threads 24");
    ck.check(o.experts == "xf4" && o.host_tag == "/C/g1/fp4/mref", "--experts xf4 by default, host tag /C/g1/fp4/mref");
    ck.check(o.pci.size() == 1 && o.pci[0] == "0000:8b:00.0", "the default card of stage 0 is group A's 8b");
    ck.check(under_root(o.out_dir, ds_work_root()), "the default --out is under DS_WORK");
  }
  {
    std::vector<std::string> s = {"m3",   "--stages",         "4",                                       "--tp",         "1",
                                  "--pci", "0000:8b:00.0,0000:8f:00.0,0000:87:00.0,0000:83:00.0", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv",
                                  "--forbid-in-place", "--cpu-experts", "avx2", "--cpu-threads", "32", "--ctx", "2047", "--slots", "1", "--card-gib", "28.3",
                                  "--prompt", "p0", "--tokens", "8", "--out", "/mnt/kvssd/ds41/windows/run-x", "--dry-run"};
    std::vector<char *> av;
    for (auto &x : s) av.push_back(const_cast<char *>(x.c_str()));
    Options o;
    std::string err;
    ck.check(parse_args(static_cast<int>(av.size()), av.data(), o, err) == 0 && err.empty(), "the window's own argument line parses");
    ck.check(o.pci.size() == 4 && o.pci[3] == "0000:83:00.0", "--pci keeps the stage order (the last card is 83)");
    ck.check(o.forbid_in_place && o.cpu_experts == CpuExperts::Avx2 && o.cpu_threads == 32, "--forbid-in-place, --cpu-experts avx2, --cpu-threads 32");
    ck.check(o.dry_run, "--dry-run");
  }
  {
    struct Bad { const char *what; std::vector<std::string> argv; };
    const std::vector<Bad> bad = {
        {"an unknown flag", {"m3", "--nope"}},
        {"--stages 0", {"m3", "--stages", "0"}},
        {"--stages 9", {"m3", "--stages", "9"}},
        {"--cpu-experts sse", {"m3", "--cpu-experts", "sse"}},
        {"--cpu-threads 0", {"m3", "--cpu-threads", "0"}},
        {"--ctx 1", {"m3", "--ctx", "1"}},
        {"--tokens 0", {"m3", "--tokens", "0"}},
        {"--card-gib 0", {"m3", "--card-gib", "0"}},
        {"a bad BDF", {"m3", "--pci", "8b"}},
        {"--stages 2 with one card", {"m3", "--stages", "2", "--pci", "0000:8b:00.0"}},
        {"--stages 2 with the same card twice", {"m3", "--stages", "2", "--pci", "0000:8b:00.0,0000:8b:00.0"}},
        {"--experts int9", {"m3", "--experts", "int9"}},
        {"a relative --out", {"m3", "--out", "out/x"}},
    };
    for (const Bad &b : bad) {
      std::vector<char *> av;
      for (const std::string &x : b.argv) av.push_back(const_cast<char *>(x.c_str()));
      Options o;
      std::string err;
      ck.check(parse_args(static_cast<int>(av.size()), av.data(), o, err) == 2 && !err.empty(), std::string("usage error 2 on ") + b.what);
    }
    std::vector<std::string> s = {"m3", "--help"};
    std::vector<char *> av;
    for (auto &x : s) av.push_back(const_cast<char *>(x.c_str()));
    Options o;
    std::string err;
    ck.check(parse_args(2, av.data(), o, err) == 2 && err.empty(), "--help: 2 with no error text");
    const std::string u = usage_text();
    ck.check(u.find("--stages") != std::string::npos && u.find("--golden") != std::string::npos && u.find("--forbid-in-place") != std::string::npos &&
                 u.find("--cpu-experts") != std::string::npos,
             "usage_text names the four flags windows/ds-windows.sh greps for");
    // Regression (pass 2): the summary line must state the twin's real default (300), not ds41-pipe's 250 — a run priced at 250 would report DOES NOT FIT.
    ck.check(u.find("[--host-gib 300]") != std::string::npos && u.find("[--host-gib 250]") == std::string::npos,
             "usage_text states the real --host-gib default (300, what the window requires free; the pipe default 250 does not fit the one-card pool)");
  }
  // ---- 2. the refusals ---------------------------------------------------------------------------
  {
    put("PAUSE-DS", "");
    std::vector<std::string> s = {"m3", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv", "--pause-file", (tmp / "PAUSE-DS").string()};
    std::vector<char *> av;
    for (auto &x : s) av.push_back(const_cast<char *>(x.c_str()));
    Options o;
    std::string err;
    parse_args(static_cast<int>(av.size()), av.data(), o, err);
    const char *saved_peer = std::getenv("PEER"), *saved_li = std::getenv("LI_REMOTE"), *saved_am = std::getenv("ZE_AFFINITY_MASK"), *saved_ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
    auto restore = [&] {
      auto set = [](const char *k, const char *v) { if (!v) ::unsetenv(k); else ::setenv(k, v, 1); };
      set("PEER", saved_peer);
      set("LI_REMOTE", saved_li);
      set("ZE_AFFINITY_MASK", saved_am);
      set("ONEAPI_DEVICE_SELECTOR", saved_ds);
    };
    ::unsetenv("PEER");
    ::unsetenv("LI_REMOTE");
    ::setenv("ZE_AFFINITY_MASK", "6", 1);
    ::setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:*", 1);
    o.pause_file = (tmp / "MISSING-PAUSE-DS").string();
    ck.check(!guard_env(o).ok && guard_env(o).why.find("PAUSE-DS") != std::string::npos, "refusal: PAUSE-DS absent");
    o.pause_file = (tmp / "PAUSE-DS").string();
    ck.check(guard_env(o).ok, "the guard passes when the pause file, the ZE env and --pci all agree");
    ::setenv("PEER", "1", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("PEER") != std::string::npos, "refusal: PEER is set");
    ::unsetenv("PEER");
    ::setenv("LI_REMOTE", "1", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("LI_REMOTE") != std::string::npos, "refusal: LI_REMOTE is set");
    ::unsetenv("LI_REMOTE");
    ::unsetenv("ZE_AFFINITY_MASK");
    ck.check(!guard_env(o).ok && guard_env(o).why.find("ZE_AFFINITY_MASK") != std::string::npos, "refusal: ZE_AFFINITY_MASK unset");
    ::setenv("ZE_AFFINITY_MASK", "6", 1);
    ::setenv("ONEAPI_DEVICE_SELECTOR", "opencl:0", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("ONEAPI") != std::string::npos, "refusal: ONEAPI_DEVICE_SELECTOR is not level_zero:");
    ::setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:*", 1);
    ::setenv("ZE_AFFINITY_MASK", "6,7", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("entries") != std::string::npos, "refusal: the mask does not match --stages x --tp");
    ::setenv("ZE_AFFINITY_MASK", "6", 1);
    restore();
    ck.check(valid_pci("0000:8b:00.0") && !valid_pci("8b:00.0") && !valid_pci("0000:8b:0g.0"), "valid_pci accepts dddd:bb:dd.f and nothing else");
  }
  // ---- 3. the gate math --------------------------------------------------------------------------
  {
    ck.check(gate_of(true, 1e-4, 3.0, 1e-3) == 1e-3, "gate: the floor wins when 3 x host error is below it");
    ck.check(std::fabs(gate_of(true, 4e-3, 3.0, 1e-3) - 1.2e-2) < 1e-12, "gate: max(3 x 4e-3, 1e-3) = 1.2e-2");
    ck.check(gate_of(false, 0, 3.0, 1e-3) < 0, "gate: a tap with no host row is -1 (information only, it never fails a run)");
    HostGates hg;
    std::string err;
    ck.check(load_host_gates((tmp / "host-all.tsv").string(), hg, err) && hg.rows == 4, "host-all.tsv loads (4 rows)");
    ck.check(hg.has("p0/prefill/C/g1/fp4/mref", "layers.0/out_h") && std::fabs(hg.at("p0/prefill/C/g1/fp4/mref", "layers.0/out_h") - 0.004) < 1e-12, "the host rel_l2 of one tap is read");
    ck.check(!hg.has("p0/prefill/C/g1/fp4/mref", "layers.31/out_h"), "a tap the host run did not emit is absent");
    Options o;
    std::string e2;
    std::vector<std::string> s = {"m3", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv"};
    std::vector<char *> av;
    for (auto &x : s) av.push_back(const_cast<char *>(x.c_str()));
    parse_args(static_cast<int>(av.size()), av.data(), o, e2);
    ck.check(host_tag_for(o, "prefill") == "p0/prefill/C/g1/fp4/mref", "the host tag of a tap is <prompt>/<file>/C/g1/fp4/mref");
    ck.check(host_tag_for(o, "decode0") == "p0/decode0/C/g1/fp4/mref", "the tag follows the run (decode0)");
    o.experts = "int4";
    o.host_tag = "/C/g1/int4/mref";
    ck.check(host_tag_for(o, "prefill") == "p0/prefill/C/g1/int4/mref", "the int4 host tag is /C/g1/int4/mref");
  }
  // ---- 4. the report writer, and a mutation that must be caught --------------------------------
  {
    std::vector<TapRow> rows = {
        {0, "layers.0/out_h", 0.004, gate_of(true, 0.004, 3.0, 1e-3), true, true, 0.004},
        {2, "layers.2/out_h", 0.07, gate_of(true, 0.02, 3.0, 1e-3), false, true, 0.02},
        {31, "layers.31/out_h", 0.5, gate_of(false, 0, 3.0, 1e-3), true, false, 0},
        {-1, "final/logits", 0.0005, gate_of(true, 1e-4, 3.0, 1e-3), true, true, 1e-4},
    };
    int pass = -1, fail = -1, info = -1;
    std::string err;
    const std::string out = (tmp / "out").string();
    ck.check(write_report(out, rows, pass, fail, info, err) == 0 && err.empty(), "write_report writes " + report_path(out));
    std::string txt;
    ck.check(read_file(report_path(out), txt), "the report can be read back");
    ck.check(txt.rfind("layer\tname\trel_l2\tgate\tpass\n", 0) == 0, "the report header is layer, name, rel_l2, gate, pass");
    ck.check(txt.find("2\tlayers.2/out_h\t0.07\t0.06\t0\n") != std::string::npos, "the gated row of layer 2 carries its gate and pass 0");
    ck.check(txt.find("31\tlayers.31/out_h\t0.5\t-1\t1\n") != std::string::npos, "a row with no host row keeps gate -1 and cannot fail");
    ck.check(pass == 2 && fail == 1 && info == 1, "the counts: 2 gated passes, 1 gated fail, 1 information row (got " + std::to_string(pass) + "/" + std::to_string(fail) +
                                                     "/" + std::to_string(info) + ")");
    // mutation: push final/logits from 5e-4 (gate 1e-3, passes) to 2e-3 (above the gate) and the verdict must flip
    std::vector<TapRow> mut = rows;
    mut[3].rel_l2 = 0.002;
    mut[3].pass = mut[3].rel_l2 <= mut[3].gate;
    int p2 = 0, f2 = 0, i2 = 0;
    std::string e3;
    write_report((tmp / "out2").string(), mut, p2, f2, i2, e3);
    ck.check(p2 == 1 && f2 == 2 && i2 == 1, "a perturbed rel_l2 above the gate flips pass (the gate is not decorative): now " + std::to_string(p2) + "/" + std::to_string(f2) +
                                                "/" + std::to_string(i2));
  }
  // ---- 5. the golden loader and the token verdict ------------------------------------------------
  {
    std::vector<std::string> s = {"m3", "--golden", tmp.string(), "--model", "/m", "--host-tsv", "/h.tsv"};
    std::vector<char *> av;
    for (auto &x : s) av.push_back(const_cast<char *>(x.c_str()));
    Options o;
    std::string err;
    parse_args(static_cast<int>(av.size()), av.data(), o, err);
    const Golden G = load_golden(o);
    ck.check(G.have_st && G.n_tokens == 2, std::string("the golden safetensors loads (2 tokens)") + (G.have_st ? "" : ": " + G.why_st));
    ck.check(G.layers.size() == 2 && G.layers[0] == 0 && G.layers[1] == 2, std::string("the layers of the golden taps are 0 and 2") + (G.have_st ? "" : ": " + G.why_st));
    ck.check(G.have_json && G.top.size() == 3 && G.top[0].id == 51119, "golden-full40 gives the top10 (token 51119 first)");
    const double margin = G.top.size() >= 2 ? G.top[0].logit - G.top[1].logit : 0;
    ck.check(margin > 14 && margin < 15, "the golden margin of p0 is 14.48 (a flip there is a FAIL, not a WARN)");
    ck.check(token_verdict(true, margin, 0.05) == 0 && token_verdict(false, 0.01, 0.05) == 1 && token_verdict(false, margin, 0.05) == 2,
             "token verdict: equal 0, a miss inside the warn margin 1, a miss above it 2");
    Options bad = o;
    bad.prompt = "p9";
    ck.check(!load_golden(bad).ok, "a prompt with no golden file is not ready");
  }
  // ---- 6. the output directory rule ----------------------------------------------------------------
  {
    ck.check(under_root("/mnt/kvssd/ds41/windows/run-x/m3a", "/mnt/kvssd/ds41/windows"), "a path under DS_WORK is allowed");
    ck.check(!under_root("/tmp/x", "/mnt/kvssd/ds41/windows") && !under_root("/", "/mnt/kvssd/ds41/windows"), "a path on the root disk is not");
    ck.check(!under_root("", "/mnt/kvssd/ds41/windows"), "an empty --out is not");
  }

  fs::remove_all(tmp, ec);
  std::printf("ds41-m3 host selftest: %d passed, %d failed\n", ck.ok, ck.bad);
  return ck.bad ? 1 : 0;
}

}  // namespace m3
