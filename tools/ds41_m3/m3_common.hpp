// Xenithium · ds41 M3 whole-model runner (tools/ds41_m3): shared declarations. HOST code only (no SYCL, no Level Zero): everything here is
// also compiled into the host twin that has no device code at all. The device part is m3_device.cpp (the ONLY place a card is opened);
// m3_nodevice.cpp is the host-only build's stand-in. The window script (windows/ds-windows.sh) is the CLI contract: it calls the host twin
// with `--dry-run --stages N --tp 1 --card-gib 28.3 --experts xf4 --ctx 2047 --slots 1 --forbid-in-place --model DIR --golden DIR
// --host-tsv FILE` and requires exit 0 plus a last line containing "-> READY", and it greps --help for --stages / --golden /
// --forbid-in-place / --cpu-experts.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT, see NOTICE.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace m3 {

// ---- CPU experts (ds-12 / ds-13): the window script passes --cpu-experts and --cpu-threads on every m3 window ---------------
enum class CpuExperts { Off, Auto, Avx2 };
const char *cpu_experts_name(CpuExperts e);
bool parse_cpu_experts(const std::string &s, CpuExperts &e, std::string &err);

struct Options {
  int stages = 1;                           // pipeline stages; the layers of every stage run on one card group
  int tp = 1;                               // cards per stage (the window uses 1)
  std::vector<std::string> pci;             // stage order: pci[i] is the card of stage i (default: group A 8b 8f 87 83)
  std::string model;                        // the converted whole model (full-xf4: config.json, trunk-Lxx, experts-xf4-Lxx, top)
  std::string golden;                       // golden-full40 (top10 per prompt) and/or golden/<variant>/<prompt>/*.safetensors
  std::string host_tsv;                     // host-all.tsv: the host run of the same call, one row per tap
  std::string experts = "xf4";
  int64_t ctx = 2047;
  int slots = 1;
  double card_gib = 28.3;                   // 29.8 usable - 1.5 reserve
  double reserve_gib = 1.5;
  bool forbid_in_place = false;             // the expert pool must never read host RAM in place (InPlaceForbidden -> exit 4)
  std::string prompt = "p0";
  int tokens = 8;                           // greedy tokens compared with the golden
  std::string out_dir;                      // default $DS_WORK (or /mnt/kvssd/ds41/windows) + /run-<UTC stamp>: never the root disk
  CpuExperts cpu_experts = CpuExperts::Auto;
  int cpu_threads = 24;
  bool dry_run = false, selftest = false;
  std::string pause_file;                   // default $HOME/octo-watch/PAUSE-DS (read only, never written)
  std::string host_tag = "/C/g1/fp4/mref";  // the tag suffix of the host row of one tap in host-all.tsv (int4 experts -> /C/g1/int4/mref)
  bool host_tag_set = false;
  double host_factor = 3.0;                 // gate = max(host_factor x host error, gate_floor)
  double gate_floor = 1e-3;                 // never gate tighter than this
  double margin_warn = 0.05;                // a greedy miss at a golden logit margin <= this is WARN, above it FAIL
  int rows = 2048;                          // prefill chunk size of the plan
  double host_gib = 300.0;                  // RAM the plan prices the pinned cold-expert pool against: what the window requires free (ds41-pipe defaults to 250)
  double pool_gib = 96.0;                   // c537: cap of the LAZY pinned host pool, all stages together (experts are read on their first pick)
  int fill_threads = 12;                    // c537: threads that read + repack experts into the pool (octo rule: at most 16)
  int repeat = 1;                           // c537: run the prompt list this many times (pass 2+ = experts already in the pinned pool)
  std::string teacher;                      // c537: diagnostic: dir of ds41_full40_taps.py outputs; every non-first stage's PREFILL input is the
                                            // reference state (out_h + pre_mix of the layer before it) instead of the previous card's hand-off
  bool experts_set = false;
  bool decode_taps = false;                 // c542: the per-layer taps (a host copy + queue wait each, ~240 a token) also on decode steps (default:
                                            // prefill only; decode steps then run without any added sync, which is the real speed)
  bool profile = false;                     // c542: the LAST --repeat pass runs its decode steps with the phase profiler (waits at every phase)
  bool trace_picks = false;                 // c542: write every call's router picks per layer to <out>/m3-picks.tsv (cache-policy studies)
  double ref_spread_floor = 0.0;            // c542: margin rule; spread of the reference used when a prompt has none in the spread file
  std::vector<std::string> env;             // c542: --env XEN_DS41_X=V (repeatable): set before any device code reads its switch (A/B in a window)
  int cpu_check = 0;                        // c542: diagnostic: recompute the first N CPU-served experts on the card and compare the bits
  int cpu_promote_min = 2;                  // c542: promote an expert only on its K-th CPU-served miss (1 = every miss)
  int cpu_promote = 0;                      // c542: with --cpu-experts: at most this many slab promotions in flight per stage (0 = none, the
                                            // default: on one card promotion made the CPU experts slower than the misses it saved)
  std::string split;                        // c542: explicit stage layers, e.g. 0-7,8-19,20-31,32-39 (a stage may start at an index-source
                                            // layer inside 20..39: the side hand-off copies layer 20's kv rows + candidate carry to it)
  std::string ref_spread;                   // c542: the reference's own top1-top2 margin spread per prompt (tsv); default <golden>/ref-spread.tsv
};

// group A stage order of windows/ds-windows.sh (win_cards m3c: 8b 8f 87 83), as PCI BDFs
std::vector<std::string> default_pci();
std::string ds_work_root();  // $DS_WORK or /mnt/kvssd/ds41/windows
// true when `p` is under `root` (a run may only write there: the root disk is 90 % full)
bool under_root(const std::string &p, const std::string &root);

// 0 ok, 2 usage. Fills the $HOME / $DS_WORK defaults. `err` gets the message on 2.
int parse_args(int argc, char **argv, Options &o, std::string &err);
std::string usage_text();

// ---- the refusals (exit 3 family). guard_env is the host half: environment + pause file + the shape of --pci. The device twin adds
// the comparison against the devices Level Zero actually reports (m2_device.cpp:103-107) and must not be weakened by this header.
struct Guard {
  bool ok = true;
  std::string why;
};
Guard guard_env(const Options &o);
bool valid_pci(const std::string &p);  // dddd:bb:dd.f

// ---- golden ---------------------------------------------------------------------------------------------------------------------------------
struct GoldenTop {
  int id = -1;
  double logit = 0;
  std::string text;
};
struct Golden {
  bool ok = false;
  bool have_st = false;                   // a golden safetensors of one forward call was read
  std::string st_path;
  int n_tokens = 0;
  std::vector<int> layers;                // the layers whose taps the file carries
  std::vector<std::string> tensors;       // the golden tensor names we use (final/logits, final/norm, embed/ids, ...)
  std::string why_st;
  bool have_json = false;                 // golden-full40/full40-*.json: the top10 of one prompt (the greedy reference)
  std::string json_path;
  std::vector<GoldenTop> top;
  std::string why_json;
  std::string why;                        // the first reason it is not usable at all
};
Golden load_golden(const Options &o);

// ---- gates: host-all.tsv (an e2e report: tag, tensor, n, max_abs, mean_abs, rel_l2, cosine, n_diff, nonfinite_mismatch, gate, pass) -----
struct HostGates {
  bool loaded = false;
  std::string path;
  size_t rows = 0;
  std::map<std::pair<std::string, std::string>, double> rel;  // (tag, tensor) -> the host rel_l2 of that tap
  bool has(const std::string &tag, const std::string &tensor) const;
  double at(const std::string &tag, const std::string &tensor) const;  // 0 when there is no such row
  size_t tags() const;
};
bool load_host_gates(const std::string &path, HostGates &g, std::string &err);
// the tag of one tap of one forward call: "<prompt>/<file><host_tag>", e.g. "p0/prefill/C/g1/fp4/mref"
std::string host_tag_for(const Options &o, const std::string &file);
// gate = max(host_factor x host error, gate_floor); -1 when the host run has no such row (information only, it never fails a run)
double gate_of(bool have_host, double host_rel_l2, double host_factor, double gate_floor);

// ---- report: one row per tap ----------------------------------------------------------------------------------------------------------------
struct TapRow {
  int layer = -1;             // -1 for the head / final rows
  std::string name;           // golden tensor name
  double rel_l2 = 0;
  double gate = 0;            // -1: no host row, information only
  bool pass = true;
  bool have_host = false;
  double host_rel_l2 = 0;
};
// writes <out>/m3-report.tsv (layer, name, rel_l2, gate, pass) and counts the gated rows. 0 ok, 5 when the file cannot be written.
int write_report(const std::string &out_dir, const std::vector<TapRow> &rows, int &pass, int &fail, int &info, std::string &err);
std::string report_path(const std::string &out_dir);

// greedy token verdict: 0 = the token equals the golden, 1 = a miss at a golden margin <= warn (WARN), 2 = a miss above it (FAIL)
int token_verdict(bool equal, double golden_margin, double warn_margin);

// everything except opening a device: plan + file checks + golden + gates. 0 = READY, 1 = NOT READY.
int dry_run(const Options &o);
// host self-test of the parsing / refusal / gate / report code on synthetic data (no files, no device). 0 ok.
// WEAK on purpose: a dedicated selftest translation unit (owned by the build sub-task) may define it strongly and override this one.
int selftest();

// ---- the device part (m3_device.cpp, or its no-device file m3_nodevice.cpp for the host-only build) ------------------------------------
bool device_build();
size_t core_slm_bytes();  // the attention core's SLM need (0 in the host-only build)
int run_device(const Options &o);

}  // namespace m3
