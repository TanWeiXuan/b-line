// Xenithium · ds41 M2 runner (tools/ds41_m2): shared declarations. HOST code only (no SYCL, no Level Zero): everything here is also
// compiled into the host-only build that has no device code at all. The device part is m2_device.cpp (the ONLY place a Device is opened).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT, see NOTICE.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace m2 {

// One comparison job: golden prompt p0..p5 / pL, run = prefill (one prefill call) or decode (prefill_part + decode0..2), variant fq1 / fq0.
struct Job {
  std::string prompt = "p0", run = "prefill", variant = "fq1";
  std::string text() const { return prompt + ":" + run + (variant == "fq1" ? "" : "@" + variant); }
  std::vector<std::string> files() const;  // golden file stems, in run order
};

struct Options {
  std::string pci = "0000:8b:00.0";  // the ONE card (spare 8f)
  std::string data;                  // xen-ds41-data (m1, m2, golden/...)
  std::vector<Job> jobs;             // default: p0:prefill
  std::vector<int> layers = {0, 2};  // the truncated model (layers 0 and 2 + head)
  bool dry_run = false, selftest = false, verify_sha = false, no_pause_check = false, quiet_rows = false;
  bool fine = false;                 // m6: ForwardOptions::fine_taps (per-op taps inside layers 0 and 2, named after golden tensors); more host copies per call, off by default
  int threads = 12;                  // expert repack threads (octo rule: at most 16)
  int core_split = 5;
  int64_t max_ctx = 4096;
  double budget_gib = 28.3;          // refuse to allocate past this (29.8 usable - 1.5 reserve)
  double warn_rel_l2 = 3e-2;         // information rows above this are flagged WARN
  double logits_gate = 0.16;         // last-position logits rel_l2 (torch fp32-vs-fp64 worst, see m3prep/RESULT.md)
  double logits_cos = 0.99;
  // m5: with --host-tsv the gated rows (attn/out, ffn/out, out_h, final hc_pre / norm, logits) are gated against the host run of the same call:
  // gate = max(host_factor x host rel_l2, gate_floor). Rows with no host row (fq0 variants) are information only. Without --host-tsv the old fixed gates apply.
  double host_factor = 3.0;          // card may be this many times the host error (the host is that far from torch itself)
  double gate_floor = 1e-3;          // never gate tighter than this (fp8 block flips: one flipped 32-block is about 1e-3 rel_l2 in an attention row)
  double logits_factor = 1.5;        // last-position logits: gate = max(logits_gate, this x host)
  double thin_margin = 0.5;          // a greedy-token miss is a FAIL only when the golden top1-top2 logit margin is above this (card logit mean_abs error is 0.13-0.39)
  std::string host_tsv;              // e2e-report.tsv of the host run: adds "x host" and flags ops above 3x
  std::string host_tag = "/C/g1/int4/mref";  // tag suffix after <prompt>/<file> in that TSV (with --experts xf4 the default becomes /C/g1/fp4/mref)
  // c220 m6: expert weight format. int4 = the converted w4g128 files (default); xf4 = DeepSeek's own mxfp4 (lossless), read from experts-xf4-LNN.safetensors in xf4_dir.
  std::string experts = "int4";
  std::string xf4_dir;               // default $HOME/octoserver-tests/xenithium-upgrades/xen-ds41-data-xf4 (converter --experts-format xf4 --only-experts)
  bool experts_set = false, host_tag_set = false;
  std::string preset;
  std::string out_dir = "/tmp/ds41-m2-out";
  std::string pause_file;            // default $HOME/octo-watch/PAUSE-DS
};

// The directories of the Store: data/m1, data/m2, plus xf4_dir when experts == xf4.
std::vector<std::string> store_dirs(const Options &o);

// 0 ok, 2 usage. Fills defaults ($HOME based paths). `err` gets the message on 2.
int parse_args(int argc, char **argv, Options &o, std::string &err);
std::string usage_text();

// Everything except opening a device: plan + file checks + tap/golden coverage. 0 ok, 1 a check failed.
int dry_run(const Options &o);
// Host self-test of the comparison code on synthetic data (no files, no device). 0 ok.
int selftest();

// ---- the device part (m2_device.cpp, or the stub in m2_nodevice.cpp for the host-only build) ----
bool device_build();         // true when linked with the device code
size_t core_slm_bytes();     // the attention core's SLM need (0 in the host-only build)
int run_device(const Options &o);

}  // namespace m2
