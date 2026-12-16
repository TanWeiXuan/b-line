// Xenithium · ds41 M3 whole-model runner, the DEVICE part: the only code in tools/ds41_m3 that can open a card. The 40-layer model over
// --stages cards in the stage order of --pci; greedy tokens of the golden prompts compared with the golden top10 (full40-lo.json) by logit
// margin; layer-0 taps compared with the fq1 golden of the same call (gate = max(3 x host error, 1e-3)); per layer the unique routed experts
// and |h|max of every call (the full40.log reference prints the same two numbers); a heartbeat line every 15 s; clean exit (queues drained,
// buffers freed).
//
// c537 (10 Dec 2026): the real runner. What replaced the stubs of ds-03 sub-6 (m3_device_iface.hpp keeps the pure comparison math):
//   ds-04 stream loader  -> ExpertPool lazy mode: one pinned host pool per stage (that card's own context), an expert is read from the model
//                           and repacked on its first pick, then kept; capped by --pool-gib: at the cap the least recently used experts are
//                           evicted (PoolFull -> exit 4 only when one call needs more than the cap). Load = trunk only.
//   ds-06 stage model    -> Forward::run_stage + an expert provider: after each layer's router the picks go to the host, pool.ensure +
//                           HotCache::prepare put every pick in the card's slab (LRU, forbid_in_place -> InPlaceForbidden, exit 4), and the
//                           MoE reads the slab's table. Kernels never read host RAM.
//   ds-05 / ds-07        -> the stages of a call run in order; the hand-off (hc streams + carried pre-mix) goes card -> pinned host -> card
//                           (Forward::export_handoff / import_handoff; no peer access). Stages are cut only at kv-source layers
//                           (stage_layers: 0..19 | 20..39 for two cards, 0..7 | 8..13 | 14..19 | 20..39 for four): every layer's kv pool,
//                           top-k and candidate carry come from a source layer on the same stage, checked against role_table at start.
//   ds-12 / ds-13        -> NOT in this build: every routed expert runs on the card. --cpu-experts other than off is reported and ignored.
//
// Safety rules built in (the same ones as tools/ds41_m2/m2_device.cpp:103-107, m2prep/WINDOW.md):
//   * refuses to start unless ZE_AFFINITY_MASK and ONEAPI_DEVICE_SELECTOR=level_zero:... are set (the runtime can only see the pinned cards);
//   * refuses when the watchdog pause file is absent (the cron restarts DeepSeek within a minute);
//   * refuses unless the visible devices are exactly the --pci cards (each stage opens the one with its BDF; stage order = --pci order);
//   * refuses unless XEN_DS41_ENGRAM=1 and XEN_DS41_CAND=1 (the whole model has Engram layers 1 / 14 and the candidate indexer of 20..39);
//   * S0 per stage: the card's local memory must hold the attention core's SLM tile before anything is allocated (exit 4 otherwise);
//   * every card allocation goes through a per-card budget (--card-gib) so an over-plan fails in our code, not in the driver;
//   * a heartbeat line every 15 s while a long step runs (the window rule is "no output for 120 s: kill");
//   * outputs go under DS_WORK (/mnt/kvssd/ds41/windows), never the root disk.
// NEVER RUN THIS WITHOUT THE OWNER'S OK for the window. Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 code and weights MIT.
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if __has_include("m3_common.hpp")
#include "m3_common.hpp"  // the host sub-task's shared header (Options, parse_args, dry_run, selftest)
#define M3_HAVE_COMMON_HPP 1
#endif
#include "m3_device_iface.hpp"  // the comparison math (greedy_row, gate_for, golden reader), the heartbeat
#include "device_alloc.hpp"
#include "device_arena.hpp"
#include "device_weights.hpp"
#include "ds41/attn.hpp"
#include "ds41_e2e_io.hpp"  // St (mmap safetensors), compare() (tests/, header only)
#include "engram_rows.hpp"
#include "cpu_experts.hpp"
#include "expert_pool.hpp"
#include "forward.hpp"
#define EP4_WITH_SYCL 1
#include "ep4_runner.hpp"
#include "ep4_sycl.hpp"
#include "forward_ops.hpp"
#include "ds41/moe.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/l0.hpp"

namespace fs = std::filesystem;
namespace l0 = xenithium::l0;
namespace ld = xenithium::arch::ds41;
namespace E = xenithium::ds41::engram;

namespace m3 {

bool device_build() { return true; }
size_t core_slm_bytes() { return xenithium::kernels::ds41::kCoreSlmBytes; }

namespace {

std::atomic<bool> g_stop{false};
// the largest |card logit - golden logit| over the golden top10 that still passes: the golden is the CPU torch reference of the same weights
// (bf16 activations, fake quant on); a 40-layer bf16 port drifts by a fraction of a logit, a broken layer by many
constexpr double kMaxLogitDrift = 3.0;
void on_signal(int) { g_stop = true; }

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double gib(uint64_t b) { return static_cast<double>(b) / 1073741824.0; }

int refuse(const std::string &why) {
  std::fprintf(stderr, "xenithium-ds41-m3: REFUSED, no device was opened: %s\n", why.c_str());
  return 3;
}

// The ONE place this file reads Options: if the shared m3_common.hpp names a field differently, fix it here and nowhere else.
struct Cfg {
  std::vector<StageCard> stages;
  std::string model, golden, host_tsv, out_dir, experts, host_tag;
  std::vector<std::string> prompts;
  int tokens = 8, fill_threads = 12, repeat = 1;
  std::string teacher;
  int64_t max_ctx = 2047;
  double card_gib = 28.3, pool_gib = 96, margin_warn = kGreedyMarginWarn, host_factor = kHostFactor, gate_floor = kGateFloor;
  bool forbid_in_place = false;
  CpuExpertConfig cpu;
  bool decode_taps = false, profile = false, trace_picks = false;  // c542
  std::string ref_spread;                                          // c542: the margin rule's spread file ("" = <golden>/ref-spread.tsv if present)
  int cpu_promote = 0;                                             // c542
  int cpu_check = 0, cpu_promote_min = 2;
  std::string split;                                               // c542: explicit stage layers "0-7,8-19,20-31,32-39" ("" = stage_layers)
  double ref_spread_floor = 0;
};

std::vector<std::string> split_list(const std::string &s) {
  std::vector<std::string> out;
  std::string cur;
  for (char ch : s) {
    if (ch == ',' || ch == ' ') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

Cfg cfg_of(const Options &o, std::string &err) {
  Cfg c;
  c.stages = stage_order(o.pci, o.stages, err);
  if (c.stages.empty()) return c;
  c.model = o.model;
  c.golden = o.golden;
  c.host_tsv = o.host_tsv;
  c.out_dir = o.out_dir;
  c.prompts = split_list(o.prompt.empty() ? std::string("p0") : o.prompt);
  c.experts = o.experts.empty() ? std::string("xf4") : o.experts;
  c.host_tag = o.host_tag;
  c.tokens = o.tokens;
  c.fill_threads = o.fill_threads;
  c.repeat = o.repeat;
  c.teacher = o.teacher;
  c.max_ctx = o.ctx;
  c.card_gib = o.card_gib;
  c.pool_gib = o.pool_gib;
  c.margin_warn = o.margin_warn;
  c.host_factor = o.host_factor;
  c.gate_floor = o.gate_floor;
  c.forbid_in_place = o.forbid_in_place;
  c.decode_taps = o.decode_taps;
  c.profile = o.profile;
  c.trace_picks = o.trace_picks;
  c.ref_spread = o.ref_spread;
  c.ref_spread_floor = o.ref_spread_floor;
  c.split = o.split;
  c.cpu_promote = o.cpu_promote;
  c.cpu_check = o.cpu_check;
  c.cpu_promote_min = std::max(1, o.cpu_promote_min);
  c.cpu = cpu_expert_config(cpu_experts_name(o.cpu_experts), o.cpu_threads);
  if (c.cpu.mode != CpuExpertsMode::Off && c.cpu.threads <= 0) {
    err = c.cpu.why;
    return c;
  }
  if (c.model.empty()) err = "--model names no directory";
  else if (c.tokens <= 0) err = "--tokens must be >= 1";
  else if (c.experts != "xf4") err = "--experts must be xf4 for the whole model (DeepSeek's own fp4; int4 was never converted for all 40 layers)";
  else if (c.prompts.empty()) err = "--prompt names no prompt";
  return c;
}

std::string env_or(const char *k) {
  const char *v = std::getenv(k);
  return v ? std::string(v) : std::string();
}

float bf16f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Every card-side object of one stage. Members are destroyed in reverse order: the forward / seq state / cache before the weights, all
// of them before the budget and the allocators they were made from.
struct Stage {
  int index = 0;
  std::string bdf;
  std::vector<int> layers;
  bool first = false, last = false;
  int side_ex = -1, side_im = -1;   // c542: side hand-off (kv source exported to / imported from the neighbouring stage)
  struct Promo {                    // c542: an asynchronous slab promotion in flight on the stage's copy queue
    int layer = 0, expert = 0;
    sycl::event ev;
  };
  std::vector<Promo> inflight;
  ld::Buffer chk_buf;               // c542: --cpu-check scratch (one expert slot + small buffers) on this card
  int max_promos = 0;               // 0 = no promotion
  int promote_min = 2;              // promote on the K-th CPU-served miss of an expert
  std::map<int64_t, int> miss_count;  // (layer << 16 | expert) -> CPU-served misses so far
  int64_t promos = 0;
  // finished copies become resident; all = wait for every copy first (before anything may move a pool slot)
  void retire(bool all) {
    for (size_t i = 0; i < inflight.size();) {
      Promo &pr = inflight[i];
      if (all) pr.ev.wait();
      if (all || pr.ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete) {
        cache->finish_promote(pr.layer, pr.expert);
        inflight[i] = inflight.back();
        inflight.pop_back();
      } else {
        ++i;
      }
    }
  }
  bool side_carry = false;
  xenithium::Device *dev = nullptr;
  std::unique_ptr<ld::SyclAllocator> dalloc, halloc;
  std::unique_ptr<ld::BudgetAllocator> budget;
  ld::ModelWeights mw;
  std::unique_ptr<ld::ExpertPool> pool;
  std::unique_ptr<ld::HotCache> cache;
  std::unique_ptr<ld::Forward> fwd;
  std::unique_ptr<ld::SeqState> st;
  // per call (reset by the caller)
  std::map<int, int> uniq;  // layer -> unique experts picked in this call
  std::map<int, std::vector<int>> picked;  // layer -> the unique experts of this call, ascending (dumped for the prefill)
  int64_t pool_reads = 0, slab_fetch = 0, evictions = 0, cpu_served = 0;
  double t_pool = 0, t_slab = 0;
};

// Drains every stage queue when it goes out of scope (declared AFTER the stages: destroyed BEFORE them, so no buffer is freed under a
// running kernel - a free under a kernel can wedge the card).
struct DrainAll {
  std::vector<xenithium::Device> *devs;
  ~DrainAll() {
    for (xenithium::Device &d : *devs) {
      try { d.compute().wait(); } catch (...) {}
      try { d.sycl_copy().wait(); } catch (...) {}
    }
  }
};

// c542 --cpu-check: recompute CPU-served experts on the card from a VRAM copy of their slot and compare the outputs bit for bit
struct CpuCheck {
  int left = 0;
  int64_t experts = 0, elems = 0, diff = 0;
  double maxd = 0;
};
void gpu_check_experts(Stage &s, const ld::CpuExpertJob *jobs, int k, const uint16_t *x, int H, int I, float limit, int64_t slot_bytes, const ld::ExpertSlot &es,
                       CpuCheck &chk) {
  namespace kd = xenithium::kernels::ds41;
  sycl::queue &q = s.dev->compute();
  const size_t off_x = static_cast<size_t>(slot_bytes + 255) / 256 * 256, off_meta = off_x + static_cast<size_t>(H) * 2 + 256,
               off_tbl = off_meta + 256, off_act = off_tbl + 256, off_out = off_act + static_cast<size_t>(I) * 4 + 256,
               total = off_out + static_cast<size_t>(H) * 4 + 256;
  if (!s.chk_buf) s.chk_buf = ld::Buffer(s.budget.get(), s.budget->alloc(total, 256), total);
  uint8_t *b = static_cast<uint8_t *>(s.chk_buf.data());
  std::vector<float> gout(static_cast<size_t>(H));
  for (int j = 0; j < k && chk.left > 0; ++j, --chk.left) {
    q.memcpy(b, jobs[j].slot, static_cast<size_t>(slot_bytes));
    q.memcpy(b + off_x, x, static_cast<size_t>(H) * 2);
    const int32_t idx0 = 0;
    const float w = jobs[j].weight;
    const uint8_t *ptrs[4] = {b + es.gu_codes, b + es.dn_codes, b + es.gu_s8, b + es.dn_s8};
    q.memcpy(b + off_meta, &idx0, 4);
    q.memcpy(b + off_meta + 4, &w, 4);
    q.memcpy(b + off_tbl, ptrs, sizeof ptrs);
    q.wait();
    kd::MoeShape ms;
    ms.hidden = H, ms.inter = I, ms.topk = 1, ms.limit = limit, ms.c0 = 0, ms.nc = I, ms.fmt = kd::kMoeFmtXF4;
    kd::ExpertTable t;
    const uint8_t *const *tp = reinterpret_cast<const uint8_t *const *>(b + off_tbl);
    t.gu_codes = tp, t.dn_codes = tp + 1, t.gu_s8 = tp + 2, t.dn_s8 = tp + 3;
    const int *didx = reinterpret_cast<const int *>(b + off_meta);
    float *act = reinterpret_cast<float *>(b + off_act), *out = reinterpret_cast<float *>(b + off_out);
    kd::moe_gate_up<sycl::ext::oneapi::bfloat16>(q, ms, 1, reinterpret_cast<const sycl::ext::oneapi::bfloat16 *>(b + off_x), didx,
                                                 reinterpret_cast<const float *>(b + off_meta + 4), t, act);
    ld::ops::fq_fp8_rows_f32(q, act, 1, I);
    kd::moe_down(q, ms, 1, didx, t, act, out);
    q.memcpy(gout.data(), out, static_cast<size_t>(H) * 4);
    q.wait();
    int64_t d = 0;
    for (int i = 0; i < H; ++i) {
      const float c = jobs[j].out[i], g = gout[static_cast<size_t>(i)];
      if (std::memcmp(&c, &g, 4) != 0 && !(c == 0.f && g == 0.f)) {
        ++d;
        chk.maxd = std::max(chk.maxd, static_cast<double>(std::fabs(c - g)));
      }
    }
    ++chk.experts, chk.elems += H, chk.diff += d;
  }
}

// c554 (XEN_DS41_EP4): one card's share of the all-cards MoE: its exact-TP rank of every expert of all layers (own pool in its context,
// own quarter slab), its input / act / output buffers on the card and the pinned host staging buffers of the exchange.
struct EpCard {
  // c686: the card's buffers and the exchange live in tools/ds41_m3/ep4_runner.hpp / ep4_sycl.hpp (xenithium::ep4::Card: the device
  // and pinned views; HostExchange: the plan / gather / land steps). This struct adds what the m3 server needs around them: the stage,
  // the expert pool and the quarter slab of the xf4 experts.
  int rank = 0;
  Stage *s = nullptr;
  std::unique_ptr<ld::ExpertSource> src;
  std::unique_ptr<ld::ExpertPool> pool;
  std::unique_ptr<ld::HotCache> cache;
  ld::Buffer dbuf, hbuf;
  xenithium::ep4::Card c;  // x, idx, w, actq, act, yq, grp, part, host (act | actfull | y | yfull)
  ld::ExpertPtrs tbl;
};

struct LayerRow {
  std::string prompt;
  int step = 0, layer = 0, uniq = 0;
  double hmax = 0, hrms = 0;
};

}  // namespace

int run_device(const Options &o) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  const auto t_start = Clock::now();

  // ---- guards before anything touches Level Zero (m2_device.cpp:103-107, extended to the stage order) --------------------------------
  const char *am = std::getenv("ZE_AFFINITY_MASK"), *ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
  if (!am || !*am) return refuse("ZE_AFFINITY_MASK is not set (pin the stage cards, see WINDOW.md step 7)");
  if (!ds || std::string(ds).rfind("level_zero:", 0) != 0) return refuse("ONEAPI_DEVICE_SELECTOR must be level_zero:<index of the cards>");
  for (const std::string &kv : o.env) {  // c542: --env XEN_DS41_X=V, before anything reads a switch
    const size_t eq = kv.find('=');
    ::setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
    std::printf("env: %s\n", kv.c_str());
  }
  {  // c542: the runner's speed defaults (card-proven 10-11 Dec, see c542-ds-speed/RESULT.md); an --env or environment value wins
    static const char *const kDefaults[][2] = {
        {"XEN_DS41_ROUTER_WIDE", "1"},    // bit-neutral, router 4.9 -> 3.5 ms a token (4 cards)
        {"XEN_DS41_QUEUE_NOPROF", "1"},   // bit-neutral, host work 28 -> 10 ms a token (4 cards)
        {"DS41_TRUNK", "fp8"},            // bit-identical to bf16 (recovered exactly), wo 12.2 -> 9.9 / q-kv 11.6 -> 10.0 ms, +50 % slab on 1 card
        {"XEN_DS41_XF4_V8", "1"},         // bit-identical; since the grouped-prefill kernels share moe.cpp the plain column compiles 2x slower
                                          // (gate/up 31.5 vs 16.0 ms a token, 4 cards): V8 is the fast one in this build
    };
    for (const auto &d : kDefaults)
      if (!std::getenv(d[0])) {
        ::setenv(d[0], d[1], 0);
        std::printf("env default: %s=%s\n", d[0], d[1]);
      }
  }
  if (env_or("XEN_DS41_ENGRAM") != "1" || env_or("XEN_DS41_CAND") != "1")
    return refuse("the whole model needs XEN_DS41_ENGRAM=1 (Engram layers 1, 14) and XEN_DS41_CAND=1 (candidate indexer of layers 20..39)");

  std::string err;
  const Cfg c = cfg_of(o, err);
  if (c.stages.empty() || !err.empty()) return refuse(err);

  const std::string pause_file = o.pause_file.empty()
                                     ? (std::string(std::getenv("HOME") ? std::getenv("HOME") : "/root") + "/octo-watch/PAUSE-DS")
                                     : o.pause_file;
  if (!fs::exists(pause_file)) return refuse(pause_file + " is absent: the watchdog would restart DeepSeek on these cards");

  // ---- the DS_WORK output rule: the run writes under /mnt/kvssd/ds41/windows, never the root disk -----------------------------------
  const std::string work = ds_work_root(std::getenv("DS_WORK") ? std::getenv("DS_WORK") : "");
  const std::string out_dir = c.out_dir.empty() ? (work + "/m3-manual") : c.out_dir;
  if (!under(out_dir, work)) return refuse("the run output " + out_dir + " is not under DS_WORK " + work + " (the root disk is 90 % full)");

  // ---- the golden prompts: ids from golden/fq1/<p>/prefill.safetensors, top10 from full40-lo.json -------------------------------------
  std::string gerr;
  bool gwrong = false;
  const std::string gjson = golden_json_path(c.golden, gwrong, gerr);
  if (gwrong) std::printf("golden: WARNING only full40-hi.json (the wrong-nibble run) is in %s: its top10 is garbage, the verdict is not meaningful\n", c.golden.c_str());
  struct Prompt {
    std::string name;
    std::vector<int32_t> ids;
    std::string st_path;  // fq1 prefill golden (layer-0 taps)
    GoldenPrompt top;
    bool have_top = false;
  };
  std::vector<Prompt> prompts;
  int max_rows = 1;
  for (const std::string &p : c.prompts) {
    Prompt pr;
    pr.name = p;
    pr.st_path = c.golden + "/fq1/" + p + "/prefill.safetensors";
    if (!fs::exists(pr.st_path)) return refuse("no golden ids for prompt " + p + ": " + pr.st_path + " is absent");
    {
      const e2e::St g = e2e::St::open(pr.st_path);
      const std::vector<int64_t> ids64 = g.i64("embed/ids");
      pr.ids.assign(ids64.begin(), ids64.end());
    }
    std::string e;
    pr.have_top = !gjson.empty() && load_golden_top10(gjson, p, pr.top, e);
    if (!pr.have_top) std::printf("golden top10 for %s: NOT loaded (%s): its greedy tokens are information only\n", p.c_str(), (gjson.empty() ? gerr : e).c_str());
    max_rows = std::max<int>(max_rows, static_cast<int>(pr.ids.size()) + std::max(0, c.tokens - 1));  // + the decode-vs-prefill check
    if (static_cast<int64_t>(pr.ids.size()) + c.tokens > c.max_ctx) return refuse("prompt " + p + " + --tokens is past --ctx");
    prompts.push_back(std::move(pr));
  }
  std::vector<HostGateRow> host_rows;
  bool have_host = false;
  if (!c.host_tsv.empty()) {
    std::string herr;
    have_host = load_host_tsv(c.host_tsv, host_rows, herr);
    if (!have_host) std::printf("host tsv: NOT loaded (%s): every layer-0 tap is information only\n", herr.c_str());
  }

  // c542: the margin rule's per-prompt reference spread (lead decision 10 Dec): an explicit --ref-spread must load; the default file is optional
  std::vector<std::pair<std::string, double>> spread;
  {
    const bool explicit_file = !c.ref_spread.empty();
    const std::string sp = explicit_file ? c.ref_spread : c.golden + "/ref-spread.tsv";
    std::string serr;
    if (fs::exists(sp) || explicit_file) {
      if (!load_ref_spread(sp, spread, serr)) return refuse("--ref-spread: " + serr);
      std::printf("margin rule: reference spread from %s (%zu prompts, floor %.3f for the others): a token-0 flip is a FAIL only above both %.3f and the spread\n",
                  sp.c_str(), spread.size(), c.ref_spread_floor, c.margin_warn);
      for (const auto &kv : spread) std::printf("  ref spread %s %.4f\n", kv.first.c_str(), kv.second);
    } else {
      std::printf("margin rule: no %s: spread %.3f for every prompt (a token-0 flip above %.3f is a FAIL)\n", sp.c_str(), c.ref_spread_floor,
                  std::max(c.margin_warn, c.ref_spread_floor));
    }
  }

  std::printf("xenithium-ds41-m3 GPU mode: %zu stage cards, ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s\n", c.stages.size(), am, ds);
  std::printf("model %s, golden %s (%s), host tsv %s, experts %s, ctx %lld, tokens %d, pool cap %.1f GiB, fill threads %d, forbid-in-place %s\n",
              c.model.c_str(), c.golden.c_str(), gjson.empty() ? "no top10 json" : gjson.c_str(), c.host_tsv.empty() ? "(none)" : c.host_tsv.c_str(),
              c.experts.c_str(), static_cast<long long>(c.max_ctx), c.tokens, c.pool_gib, c.fill_threads, c.forbid_in_place ? "on" : "off");
  std::printf("cpu experts: %s - %s\n", cpu_experts_name(o.cpu_experts),
              c.cpu.active ? "c542: decode picks that miss the card's slab run on the CPU (AVX2, the card's arithmetic) from the pinned pool, "
                             "while the card runs the slab picks; a free slab slot is filled instead (no eviction); prefill keeps the slab path"
                           : "off: every routed expert runs on the card from the slab");
  for (const Prompt &p : prompts)
    std::printf("prompt %s: %zu tokens%s\n", p.name.c_str(), p.ids.size(),
                p.have_top ? (", golden top1 " + std::to_string(p.top.top10[0].id) + " \"" + p.top.top10[0].text + "\"").c_str() : "");
  std::fflush(stdout);

  // ---- S0: the visible devices must be exactly the --pci cards. c537: the stage order is --pci; each stage opens the visible device with
  // its BDF (Level Zero lists the masked cards in bus order whatever the mask order, so m3c's 8b 8f 87 83 is found by address, not position).
  l0::Loader loader = l0::Loader::open();
  if (loader.size() != c.stages.size())
    return refuse(std::to_string(loader.size()) + " devices visible, --pci names " + std::to_string(c.stages.size()) + " (check the mask)");
  std::vector<size_t> dev_index;
  for (const StageCard &s : c.stages) {
    size_t found = loader.size();
    for (size_t k = 0; k < loader.size(); ++k)
      if (loader.info(k).pci_bdf() == s.bdf) found = k;
    if (found == loader.size()) return refuse("stage " + std::to_string(s.index) + ": card " + s.bdf + " is not among the visible devices (check the mask)");
    for (size_t k : dev_index)
      if (k == found) return refuse("card " + s.bdf + " named twice");
    dev_index.push_back(found);
    const l0::DeviceInfo info = loader.info(found);
    std::printf("S0 stage %d: %s, pci %s (L0 index %zu of the mask), vram %.1f GiB, %u EUs\n", s.index, info.name.c_str(), info.pci_bdf().c_str(), found,
                gib(info.vram_bytes), info.eu_total());
  }
  std::fflush(stdout);

  int exit_code = 0;
  std::vector<xenithium::Device> devs;
  devs.reserve(c.stages.size());
  for (const StageCard &s : c.stages) {
    xenithium::Device dev = xenithium::Device::open(loader, dev_index[static_cast<size_t>(s.index)]);
    sycl::queue &q = dev.compute();
    const size_t slm = q.get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t need = core_slm_bytes();
    std::printf("S0 stage %d local_mem_size %zu bytes, attention core needs %zu: %s\n", s.index, slm, need, slm >= need ? "OK" : "TOO SMALL");
    if (slm < need) {
      std::fprintf(stderr, "S0 STOP: SLM too small for the core tile on stage %d. Nothing was allocated on any card.\n", s.index);
      return 4;
    }
    const uint64_t cap = static_cast<uint64_t>(c.card_gib * 1073741824.0);
    std::printf("stage %d budget %.2f GiB of %.2f GiB card\n", s.index, c.card_gib, gib(dev.budget_vram()));
    if (cap > dev.budget_vram()) {
      std::fprintf(stderr, "stage %d: --card-gib %.2f is more than the card's budget %.2f GiB\n", s.index, c.card_gib, gib(dev.budget_vram()));
      return 4;
    }
    devs.push_back(std::move(dev));
  }
  std::fflush(stdout);

  std::vector<DevTapRow> taps;
  std::vector<GreedyRow> greedy;       // token 0 of every prompt vs the golden top10
  std::vector<GreedyRow> consist;      // the last decode step vs a prefill of the same sequence (decode path self-check)
  int numeric_fail = 0;                // non-finite logits anywhere, golden-top10 logit drift above kMaxLogitDrift
  std::vector<LayerRow> layer_rows;
  std::vector<std::string> token_lines;
  uint64_t leaked = 0;
  {
    std::vector<std::unique_ptr<Stage>> S;
    std::vector<std::unique_ptr<EpCard>> EP;  // c554: after S (freed first), before drain (queues drained before anything is freed)
    DrainAll drain{&devs};  // after S: destroyed first
    try {
      const ld::Store store = ld::Store::open({c.model});
      const auto &cfg = store.config();
      std::vector<std::vector<int>> split;
      if (c.split.empty()) {  // c542: balanced stages (cuts also at index sources after layer 20, with the side hand-off)
        split = stage_layers_balanced(static_cast<int>(c.stages.size()), cfg.layers, cfg.kv_sources, cfg.index_sources, cfg.candidate_source);
      } else {  // c542: --split a-b,c-d,...: contiguous ranges covering every layer once, in order
        int next = 0;
        for (const std::string &r : split_list(c.split)) {
          const size_t dash = r.find('-');
          if (dash == std::string::npos) throw std::runtime_error("--split: range " + r + " is not a-b");
          const int a = std::atoi(r.substr(0, dash).c_str()), b = std::atoi(r.substr(dash + 1).c_str());
          if (a != next || b < a || b >= cfg.layers) throw std::runtime_error("--split: range " + r + " must start at layer " + std::to_string(next) + " and stay inside the model");
          split.emplace_back();
          for (int l = a; l <= b; ++l) split.back().push_back(l);
          next = b + 1;
        }
        if (next != cfg.layers) throw std::runtime_error("--split does not cover every layer");
      }
      if (split.size() != c.stages.size()) throw std::runtime_error(std::to_string(c.stages.size()) + " stages, the split has " + std::to_string(split.size()));
      // every layer's top-k source must run on its own stage; its kv source and the candidate source on its own stage OR (c542) on the
      // stage just before it, which then hands the source's rows of every call (and the candidate carry) to it: the side hand-off
      std::vector<int> side_src(split.size(), -1);
      std::vector<bool> side_carry(split.size(), false);
      {
        const auto roles = xenithium::arch::deepseek41::role_table(cfg);
        for (size_t si = 0; si < split.size(); ++si) {
          const auto &st = split[si];
          auto on = [&](size_t k, int src) { return std::find(split[k].begin(), split[k].end(), src) != split[k].end(); };
          for (int l : st) {
            const auto &r = roles[static_cast<size_t>(l)];
            auto here = [&](int src) { return src < 0 || on(si, src); };
            if (!here(r.topk_from)) throw std::runtime_error("stage split: layer " + std::to_string(l) + " reads the top-k of layer " + std::to_string(r.topk_from) + " on another stage (cut at an index-source layer)");
            auto prev = [&](int src) { return si > 0 && on(si - 1, src); };
            if (!here(r.kv_from)) {
              if (!prev(r.kv_from) || (side_src[si] >= 0 && side_src[si] != r.kv_from))
                throw std::runtime_error("stage split: layer " + std::to_string(l) + " reads kv source " + std::to_string(r.kv_from) + " two stages back");
              side_src[si] = r.kv_from;
            }
            if (r.uses_candidates && !here(cfg.candidate_source)) {
              if (!prev(cfg.candidate_source) || side_src[si] != cfg.candidate_source)
                throw std::runtime_error("stage split: layer " + std::to_string(l) + " uses the candidates of layer " + std::to_string(cfg.candidate_source) + " not on this or the previous stage");
              side_carry[si] = true;
            }
          }
        }
        for (size_t si = 0; si < split.size(); ++si)
          std::printf("stage split %zu: layers %d..%d%s\n", si, split[si].front(), split[si].back(),
                      side_src[si] >= 0 ? (" (side hand-off: replica of kv source " + std::to_string(side_src[si]) + (side_carry[si] ? " + candidate carry" : "") + " from the stage before)").c_str() : "");
      }
      const ld::ExpertSlot slot = ld::slice_slot(cfg.hidden, cfg.moe_inter, 1, ld::ExpertFmt::xf4);
      std::printf("model: %d layers, hidden %d, %d routed experts top %d, expert slot %.2f MiB (xf4)\n", cfg.layers, cfg.hidden, cfg.n_routed, cfg.topk,
                  static_cast<double>(slot.bytes) / 1048576.0);
      std::unique_ptr<ld::ExpertSource> src = ld::make_store_source(store, 1, ld::ExpertFmt::xf4, true);

      // ---- Engram: the hash plan and the two 95 GiB tables, read in place by pread (page cache), never copied ----------------------
      const E::Plan eplan = E::Plan::load(c.model + "/engram.json");
      const E::Geometry eg{};
      E::FileRows erows(eplan, eg, 8);

      // ---- load: the trunk of every stage's layers + embed (first) / head (last), then the scratch, the seq state, the slab ---------
      const auto t_load = Clock::now();
      ld::ForwardOptions fo;
      fo.max_rows = max_rows;
      fo.max_ctx = c.max_ctx;
      fo.fake_quant = true;  // full40-lo.json is the fake-quant-on reference (ds41_full40.py: KS.FAKEQUANT = True)
      fo.head_rows = 1;
      fo.experts = ld::ExpertFmt::xf4;
      struct TraceCtx {  // c542: --trace-picks (one line per layer call: prompt, pass, step, layer, the n x topk picks)
        std::FILE *f = nullptr;
        std::string prompt;
        int pass = 0, step = 0;
      } trace;
      if (c.trace_picks) {
        fs::create_directories(out_dir);
        trace.f = std::fopen((out_dir + "/m3-picks.tsv").c_str(), "w");
        if (!trace.f) throw std::runtime_error("--trace-picks: cannot write " + out_dir + "/m3-picks.tsv");
        std::fprintf(trace.f, "prompt\tpass\tstep\tlayer\tpicks\n");
      }
      // c542: the CPU expert pool (one for all stages: they run one after the other), pinned to the first cores this process may use
      std::unique_ptr<ld::CpuExpertPool> cpu;
      std::vector<ld::CpuExpertJob> cpu_jobs(8);
      std::vector<float> cpu_out(static_cast<size_t>(8) * static_cast<size_t>(cfg.hidden));
      int cpu_k = 0;
      CpuCheck cpu_chk;
      cpu_chk.left = c.cpu_check;
      const uint16_t *cpu_x = nullptr;
      const ld::ExpertSlot xslot = ld::slice_slot(cfg.hidden, cfg.moe_inter, 1, ld::ExpertFmt::xf4);
      if (c.cpu.active) {
        const ld::CpuExpertLayout cl = ld::cpu_expert_layout(cfg.hidden, cfg.moe_inter);
        const ld::ExpertSlot es = ld::slice_slot(cfg.hidden, cfg.moe_inter, 1, ld::ExpertFmt::xf4);
        if (cl.gu_codes != es.gu_codes || cl.gu_s8 != es.gu_s8 || cl.dn_codes != es.dn_codes || cl.dn_s8 != es.dn_s8 || cl.bytes != es.bytes)
          throw std::runtime_error("CPU expert layout differs from the pool's ExpertSlot (xf4)");
        std::vector<int> allowed;
        {
          cpu_set_t m;
          CPU_ZERO(&m);
          if (sched_getaffinity(0, sizeof m, &m) == 0)
            for (int k = 0; k < CPU_SETSIZE; ++k)
              if (CPU_ISSET(k, &m)) allowed.push_back(k);
        }
        // c542: more threads than physical cores uses the SMT siblings too (the CPU-expert wait fell 77 -> 29 ms a token with 30), but then
        // one whole core (the last allowed cpu and its sibling 64 below) stays free for the host thread (with all 30 it lost 13 -> 72 ms)
        std::vector<int> cand = allowed;
        if (c.cpu.threads > static_cast<int>(allowed.size()) / 2 && !allowed.empty()) {
          const int last = allowed.back();
          cand.erase(std::remove_if(cand.begin(), cand.end(), [last](int k) { return k == last || k == last - 64; }), cand.end());
        }
        const int nt = std::max(1, std::min<int>(c.cpu.threads, static_cast<int>(cand.size())));
        std::vector<int> pin(cand.begin(), cand.begin() + std::min<size_t>(cand.size(), static_cast<size_t>(nt)));
        cpu = std::make_unique<ld::CpuExpertPool>(cfg.hidden, cfg.moe_inter, static_cast<float>(cfg.swiglu_limit), nt, pin);
        std::string ps;
        for (int k : pin) ps += (ps.empty() ? "" : ",") + std::to_string(k);
        std::printf("cpu experts: %d threads pinned to cpus %s\n", cpu->threads(), ps.c_str());
      }
      const bool ep4 = env_or("XEN_DS41_EP4") == "1";  // c554: the routed experts of every layer on all cards (exact TP slices)
      if (ep4 && cpu) throw std::runtime_error("XEN_DS41_EP4=1 and --cpu-experts together are not wired: run EP4 with --cpu-experts off");
      if (ep4) std::printf("c554 EP4: the routed experts of every layer run on all %zu cards (exact TP slices: gate/up %d columns, down %d output columns each)\n",
                           c.stages.size(), cfg.moe_inter / static_cast<int>(c.stages.size()), cfg.hidden / static_cast<int>(c.stages.size()));
      std::vector<int> all_layers;
      for (int l = 0; l < cfg.layers; ++l) all_layers.push_back(l);
      for (size_t i = 0; i < c.stages.size() && !g_stop; ++i) {
        // the pool cap of a stage: --pool-gib in proportion to its layers (the last stage of m3c owns 20 of the 40)
        const int64_t pool_cap = static_cast<int64_t>(c.pool_gib * 1073741824.0 * static_cast<double>(split[i].size()) / static_cast<double>(cfg.layers));
        auto st = std::make_unique<Stage>();
        Stage &s = *st;
        s.index = static_cast<int>(i);
        s.bdf = c.stages[i].bdf;
        s.layers = split[i];
        s.first = i == 0;
        s.last = i + 1 == c.stages.size();
        s.side_im = side_src[i];
        s.side_carry = side_carry[i];
        s.side_ex = (i + 1 < split.size()) ? side_src[i + 1] : -1;
        s.dev = &devs[i];
        s.dalloc = std::make_unique<ld::SyclAllocator>(*s.dev, l0::MemKind::Device);
        s.halloc = std::make_unique<ld::SyclAllocator>(*s.dev, l0::MemKind::Host);
        s.budget = std::make_unique<ld::BudgetAllocator>(*s.dalloc, static_cast<uint64_t>(c.card_gib * 1073741824.0));
        S.push_back(std::move(st));
        std::printf("stage %d: layers %d..%d on %s%s%s\n", s.index, s.layers.front(), s.layers.back(), s.bdf.c_str(), s.first ? " (embed)" : "",
                    s.last ? " (head)" : "");
        std::fflush(stdout);
        ld::UploadOptions uo;
        uo.verify_sha = true;
        uo.threads = c.fill_threads;
        uo.experts = ld::ExpertFmt::xf4;
        uo.trunk_fp8_block = 32;  // c542: the checkpoint's fp8 trunk scales are 32 x 32 blocks (DS41_TRUNK=fp8 recovers the codes exactly at 32)
        ld::DeviceWeights dw(store, *s.budget, uo);
        {
          Heartbeat hb("stage " + std::to_string(s.index) + " trunk upload (" + std::to_string(s.layers.size()) + " layers)");
          for (int L : s.layers) {
            if (g_stop) break;
            s.mw.layers.push_back(dw.upload_layer(L));
          }
          s.mw.top = dw.upload_top(s.first, s.last);
        }
        s.dev->compute().wait();
        std::printf("stage %d trunk + top: %.2f GiB on the card (budget live %.2f GiB)\n", s.index, gib(s.mw.bytes()), gib(s.budget->live()));
        s.fwd = std::make_unique<ld::Forward>(s.dev->compute(), *s.budget, cfg, s.layers, fo);
        if (s.side_im >= 0) s.fwd->set_side_import(s.side_im, s.side_carry);  // c542
        if (s.side_ex >= 0) s.fwd->set_side_export(s.side_ex, i + 1 < split.size() && side_carry[i + 1]);
        s.st = std::make_unique<ld::SeqState>(*s.budget, cfg, s.layers, c.max_ctx);
        if (ep4) {  // c554: no stage pool / slab: the EP cards below hold every layer's expert slices
          std::fflush(stdout);
          continue;
        }
        // the pool: lazy, this card's own pinned host memory; the slab: what is left of the budget minus 0.5 GiB (pointer tables, slack)
        ld::PoolOptions po;
        po.hidden = cfg.hidden, po.inter = cfg.moe_inter, po.tp = 1, po.fmt = ld::ExpertFmt::xf4, po.threads = c.fill_threads;
        po.blob_bytes = 1ll << 30;
        po.cap_bytes = pool_cap;
        po.evict = true;  // at the cap the least recently used experts leave the pool (the cache is forbid_in_place: a stale entry is never read)
        s.pool = std::make_unique<ld::ExpertPool>(*s.halloc, po);
        for (int L : s.layers) s.pool->add_layer_lazy(L, cfg.n_routed);
        const int64_t left = static_cast<int64_t>(s.budget->budget()) - static_cast<int64_t>(s.budget->live()) - (512ll << 20);
        const int64_t need_min = std::min<int64_t>(static_cast<int64_t>(max_rows) * cfg.topk, cfg.n_routed);  // one layer's picks must all fit at once
        int64_t slots = left / slot.bytes;
        slots = std::min<int64_t>(slots, static_cast<int64_t>(s.layers.size()) * cfg.n_routed);
        if (slots < need_min) throw std::runtime_error("stage " + std::to_string(s.index) + ": only " + std::to_string(slots) + " expert slots fit, a " +
                                                       std::to_string(max_rows) + "-token prefill may pick " + std::to_string(need_min) + " in one layer");
        ld::CacheOptions co;
        co.rank = 0;
        co.slots = slots;
        co.forbid_in_place = true;  // the runner's rule: kernels never read host RAM (whatever --forbid-in-place says; the window passes it)
        s.cache = std::make_unique<ld::HotCache>(*s.budget, *s.pool, s.layers, co);
        std::printf("stage %d: scratch %.2f GiB, seq state %.2f GiB, slab %lld slots = %.2f GiB, budget live %.2f of %.2f GiB; pool cap %.1f GiB (lazy)\n",
                    s.index, gib(static_cast<uint64_t>(s.fwd->scratch_bytes())), gib(static_cast<uint64_t>(s.st->bytes())), static_cast<long long>(slots),
                    gib(static_cast<uint64_t>(s.cache->slab_bytes())), gib(s.budget->live()), gib(s.budget->budget()), gib(static_cast<uint64_t>(pool_cap)));
        Stage *sp = &s;
        ld::ExpertSource *srcp = src.get();
        TraceCtx *tr = &trace;
        s.fwd->set_expert_provider([sp, srcp, tr](int layer, const int32_t *picks, int n) -> ld::ExpertPtrs {
          std::vector<int> pk(picks, picks + n);
          if (tr->f) {
            std::fprintf(tr->f, "%s\t%d\t%d\t%d\t", tr->prompt.c_str(), tr->pass, tr->step, layer);
            for (int j = 0; j < n; ++j) std::fprintf(tr->f, "%s%d", j ? "," : "", picks[j]);
            std::fprintf(tr->f, "\n");
          }
          std::set<int> u;
          for (int e : pk)
            if (e >= 0) u.insert(e);
          sp->uniq[layer] = static_cast<int>(u.size());
          sp->picked[layer].assign(u.begin(), u.end());
          const auto t0 = Clock::now();
          sp->retire(true);  // c542: no promotion copy may be reading a pool slot while ensure() may evict one
          sp->pool_reads += sp->pool->ensure(layer, pk.data(), n, *srcp);
          const auto t1 = Clock::now();
          const ld::FetchStats fs = sp->cache->prepare(layer, pk.data(), n);
          sp->t_pool += std::chrono::duration<double>(t1 - t0).count();
          sp->t_slab += since(t1);
          sp->slab_fetch += fs.misses;
          sp->evictions += fs.evictions;
          return sp->cache->table(layer);
        });
        s.max_promos = cpu ? c.cpu_promote : 0;
        s.promote_min = c.cpu_promote_min;
        if (cpu) {  // c542: decode rows: slab picks on the card, misses on the CPU (a free slab slot is filled instead while one exists)
          ld::CpuExpertPool *cp = cpu.get();
          std::vector<ld::CpuExpertJob> *jobs = &cpu_jobs;
          std::vector<float> *outv = &cpu_out;
          int *kp = &cpu_k;
          const int H = cfg.hidden, I = cfg.moe_inter;
          const float lim = static_cast<float>(cfg.swiglu_limit);
          CpuCheck *chk = &cpu_chk;
          const uint16_t **xpp = &cpu_x;
          const ld::ExpertSlot *xs = &xslot;
          s.fwd->set_cpu_experts(
              [sp, srcp, tr, cp, jobs, outv, kp, H, xpp](int layer, const int32_t *picks, const float *w, int n, const uint16_t *x, int32_t *sel) -> ld::ExpertPtrs {
                *xpp = x;
                if (tr->f) {
                  std::fprintf(tr->f, "%s\t%d\t%d\t%d\t", tr->prompt.c_str(), tr->pass, tr->step, layer);
                  for (int j = 0; j < n; ++j) std::fprintf(tr->f, "%s%d", j ? "," : "", picks[j]);
                  std::fprintf(tr->f, "\n");
                }
                sp->retire(false);  // c542: promotions that landed are resident from now on
                std::vector<int> slab, miss, missj, all;
                int64_t free_left = sp->cache->free_slots();
                for (int j = 0; j < n; ++j) {
                  sel[j] = -1;
                  const int e = picks[j];
                  if (e < 0) continue;
                  all.push_back(e);
                  if (sp->cache->resident(layer, e)) slab.push_back(e);
                  else if (free_left > 0) slab.push_back(e), --free_left;  // a free slot: fill it (no eviction ever on this path)
                  else miss.push_back(e), missj.push_back(j);
                }
                {
                  std::set<int> u(all.begin(), all.end());
                  sp->uniq[layer] = static_cast<int>(u.size());
                  sp->picked[layer].assign(u.begin(), u.end());
                }
                const auto t0 = Clock::now();
                {
                  bool cold = false;
                  for (int e : all) cold = cold || !sp->pool->has(layer, e);
                  if (cold) sp->retire(true);  // a cold read may evict a pool slot: no promotion copy may still read one
                }
                sp->pool_reads += sp->pool->ensure(layer, all.data(), static_cast<int>(all.size()), *srcp);  // every pick pooled (cold reads)
                const auto t1 = Clock::now();
                const ld::FetchStats fs = sp->cache->prepare(layer, slab.data(), static_cast<int>(slab.size()));
                sp->t_pool += std::chrono::duration<double>(t1 - t0).count();
                sp->t_slab += since(t1);
                sp->slab_fetch += fs.misses;
                sp->evictions += fs.evictions;
                if (fs.evictions) throw std::runtime_error("CPU expert path: the slab evicted (layer " + std::to_string(layer) + ")");
                int k = 0;
                for (size_t m = 0; m < miss.size(); ++m) {
                  const uint8_t *slot = sp->pool->slot(layer, miss[m], 0);
                  if (!slot) throw std::runtime_error("CPU expert path: expert " + std::to_string(miss[m]) + " of layer " + std::to_string(layer) + " not pooled");
                  (*jobs)[static_cast<size_t>(k)] = ld::CpuExpertJob{slot, w[missj[m]], outv->data() + static_cast<size_t>(k) * H};
                  sel[missj[m]] = k++;
                }
                *kp = k;
                if (k > 0) cp->submit(x, jobs->data(), k);
                sp->cpu_served += k;
                // c542: copy this call's CPU-served experts into the slab in the background (they are hits from the next time on)
                for (size_t m = 0; m < miss.size(); ++m) {
                  if (sp->max_promos <= 0) break;
                  if (++sp->miss_count[(static_cast<int64_t>(layer) << 16) | miss[m]] < sp->promote_min) continue;  // admission: not on the first touch
                  if (static_cast<int>(sp->inflight.size()) >= sp->max_promos) continue;
                  uint8_t *dst = sp->cache->begin_promote(layer, miss[m]);
                  if (!dst) continue;
                  Stage::Promo pr;
                  pr.layer = layer, pr.expert = miss[m];
                  pr.ev = sp->dev->sycl_copy().memcpy(dst, sp->pool->slot(layer, miss[m], 0), static_cast<size_t>(sp->cache->slot_bytes()));
                  sp->inflight.push_back(std::move(pr));
                  ++sp->promos;
                }
                return sp->cache->table(layer);
              },
              [cp, outv, kp, sp, jobs, xpp, chk, H, I, lim, xs](int &rows) -> const float * {
                if (*kp > 0) cp->wait();
                if (chk->left > 0 && *kp > 0) gpu_check_experts(*sp, jobs->data(), *kp, *xpp, H, I, lim, xs->bytes, *xs, *chk);
                rows = *kp;
                return outv->data();
              });
        }
        std::fflush(stdout);
      }
      if (ep4 && !g_stop) {  // ---- c554: the all-cards MoE: one exact-TP rank per card, pools + quarter slabs over ALL layers ----------
        namespace kd = xenithium::kernels::ds41;
        const int T = static_cast<int>(S.size()), H = cfg.hidden, I = cfg.moe_inter, K = cfg.topk, NR = cfg.n_routed;
        const int nc = I / T, hc = H / T;
        const ld::ExpertSlot xs = ld::xtp_slot(H, I, T, ld::ExpertFmt::xf4);
        // c686: the card buffers and the exchange layout come from ep4_runner.hpp / ep4_sycl.hpp (one layout for the m3 and the IQ server).
        // device: x | idx | w | actq | act | yq | grp | part; pinned: act | actfull | y | yfull | (x | idx | w staging)
        const xenithium::ep4::Geom g(H, I, K, T);
        if (g.nc() != nc || g.hc() != hc) throw std::runtime_error("EP4: ep4 geometry disagrees with the server's");
        const int64_t grp_bytes = static_cast<int64_t>(kd::moe_group_ints(max_rows, K, NR)) * 4, part_bytes = static_cast<int64_t>(max_rows) * K * hc * 2;
        const int64_t d_bytes = xenithium::ep4::dev_bytes(g, max_rows, grp_bytes + part_bytes), h_bytes = xenithium::ep4::host_bytes(g, max_rows);
        for (int r = 0; r < T; ++r) {
          auto e = std::make_unique<EpCard>();
          EpCard &E = *e;
          E.rank = r;
          E.s = S[static_cast<size_t>(r)].get();
          Stage &s = *E.s;
          E.dbuf = ld::Buffer(s.budget.get(), s.budget->alloc(static_cast<size_t>(d_bytes), 256), static_cast<size_t>(d_bytes));
          E.hbuf = ld::Buffer(s.halloc.get(), s.halloc->alloc(static_cast<size_t>(h_bytes), 256), static_cast<size_t>(h_bytes));
          E.c.q = &s.dev->compute();
          uint8_t *tail = xenithium::ep4::set_dev_block(E.c, static_cast<uint8_t *>(E.dbuf.data()), g, max_rows, grp_bytes + part_bytes);
          E.c.rank = r;
          E.c.grp = reinterpret_cast<int32_t *>(tail);
          E.c.part = reinterpret_cast<uint16_t *>(tail + xenithium::ep4::ExchangeLayout::align256(grp_bytes));
          E.src = ld::make_store_source_xtp(store, T, r, ld::ExpertFmt::xf4, true);
          ld::PoolOptions po;
          po.hidden = H, po.inter = I, po.tp = 1, po.fmt = ld::ExpertFmt::xf4, po.threads = c.fill_threads, po.slot = xs;
          po.blob_bytes = 1ll << 30;
          po.cap_bytes = static_cast<int64_t>(c.pool_gib * 1073741824.0 / T);
          po.evict = true;
          E.pool = std::make_unique<ld::ExpertPool>(*s.halloc, po);
          for (int L : all_layers) E.pool->add_layer_lazy(L, NR);
          const int64_t left = static_cast<int64_t>(s.budget->budget()) - static_cast<int64_t>(s.budget->live()) - (512ll << 20);
          int64_t slots = std::min<int64_t>(left / xs.bytes, static_cast<int64_t>(cfg.layers) * NR);
          const int64_t need_min = std::min<int64_t>(RK, NR);
          if (slots < need_min) throw std::runtime_error("EP4 card " + std::to_string(r) + ": only " + std::to_string(slots) + " slice slots fit");
          ld::CacheOptions co;
          co.rank = 0, co.slots = slots, co.forbid_in_place = true;
          E.cache = std::make_unique<ld::HotCache>(*s.budget, *E.pool, all_layers, co);
          std::printf("EP4 card %d (%s): slice slot %.2f MiB, slab %lld slots = %.2f GiB (all %d layers), exchange %.1f MiB card + %.1f MiB pinned, budget live %.2f GiB\n", r,
                      s.bdf.c_str(), static_cast<double>(xs.bytes) / 1048576.0, static_cast<long long>(slots), gib(static_cast<uint64_t>(E.cache->slab_bytes())), cfg.layers,
                      static_cast<double>(d_bytes) / 1048576.0, static_cast<double>(h_bytes) / 1048576.0, gib(s.budget->live()));
          EP.push_back(std::move(e));
        }
        // c686: the exchange's view of the cards (their device / pinned views) and the pinned blocks it gathers through. The m3 server
        // runs its stages in sequence on ONE thread (run_stage below), so a home's plan / finish pair never interleaves with another's
        // and every card needs just one pinned block. (The IQ server runs its stages concurrently: per-home blocks + a mutex there,
        // iq/inc/ep4_iq.hpp.)
        std::vector<xenithium::ep4::Card> ep4_cards;
        std::vector<uint8_t *> ep4_blocks;
        for (const auto &E : EP) ep4_cards.push_back(E->c), ep4_blocks.push_back(E->c.host);
        std::vector<uint8_t *> *blocks = &ep4_blocks;
        std::vector<std::unique_ptr<xenithium::ep4::HostExchange>> pending(static_cast<size_t>(T));
        const bool grouped = env_or("XEN_DS41_MOE_GROUPED") != "0";
        const float lim = static_cast<float>(cfg.swiglu_limit);
        std::vector<std::unique_ptr<EpCard>> *ep = &EP;
        TraceCtx *tr = &trace;
        std::vector<xenithium::ep4::Card> *cards = &ep4_cards;  // c686: the exchange sees the cards' views only
        for (int hs = 0; hs < T; ++hs) {
          Stage *home = S[static_cast<size_t>(hs)].get();
          home->fwd->set_remote_moe(
              [=, &pending](int layer, int rows, const int32_t *picks, const float *wts, const uint16_t *xh, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) {
                const int np = rows * K;
                (void)idx_dev;
                (void)w_dev;
                if (tr->f) {
                  std::fprintf(tr->f, "%s\t%d\t%d\t%d\t", tr->prompt.c_str(), tr->pass, tr->step, layer);
                  for (int j = 0; j < np; ++j) std::fprintf(tr->f, "%s%d", j ? "," : "", picks[j]);
                  std::fprintf(tr->f, "\n");
                }
                std::set<int> u;
                for (int j = 0; j < np; ++j)
                  if (picks[j] >= 0) u.insert(picks[j]);
                home->uniq[layer] = static_cast<int>(u.size());
                home->picked[layer].assign(u.begin(), u.end());
                const auto t0 = Clock::now();
                for (auto &E : *ep) {
                  const int64_t rd = E->pool->ensure(layer, picks, np, *E->src);
                  if (E->rank == 0) home->pool_reads += rd;
                }
                const auto t1 = Clock::now();
                for (auto &E : *ep) {
                  const ld::FetchStats fs = E->cache->prepare(layer, picks, np);
                  if (E->rank == 0) home->slab_fetch += fs.misses, home->evictions += fs.evictions;
                  E->tbl = E->cache->table(layer);
                }
                home->t_pool += std::chrono::duration<double>(t1 - t0).count();
                home->t_slab += since(t1);
                // c686: the input fan-out (from the host copies: the pool needed the picks here anyway; no wait), the gate/up slice of
                // every card, the act slices to the pinned blocks. Then the gathers and the down slices in the finish.
                auto *ex = new xenithium::ep4::HostExchange(g, max_rows, *cards, *blocks, rows);
                ex->start_from_host(hs, rows, x_dev, xh, picks, wts, [&](xenithium::ep4::Card &C, int rws, const uint16_t *xd, const int32_t *id, const float *wd) {
                  EpCard &E = *(*ep)[static_cast<size_t>(C.rank)];
                  sycl::queue &q = *C.q;
                  kd::MoeShape gu;
                  gu.hidden = H, gu.inter = nc, gu.topk = K, gu.limit = lim, gu.c0 = 0, gu.nc = nc, gu.fmt = kd::kMoeFmtXF4;
                  kd::ExpertTable t;
                  t.gu_codes = E.tbl.gu_codes, t.dn_codes = E.tbl.dn_codes, t.gu_s8 = E.tbl.gu_s8, t.dn_s8 = E.tbl.dn_s8;
                  using Bf = sycl::ext::oneapi::bfloat16;
                  if (grouped && rows >= 8) {
                    kd::moe_group_build(q, rws, K, NR, id, nullptr, C.grp);
                    kd::moe_gate_up_grouped<Bf>(q, gu, rws, reinterpret_cast<const Bf *>(xd), id, wd, t, C.actq, C.grp, NR);
                  } else {
                    kd::moe_gate_up<Bf>(q, gu, rws, reinterpret_cast<const Bf *>(xd), id, wd, t, C.actq);
                  }
                });
                pending[hs] = std::unique_ptr<xenithium::ep4::HostExchange>(ex);  // the finish picks it up (same stage thread)
              },
              [=, &pending](int rows, float *y_dev) {
                xenithium::ep4::HostExchange &ex = *pending[hs];
                const int np = rows * K;
                ex.down_all(rows,
                            [&](xenithium::ep4::Card &C, int) {  // the same row and kernel on every card -> the same bits
                              ld::ops::fq_fp8_rows_f32(*C.q, C.act, np, I);
                            },
                            [&](xenithium::ep4::Card &C, int rws) {
                              EpCard &E = *(*ep)[static_cast<size_t>(C.rank)];
                              sycl::queue &q = *C.q;
                              kd::MoeShape dn;
                              dn.hidden = hc, dn.inter = I, dn.topk = K, dn.limit = lim, dn.c0 = 0, dn.nc = I, dn.fmt = kd::kMoeFmtXF4;
                              kd::ExpertTable t;
                              t.gu_codes = E.tbl.gu_codes, t.dn_codes = E.tbl.dn_codes, t.gu_s8 = E.tbl.gu_s8, t.dn_s8 = E.tbl.dn_s8;
                              if (grouped && rows >= 8) kd::moe_down_grouped(q, dn, rws, C.idx, t, C.act, C.yq, C.grp, NR, C.part);
                              else kd::moe_down(q, dn, rws, C.idx, t, C.act, C.yq);
                            });
                ex.land(hs, rows, y_dev);
                pending[hs].reset();
              });
        }
      }
      const double load_s = since(t_load);
      std::printf("LOAD done: %.1f s (trunk + top of %zu stages; experts are read on their first pick)\n", load_s, S.size());
      std::fflush(stdout);
      fs::create_directories(out_dir);

      // ---- the prompts: prefill + greedy decode, every stage in order, hand-off through pinned host memory ------------------------
      std::vector<uint8_t> hand, side;  // c542: side = the side hand-off (kv source rows + candidate carry)
      double decode_s = 0;
      int decode_n = 0;
      for (int pass = 0; pass < c.repeat && !g_stop; ++pass)
      for (Prompt &p : prompts) {
        if (g_stop) break;
        if (c.repeat > 1) std::printf("== pass %d of %d: %s\n", pass + 1, c.repeat, p.name.c_str());
        std::unique_ptr<e2e::St> teach;  // --teacher: the CPU reference state of this prompt
        if (!c.teacher.empty()) {
          teach = std::make_unique<e2e::St>(e2e::St::open(c.teacher + "/full40-taps-" + p.name + ".safetensors"));
          if (teach->numel("embed/ids") != static_cast<int64_t>(p.ids.size())) throw std::runtime_error("--teacher: the reference of " + p.name + " has other ids");
        }
        E::HashState hs(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map);
        for (auto &s : S) {
          s->st->reset(s->dev->compute());
          s->fwd->set_engram(&hs, &erows);
        }
        std::unique_ptr<e2e::St> gold;
        try {
          gold = std::make_unique<e2e::St>(e2e::St::open(p.st_path));
        } catch (const std::exception &e) {
          std::printf("golden taps of %s: not readable (%s): layer-0 taps are information only\n", p.name.c_str(), e.what());
        }
        std::vector<int32_t> cur = p.ids;
        std::vector<int> got_ids;
        std::vector<float> last_logits;
        const bool prof_pass = c.profile && pass + 1 == c.repeat;  // c542: the last pass is the profiled one
        ld::PhaseProfile prof;
        double t_hand = 0, p_dec_s = 0;  // c542: hand-off time in the profiled steps; this prompt's decode time
        int p_dec_n = 0;
        int64_t p_fetch = 0, p_reads = 0, p_cpu = 0;
        double p_blk = 0, p_cpuw = 0;  // c542: host blocked on the cards / on the CPU experts (decode steps)
        trace.prompt = p.name;
        trace.pass = pass;
        for (int step = 0; step < c.tokens && !g_stop; ++step) {
          trace.step = step;
          const int n = static_cast<int>(cur.size());
          const bool prefill = step == 0;
          std::map<int, std::pair<double, double>> hstat;  // layer -> (|h|max, rms) of this call
          std::map<int, std::vector<uint16_t>> outh;       // prefill only: layer -> the 4 streams after the layer (bf16 [n][4D]), dumped for the per-layer compare
          for (auto &s : S) {
            s->uniq.clear();
            s->picked.clear();
            s->pool_reads = s->slab_fetch = s->evictions = s->cpu_served = 0;
            s->t_pool = s->t_slab = 0;
            s->fwd->set_tap([&, prefill](const std::string &name, const void *host, const char *dtype, int64_t rows, int64_t cols) {
              const int64_t k = rows * cols;
              const bool is_bf = std::strcmp(dtype, "bf16") == 0, is_f = std::strcmp(dtype, "f32") == 0;
              if (name.size() > 6 && name.compare(name.size() - 6, 6, "/out_h") == 0 && is_bf) {
                const int L = std::atoi(name.c_str() + 7);
                double mx = 0, ss = 0;
                const uint16_t *h = static_cast<const uint16_t *>(host);
                for (int64_t i = 0; i < k; ++i) {
                  const double v = bf16f(h[i]);
                  mx = std::max(mx, std::fabs(v));
                  ss += v * v;
                }
                hstat[L] = {mx, std::sqrt(ss / static_cast<double>(std::max<int64_t>(1, k)))};
                if (prefill) outh[L].assign(h, h + k);
              }
              // layer 0 of the prefill: the same call as the 2-layer fq1 golden (layer 0 reads the embedding in both models)
              if (!prefill || !gold || (name.compare(0, 9, "layers.0/") != 0 && name.compare(0, 9, "layers.0.") != 0)) return;
              if (!is_bf && !is_f) return;
              std::string gn = gold->has(name) ? name : (gold->has(name + "/out") ? name + "/out" : "");
              if (gn.empty() || gold->numel(gn) != k) return;
              std::vector<float> a(static_cast<size_t>(k));
              if (is_bf) {
                const uint16_t *h = static_cast<const uint16_t *>(host);
                for (int64_t i = 0; i < k; ++i) a[static_cast<size_t>(i)] = bf16f(h[i]);
              } else {
                std::memcpy(a.data(), host, static_cast<size_t>(k) * 4);
              }
              const std::vector<float> b = gold->f32(gn);
              const e2e::Stat stt = e2e::compare(a.data(), b.data(), k);
              DevTapRow t;
              t.stage = 0;
              t.layer = 0;
              t.name = p.name + ":" + gn;
              t.rel_l2 = stt.rel_l2;
              const HostGateRow *hr = have_host ? find_host_row(host_rows, p.name + "/prefill" + c.host_tag, gn) : nullptr;
              if (hr) {
                t.has_host = true;
                t.gate = gate_for(hr->rel_l2, c.host_factor, c.gate_floor);
                t.verdict = (stt.rel_l2 <= t.gate && stt.n_nonfinite_mismatch == 0) ? Verdict::Pass : Verdict::Fail;
              }
              std::printf("  tap %-34s rel_l2 %.3e cos %.6f max %.3e gate %s -> %s\n", gn.c_str(), stt.rel_l2, stt.cosine, stt.max_abs,
                          t.has_host ? std::to_string(t.gate).c_str() : "info", t.has_host ? verdict_name(t.verdict) : "info");
              taps.push_back(t);
            });
          }
          if (!prefill && !c.decode_taps)  // c542: decode steps run without taps (no host copy + wait per layer): the real speed
            for (auto &s : S) s->fwd->set_tap(nullptr);
          const bool prof_step = prof_pass && !prefill;
          for (auto &s : S) s->fwd->set_profile(prof_step ? &prof : nullptr);
          std::vector<float> logits;
          const auto t0 = Clock::now();
          {
            Heartbeat hb(p.name + (prefill ? " prefill " + std::to_string(n) + " tokens" : " decode step " + std::to_string(step)));
            for (size_t i = 0; i < S.size() && !g_stop; ++i) {
              Stage &s = *S[i];
              if (!s.first && prefill && teach) {  // teacher-forced: the reference state after layer F-1 instead of the previous card's
                const int F = s.layers.front();
                const std::string hn = "layers." + std::to_string(F - 1) + "/out_h", pn = "layers." + std::to_string(F - 1) + "/pre_mix";
                const int64_t sb = static_cast<int64_t>(n) * cfg.hc_mult * cfg.hidden * 2;
                if (teach->numel(hn) * 2 != sb || teach->numel(pn) != static_cast<int64_t>(n) * cfg.hc_mult) throw std::runtime_error("--teacher: " + hn + " / " + pn + " shape");
                std::vector<uint8_t> tb(static_cast<size_t>(s.fwd->handoff_bytes(n)), 0);
                std::memcpy(tb.data(), teach->ptr(hn), static_cast<size_t>(sb));
                const std::vector<float> pm = teach->f32(pn);
                float *coef = reinterpret_cast<float *>(tb.data() + sb);
                const int nc = static_cast<int>((tb.size() - static_cast<size_t>(sb)) / 4 / static_cast<size_t>(n));  // floats per coefficient row
                for (int r = 0; r < n; ++r)
                  for (int h = 0; h < cfg.hc_mult; ++h) coef[static_cast<size_t>(r) * nc + h] = pm[static_cast<size_t>(r) * cfg.hc_mult + h];  // pre only; post / comb are never read from the carry
                std::printf("  TEACHER-FORCED: stage %d starts layer %d from the CPU reference state of layer %d\n", s.index, F, F - 1);
                s.fwd->import_handoff(n, tb.data());
              } else if (!s.first) {
                const auto th = Clock::now();
                s.fwd->import_handoff(n, hand.data());
                if (prof_step) t_hand += since(th);
              }
              if (s.side_im >= 0) {  // c542
                const auto th = Clock::now();
                s.fwd->import_side(*s.st, n, side);
                if (prof_step) t_hand += since(th);
              }
              std::vector<float> out = s.fwd->run_stage(s.mw, *s.st, cur.data(), n, s.first, s.last);
              if (!s.last) {
                const auto th = Clock::now();
                hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(n)));
                s.fwd->export_handoff(n, hand.data());
                if (s.side_ex >= 0) s.fwd->export_side(*s.st, n, side);
                if (prof_step) t_hand += since(th);
              } else {
                logits = std::move(out);
              }
            }
          }
          const double dt = since(t0);
          if (g_stop) break;
          if (logits.empty()) throw std::runtime_error("the last stage returned no logits");
          int64_t reads = 0, fetch = 0, evict = 0, cpus = 0;
          double tp = 0, ts = 0;
          for (auto &s : S) reads += s->pool_reads, fetch += s->slab_fetch, evict += s->evictions, tp += s->t_pool, ts += s->t_slab, cpus += s->cpu_served;
          for (auto &s : S)
            for (const auto &kv : s->uniq) {
              LayerRow r;
              r.prompt = p.name, r.step = step, r.layer = kv.first, r.uniq = kv.second;
              auto it = hstat.find(kv.first);
              if (it != hstat.end()) r.hmax = it->second.first, r.hrms = it->second.second;
              layer_rows.push_back(r);
            }
          if (!prefill) decode_s += dt, ++decode_n;
          if (!prefill) p_dec_s += dt, ++p_dec_n, p_fetch += fetch, p_reads += reads, p_cpu += cpus;
          for (auto &s : S) {
            double b = 0, cw = 0;
            s->fwd->take_block_times(b, cw);
            if (!prefill) p_blk += b, p_cpuw += cw;
          }
          // top10 of the cards
          std::vector<int> idx(logits.size());
          for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
          std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int b) { return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]; });
          const int got = idx[0];
          got_ids.push_back(got);
          bool finite = true;
          for (float v : logits) finite = finite && std::isfinite(v);
          if (!finite) ++numeric_fail;
          last_logits = logits;
          std::printf("%s step %d (%s, %d rows): %.2f s, token %d logit %.4f; experts: %lld read into the pool (%.1f s), %lld to the slab (%.1f s), %lld evicted, %lld on the CPU%s\n",
                      p.name.c_str(), step, prefill ? "prefill" : "decode", n, dt, got, logits[static_cast<size_t>(got)], static_cast<long long>(reads), tp,
                      static_cast<long long>(fetch), ts, static_cast<long long>(evict), static_cast<long long>(cpus), finite ? "" : "; NON-FINITE logits");
          std::string top_s;
          for (int j = 0; j < 10; ++j) top_s += " " + std::to_string(idx[static_cast<size_t>(j)]) + ":" + std::to_string(logits[static_cast<size_t>(idx[static_cast<size_t>(j)])]).substr(0, 7);
          std::printf("  card top10:%s\n", top_s.c_str());
          if (prefill) {
            for (const LayerRow &r : layer_rows)
              if (r.prompt == p.name && r.step == 0) std::printf("  layer %2d: unique experts %3d, |h|max %.4g, rms %.4g\n", r.layer, r.uniq, r.hmax, r.hrms);
            {  // the per-layer dump of the prefill: out_h of every layer in layer order (bf16), and the unique routed experts of every layer
              const std::string hf = out_dir + "/m3-" + p.name + "-prefill-outh.bf16";
              if (std::FILE *f = std::fopen(hf.c_str(), "wb")) {
                for (const auto &kv : outh) std::fwrite(kv.second.data(), 2, kv.second.size(), f);
                std::fclose(f);
              }
              if (std::FILE *f = std::fopen((out_dir + "/m3-" + p.name + "-prefill-experts.tsv").c_str(), "w")) {
                std::fprintf(f, "layer\texperts\n");
                for (auto &st : S)
                  for (const auto &kv : st->picked) {
                    std::fprintf(f, "%d\t", kv.first);
                    for (size_t j = 0; j < kv.second.size(); ++j) std::fprintf(f, "%s%d", j ? "," : "", kv.second[j]);
                    std::fprintf(f, "\n");
                  }
                std::fclose(f);
              }
            }
            const std::string lf = out_dir + "/m3-" + p.name + "-logits0.f32";
            if (std::FILE *f = std::fopen(lf.c_str(), "wb")) {
              std::fwrite(logits.data(), 4, logits.size(), f);
              std::fclose(f);
            }
            if (p.have_top) {
              double maxd = 0;
              std::string gl;
              for (const DevGoldenTop &gt : p.top.top10) {
                const double d = logits[static_cast<size_t>(gt.id)] - gt.logit;
                maxd = std::max(maxd, std::fabs(d));
                gl += " " + std::to_string(gt.id) + ":" + std::to_string(logits[static_cast<size_t>(gt.id)]).substr(0, 7) + "(g " + std::to_string(gt.logit).substr(0, 7) + ")";
              }
              const bool drift = maxd > kMaxLogitDrift;
              if (drift) ++numeric_fail;
              std::printf("  golden top10 on the card:%s\n  max |card - golden| logit over the golden top10: %.4f (limit %.1f) -> %s\n", gl.c_str(), maxd,
                          kMaxLogitDrift, drift ? "FAIL" : "ok");
              greedy.push_back(greedy_row(0, got, p.top.top10[0].id, p.top.top10[0].logit, p.top.top10.size() > 1 ? p.top.top10[1].logit : p.top.top10[0].logit,
                                          p.top.top10[0].text));
              GreedyRow &g = greedy.back();
              const double sp = ref_spread_of(spread, p.name, c.ref_spread_floor);
              if (g.verdict != Verdict::Pass) g.verdict = flip_verdict(g.margin, c.margin_warn, sp);  // c542: the margin rule
              if (!finite) g.verdict = Verdict::Fail;
              std::printf("%s token 0: got %d, golden %d (\"%s\"), golden margin %.4f, reference spread %.4f -> %s\n", p.name.c_str(), g.got, g.golden,
                          g.golden_text.c_str(), g.margin, sp, verdict_name(g.verdict));
            }
          }
          std::fflush(stdout);
          cur.assign(1, got);
        }
        for (auto &s : S) s->fwd->set_tap(nullptr);
        for (auto &s : S) s->fwd->set_profile(nullptr);
        if (p_dec_n > 0)  // c542: one line per pass and prompt, grep SPEED
          std::printf("SPEED pass %d %s: %d decode tokens in %.3f s = %.2f tok/s (%.1f ms/token; %s; %lld slab fetches = %.1f/token, %.1f CPU experts/token, %lld pool reads)%s\n", pass + 1,
                      p.name.c_str(), p_dec_n, p_dec_s, p_dec_n / p_dec_s, 1e3 * p_dec_s / p_dec_n, c.decode_taps ? "decode taps ON" : "no decode taps",
                      static_cast<long long>(p_fetch), static_cast<double>(p_fetch) / p_dec_n, static_cast<double>(p_cpu) / p_dec_n, static_cast<long long>(p_reads),
                      prof_pass ? " [PROFILED: waits at every phase]" : "");
        if (p_dec_n > 0)
          std::printf("HOST pass %d %s: per token %.1f ms wall = %.1f ms blocked on the cards + %.1f ms waiting for CPU experts + %.1f ms host work (submit, plan, hand-off)\n",
                      pass + 1, p.name.c_str(), 1e3 * p_dec_s / p_dec_n, 1e3 * p_blk / p_dec_n, 1e3 * p_cpuw / p_dec_n, 1e3 * (p_dec_s - p_blk - p_cpuw) / p_dec_n);
        if (prof_pass && p_dec_n > 0) {  // c542: where a decode token goes (every phase drained: the sum is the profiled step, slower than the real one)
          double tot = t_hand;
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) tot += prof.sec[i];
          std::printf("PROFILE %s (%d decode tokens, %zu stages; per token, phases drained one by one):\n", p.name.c_str(), p_dec_n, S.size());
          std::vector<int> order;
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) order.push_back(i);
          std::sort(order.begin(), order.end(), [&](int a, int b) { return prof.sec[a] > prof.sec[b]; });
          for (int i : order)
            if (prof.calls[i] > 0)
              std::printf("PROFILE   %-26s %8.3f ms/token %5.1f %%  (%lld calls/token, %.1f us each)\n", ld::PhaseProfile::name(i), 1e3 * prof.sec[i] / p_dec_n,
                          100.0 * prof.sec[i] / tot, static_cast<long long>(prof.calls[i] / p_dec_n), 1e6 * prof.sec[i] / static_cast<double>(prof.calls[i]));
          std::printf("PROFILE   %-26s %8.3f ms/token %5.1f %%\n", "stage hand-off (host)", 1e3 * t_hand / p_dec_n, 100.0 * t_hand / tot);
          std::printf("PROFILE   %-26s %8.3f ms/token (wall of the profiled steps %.3f ms/token)\n", "SUM", 1e3 * tot / p_dec_n, 1e3 * p_dec_s / p_dec_n);
        }
        // decode-path self-check: one prefill of prompt + the first T-1 greedy tokens must give the last decode step's logits (same position,
        // same weights; only the call shape differs: KV ring, compressed pools, top-k, positions all rebuilt in one pass)
        if (!g_stop && got_ids.size() >= 2 && !last_logits.empty()) {
          std::vector<int32_t> full = p.ids;
          for (size_t j = 0; j + 1 < got_ids.size(); ++j) full.push_back(got_ids[j]);
          E::HashState hs2(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map);
          for (auto &s : S) {
            s->st->reset(s->dev->compute());
            s->fwd->set_engram(&hs2, &erows);
          }
          std::vector<float> pf;
          const auto t1 = Clock::now();
          {
            trace.step = -1;  // c542: the check prefill's picks are marked step -1 in the trace
            Heartbeat hb(p.name + " decode-vs-prefill check, " + std::to_string(full.size()) + " tokens");
            const int n = static_cast<int>(full.size());
            for (size_t i = 0; i < S.size() && !g_stop; ++i) {
              Stage &s = *S[i];
              if (!s.first) s.fwd->import_handoff(n, hand.data());
              if (s.side_im >= 0) s.fwd->import_side(*s.st, n, side);  // c542
              std::vector<float> out = s.fwd->run_stage(s.mw, *s.st, full.data(), n, s.first, s.last);
              if (!s.last) {
                hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(n)));
                s.fwd->export_handoff(n, hand.data());
                if (s.side_ex >= 0) s.fwd->export_side(*s.st, n, side);
              } else {
                pf = std::move(out);
              }
            }
          }
          if (!g_stop && pf.size() == last_logits.size()) {
            double dot = 0, na = 0, nb = 0, md = 0;
            int a1 = 0, a2 = -1;
            for (size_t i = 0; i < pf.size(); ++i) {
              dot += static_cast<double>(pf[i]) * last_logits[i], na += static_cast<double>(pf[i]) * pf[i], nb += static_cast<double>(last_logits[i]) * last_logits[i];
              md = std::max(md, std::fabs(static_cast<double>(pf[i]) - last_logits[i]));
              if (pf[i] > pf[static_cast<size_t>(a1)]) a1 = static_cast<int>(i);
            }
            for (size_t i = 0; i < pf.size(); ++i)
              if (static_cast<int>(i) != a1 && (a2 < 0 || pf[i] > pf[static_cast<size_t>(a2)])) a2 = static_cast<int>(i);
            const double cosv = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
            consist.push_back(greedy_row(static_cast<int>(got_ids.size()) - 1, got_ids.back(), a1, pf[static_cast<size_t>(a1)], pf[static_cast<size_t>(a2)], "prefill argmax"));
            GreedyRow &g = consist.back();
            if (g.verdict != Verdict::Pass) g.verdict = (g.margin < c.margin_warn) ? Verdict::Warn : Verdict::Fail;
            std::printf("%s decode-vs-prefill (position %zu): %.2f s; decode token %d, prefill argmax %d (margin %.4f), cos %.6f, max |d| %.4f -> %s\n", p.name.c_str(),
                        full.size() - 1, since(t1), g.got, g.golden, g.margin, cosv, md, verdict_name(g.verdict));
          } else if (!g_stop) {
            std::printf("%s decode-vs-prefill: no logits from the check prefill\n", p.name.c_str());
            ++numeric_fail;
          }
          std::fflush(stdout);
        }
        std::string line = p.name + "\t";
        for (size_t j = 0; j < got_ids.size(); ++j) line += (j ? "," : "") + std::to_string(got_ids[j]);
        token_lines.push_back(line);
        std::printf("%s greedy ids: %s\n", p.name.c_str(), line.substr(p.name.size() + 1).c_str());
      }
      if (trace.f) std::fclose(trace.f), trace.f = nullptr;
      if (c.cpu_check > 0)
        std::printf("CPUCHECK %lld CPU-served experts recomputed on the card: %lld of %lld output floats differ (max |d| %.3g) -> %s\n",
                    static_cast<long long>(cpu_chk.experts), static_cast<long long>(cpu_chk.diff), static_cast<long long>(cpu_chk.elems), cpu_chk.maxd,
                    cpu_chk.diff == 0 ? "BIT-IDENTICAL" : "DIFFERENT");
      int64_t pooled = 0, pool_bytes = 0, pool_evicted = 0;
      for (auto &s : S)
        if (s->pool) pooled += s->pool->pooled_total(), pool_bytes += s->pool->bytes(), pool_evicted += s->pool->evicted();
      for (auto &e : EP) pool_bytes += e->pool->bytes(), pool_evicted += e->pool->evicted();  // c554: experts held = the rank-0 pool's count
      if (!EP.empty()) pooled = EP[0]->pool->pooled_total();
      std::printf("RESULT load %.1f s; decode %d tokens in %.2f s = %.3f tok/s (cold pool and slab included); pool %lld experts held, %.1f GiB pinned, %lld evicted\n", load_s,
                  decode_n, decode_s, decode_n ? decode_n / decode_s : 0.0, static_cast<long long>(pooled), gib(static_cast<uint64_t>(pool_bytes)),
                  static_cast<long long>(pool_evicted));
      for (auto &e : EP) {  // c554
        const ld::FetchStats &fs = e->cache->stats();
        std::printf("EP4 card %d slab: %lld hits, %lld misses, %lld evictions, %.1f GiB fetched\n", e->rank, static_cast<long long>(fs.hits),
                    static_cast<long long>(fs.misses), static_cast<long long>(fs.evictions), gib(static_cast<uint64_t>(fs.fetched_bytes)));
      }
      for (auto &s : S) {
        if (!s->cache) continue;
        const ld::FetchStats &fs = s->cache->stats();
        std::printf("stage %d slab: %lld hits, %lld misses, %lld evictions, %.1f GiB fetched, %lld background promotions (%lld landed)\n", s->index,
                    static_cast<long long>(fs.hits), static_cast<long long>(fs.misses), static_cast<long long>(fs.evictions), gib(static_cast<uint64_t>(fs.fetched_bytes)),
                    static_cast<long long>(s->promos), static_cast<long long>(s->cache->promoted()));
      }
      for (auto &s : S) s->dev->compute().wait();
    } catch (const ld::InPlaceForbidden &e) {
      std::fprintf(stderr, "xenithium-ds41-m3: %s\nxenithium-ds41-m3: exit 4, in-place host read forbidden: the slab is too small for one layer's picks\n", e.what());
      exit_code = 4;
    } catch (const ld::PoolFull &e) {
      std::fprintf(stderr, "xenithium-ds41-m3: %s\nxenithium-ds41-m3: exit 4, the lazy host pool reached --pool-gib\n", e.what());
      exit_code = 4;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "xenithium-ds41-m3: %s\n", e.what());
      exit_code = 5;
    }
    for (auto &s : S) {
      try { s->dev->compute().wait(); } catch (...) {}
    }
    EP.clear();  // c554: the EP buffers / slabs come from the stage budgets (queues drained above)
    // free in order, then the leak check per card
    for (auto &s : S) {
      s->st.reset();
      s->fwd.reset();
      s->chk_buf = ld::Buffer();
      s->cache.reset();
      s->mw = ld::ModelWeights();
      leaked += s->budget->live();
    }
  }

  // ---- the report and the exit code --------------------------------------------------------------------------------------------------
  {
    std::string werr;
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (!write_taps_tsv(out_dir + "/m3-device-taps.tsv", taps, werr)) std::fprintf(stderr, "xenithium-ds41-m3: cannot write the tap report: %s\n", werr.c_str());
    if (std::FILE *f = std::fopen((out_dir + "/m3-layers.tsv").c_str(), "w")) {
      std::fprintf(f, "prompt\tstep\tlayer\tunique_experts\thmax\thrms\n");
      for (const LayerRow &r : layer_rows) std::fprintf(f, "%s\t%d\t%d\t%d\t%.6g\t%.6g\n", r.prompt.c_str(), r.step, r.layer, r.uniq, r.hmax, r.hrms);
      std::fclose(f);
    }
    if (std::FILE *f = std::fopen((out_dir + "/m3-tokens.tsv").c_str(), "w")) {
      std::fprintf(f, "prompt\tgreedy_ids\n");
      for (const std::string &l : token_lines) std::fprintf(f, "%s\n", l.c_str());
      std::fclose(f);
    }
    std::printf("report: %s/{m3-device-taps,m3-layers,m3-tokens}.tsv (%zu layer-0 taps)\n", out_dir.c_str(), taps.size());
  }
  int npass = 0, nfail = 0, nwarn = 0;
  for (const DevTapRow &t : taps)
    if (t.has_host) (t.verdict == Verdict::Fail ? nfail : npass)++;
  for (const GreedyRow &r : greedy) (r.verdict == Verdict::Fail ? nfail : r.verdict == Verdict::Warn ? nwarn : npass)++;
  for (const GreedyRow &r : consist) (r.verdict == Verdict::Fail ? nfail : r.verdict == Verdict::Warn ? nwarn : npass)++;
  nfail += numeric_fail;
  if (exit_code == 0) {
    if (g_stop) exit_code = 5;
    else if (nfail) exit_code = 1;
    else if (greedy.size() != prompts.size() * static_cast<size_t>(c.repeat)) exit_code = 1;  // a prompt without a golden verdict is not a pass
    else if (!have_host) {  // the layer-0 taps were information only: not a full pass
      std::printf("VERDICT note: no host gate rows were loaded (--host-tsv): the layer-0 taps were not gated, so this is not a PASS\n");
      exit_code = 1;
    }
  }
  std::printf("VERDICT: %d pass, %d warn, %d fail (layer-0 taps with a host row, token 0 of every prompt vs the golden, golden-top10 logit drift, "
              "decode-vs-prefill, finite logits) -> %s\n", npass, nwarn, nfail,
              exit_code == 0 ? (nwarn ? "PASS (with WARN rows: a miss at a near-tie, read them)" : "PASS") : exit_code == 1 ? "FAIL (numerics)" : "ERROR / STOPPED");
  for (xenithium::Device &d : devs) {
    d.compute().wait();
    d.sycl_copy().wait();
  }
  std::printf("exit: queues drained, buffers freed (live after free: %llu bytes%s), total %.0f s, code %d\n", static_cast<unsigned long long>(leaked),
              leaked ? " LEAK" : "", since(t_start), exit_code);
  return exit_code;
}

}  // namespace m3
