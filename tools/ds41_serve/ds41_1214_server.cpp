// Xenithium · DeepSeek-V4.1-Flash-1214 4-Card PP4 Test Server (Job c673).
// Reuses the proven 1017 ds41 engine libraries (e2ab4d6: balanced 4-stage pipeline 0-7|8-19|20-31|32-39
// with side hand-off, DS41_TRUNK=fp8, XEN_DS41_XF4_V8=1, XEN_DS41_ROUTER_WIDE=1, XEN_DS41_QUEUE_NOPROF=1,
// XEN_DS41_MOE_GROUPED=1, XEN_DS41_ENGRAM=1, XEN_DS41_CAND=1, XEN_P2P_MODE=host, forbid_in_place=1,
// and AVX2 CPU-expert fallback) and adds:
//   - arbitrary token-ID prompts (from 1214 encoding/encoding.py tokenize_prompt),
//   - greedy AND temperature/top-p sampled decoding with EOS stop,
//   - true 4-user 4-stage pipelined concurrent decoding across all 4 cards (POST /v1/generate_batch),
//   - exact VRAM hot-expert hit-rate, slab-fill, CPU-expert, prefill/decode tok/s, and VRAM/RAM telemetry,
//   - clean loopback-only HTTP server (127.0.0.1:<port>) with exact-PID SIGTERM / /v1/shutdown drain.
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 weights and reference code are MIT.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cpu_experts.hpp"
#include "device_alloc.hpp"
#include "device_arena.hpp"
#include "device_weights.hpp"
#include "ds41/attn.hpp"
#include "ds41/moe.hpp"
#include "ds41_1214_core.hpp"
#include "engram_rows.hpp"
#include "expert_pool.hpp"
#include "forward.hpp"
#include "forward_ops.hpp"
#include "m3_device_iface.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace l0 = xenithium::l0;
namespace ld = xenithium::arch::ds41;
namespace E = xenithium::ds41::engram;
namespace J = xenithium::json;

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double gib(uint64_t b) { return static_cast<double>(b) / 1073741824.0; }
std::string env_or(const char *k) {
  const char *v = std::getenv(k);
  return v ? std::string(v) : std::string();
}

struct ServerCfg {
  std::string model;
  std::string pci;
  std::string split;
  std::string hold_stub;
  std::string pid_file;
  std::string cpu_experts = "avx2";
  int stages = 4;
  int slots = 4;
  int64_t max_ctx = 2047;
  int max_rows = 2048;
  double card_gib = 28.3;
  double pool_gib = 180.0;
  int fill_threads = 12;
  int cpu_threads = 15;
  int port = 18099;
};

struct StageStats {
  int64_t vram_hits = 0;
  int64_t slab_fills = 0;
  int64_t cpu_misses = 0;
  int64_t pool_reads = 0;
  int64_t evictions = 0;
  double t_pool = 0.0;
  double t_slab = 0.0;
  double t_block = 0.0;
  double t_cpu_wait = 0.0;
  double t_stage_busy = 0.0;
  StageStats operator-(const StageStats &o) const {
    return {vram_hits - o.vram_hits, slab_fills - o.slab_fills, cpu_misses - o.cpu_misses,
            pool_reads - o.pool_reads, evictions - o.evictions,
            t_pool - o.t_pool, t_slab - o.t_slab, t_block - o.t_block,
            t_cpu_wait - o.t_cpu_wait, t_stage_busy - o.t_stage_busy};
  }
  void add(const StageStats &o) {
    vram_hits += o.vram_hits;
    slab_fills += o.slab_fills;
    cpu_misses += o.cpu_misses;
    pool_reads += o.pool_reads;
    evictions += o.evictions;
    t_pool += o.t_pool;
    t_slab += o.t_slab;
    t_block += o.t_block;
    t_cpu_wait += o.t_cpu_wait;
    t_stage_busy += o.t_stage_busy;
  }
};

struct Stage {
  int index = 0;
  std::string bdf;
  std::vector<int> layers;
  bool first = false, last = false;
  int side_ex = -1, side_im = -1;
  bool side_carry = false;
  xenithium::Device *dev = nullptr;
  std::unique_ptr<ld::SyclAllocator> dalloc, halloc;
  std::unique_ptr<ld::BudgetAllocator> budget;
  ld::ModelWeights mw;
  std::unique_ptr<ld::ExpertSource> src;
  std::unique_ptr<ld::ExpertPool> pool;
  std::unique_ptr<ld::HotCache> cache;
  std::unique_ptr<ld::Forward> fwd;
  std::vector<std::unique_ptr<ld::SeqState>> sts;
  std::unique_ptr<E::FileRows> erows;  // per-stage FileRows (only if stage owns an Engram layer)

  // Per-stage CPU-expert scratch + leaf mutex lock held strictly between cpu_plan_ and cpu_finish_
  std::vector<ld::CpuExpertJob> cpu_jobs;
  std::vector<float> cpu_out;
  int cpu_k = 0;
  std::unique_lock<std::mutex> cpu_lk;

  // Reported static memory numbers
  double trunk_gib = 0.0, scratch_gib = 0.0, seq_total_gib = 0.0, slab_gib = 0.0, live_gib = 0.0, pool_cap_gib = 0.0;
  int64_t slab_slots = 0;

  // Cumulative counters (written ONLY by this stage's owning thread during a run)
  StageStats stats;
};

struct DrainAll {
  std::vector<xenithium::Device> *devs;
  ~DrainAll() {
    for (xenithium::Device &d : *devs) {
      try { d.compute().wait(); } catch (...) {}
      try { d.sycl_copy().wait(); } catch (...) {}
    }
  }
};

struct GenReq {
  std::string id;
  std::vector<int32_t> prompt_ids;
  int max_tokens = 128;
  double temperature = 0.0;
  double top_p = 1.0;
  uint64_t seed = 42;
  std::vector<int32_t> stop_ids = {1};
  bool profile = false;
  int prefill_chunk = 0;  // c681: rows per prefill call for THIS request (0 = the server's max_rows); the chunk-identity check compares 0 with a small value
  std::function<void(int32_t)> emit;  // c681: streamed requests get each token as it is picked (NDJSON, see /v1/generate "stream")
};

struct GenOut {
  std::string id;
  std::vector<int32_t> output_ids;
  int32_t first_token_id = -1;
  std::vector<c673::TopEntry> top5_first;
  int nonfinite = 0;
  std::string finish_reason = "length";
  int prompt_tokens = 0;
  double prefill_s = 0.0;
  double decode_s = 0.0;
  StageStats prefill_stats;
  StageStats decode_stats;  // populated for single-request generate
  std::string profile_text;
  std::string prefill_profile;  // c681: per-phase ms of the whole prompt read (summed over the stages), when the request says profile:true
};

bool is_stop(int32_t tok, const std::vector<int32_t> &stops) {
  for (int32_t s : stops)
    if (tok == s) return true;
  return false;
}

StageStats sum_stats(const std::vector<std::unique_ptr<Stage>> &S) {
  StageStats out;
  for (const auto &s : S) out.add(s->stats);
  return out;
}

void harvest_block_times(std::vector<std::unique_ptr<Stage>> &S) {
  for (auto &s : S) {
    double b = 0.0, cw = 0.0;
    s->fwd->take_block_times(b, cw);
    s->stats.t_block += b;
    s->stats.t_cpu_wait += cw;
  }
}

J::Value stats_to_json(const StageStats &st) {
  J::Value v = J::Value::object();
  const int64_t total_picks = st.vram_hits + st.slab_fills + st.cpu_misses;
  const double hit_rate = total_picks > 0 ? static_cast<double>(st.vram_hits) / static_cast<double>(total_picks) : 0.0;
  v.set("total_picks", J::Value::integer(total_picks));
  v.set("vram_hits", J::Value::integer(st.vram_hits));
  v.set("slab_fills", J::Value::integer(st.slab_fills));
  v.set("cpu_misses", J::Value::integer(st.cpu_misses));
  v.set("hit_rate", J::Value::real(hit_rate));
  v.set("pool_reads", J::Value::integer(st.pool_reads));
  v.set("evictions", J::Value::integer(st.evictions));
  v.set("t_pool_s", J::Value::real(st.t_pool));
  v.set("t_slab_s", J::Value::real(st.t_slab));
  v.set("card_block_s", J::Value::real(st.t_block));
  v.set("cpu_wait_s", J::Value::real(st.t_cpu_wait));
  v.set("stage_busy_s", J::Value::real(st.t_stage_busy));
  return v;
}

J::Value mem_snapshot_json(const std::vector<std::unique_ptr<Stage>> &S) {
  int64_t pooled = 0, pool_bytes = 0, pool_evicted = 0;
  for (const auto &s : S) {
    if (s->pool) {
      pooled += s->pool->pooled_total();
      pool_bytes += s->pool->bytes();
      pool_evicted += s->pool->evicted();
    }
  }
  J::Value m = J::Value::object();
  m.set("pool_experts", J::Value::integer(pooled));
  m.set("pool_gib", J::Value::real(gib(static_cast<uint64_t>(pool_bytes))));
  m.set("pool_evicted", J::Value::integer(pool_evicted));
  m.set("rss_gib", J::Value::real(c673::proc_rss_gib()));
  m.set("avail_gib", J::Value::real(c673::meminfo_avail_gib()));
  return m;
}

J::Value gen_out_to_json(const GenOut &o) {
  J::Value v = J::Value::object();
  if (!o.id.empty()) v.set("id", J::Value::string(o.id));
  J::Value ids = J::Value::array();
  for (int32_t x : o.output_ids) ids.push(J::Value::integer(x));
  v.set("output_ids", std::move(ids));
  v.set("first_token_id", J::Value::integer(o.first_token_id));
  J::Value t5 = J::Value::array();
  for (const auto &e : o.top5_first) {
    J::Value p = J::Value::array();
    p.push(J::Value::integer(e.id));
    p.push(J::Value::real(e.logit));
    t5.push(std::move(p));
  }
  v.set("top5_first", std::move(t5));
  v.set("nonfinite", J::Value::integer(o.nonfinite));
  v.set("finish_reason", J::Value::string(o.finish_reason));
  v.set("prompt_tokens", J::Value::integer(o.prompt_tokens));
  v.set("prefill_s", J::Value::real(o.prefill_s));
  v.set("prefill_tok_s", J::Value::real(o.prefill_s > 0.0 ? o.prompt_tokens / o.prefill_s : 0.0));
  const int dec_n = o.output_ids.size() > 1 ? static_cast<int>(o.output_ids.size()) - 1 : 0;
  v.set("generated_tokens", J::Value::integer(static_cast<int64_t>(o.output_ids.size())));
  v.set("decode_tokens", J::Value::integer(dec_n));
  v.set("decode_s", J::Value::real(o.decode_s));
  v.set("decode_tok_s", J::Value::real(o.decode_s > 0.0 ? dec_n / o.decode_s : 0.0));
  v.set("prefill_stats", stats_to_json(o.prefill_stats));
  v.set("decode_stats", stats_to_json(o.decode_stats));
  if (!o.profile_text.empty()) v.set("profile", J::Value::string(o.profile_text));
  if (!o.prefill_profile.empty()) v.set("prefill_profile", J::Value::string(o.prefill_profile));
  return v;
}

bool parse_gen_req(const J::Value &obj, GenReq &out, std::string &err, int64_t max_ctx, int max_rows) {
  if (!obj.is_object()) {
    err = "request must be a JSON object";
    return false;
  }
  if (const std::string *id = obj.get_string("id")) out.id = *id;
  const J::Value *pids = obj.get_array("prompt_ids");
  if (!pids || pids->arr.empty()) {
    err = "prompt_ids must be a non-empty integer array";
    return false;
  }
  out.prompt_ids.clear();
  out.prompt_ids.reserve(pids->arr.size());
  for (const J::Value &x : pids->arr) {
    if (!x.is_int()) {
      err = "prompt_ids contains non-integer";
      return false;
    }
    out.prompt_ids.push_back(static_cast<int32_t>(std::stoll(x.str)));
  }
  if (static_cast<int>(out.prompt_ids.size()) > max_rows) {
    err = "prompt length " + std::to_string(out.prompt_ids.size()) + " exceeds max_rows " + std::to_string(max_rows);
    return false;
  }
  if (const J::Value *mt = obj.get("max_tokens"); mt && mt->is_number()) out.max_tokens = std::max(1, static_cast<int>(mt->num));
  if (const J::Value *tp = obj.get("temperature"); tp && tp->is_number()) out.temperature = tp->num;
  if (const J::Value *pp = obj.get("top_p"); pp && pp->is_number()) out.top_p = pp->num;
  if (const J::Value *sd = obj.get("seed"); sd && sd->is_number()) out.seed = static_cast<uint64_t>(sd->num);
  if (const J::Value *pc = obj.get("prefill_chunk"); pc && pc->is_number()) out.prefill_chunk = std::max(0, static_cast<int>(pc->num));
  if (const J::Value *pr = obj.get("profile"); pr && pr->is_bool()) out.profile = pr->b;
  if (const J::Value *st = obj.get_array("stop_ids")) {
    out.stop_ids.clear();
    for (const J::Value &x : st->arr)
      if (x.is_int()) out.stop_ids.push_back(static_cast<int32_t>(std::stoll(x.str)));
  }
  if (static_cast<int64_t>(out.prompt_ids.size()) >= max_ctx) {
    err = "prompt length reaches or exceeds max_ctx";
    return false;
  }
  return true;
}

bool send_all(int fd, const std::string &data) {
  size_t off = 0;
  while (off < data.size()) {
    const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool parse_cli(int argc, char **argv, ServerCfg &c, std::string &err) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char *flag) -> std::string {
      if (i + 1 >= argc) {
        err = std::string("missing value for ") + flag;
        return {};
      }
      return argv[++i];
    };
    if (a == "--model") c.model = need("--model");
    else if (a == "--pci") c.pci = need("--pci");
    else if (a == "--split") c.split = need("--split");
    else if (a == "--hold-stub") c.hold_stub = need("--hold-stub");
    else if (a == "--pid-file") c.pid_file = need("--pid-file");
    else if (a == "--cpu-experts") c.cpu_experts = need("--cpu-experts");
    else if (a == "--stages") c.stages = std::atoi(need("--stages").c_str());
    else if (a == "--slots") c.slots = std::atoi(need("--slots").c_str());
    else if (a == "--ctx") c.max_ctx = std::atoll(need("--ctx").c_str());
    else if (a == "--max-rows") c.max_rows = std::atoi(need("--max-rows").c_str());
    else if (a == "--card-gib") c.card_gib = std::atof(need("--card-gib").c_str());
    else if (a == "--pool-gib") c.pool_gib = std::atof(need("--pool-gib").c_str());
    else if (a == "--fill-threads") c.fill_threads = std::atoi(need("--fill-threads").c_str());
    else if (a == "--cpu-threads") c.cpu_threads = std::atoi(need("--cpu-threads").c_str());
    else if (a == "--port") c.port = std::atoi(need("--port").c_str());
    else if (a == "--help" || a == "-h") {
      std::printf("usage: xenithium-ds41-1214 --model DIR --pci BDF,... --hold-stub PATH [--stages 4] [--slots 4] [--ctx 2047] [--max-rows 2048] [--card-gib 28.3] [--pool-gib 180] [--cpu-experts avx2|off] [--cpu-threads 15] [--port 18099] [--pid-file FILE]\n");
      std::exit(0);
    } else {
      err = "unknown arg: " + a;
      return false;
    }
    if (!err.empty()) return false;
  }
  if (c.model.empty()) { err = "--model required"; return false; }
  if (c.pci.empty()) { err = "--pci required"; return false; }
  if (c.hold_stub.empty()) {
    const char *h = std::getenv("HOME");
    c.hold_stub = std::string(h ? h : "/root") + "/larry-ds/start-ds41-8slot.sh";
  }
  if (c.slots < 1 || c.slots > 8) { err = "--slots must be 1..8"; return false; }
  if (c.port < 1024 || c.port > 65535) { err = "--port must be 1024..65535"; return false; }
  return true;
}

int refuse(const std::string &why) {
  std::fprintf(stderr, "xenithium-ds41-1214: REFUSED (no card opened): %s\n", why.c_str());
  return 3;
}

}  // namespace

int main(int argc, char **argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::signal(SIGPIPE, SIG_IGN);
  const auto t_boot = Clock::now();

  ServerCfg cfg_cli;
  std::string err;
  if (!parse_cli(argc, argv, cfg_cli, err)) {
    std::fprintf(stderr, "xenithium-ds41-1214: %s\n", err.c_str());
    return 2;
  }

  // ---- Safety guards BEFORE opening any Level Zero device ------------------------------------------------------
  const char *am = std::getenv("ZE_AFFINITY_MASK"), *ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
  if (!am || !*am) return refuse("ZE_AFFINITY_MASK is not set");
  if (!ds || std::string(ds).rfind("level_zero:", 0) != 0) return refuse("ONEAPI_DEVICE_SELECTOR must start with level_zero:");
  if (env_or("XEN_DS41_ENGRAM") != "1" || env_or("XEN_DS41_CAND") != "1")
    return refuse("XEN_DS41_ENGRAM=1 and XEN_DS41_CAND=1 are required");
  const std::string p2p = env_or("XEN_P2P_MODE");
  if (!p2p.empty() && p2p != "host") return refuse("XEN_P2P_MODE must be host (no P2P across root complexes)");
  ::setenv("XEN_P2P_MODE", "host", 0);

  // c681: the hold stub is octo's own guard (a production service it keeps from starting beside us). `--hold-stub off` (what scripts/start-ds41.sh passes) skips it.
  if (cfg_cli.hold_stub != "off" && !c673::check_hold_stub_file(cfg_cli.hold_stub, err)) return refuse(err);

  // c542 proven bit-neutral speed defaults
  static const char *const kDefaults[][2] = {
      {"XEN_DS41_ROUTER_WIDE", "1"},
      {"XEN_DS41_QUEUE_NOPROF", "1"},
      {"DS41_TRUNK", "fp8"},
      {"XEN_DS41_XF4_V8", "1"},
      {"XEN_DS41_MOE_GROUPED", "1"},
  };
  for (const auto &d : kDefaults) {
    if (!std::getenv(d[0])) {
      ::setenv(d[0], d[1], 0);
      std::printf("env default: %s=%s\n", d[0], d[1]);
    }
  }

  const auto stages_pci = m3::stage_order(cfg_cli.pci, cfg_cli.stages, err);
  if (stages_pci.empty()) return refuse(err);
  const auto cpu_cfg = m3::cpu_expert_config(cfg_cli.cpu_experts, cfg_cli.cpu_threads);
  if (cpu_cfg.mode != m3::CpuExpertsMode::Off && cpu_cfg.threads <= 0) return refuse(cpu_cfg.why);

  if (!cfg_cli.pid_file.empty()) {
    std::ofstream pf(cfg_cli.pid_file);
    if (pf) pf << ::getpid() << "\n";
  }

  // ---- S0: verify visible Level Zero devices match --pci exactly -----------------------------------------------
  l0::Loader loader = l0::Loader::open();
  if (loader.size() != stages_pci.size())
    return refuse(std::to_string(loader.size()) + " devices visible, --pci names " + std::to_string(stages_pci.size()));
  std::vector<size_t> dev_index;
  for (const m3::StageCard &sc : stages_pci) {
    size_t found = loader.size();
    for (size_t k = 0; k < loader.size(); ++k)
      if (loader.info(k).pci_bdf() == sc.bdf) found = k;
    if (found == loader.size()) return refuse("card " + sc.bdf + " not among visible devices");
    for (size_t k : dev_index)
      if (k == found) return refuse("duplicate card " + sc.bdf);
    dev_index.push_back(found);
    const l0::DeviceInfo info = loader.info(found);
    std::printf("S0 stage %d: %s, pci %s (L0 mask idx %zu), vram %.2f GiB, %u EUs\n",
                sc.index, info.name.c_str(), info.pci_bdf().c_str(), found, gib(info.vram_bytes), info.eu_total());
  }
  std::fflush(stdout);

  std::vector<xenithium::Device> devs;
  devs.reserve(stages_pci.size());
  for (const m3::StageCard &sc : stages_pci) {
    xenithium::Device dev = xenithium::Device::open(loader, dev_index[static_cast<size_t>(sc.index)]);
    const size_t slm = dev.compute().get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t need = xenithium::kernels::ds41::kCoreSlmBytes;
    if (slm < need) {
      std::fprintf(stderr, "S0 STOP: SLM %zu < %zu on stage %d\n", slm, need, sc.index);
      return 4;
    }
    const uint64_t cap = static_cast<uint64_t>(cfg_cli.card_gib * 1073741824.0);
    if (cap > dev.budget_vram()) {
      std::fprintf(stderr, "S0 STOP: --card-gib %.2f > budget %.2f on stage %d\n", cfg_cli.card_gib, gib(dev.budget_vram()), sc.index);
      return 4;
    }
    devs.push_back(std::move(dev));
  }

  uint64_t leaked = 0;
  int exit_code = 0;
  {
    std::vector<std::unique_ptr<Stage>> S;
    DrainAll drain{&devs};
    try {
      const ld::Store store = ld::Store::open({cfg_cli.model});
      const auto &mcfg = store.config();
      const auto split = m3::stage_layers_balanced(cfg_cli.stages, mcfg.layers, mcfg.kv_sources, mcfg.index_sources, mcfg.candidate_source);
      if (static_cast<int>(split.size()) != cfg_cli.stages) throw std::runtime_error("balanced split mismatch");

      // Side hand-off resolution (layer 20 -> stage 3)
      std::vector<int> side_src(split.size(), -1);
      std::vector<bool> side_carry(split.size(), false);
      {
        const auto roles = xenithium::arch::deepseek41::role_table(mcfg);
        for (size_t si = 0; si < split.size(); ++si) {
          auto on = [&](size_t k, int src) { return std::find(split[k].begin(), split[k].end(), src) != split[k].end(); };
          for (int l : split[si]) {
            const auto &r = roles[static_cast<size_t>(l)];
            if (r.topk_from >= 0 && !on(si, r.topk_from)) throw std::runtime_error("topk_from crosses stage");
            if (r.kv_from >= 0 && !on(si, r.kv_from)) {
              if (si == 0 || !on(si - 1, r.kv_from)) throw std::runtime_error("kv_from > 1 stage back");
              side_src[si] = r.kv_from;
            }
            if (r.uses_candidates && !on(si, mcfg.candidate_source)) {
              if (si == 0 || !on(si - 1, mcfg.candidate_source) || side_src[si] != mcfg.candidate_source)
                throw std::runtime_error("candidate_source invalid");
              side_carry[si] = true;
            }
          }
          std::printf("stage split %zu: layers %d..%d%s\n", si, split[si].front(), split[si].back(),
                      side_src[si] >= 0 ? (" (side hand-off kv_src " + std::to_string(side_src[si]) + (side_carry[si] ? " + carry" : "") + ")").c_str() : "");
        }
      }

      const ld::ExpertSlot slot = ld::slice_slot(mcfg.hidden, mcfg.moe_inter, 1, ld::ExpertFmt::xf4);
      std::printf("model: %s (%d layers, hidden %d, %d routed top-%d, vocab %lld, slot %.2f MiB xf4)\n",
                  cfg_cli.model.c_str(), mcfg.layers, mcfg.hidden, mcfg.n_routed, mcfg.topk,
                  static_cast<long long>(mcfg.vocab), static_cast<double>(slot.bytes) / 1048576.0);

      // Engram plan (loaded once; each Engram-owning stage gets its own FileRows for race-free 4-stage pipeline)
      const E::Plan eplan = E::Plan::load(cfg_cli.model + "/engram.json");
      const E::Geometry eg{};

      // Shared AVX2 CPU expert pool (guarded by leaf mutex cpu_mu across stages during decode misses)
      std::unique_ptr<ld::CpuExpertPool> cpu;
      std::mutex cpu_mu;
      if (cpu_cfg.active) {
        std::vector<int> allowed;
        cpu_set_t m;
        CPU_ZERO(&m);
        if (sched_getaffinity(0, sizeof m, &m) == 0) {
          for (int k = 0; k < CPU_SETSIZE; ++k)
            if (CPU_ISSET(k, &m)) allowed.push_back(k);
        }
        std::vector<int> cand = allowed;
        if (cpu_cfg.threads > static_cast<int>(allowed.size()) / 2 && !allowed.empty()) {
          const int last = allowed.back();
          cand.erase(std::remove_if(cand.begin(), cand.end(), [last](int k) { return k == last || k == last - 64; }), cand.end());
        }
        const int nt = std::max(1, std::min<int>(cpu_cfg.threads, static_cast<int>(cand.size())));
        std::vector<int> pin(cand.begin(), cand.begin() + static_cast<size_t>(nt));
        cpu = std::make_unique<ld::CpuExpertPool>(mcfg.hidden, mcfg.moe_inter, static_cast<float>(mcfg.swiglu_limit), nt, pin);
        std::string ps;
        for (int k : pin) ps += (ps.empty() ? "" : ",") + std::to_string(k);
        std::printf("cpu experts: avx2 (%d threads pinned to cpus %s)\n", cpu->threads(), ps.c_str());
      } else {
        std::printf("cpu experts: off (pure GPU slab LRU)\n");
      }

      // ---- Load all 4 stages -----------------------------------------------------------------------------------
      const auto t_load = Clock::now();
      ld::ForwardOptions fo;
      fo.max_rows = cfg_cli.max_rows;
      fo.max_ctx = cfg_cli.max_ctx;
      fo.fake_quant = true;
      fo.head_rows = 1;
      fo.experts = ld::ExpertFmt::xf4;

      for (size_t i = 0; i < stages_pci.size() && !g_stop; ++i) {
        const int64_t pool_cap = static_cast<int64_t>(
            cfg_cli.pool_gib * 1073741824.0 * static_cast<double>(split[i].size()) / static_cast<double>(mcfg.layers));
        auto st = std::make_unique<Stage>();
        Stage &s = *st;
        s.index = static_cast<int>(i);
        s.bdf = stages_pci[i].bdf;
        s.layers = split[i];
        s.first = (i == 0);
        s.last = (i + 1 == stages_pci.size());
        s.side_im = side_src[i];
        s.side_carry = side_carry[i];
        s.side_ex = (i + 1 < split.size()) ? side_src[i + 1] : -1;
        s.dev = &devs[i];
        s.dalloc = std::make_unique<ld::SyclAllocator>(*s.dev, l0::MemKind::Device);
        s.halloc = std::make_unique<ld::SyclAllocator>(*s.dev, l0::MemKind::Host);
        s.budget = std::make_unique<ld::BudgetAllocator>(*s.dalloc, static_cast<uint64_t>(cfg_cli.card_gib * 1073741824.0));
        s.src = ld::make_store_source(store, 1, ld::ExpertFmt::xf4, true);
        s.cpu_jobs.resize(8);
        s.cpu_out.resize(static_cast<size_t>(8) * static_cast<size_t>(mcfg.hidden));

        // Own FileRows if this stage has an Engram layer (layers 1 or 14)
        for (int el : eplan.layers) {
          if (std::find(s.layers.begin(), s.layers.end(), el) != s.layers.end()) {
            s.erows = std::make_unique<E::FileRows>(eplan, eg, 8);
            break;
          }
        }

        S.push_back(std::move(st));
        ld::UploadOptions uo;
        uo.verify_sha = true;
        uo.threads = cfg_cli.fill_threads;
        uo.experts = ld::ExpertFmt::xf4;
        uo.trunk_fp8_block = 32;
        ld::DeviceWeights dw(store, *s.budget, uo);
        {
          m3::Heartbeat hb("stage " + std::to_string(s.index) + " trunk upload (" + std::to_string(s.layers.size()) + " layers)");
          for (int L : s.layers) {
            if (g_stop) break;
            s.mw.layers.push_back(dw.upload_layer(L));
          }
          s.mw.top = dw.upload_top(s.first, s.last);
        }
        s.dev->compute().wait();
        s.trunk_gib = gib(s.mw.bytes());
        s.fwd = std::make_unique<ld::Forward>(s.dev->compute(), *s.budget, mcfg, s.layers, fo);
        if (s.side_im >= 0) s.fwd->set_side_import(s.side_im, s.side_carry);
        if (s.side_ex >= 0) s.fwd->set_side_export(s.side_ex, i + 1 < split.size() && side_carry[i + 1]);

        uint64_t seq_b = 0;
        s.sts.reserve(static_cast<size_t>(cfg_cli.slots));
        for (int u = 0; u < cfg_cli.slots; ++u) {
          s.sts.push_back(std::make_unique<ld::SeqState>(*s.budget, mcfg, s.layers, cfg_cli.max_ctx));
          seq_b += static_cast<uint64_t>(s.sts.back()->bytes());
        }
        s.scratch_gib = gib(static_cast<uint64_t>(s.fwd->scratch_bytes()));
        s.seq_total_gib = gib(seq_b);

        ld::PoolOptions po;
        po.hidden = mcfg.hidden;
        po.inter = mcfg.moe_inter;
        po.tp = 1;
        po.fmt = ld::ExpertFmt::xf4;
        po.threads = cfg_cli.fill_threads;
        po.blob_bytes = 1ll << 30;
        po.cap_bytes = pool_cap;
        po.evict = true;
        s.pool = std::make_unique<ld::ExpertPool>(*s.halloc, po);
        for (int L : s.layers) s.pool->add_layer_lazy(L, mcfg.n_routed);

        const int64_t left = static_cast<int64_t>(s.budget->budget()) - static_cast<int64_t>(s.budget->live()) - (512ll << 20);
        const int64_t need_min = std::min<int64_t>(static_cast<int64_t>(cfg_cli.max_rows) * mcfg.topk, mcfg.n_routed);
        int64_t slots_n = std::min<int64_t>(left / slot.bytes, static_cast<int64_t>(s.layers.size()) * mcfg.n_routed);
        if (slots_n < need_min)
          throw std::runtime_error("stage " + std::to_string(s.index) + ": only " + std::to_string(slots_n) + " slab slots fit (< " + std::to_string(need_min) + ")");

        ld::CacheOptions co;
        co.rank = 0;
        co.slots = slots_n;
        co.forbid_in_place = true;
        s.cache = std::make_unique<ld::HotCache>(*s.budget, *s.pool, s.layers, co);
        s.slab_slots = slots_n;
        s.slab_gib = gib(static_cast<uint64_t>(s.cache->slab_bytes()));
        s.live_gib = gib(s.budget->live());
        s.pool_cap_gib = gib(static_cast<uint64_t>(pool_cap));
        std::printf("stage %d (%s): trunk %.2f GiB, scratch %.2f GiB, seq x%d %.3f GiB, slab %lld slots (%.2f GiB), live %.2f/%.2f GiB, pool cap %.1f GiB\n",
                    s.index, s.bdf.c_str(), s.trunk_gib, s.scratch_gib, cfg_cli.slots, s.seq_total_gib,
                    static_cast<long long>(s.slab_slots), s.slab_gib, s.live_gib, cfg_cli.card_gib, s.pool_cap_gib);

        Stage *sp = &s;
        s.fwd->set_expert_provider([sp](int layer, const int32_t *picks, int n) -> ld::ExpertPtrs {
          const auto t0 = Clock::now();
          sp->stats.pool_reads += sp->pool->ensure(layer, picks, n, *sp->src);
          const auto t1 = Clock::now();
          const ld::FetchStats fs = sp->cache->prepare(layer, picks, n);
          sp->stats.t_pool += std::chrono::duration<double>(t1 - t0).count();
          sp->stats.t_slab += since(t1);
          sp->stats.vram_hits += fs.hits;
          sp->stats.slab_fills += fs.misses;
          sp->stats.evictions += fs.evictions;
          return sp->cache->table(layer);
        });

        if (cpu) {
          ld::CpuExpertPool *cp = cpu.get();
          std::mutex *mu = &cpu_mu;
          const int H = mcfg.hidden;
          s.fwd->set_cpu_experts(
              [sp, cp, mu, H](int layer, const int32_t *picks, const float *w, int n, const uint16_t *x, int32_t *sel) -> ld::ExpertPtrs {
                std::vector<int> slab, miss, missj, all;
                int64_t free_left = sp->cache->free_slots();
                for (int j = 0; j < n; ++j) {
                  sel[j] = -1;
                  const int e = picks[j];
                  if (e < 0) continue;
                  all.push_back(e);
                  if (sp->cache->resident(layer, e)) {
                    slab.push_back(e);
                    ++sp->stats.vram_hits;
                  } else if (free_left > 0) {
                    slab.push_back(e);
                    --free_left;
                    ++sp->stats.slab_fills;
                  } else {
                    miss.push_back(e);
                    missj.push_back(j);
                    ++sp->stats.cpu_misses;
                  }
                }
                const auto t0 = Clock::now();
                sp->stats.pool_reads += sp->pool->ensure(layer, all.data(), static_cast<int>(all.size()), *sp->src);
                const auto t1 = Clock::now();
                const ld::FetchStats fs = sp->cache->prepare(layer, slab.data(), static_cast<int>(slab.size()));
                sp->stats.t_pool += std::chrono::duration<double>(t1 - t0).count();
                sp->stats.t_slab += since(t1);
                sp->stats.evictions += fs.evictions;
                if (fs.evictions) throw std::runtime_error("CPU expert path unexpectedly evicted slab");

                int k = 0;
                for (size_t m = 0; m < miss.size(); ++m) {
                  const uint8_t *pslot = sp->pool->slot(layer, miss[m], 0);
                  if (!pslot) throw std::runtime_error("expert missing in pool");
                  sp->cpu_jobs[static_cast<size_t>(k)] = ld::CpuExpertJob{pslot, w[missj[m]], sp->cpu_out.data() + static_cast<size_t>(k) * H};
                  sel[missj[m]] = k++;
                }
                sp->cpu_k = k;
                if (k > 0) {
                  sp->cpu_lk = std::unique_lock<std::mutex>(*mu);
                  cp->submit(x, sp->cpu_jobs.data(), k);
                }
                return sp->cache->table(layer);
              },
              [sp, cp](int &rows) -> const float * {
                if (sp->cpu_k > 0) {
                  cp->wait();
                  if (sp->cpu_lk.owns_lock()) sp->cpu_lk.unlock();
                }
                rows = sp->cpu_k;
                sp->cpu_k = 0;
                return sp->cpu_out.data();
              });
        }
        std::fflush(stdout);
      }

      const double load_s = since(t_load);
      std::printf("LOAD done in %.1f s (rss %.2f GiB, avail %.2f GiB)\n", load_s, c673::proc_rss_gib(), c673::meminfo_avail_gib());
      std::fflush(stdout);

      // ---- Core prefill & decode functions ---------------------------------------------------------------------
      auto prefill_slot = [&](int u, const GenReq &req, E::HashState &hs, std::mt19937_64 &rng, GenOut &out) -> int32_t {
        hs.reset();
        for (auto &s : S) {
          s->sts[static_cast<size_t>(u)]->reset(s->dev->compute());
          s->fwd->set_tap(nullptr);
          s->fwd->set_profile(nullptr);
        }
        // c681: profile:true also profiles the prompt read (one PhaseProfile per stage; the queue is drained at every phase boundary, so it is slower than the plain read)
        std::vector<ld::PhaseProfile> pf_prof(S.size());
        if (req.profile)
          for (size_t i = 0; i < S.size(); ++i) S[i]->fwd->set_profile(&pf_prof[i]);
        harvest_block_times(S);
        const StageStats st0 = sum_stats(S);
        const auto tp0 = Clock::now();
        std::vector<uint8_t> hand, side;
        std::vector<float> logits;
        const int n = static_cast<int>(req.prompt_ids.size());
        // c681 chunked prefill: a prompt longer than max_rows is read in chunks of at most max_rows rows (every chunk goes through all stages before the next one starts);
        // a call of 1 row would be the decode path, so a last chunk of 1 row is avoided by shortening the one before it. The logits are the last chunk's.
        std::vector<int> chunk_rows;
        for (int left = n; left > 0;) {
          int c = std::min(left, std::max(2, req.prefill_chunk > 0 ? std::min(req.prefill_chunk, cfg_cli.max_rows) : cfg_cli.max_rows));
          if (left - c == 1) --c;
          chunk_rows.push_back(c);
          left -= c;
        }
        int off = 0;
        for (const int nk : chunk_rows) {
          for (size_t i = 0; i < S.size() && !g_stop; ++i) {
            Stage &s = *S[i];
            if (s.erows) s.fwd->set_engram(&hs, s.erows.get());
            const auto ts0 = Clock::now();
            if (!s.first) s.fwd->import_handoff(nk, hand.data());
            if (s.side_im >= 0) s.fwd->import_side(*s.sts[static_cast<size_t>(u)], nk, side);
            std::vector<float> res = s.fwd->run_stage(s.mw, *s.sts[static_cast<size_t>(u)], req.prompt_ids.data() + off, nk, s.first, s.last);
            if (!s.last) {
              hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(nk)));
              s.fwd->export_handoff(nk, hand.data());
              if (s.side_ex >= 0) s.fwd->export_side(*s.sts[static_cast<size_t>(u)], nk, side);
            } else {
              logits = std::move(res);
            }
            s.stats.t_stage_busy += since(ts0);
          }
          off += nk;
          if (g_stop) break;
        }
        out.prefill_s = since(tp0);
        if (req.profile) {
          for (auto &s : S) s->fwd->set_profile(nullptr);
          std::ostringstream ps;
          double tot = 0.0;
          for (const auto &pp : pf_prof)
            for (int k = 0; k < ld::PhaseProfile::kCount; ++k) tot += pp.sec[k];
          for (int k = 0; k < ld::PhaseProfile::kCount; ++k) {
            double sec = 0.0;
            int64_t calls = 0;
            for (const auto &pp : pf_prof) sec += pp.sec[k], calls += pp.calls[k];
            if (calls > 0) {
              char buf[160];
              std::snprintf(buf, sizeof buf, "%s=%.2fs(%.1f%%) ", ld::PhaseProfile::name(k), sec, tot > 0 ? 100.0 * sec / tot : 0.0);
              ps << buf;
            }
          }
          out.prefill_profile = ps.str();
        }
        out.prompt_tokens = n;
        harvest_block_times(S);
        out.prefill_stats = sum_stats(S) - st0;
        const auto sr = c673::sample_next_token(logits, req.temperature, req.top_p, rng);
        out.first_token_id = sr.token;
        out.top5_first = sr.top5;
        out.nonfinite += sr.nonfinite;
        out.output_ids.push_back(sr.token);
        if (req.emit) req.emit(sr.token);
        if (c673::sample_next_token(logits, 0.0, 1.0, rng).nonfinite > 0) {
          // already counted
        }
        return sr.token;
      };

      auto run_single = [&](const GenReq &req) -> GenOut {
        GenOut out;
        out.id = req.id;
        E::HashState hs(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map);
        std::mt19937_64 rng(req.seed);
        int32_t tok = prefill_slot(0, req, hs, rng, out);
        if (is_stop(tok, req.stop_ids)) {
          out.finish_reason = "eos";
          return out;
        }
        if (req.max_tokens <= 1) {
          out.finish_reason = "length";
          return out;
        }

        ld::PhaseProfile prof;
        double t_hand_prof = 0.0;
        if (req.profile) {
          for (auto &s : S) s->fwd->set_profile(&prof);
        }
        harvest_block_times(S);
        const StageStats st0 = sum_stats(S);
        const auto td0 = Clock::now();
        std::vector<uint8_t> hand, side;
        int steps_done = 0;
        for (int step = 1; step < req.max_tokens && !g_stop; ++step) {
          if (S[0]->sts[0]->pos + 1 > cfg_cli.max_ctx) {
            out.finish_reason = "max_ctx";
            break;
          }
          std::vector<float> logits;
          for (size_t i = 0; i < S.size() && !g_stop; ++i) {
            Stage &s = *S[i];
            if (s.erows) s.fwd->set_engram(&hs, s.erows.get());
            const auto ts0 = Clock::now();
            if (!s.first) {
              const auto th = Clock::now();
              s.fwd->import_handoff(1, hand.data());
              if (req.profile) t_hand_prof += since(th);
            }
            if (s.side_im >= 0) {
              const auto th = Clock::now();
              s.fwd->import_side(*s.sts[0], 1, side);
              if (req.profile) t_hand_prof += since(th);
            }
            std::vector<float> res = s.fwd->run_stage(s.mw, *s.sts[0], &tok, 1, s.first, s.last);
            if (!s.last) {
              const auto th = Clock::now();
              hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(1)));
              s.fwd->export_handoff(1, hand.data());
              if (s.side_ex >= 0) s.fwd->export_side(*s.sts[0], 1, side);
              if (req.profile) t_hand_prof += since(th);
            } else {
              logits = std::move(res);
            }
            s.stats.t_stage_busy += since(ts0);
          }
          if (g_stop) break;
          ++steps_done;
          const auto sr = c673::sample_next_token(logits, req.temperature, req.top_p, rng);
          tok = sr.token;
          out.nonfinite += sr.nonfinite;
          out.output_ids.push_back(tok);
          if (req.emit) req.emit(tok);
          if (is_stop(tok, req.stop_ids)) {
            out.finish_reason = "eos";
            break;
          }
        }
        out.decode_s = since(td0);
        for (auto &s : S) s->fwd->set_profile(nullptr);
        harvest_block_times(S);
        out.decode_stats = sum_stats(S) - st0;

        if (req.profile && steps_done > 0) {
          std::ostringstream ps;
          double tot = t_hand_prof;
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) tot += prof.sec[i];
          for (int i = 0; i < ld::PhaseProfile::kCount; ++i) {
            if (prof.calls[i] > 0) {
              char buf[160];
              std::snprintf(buf, sizeof buf, "%s=%.2fms(%.1f%%) ", ld::PhaseProfile::name(i),
                            1e3 * prof.sec[i] / steps_done, tot > 0 ? 100.0 * prof.sec[i] / tot : 0.0);
              ps << buf;
            }
          }
          char hbuf[96];
          std::snprintf(hbuf, sizeof hbuf, "handoff=%.2fms sum=%.2fms wall=%.2fms",
                        1e3 * t_hand_prof / steps_done, 1e3 * tot / steps_done, 1e3 * out.decode_s / steps_done);
          ps << hbuf;
          out.profile_text = ps.str();
        }
        return out;
      };

      // ---- True 4-stage pipelined concurrent batch decode (1..4 users across all 4 cards simultaneously) ------
      auto run_batch = [&](const std::vector<GenReq> &reqs) -> J::Value {
        const int B = static_cast<int>(reqs.size());
        std::vector<GenOut> outs(static_cast<size_t>(B));
        std::vector<std::unique_ptr<E::HashState>> hss;
        std::vector<std::mt19937_64> rngs;
        hss.reserve(static_cast<size_t>(B));
        rngs.reserve(static_cast<size_t>(B));

        // Phase 1: Prefill each user into its dedicated SeqState slot u
        const auto t_pf_all = Clock::now();
        std::vector<int32_t> first_toks(static_cast<size_t>(B), 0);
        std::vector<bool> done_after_pf(static_cast<size_t>(B), false);
        int active_init = 0;
        for (int u = 0; u < B; ++u) {
          outs[static_cast<size_t>(u)].id = reqs[static_cast<size_t>(u)].id;
          hss.push_back(std::make_unique<E::HashState>(eg, eplan.layers, eplan.primes, eplan.multipliers, eplan.pad, eplan.token_map));
          rngs.emplace_back(reqs[static_cast<size_t>(u)].seed);
          first_toks[static_cast<size_t>(u)] = prefill_slot(u, reqs[static_cast<size_t>(u)], *hss.back(), rngs.back(), outs[static_cast<size_t>(u)]);
          if (is_stop(first_toks[static_cast<size_t>(u)], reqs[static_cast<size_t>(u)].stop_ids)) {
            outs[static_cast<size_t>(u)].finish_reason = "eos";
            done_after_pf[static_cast<size_t>(u)] = true;
          } else if (reqs[static_cast<size_t>(u)].max_tokens <= 1) {
            outs[static_cast<size_t>(u)].finish_reason = "length";
            done_after_pf[static_cast<size_t>(u)] = true;
          } else {
            ++active_init;
          }
        }
        const double prefill_wall_s = since(t_pf_all);

        // Phase 2: Concurrent 4-stage pipeline decode
        struct PipePkt {
          int u = 0;
          int32_t tok = 0;
          std::vector<uint8_t> hand;
          std::vector<uint8_t> side;
        };
        const size_t NS = S.size();
        std::vector<c673::StageQueue<PipePkt>> queues(NS);
        std::vector<Clock::time_point> u_t0(static_cast<size_t>(B));
        std::vector<Clock::time_point> u_t1(static_cast<size_t>(B));

        harvest_block_times(S);
        const StageStats dec_st0 = sum_stats(S);
        std::vector<double> stage_busy0(NS, 0.0);
        for (size_t s = 0; s < NS; ++s) stage_busy0[s] = S[s]->stats.t_stage_busy;

        const auto t_dec_wall0 = Clock::now();
        std::atomic<int> active{active_init};
        std::atomic<bool> pipe_err{false};
        std::mutex err_mu;
        std::string pipe_err_msg;

        if (active_init > 0) {
          std::vector<std::thread> workers;
          workers.reserve(NS);
          for (size_t si = 0; si < NS; ++si) {
            workers.emplace_back([&, si] {
              Stage &s = *S[si];
              try {
                PipePkt pkt;
                while (queues[si].pop(pkt)) {
                  if (g_stop || pipe_err.load()) break;
                  const int u = pkt.u;
                  if (s.erows) s.fwd->set_engram(hss[static_cast<size_t>(u)].get(), s.erows.get());
                  const auto ts0 = Clock::now();
                  if (!s.first) s.fwd->import_handoff(1, pkt.hand.data());
                  if (s.side_im >= 0) s.fwd->import_side(*s.sts[static_cast<size_t>(u)], 1, pkt.side);
                  std::vector<float> logits = s.fwd->run_stage(s.mw, *s.sts[static_cast<size_t>(u)], &pkt.tok, 1, s.first, s.last);
                  if (!s.last) {
                    pkt.hand.resize(static_cast<size_t>(s.fwd->handoff_bytes(1)));
                    s.fwd->export_handoff(1, pkt.hand.data());
                    if (s.side_ex >= 0) s.fwd->export_side(*s.sts[static_cast<size_t>(u)], 1, pkt.side);
                    s.stats.t_stage_busy += since(ts0);
                    queues[si + 1].push(std::move(pkt));
                  } else {
                    s.stats.t_stage_busy += since(ts0);
                    const auto sr = c673::sample_next_token(logits, reqs[static_cast<size_t>(u)].temperature, reqs[static_cast<size_t>(u)].top_p, rngs[static_cast<size_t>(u)]);
                    outs[static_cast<size_t>(u)].nonfinite += sr.nonfinite;
                    outs[static_cast<size_t>(u)].output_ids.push_back(sr.token);
                    u_t1[static_cast<size_t>(u)] = Clock::now();
                    const bool hit_stop = is_stop(sr.token, reqs[static_cast<size_t>(u)].stop_ids);
                    const bool hit_len = static_cast<int>(outs[static_cast<size_t>(u)].output_ids.size()) >= reqs[static_cast<size_t>(u)].max_tokens;
                    const bool hit_ctx = s.sts[static_cast<size_t>(u)]->pos + 1 > cfg_cli.max_ctx;
                    if (hit_stop || hit_len || hit_ctx || g_stop) {
                      outs[static_cast<size_t>(u)].finish_reason = hit_stop ? "eos" : (hit_ctx ? "max_ctx" : "length");
                      if (active.fetch_sub(1) == 1) {
                        for (size_t k = 0; k < NS; ++k) queues[k].close();
                      }
                    } else {
                      PipePkt next;
                      next.u = u;
                      next.tok = sr.token;
                      queues[0].push(std::move(next));
                    }
                  }
                }
              } catch (const std::exception &ex) {
                if (s.cpu_lk.owns_lock()) s.cpu_lk.unlock();
                pipe_err.store(true);
                {
                  std::lock_guard<std::mutex> lk(err_mu);
                  if (pipe_err_msg.empty()) pipe_err_msg = "stage " + std::to_string(si) + ": " + ex.what();
                }
                for (size_t k = 0; k < NS; ++k) queues[k].close();
              }
            });
          }

          for (int u = 0; u < B; ++u) {
            if (!done_after_pf[static_cast<size_t>(u)]) {
              u_t0[static_cast<size_t>(u)] = Clock::now();
              u_t1[static_cast<size_t>(u)] = u_t0[static_cast<size_t>(u)];
              PipePkt p;
              p.u = u;
              p.tok = first_toks[static_cast<size_t>(u)];
              queues[0].push(std::move(p));
            }
          }
          for (auto &w : workers) w.join();
        }
        const double batch_decode_wall_s = since(t_dec_wall0);
        if (pipe_err.load()) throw std::runtime_error("pipeline error: " + pipe_err_msg);

        harvest_block_times(S);
        const StageStats dec_stats = sum_stats(S) - dec_st0;
        int total_dec_tokens = 0;
        double sum_user_tps = 0.0;
        int active_users_done = 0;
        for (int u = 0; u < B; ++u) {
          const int dn = outs[static_cast<size_t>(u)].output_ids.size() > 1 ? static_cast<int>(outs[static_cast<size_t>(u)].output_ids.size()) - 1 : 0;
          if (dn > 0) {
            outs[static_cast<size_t>(u)].decode_s = std::chrono::duration<double>(u_t1[static_cast<size_t>(u)] - u_t0[static_cast<size_t>(u)]).count();
            total_dec_tokens += dn;
            if (outs[static_cast<size_t>(u)].decode_s > 0.0) {
              sum_user_tps += dn / outs[static_cast<size_t>(u)].decode_s;
              ++active_users_done;
            }
          }
        }

        J::Value resp = J::Value::object();
        resp.set("ok", J::Value::boolean(true));
        resp.set("concurrency", J::Value::integer(B));
        resp.set("prefill_wall_s", J::Value::real(prefill_wall_s));
        resp.set("batch_decode_wall_s", J::Value::real(batch_decode_wall_s));
        resp.set("total_decode_tokens", J::Value::integer(total_dec_tokens));
        resp.set("aggregate_tok_s", J::Value::real(batch_decode_wall_s > 0.0 ? total_dec_tokens / batch_decode_wall_s : 0.0));
        resp.set("mean_per_user_tok_s", J::Value::real(active_users_done > 0 ? sum_user_tps / active_users_done : 0.0));
        resp.set("decode_stats", stats_to_json(dec_stats));
        J::Value sbusy = J::Value::array();
        for (size_t s = 0; s < NS; ++s) {
          const double dt = S[s]->stats.t_stage_busy - stage_busy0[s];
          sbusy.push(J::Value::real(batch_decode_wall_s > 0.0 ? dt / batch_decode_wall_s : 0.0));
        }
        resp.set("stage_utilization", std::move(sbusy));
        J::Value rarr = J::Value::array();
        for (const auto &o : outs) rarr.push(gen_out_to_json(o));
        resp.set("results", std::move(rarr));
        resp.set("mem", mem_snapshot_json(S));
        return resp;
      };

      // ---- Bind loopback HTTP server 127.0.0.1:<port> ----------------------------------------------------------
      const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
      if (srv < 0) throw std::runtime_error("socket() failed");
      int one = 1;
      ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(static_cast<uint16_t>(cfg_cli.port));
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof addr) < 0) {
        ::close(srv);
        throw std::runtime_error("bind(127.0.0.1:" + std::to_string(cfg_cli.port) + ") failed");
      }
      if (::listen(srv, 16) < 0) {
        ::close(srv);
        throw std::runtime_error("listen() failed");
      }

      std::printf("READY listening on 127.0.0.1:%d (pid=%d, stages=%d, slots=%d, ctx=%lld, max_rows=%d)\n",
                  cfg_cli.port, static_cast<int>(::getpid()), cfg_cli.stages, cfg_cli.slots,
                  static_cast<long long>(cfg_cli.max_ctx), cfg_cli.max_rows);
      std::fflush(stdout);

      while (!g_stop) {
        pollfd pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0) continue;
        const int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        struct FdCloser { int fd; ~FdCloser() { if (fd >= 0) ::close(fd); } } closer{cli};

        timeval tv{};
        tv.tv_sec = 30;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);

        std::string raw;
        c673::HttpRequest req;
        int parse_rc = 0;
        char buf[16384];
        while (parse_rc == 0 && !g_stop) {
          const ssize_t n = ::recv(cli, buf, sizeof buf, 0);
          if (n <= 0) { parse_rc = -1; break; }
          raw.append(buf, static_cast<size_t>(n));
          parse_rc = c673::parse_http_request(raw, req);
        }
        if (parse_rc != 1) {
          send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"bad http request\"}"));
          continue;
        }

        try {
          if (req.method == "GET" && req.path == "/health") {
            J::Value h = J::Value::object();
            h.set("ok", J::Value::boolean(true));
            h.set("loaded", J::Value::boolean(true));
            h.set("pid", J::Value::integer(::getpid()));
            h.set("load_s", J::Value::real(load_s));
            h.set("uptime_s", J::Value::real(since(t_boot)));
            h.set("stages", J::Value::integer(cfg_cli.stages));
            h.set("slots", J::Value::integer(cfg_cli.slots));
            h.set("max_ctx", J::Value::integer(cfg_cli.max_ctx));
            h.set("max_rows", J::Value::integer(cfg_cli.max_rows));
            h.set("cpu_experts", J::Value::string(cpu ? "avx2" : "off"));
            h.set("cpu_threads", J::Value::integer(cpu ? cpu->threads() : 0));
            J::Value st_arr = J::Value::array();
            for (const auto &s : S) {
              J::Value o = J::Value::object();
              o.set("stage", J::Value::integer(s->index));
              o.set("bdf", J::Value::string(s->bdf));
              o.set("layers", J::Value::string(std::to_string(s->layers.front()) + "-" + std::to_string(s->layers.back())));
              o.set("trunk_gib", J::Value::real(s->trunk_gib));
              o.set("scratch_gib", J::Value::real(s->scratch_gib));
              o.set("seq_total_gib", J::Value::real(s->seq_total_gib));
              o.set("slab_slots", J::Value::integer(s->slab_slots));
              o.set("slab_gib", J::Value::real(s->slab_gib));
              o.set("vram_live_gib", J::Value::real(s->live_gib));
              o.set("vram_budget_gib", J::Value::real(cfg_cli.card_gib));
              o.set("pool_cap_gib", J::Value::real(s->pool_cap_gib));
              o.set("resident_experts", J::Value::integer(s->cache->resident_count()));
              o.set("pooled_experts", J::Value::integer(s->pool->pooled_total()));
              st_arr.push(std::move(o));
            }
            h.set("stage_info", std::move(st_arr));
            h.set("cumulative_stats", stats_to_json(sum_stats(S)));
            h.set("mem", mem_snapshot_json(S));
            send_all(cli, c673::build_http_response(200, "OK", J::dump(h)));
          } else if (req.method == "POST" && req.path == "/v1/shutdown") {
            g_stop = true;
            send_all(cli, c673::build_http_response(200, "OK", "{\"ok\":true,\"stopping\":true}"));
            break;
          } else if (req.method == "POST" && req.path == "/v1/generate") {
            J::Value body;
            std::string jerr;
            if (!J::parse(req.body, body, &jerr)) {
              send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"invalid json\"}"));
              continue;
            }
            GenReq greq;
            if (!parse_gen_req(body, greq, jerr, cfg_cli.max_ctx, static_cast<int>(cfg_cli.max_ctx))) {
              J::Value er = J::Value::object();
              er.set("ok", J::Value::boolean(false));
              er.set("error", J::Value::string(jerr));
              send_all(cli, c673::build_http_response(400, "Bad Request", J::dump(er)));
              continue;
            }
            std::printf("[req] /v1/generate id=%s prompt=%zu max_tok=%d temp=%.2f top_p=%.2f\n",
                        greq.id.c_str(), greq.prompt_ids.size(), greq.max_tokens, greq.temperature, greq.top_p);
            std::fflush(stdout);
            // c681: "stream": true answers application/x-ndjson, one {"ids":[t]} line per token as it is picked, then one last line {"done":true,...} (the usual
            // document without output_ids); without it the reply is the one JSON document as before. A client that went away only makes the sends fail (MSG_NOSIGNAL).
            const J::Value *stv = body.get("stream");
            const bool stream = stv && stv->is_bool() && stv->b;
            if (stream) {
              send_all(cli, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n");
              greq.emit = [&cli](int32_t t) { send_all(cli, "{\"ids\":[" + std::to_string(t) + "]}\n"); };
            }
            const GenOut gout = run_single(greq);
            J::Value resp = gen_out_to_json(gout);
            resp.set("ok", J::Value::boolean(true));
            resp.set("mem", mem_snapshot_json(S));
            std::printf("[done] id=%s pf=%d tok (%.2fs = %.1f tok/s) dec=%d tok (%.2fs = %.2f tok/s) hit=%.1f%% fin=%s\n",
                        gout.id.c_str(), gout.prompt_tokens, gout.prefill_s,
                        gout.prefill_s > 0 ? gout.prompt_tokens / gout.prefill_s : 0.0,
                        gout.output_ids.size() > 1 ? static_cast<int>(gout.output_ids.size()) - 1 : 0,
                        gout.decode_s,
                        (gout.output_ids.size() > 1 && gout.decode_s > 0) ? (gout.output_ids.size() - 1) / gout.decode_s : 0.0,
                        (gout.decode_stats.vram_hits + gout.decode_stats.slab_fills + gout.decode_stats.cpu_misses) > 0
                            ? 100.0 * gout.decode_stats.vram_hits / (gout.decode_stats.vram_hits + gout.decode_stats.slab_fills + gout.decode_stats.cpu_misses)
                            : 0.0,
                        gout.finish_reason.c_str());
            std::fflush(stdout);
            if (stream) {
              resp.erase("output_ids");
              resp.set("done", J::Value::boolean(true));
              send_all(cli, J::dump(resp) + "\n");
            } else {
              send_all(cli, c673::build_http_response(200, "OK", J::dump(resp)));
            }
          } else if (req.method == "POST" && req.path == "/v1/generate_batch") {
            J::Value body;
            std::string jerr;
            if (!J::parse(req.body, body, &jerr) || !body.is_object()) {
              send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"invalid json\"}"));
              continue;
            }
            const J::Value *rarr = body.get_array("requests");
            if (!rarr || rarr->arr.empty() || static_cast<int>(rarr->arr.size()) > cfg_cli.slots) {
              send_all(cli, c673::build_http_response(400, "Bad Request", "{\"ok\":false,\"error\":\"requests count must be 1..slots\"}"));
              continue;
            }
            std::vector<GenReq> greqs;
            greqs.reserve(rarr->arr.size());
            bool ok_req = true;
            for (const J::Value &it : rarr->arr) {
              GenReq gr;
              if (!parse_gen_req(it, gr, jerr, cfg_cli.max_ctx, static_cast<int>(cfg_cli.max_ctx))) {
                ok_req = false;
                break;
              }
              greqs.push_back(std::move(gr));
            }
            if (!ok_req) {
              J::Value er = J::Value::object();
              er.set("ok", J::Value::boolean(false));
              er.set("error", J::Value::string(jerr));
              send_all(cli, c673::build_http_response(400, "Bad Request", J::dump(er)));
              continue;
            }
            std::printf("[req] /v1/generate_batch concurrency=%zu\n", greqs.size());
            std::fflush(stdout);
            J::Value resp = run_batch(greqs);
            std::printf("[done] batch concurrency=%zu agg=%.2f tok/s per_user=%.2f tok/s wall=%.2fs\n",
                        greqs.size(), resp.get("aggregate_tok_s")->num, resp.get("mean_per_user_tok_s")->num,
                        resp.get("batch_decode_wall_s")->num);
            std::fflush(stdout);
            send_all(cli, c673::build_http_response(200, "OK", J::dump(resp)));
          } else {
            send_all(cli, c673::build_http_response(404, "Not Found", "{\"ok\":false,\"error\":\"unknown route\"}"));
          }
        } catch (const std::exception &ex) {
          std::fprintf(stderr, "[error] request %s failed: %s\n", req.path.c_str(), ex.what());
          J::Value er = J::Value::object();
          er.set("ok", J::Value::boolean(false));
          er.set("error", J::Value::string(ex.what()));
          send_all(cli, c673::build_http_response(500, "Internal Server Error", J::dump(er)));
        }
      }

      ::close(srv);
      for (auto &s : S) s->dev->compute().wait();
    } catch (const ld::InPlaceForbidden &e) {
      std::fprintf(stderr, "xenithium-ds41-1214: exit 4 InPlaceForbidden: %s\n", e.what());
      exit_code = 4;
    } catch (const ld::PoolFull &e) {
      std::fprintf(stderr, "xenithium-ds41-1214: exit 4 PoolFull: %s\n", e.what());
      exit_code = 4;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "xenithium-ds41-1214: exit 5 error: %s\n", e.what());
      exit_code = 5;
    }

    for (auto &s : S) {
      try { s->dev->compute().wait(); } catch (...) {}
      try { s->dev->sycl_copy().wait(); } catch (...) {}
    }
    for (auto &s : S) {
      s->sts.clear();
      s->fwd.reset();
      s->cache.reset();
      s->mw = ld::ModelWeights();
      leaked += s->budget->live();
    }
  }

  for (xenithium::Device &d : devs) {
    try { d.compute().wait(); } catch (...) {}
    try { d.sycl_copy().wait(); } catch (...) {}
  }
  if (!cfg_cli.pid_file.empty()) {
    std::error_code ec;
    fs::remove(cfg_cli.pid_file, ec);
  }
  std::printf("EXIT clean: queues drained, buffers freed (live after free: %llu bytes%s), uptime %.1f s, rc=%d\n",
              static_cast<unsigned long long>(leaked), leaked ? " LEAK" : "", since(t_boot), exit_code);
  std::fflush(stdout);
  return exit_code;
}
