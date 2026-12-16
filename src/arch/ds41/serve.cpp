// Xenithium · ds41 serving adapter skeleton (c360 ds41-ready). See include/xenithium/arch/ds41/serve.hpp. Host code only: the device runtime (Forward, stages,
// transport) is NOT linked here, so the production server stays what it was; open() says what is missing instead of loading half a model.
// Compare src/arch/qwen38/serve.cpp: the same shape (model_options -> plan -> open), the same refuse-at-load rule.
#include "xenithium/arch/ds41/serve.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <memory>

#include "pipeline.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/core/remote_gen_engine.hpp"
#include "xenithium/core/remote_step_model.hpp"
#include "xenithium/model/config.hpp"

namespace xenithium::arch::ds41 {

namespace {
constexpr double G = 1073741824.0;
// the forward proves positions below this (ForwardOptions::max_ctx = 4096, the M3 gate itself runs ctx <= 2047); chunked prefill and positions past 2047 are ladder gaps 5 and 6
constexpr int64_t kMaxProvenContext = 2047;

[[noreturn]] void refuse(const std::string &m) { throw serve::OptionError(m); }

bool has_env(const char *k) {
  const char *e = std::getenv(k);
  return e && *e && std::string(e) != "0";
}
}  // namespace

void check_options(const serve::Options &o, const model::ModelConfig &) {
  if (o.tp < 1 || o.tp > 6) refuse("--tp " + std::to_string(o.tp) + ": arch deepseek41 runs " "N cards as N pipeline stages of one card each (1..6); no tensor parallel across cards (no peer access)");
  if (o.vision) refuse("--vision: deepseek41 has no vision tower in this port");
  if (!o.lora.empty()) refuse("--lora: deepseek41 has no LoRA adapter path");
  if (!o.mtp.empty() || !o.drafter_model.empty()) refuse("a drafter (--mtp / --drafter-model): the DeepSeek MTP / DSpark layers 40..42 have no forward yet (ladder row 11); run without one");
  if (o.kv != "bf16" && o.kv != "nvfp4")
    refuse("--kv " + o.kv + ": deepseek41 takes bf16 or nvfp4 (its attention keeps a window ring + compressed pools, not the Qwen QSA int8 / int8-v4 pages; --kv int8 is the server default, set --kv bf16)");
  if (o.context > kMaxProvenContext && !has_env("XEN_DS41_LONG"))
    refuse("--context " + std::to_string(o.context) + ": the first DeepSeek windows prove positions below " + std::to_string(kMaxProvenContext + 1) +
           " only (chunked prefill and positions past 2047 are gaps 5 and 6); set XEN_DS41_LONG=1 only for the window that tests them");
  if (o.slots < 1 || o.slots > 8) refuse("--slots " + std::to_string(o.slots) + ": 1..8");
  if (o.hot != 0) refuse("--hot: the DeepSeek hot set is the per-card expert LRU of the RAM tier, sized by the plan (DS41_HOST_GIB), not a global count");
  if (!has_env("XEN_DS41_ENGRAM")) refuse("XEN_DS41_ENGRAM=1 is required: layers 1 and 14 are Engram layers and throw without the flow (engram_flow.hpp)");
  if (!has_env("XEN_DS41_CAND")) refuse("XEN_DS41_CAND=1 is required: layers 20..39 use the two-level candidate indexer (cand_flow.hpp)");
  const char *p2p = std::getenv("XEN_P2P_MODE");
  if (p2p && *p2p && std::string(p2p) != "host") refuse("XEN_P2P_MODE=" + std::string(p2p) + ": stage hand-offs go through pinned host memory only (host); no peer access across root complexes");
}

std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view arch_id) {
  check_options(o, cfg);
  const deepseek41::Config c = deepseek41::Config::parse(cfg);
  PipePlanOptions po;
  po.pipe.stages = o.tp;
  po.pipe.tp = 1;
  po.ctx = o.context;
  po.slots = o.slots;
  po.rows = o.prefill_chunk > 0 ? o.prefill_chunk : 2048;
  po.kv = o.kv == "nvfp4" ? deepseek41::KvFormat::nvfp4 : deepseek41::KvFormat::bf16;
  po.experts = ExpertFmt::xf4;
  if (const char *g = std::getenv("DS41_CARD_GIB")) po.card_gib = std::atof(g);
  else po.card_gib = 28.3;
  po.reserve_gib = std::max(1.5, o.reserve_gib);
  if (const char *h = std::getenv("DS41_HOST_GIB")) po.host_gib = std::atof(h);
  po.card_names.clear();
  for (int i = 0; i < o.tp; ++i) po.card_names.push_back("L0-" + std::to_string(o.card + i));
  const PipePlan p = make_pipe_plan(c, po);
  serve::MemPlan m;
  m.arch = std::string(arch_id);
  m.exact = false;  // the hit rate and the link speed are assumptions (pipeline.hpp PipePlanOptions), the byte counts are exact
  m.cards = o.tp;
  m.card_gib = po.card_gib;
  auto line_max = [&](const char *prefix) {
    double mx = 0;
    for (const PlanLine &l : p.lines)
      if (l.what.rfind(prefix, 0) == 0) mx = std::max(mx, *std::max_element(l.gib.begin(), l.gib.end()));
    return mx;
  };
  m.weights_gib = line_max("attention trunk") + line_max("shared expert") + line_max("head");
  m.kv_gib = line_max("KV of the stage");
  m.scratch_gib = line_max("work space") + line_max("free reserve");
  int64_t hot = 0, total = 0;
  for (const StageNumbers &s : p.st) hot += s.hot_experts, total += s.experts;
  m.hot_experts = hot;
  m.experts_total = total;
  m.moe_layers = c.layers;
  m.hot_gib = static_cast<double>(hot) * static_cast<double>(p.slice_bytes) / G;
  m.cold_gib = p.host_pool_gib;
  m.embed_gib = p.host_embed_gib;
  m.context = o.context;
  m.slots = o.slots;
  m.kv_tokens = o.context * o.slots;
  m.host_other_gib = p.host_handoff_gib;
  return serve::plan_json(m);
}

bool prompt_opens_reasoning(std::string_view prompt) {
  constexpr std::string_view k = "<think>";
  return prompt.size() >= k.size() && prompt.substr(prompt.size() - k.size()) == k;
}

std::string empty_reply_warning(bool tool_choice_none, bool call_dropped, bool content_empty) {
  if (tool_choice_none && call_dropped && content_empty)
    return "chat: tool_choice \"none\": the model wrote a tool call, it was dropped and the reply is empty (tools are not rendered under \"none\"; check the prompt)";
  return {};
}

std::vector<int32_t> engine_stop_ids(const std::vector<int32_t> &eos) {
  if (!eos.empty()) return eos;
  std::fprintf(stderr, "server: WARNING no end-of-reply id from the model folder; using <end of sentence> id %d for the DeepSeek engine\n", kDeepseekEos);
  return {kDeepseekEos};
}

std::string remote_engine_address() {
  const char *e = std::getenv("XEN_DS41_ENGINE");
  return e && *e ? std::string(e) : std::string();
}

bool parse_remote_address(const std::string &a, std::string &host, int &port) {
  const size_t c = a.rfind(':');
  if (c == std::string::npos || c == 0 || c + 1 >= a.size()) return false;
  host = a.substr(0, c);
  char *end = nullptr;
  const long p = std::strtol(a.c_str() + c + 1, &end, 10);
  if (*end != '\0' || p < 1 || p > 65535) return false;
  port = static_cast<int>(p);
  return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

namespace {
// The DeepSeek-V4.1 engine runs in its own process (tools/ds41_serve: xenithium-ds41-1214[-iq]: the 4-stage pipeline over the cards, token ids in and out).
// This backend owns nothing on a card: it hands the server a RemoteGenEngine that talks to that process over loopback, so everything above the engine (the chat
// format and its tool-call parser, auth, /ui, /metrics) is B-Line's own. XEN_DS41_ENGINE=127.0.0.1:PORT switches it on (scripts/start-ds41.sh sets it).
class RemoteBackend final : public serve::Backend {
 public:
  RemoteBackend(std::string host, int port, int64_t vocab, int64_t context) : host_(std::move(host)), port_(port), vocab_(vocab), context_(context) {}
  std::unique_ptr<core::Engine> make_engine(const core::ModelInfo &info, const std::vector<int32_t> &eos) override {
    core::RemoteGenConfig rc;
    rc.model = info;
    rc.model.max_model_len = static_cast<int32_t>(context_);
    rc.host = host_;
    rc.port = port_;
    rc.eos_ids = engine_stop_ids(eos);
    if (const char *r = std::getenv("XEN_DS41_MAX_ROWS")) rc.max_prompt = std::max(0, std::atoi(r));
    else rc.max_prompt = 2048;
    if (const char *s = std::getenv("XEN_DS41_STREAM")) rc.stream = std::string(s) != "0";
    if (const char *c = std::getenv("XEN_DS41_CONSTRAINTS")) rc.constraints = std::string(c) != "0";  // c762: the server-side off switch (default on)
    std::fprintf(stderr, "server: DeepSeek engine process at %s:%d (prompt limit %d tokens, context %lld, one request at a time)\n", host_.c_str(), port_, rc.max_prompt,
                 static_cast<long long>(context_));
    return std::make_unique<core::RemoteGenEngine>(std::move(rc));
  }
  core::StepModel &step_model() override { throw std::logic_error("deepseek41 remote backend: no StepModel (the engine is a separate process)"); }
  int64_t vocab() const override { return vocab_; }
  double prefill_part_ms() const override { return 0.0; }
  void start(core::BatchEngine &, const text::Tokenizer &, bool) override {}
  std::string drafter() const override { return has_env("XEN_DS41_MTP") ? "mtp" : "none"; }

 private:
  std::string host_;
  int port_;
  int64_t vocab_, context_;
};

// c764: XEN_DS41_ENGINE_STEP=1 (with XEN_DS41_ENGINE): B-Line's own BatchEngine (the Qwen slot scheduler) drives the engine process
// through core::RemoteStepModel - one decode row per active slot every step, all rows in one TP4 step on the cards (Forward::run_multi_tp4),
// prompts admitted between steps in chunks. Plain decode only (the drafter stays on the RemoteGenEngine path). Default off: unchanged.
class StepBackend final : public serve::Backend {
 public:
  StepBackend(std::string host, int port, int64_t vocab, int64_t context) : model_(make_cfg(host, port)), vocab_(vocab), host_(host), port_(port), context_(context) {
    if (model_.vocab() != vocab_) throw serve::OptionError("XEN_DS41_ENGINE_STEP: the engine's vocab " + std::to_string(model_.vocab()) + " is not the checkpoint's " + std::to_string(vocab_));
    if (context > model_.capacity())
      throw serve::OptionError("--context " + std::to_string(context) + ": the engine process holds " + std::to_string(model_.capacity()) + " tokens a slot (its --ctx)");
    std::fprintf(stderr, "server: DeepSeek engine process at %s:%d through the step bridge (B-Line batch engine: %d slots, %d rows a step, prompt chunks of %d, %lld tokens a slot)\n",
                 host.c_str(), port, model_.slots(), model_.max_rows(), model_.prefill_chunk(), static_cast<long long>(model_.capacity()));
  }
  // c810: the step bridge decodes one token a step with the logits on the host (no drafter). A lone request is faster through the engine's /v1/generate (chains, trees, prompt lookup,
  // the on-card sampled verify): XEN_DS41_FAST_PATH=0 turns the second engine off (the step bridge alone, as before).
  std::unique_ptr<core::Engine> make_fast_engine(const core::ModelInfo &info, const std::vector<int32_t> &eos) override {
    if (const char *f = std::getenv("XEN_DS41_FAST_PATH"); f && std::string(f) == "0") return nullptr;
    core::RemoteGenConfig rc;
    rc.model = info;
    rc.model.max_model_len = static_cast<int32_t>(context_);
    rc.host = host_;
    rc.port = port_;
    rc.eos_ids = engine_stop_ids(eos);
    rc.max_prompt = 0;  // the hybrid engine limits the prompt (XEN_DS41_FAST_MAX_PROMPT)
    if (const char *s = std::getenv("XEN_DS41_STREAM")) rc.stream = std::string(s) != "0";
    if (const char *c = std::getenv("XEN_DS41_CONSTRAINTS")) rc.constraints = std::string(c) != "0";
    return std::make_unique<core::RemoteGenEngine>(std::move(rc));
  }
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return vocab_; }
  double prefill_part_ms() const override { return 0.0; }
  void start(core::BatchEngine &, const text::Tokenizer &, bool) override {}
  std::string drafter() const override { return "none"; }

 private:
  static core::RemoteStepConfig make_cfg(const std::string &host, int port) {
    core::RemoteStepConfig c;
    c.host = host;
    c.port = port;
    return c;
  }
  core::RemoteStepModel model_;
  int64_t vocab_;
  std::string host_;
  int port_;
  int64_t context_;
};

std::unique_ptr<serve::Backend> open(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  if (const std::string addr = remote_engine_address(); !addr.empty()) {
    std::string host;
    int port = 0;
    if (!parse_remote_address(addr, host, port)) refuse("XEN_DS41_ENGINE=" + addr + ": expected 127.0.0.1:PORT (the engine process has no authentication, loopback only)");
    if (o.vision) refuse("--vision: deepseek41 has no vision tower in this port");
    if (!o.lora.empty()) refuse("--lora: deepseek41 has no LoRA adapter path");
    if (o.context < 2) refuse("--context " + std::to_string(o.context) + ": give the engine process's --ctx");
    if (has_env("XEN_DS41_ENGINE_STEP")) return std::make_unique<StepBackend>(host, port, deepseek41::Config::parse(cfg).vocab, o.context);  // c764
    return std::make_unique<RemoteBackend>(host, port, deepseek41::Config::parse(cfg).vocab, o.context);
  }
  check_options(o, cfg);
  throw serve::OptionError(
      "deepseek41 serving needs its engine process: start xenithium-ds41-1214[-iq] (scripts/start-ds41.sh) and set XEN_DS41_ENGINE=127.0.0.1:PORT. Running the model inside this server is not wired yet. Missing (docs/ds41/GAP-PLAN.md): SyclTransport + SyclStageModel (ladder row 9: stage.hpp interfaces have only the host mini model), the whole-model runner "
      "(tools/ds41_m3), the in-place host-read switch (DS41_FORBID_IN_PLACE), the core:StepModel adapter (this file's Ds41Backend), a streaming loader for the 292 GiB pool, and the first full-model card window");
}
}  // namespace

serve::BackendEntry serve_entry() {
  serve::BackendEntry e;
  e.name = "ds41";
  e.archs = {"deepseek41"};
  e.open = &open;
  e.plan = &plan;
  return e;
}

}  // namespace xenithium::arch::ds41
