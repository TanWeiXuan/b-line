// Xenithium · ds41 host gate (c360 ds41-ready): the serving adapter skeleton (src/arch/ds41/serve.cpp). Host only, no model, no device. What it proves:
//   1. every option the runtime cannot honour is refused at load with a message (Qwen lesson: refuse, never run a path that was not built);
//   2. --plan gives the numbers of the presets (models/presets/deepseek41-flash.pp{1,2,4}.env): cards, 28.3 GiB, the RAM expert tier in cold_gib;
//   3. open() throws an OptionError that names what is missing, never returns half a backend; the registry entry serves arch deepseek41 only;
//   4. prompt_opens_reasoning reads the generation prompt (reasoning_effort "none" turns thinking off without the enable_thinking flag), empty_reply_warning says issue #10.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <cstdio>
#include <cstdlib>
#include <string>

#include "xenithium/arch/ds41/serve.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"

// serve::plan_json lives in src/serve/backend.cpp, which pulls in the Level Zero headers; the host gate supplies a stand-in with the fields it reads
// (the real formatter is the one the Qwen --plan already uses).
namespace xenithium::serve {
std::string plan_json(const MemPlan &p) {
  auto n = [](double v) { return std::to_string(v); };
  return "{\"arch\":\"" + p.arch + "\",\"cards\":" + std::to_string(p.cards) + ",\"card_gib\":" + n(p.card_gib) + ",\"cold_gib\":" + n(p.cold_gib) + ",\"hot_experts\":" +
         std::to_string(p.hot_experts) + ",\"experts_total\":" + std::to_string(p.experts_total) + "}";
}
}  // namespace xenithium::serve
namespace S = xenithium::serve;
namespace D = xenithium::arch::ds41;
namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &w) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", w.c_str());
  }
}
std::string refused(const S::Options &o, const xenithium::model::ModelConfig &cfg) {
  try {
    D::check_options(o, cfg);
  } catch (const S::OptionError &e) {
    return e.what();
  }
  return "";
}
S::Options good(int tp) {
  S::Options o;
  o.tp = tp;
  o.kv = "bf16";
  o.context = 2047;
  o.slots = 1;
  o.model_dir = ".";
  return o;
}
double num(const xenithium::json::Value &v, const char *k) {
  const auto *x = v.get(k);
  return x ? std::atof(x->str.c_str()) : -1;
}
}  // namespace

int main() {
  const auto cfg = xenithium::model::ModelConfig::load(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/ds41");
  unsetenv("XEN_DS41_ENGRAM");
  unsetenv("XEN_DS41_CAND");
  unsetenv("XEN_P2P_MODE");
  unsetenv("XEN_DS41_LONG");
  unsetenv("DS41_CARD_GIB");
  unsetenv("DS41_HOST_GIB");
  std::printf("[options] refusals\n");
  check(refused(good(1), cfg).find("XEN_DS41_ENGRAM=1 is required") != std::string::npos, "without the Engram switch the load is refused (layers 1 and 14 would throw mid-prompt)");
  setenv("XEN_DS41_ENGRAM", "1", 1);
  check(refused(good(1), cfg).find("XEN_DS41_CAND=1 is required") != std::string::npos, "without the candidate-indexer switch the load is refused");
  setenv("XEN_DS41_CAND", "1", 1);
  check(refused(good(1), cfg).empty(), "tp 1 / bf16 / 2047 / 1 slot with both switches passes");
  check(refused(good(4), cfg).empty() && refused(good(2), cfg).empty() && refused(good(6), cfg).empty(), "tp 2, 4, 6 pass");
  auto bad = [&](const char *what, S::Options o, const char *want) { check(refused(o, cfg).find(want) != std::string::npos, std::string("refused: ") + what); };
  { S::Options o = good(7); bad("--tp 7", o, "--tp 7"); }
  { S::Options o = good(0); bad("--tp 0", o, "--tp 0"); }
  { S::Options o = good(2); o.vision = 1; bad("--vision", o, "vision"); }
  { S::Options o = good(2); o.lora = "x"; bad("--lora", o, "LoRA"); }
  { S::Options o = good(2); o.mtp = "x"; bad("--mtp", o, "drafter"); }
  { S::Options o = good(2); o.drafter_model = "x"; bad("--drafter-model", o, "drafter"); }
  { S::Options o = good(2); o.kv = "int8"; bad("--kv int8 (the server default)", o, "bf16 or nvfp4"); }
  { S::Options o = good(2); o.kv = "int8-v4"; bad("--kv int8-v4", o, "bf16 or nvfp4"); }
  { S::Options o = good(2); o.context = 65536; bad("--context 65536 before the long-context windows", o, "XEN_DS41_LONG"); }
  { S::Options o = good(2); o.slots = 9; bad("--slots 9", o, "--slots"); }
  { S::Options o = good(2); o.hot = 100; bad("--hot", o, "RAM tier"); }
  setenv("XEN_P2P_MODE", "peer", 1);
  check(refused(good(2), cfg).find("host") != std::string::npos, "XEN_P2P_MODE=peer is refused (hand-offs are host-staged)");
  setenv("XEN_P2P_MODE", "host", 1);
  check(refused(good(2), cfg).empty(), "XEN_P2P_MODE=host passes");
  setenv("XEN_DS41_LONG", "1", 1);
  { S::Options o = good(2); o.context = 65536; check(refused(o, cfg).empty(), "XEN_DS41_LONG=1 lets a long-context window pass"); }
  unsetenv("XEN_DS41_LONG");

  std::printf("[plan] the presets' numbers\n");
  struct Row {
    int tp;
    double cold, room;
  } rows[] = {{1, 260.7, 0}, {2, 242.1, 0}, {4, 205.0, 0}};
  for (const Row &r : rows) {
    S::Options o = good(r.tp);
    setenv("DS41_HOST_GIB", "400", 1);
    std::string js = D::plan(o, cfg, "deepseek41");
    xenithium::json::Value v;
    check(xenithium::json::parse(js, v), "plan(tp " + std::to_string(r.tp) + ") is JSON");
    check(num(v, "cards") == r.tp && num(v, "card_gib") > 28.2 && num(v, "card_gib") < 28.4, "plan(tp " + std::to_string(r.tp) + "): cards and the 28.3 GiB card");
    const double cold = num(v, "cold_gib");
    check(cold > r.cold - 1 && cold < r.cold + 1, "plan(tp " + std::to_string(r.tp) + "): the RAM tier holds " + std::to_string(r.cold) + " GiB (got " + std::to_string(cold) + ")");
    check(num(v, "experts_total") == 15360 && num(v, "hot_experts") > 0 && num(v, "hot_experts") < 15360, "plan(tp " + std::to_string(r.tp) + "): 15,360 experts, some hot, the rest in RAM");
  }
  unsetenv("DS41_HOST_GIB");

  std::printf("[entry] registry entry, open()\n");
  const S::BackendEntry e = D::serve_entry();
  check(e.archs.size() == 1 && e.archs[0] == "deepseek41" && e.plan && e.open, "the entry serves deepseek41 only, with a plan and an open");
  bool threw = false;
  std::string msg;
  try {
    (void)e.open(good(2), cfg, "deepseek41");
  } catch (const S::OptionError &x) {
    threw = true;
    msg = x.what();
  }
  check(threw && msg.find("not wired yet") != std::string::npos && msg.find("SyclStageModel") != std::string::npos && msg.find("XEN_DS41_ENGINE") != std::string::npos, "open() throws an OptionError that names the missing runtime");

  std::printf("[remote engine process]\n");  // c681: XEN_DS41_ENGINE=127.0.0.1:PORT opens the bridge backend (no card, no model in this process)
  {
    auto open_with = [&](const char *addr, S::Options o, std::string &why) -> std::unique_ptr<S::Backend> {
      setenv("XEN_DS41_ENGINE", addr, 1);
      try {
        return e.open(o, cfg, "deepseek41");
      } catch (const S::OptionError &x) {
        why = x.what();
        return nullptr;
      }
    };
    std::string why;
    auto be = open_with("127.0.0.1:18098", good(4), why);
    check(be != nullptr && be->vocab() > 100000, "XEN_DS41_ENGINE opens the bridge backend (vocab from the checkpoint config)");
    if (be) {
      xenithium::core::ModelInfo mi;
      mi.name = "deepseek";
      auto eng = be->make_engine(mi, {1});
      check(eng != nullptr && eng->model().max_model_len == 2047 && eng->model().name == "deepseek", "make_engine builds the remote engine with the context of --context");
      bool t = false;
      try {
        (void)be->step_model();
      } catch (const std::logic_error &) {
        t = true;
      }
      check(t, "the bridge backend has no StepModel");
    }
    why.clear();
    check(open_with("192.168.0.10:18098", good(4), why) == nullptr && why.find("loopback") != std::string::npos, "a non-loopback engine address is refused");
    why.clear();
    check(open_with("127.0.0.1:0", good(4), why) == nullptr && !why.empty(), "a bad port is refused");
    why.clear();
    { S::Options o = good(4); o.vision = true; check(open_with("127.0.0.1:18098", o, why) == nullptr && why.find("--vision") != std::string::npos, "--vision is still refused"); }
    unsetenv("XEN_DS41_ENGINE");
  }

  std::printf("[helpers]\n");
  check(D::prompt_opens_reasoning("<｜User｜>x<｜Assistant｜><think>") && !D::prompt_opens_reasoning("<｜User｜>x<｜Assistant｜></think>") && !D::prompt_opens_reasoning(""),
        "prompt_opens_reasoning reads the end of the prompt");
  check(!D::empty_reply_warning(true, true, true).empty() && D::empty_reply_warning(true, true, false).empty() && D::empty_reply_warning(false, true, true).empty(),
        "empty_reply_warning fires only for tool_choice none + a dropped call + an empty reply (issue #10)");
  {  // c792: a folder with no end-of-reply id must not give the engine an empty stop set (replies ran to max_tokens, c769 S2b)
    check(D::engine_stop_ids({}) == std::vector<int32_t>{D::kDeepseekEos} && D::kDeepseekEos == 1, "engine_stop_ids: empty set -> {<end of sentence> = 1}");
    check(D::engine_stop_ids({1, 5}) == std::vector<int32_t>({1, 5}), "engine_stop_ids: a given set is kept as is");
  }
  std::printf("ds41-serve-skeleton: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
