// Xenithium · muse arch: the serving backend for Muse-Glimmer-1.5-30B (text only, one B70 card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/serve.hpp"

#include <cstdio>
#include <memory>
#include <string>

#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::arch::muse {
namespace {

void check(const serve::Options &o) {
  if (o.tp != 1 || o.card != 0) throw serve::OptionError("Muse runs on one card: use --tp 1 --card 0 (TP2 is a later step)");
  if (o.kv != "bf16") throw serve::OptionError("Muse serves --kv bf16 KV only for now (int8 KV for 1M context is the follow-up)");
  if (o.slots != 1) throw serve::OptionError("Muse currently serves --slots 1 only");
  // (--drafter defaults to 1 for the MTP-carrying archs; Muse has none and ignores it)
  if (o.vision || !o.drafter_model.empty() || !o.mtp.empty())
    throw serve::OptionError("Muse is text only and has no drafter wired (no vision, no DFlash-2/MTP)");
  if (o.context < 2 || o.context > 1048576) throw serve::OptionError("Muse context must be 2..1048576");
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) {
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    fab_ = std::make_unique<Fabric>(*loader_, serve::cards_for(*loader_, o.tp, o.card, "muse", true), false);
    EngineOptions eo;
    eo.context = o.context;
    eo.prefill_chunk = o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 512) : 256;
    eo.threads = o.threads;
    model_ = std::make_unique<EngineModel>(*fab_, o.model_dir, eo);
  }
  core::StepModel &step_model() override { return *model_; }
  int64_t vocab() const override { return model_->vocab(); }
  double prefill_part_ms() const override { return 0.0; }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  void start(core::BatchEngine &engine, const text::Tokenizer &, bool warm) override {
    engine.set_warmup_pending(true);
    if (warm) {
      core::WarmRequest r;
      r.prompt = {model_->config().bos_token_id, 1, 1};
      r.params.temperature = 0;
      r.params.max_tokens = 2;
      r.params.ignore_eos = true;
      engine.warm_up({{r}});
    }
    engine.set_warmup_pending(false);
  }

 private:
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<EngineModel> model_;
};

std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  check(o);
  constexpr double G = 1073741824.0;
  const auto ck = model::Checkpoint::open(o.model_dir);
  const auto arch = model::open_arch(cfg);
  model::DeployParams p;
  p.cards = 1;
  p.context = o.context;
  p.seqs = o.slots;
  p.kv_bytes = o.kv == "bf16" ? 2 : 1;
  const model::Budget b = arch->budget(ck, p);
  serve::MemPlan m;
  m.arch = "muse";
  m.exact = true;
  m.cards = 1;
  m.slots = o.slots;
  m.card_gib = p.vram_gib;
  m.context = o.context;
  m.kv_tokens = o.context * o.slots;
  for (const auto &r : b.rows) {
    if (r.name.rfind("KV", 0) == 0)
      m.kv_gib += r.resident_bytes / G;
    else
      m.weights_gib += r.resident_bytes / G;
  }
  m.scratch_gib = 0.25 + 0.35 * static_cast<double>(o.prefill_chunk > 0 ? o.prefill_chunk : 256) / 256.0;  // activations (est)
  return serve::plan_json(m);
}

}  // namespace

serve::BackendEntry serve_entry() {
  return {"muse",
          {"muse"},
          [](const serve::Options &o, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> {
            check(o);
            return std::make_unique<Backend>(o);
          },
          plan,
          {}};
}

}  // namespace xenithium::arch::muse
