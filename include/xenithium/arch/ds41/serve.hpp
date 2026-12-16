// Xenithium · ds41 serving adapter (c360 ds41-ready): the deepseek41 entry of the backend registry (serve/backend.hpp). SKELETON: option checks, --plan and the
// reasoning-state helper are real and host-tested; open() throws an OptionError that lists what is still missing (docs/ds41/GAP-PLAN.md rows 7, 11, 12).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 weights and reference code are MIT.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::ds41 {

serve::BackendEntry serve_entry();

// What `--tp N` means for this arch: N cards = N pipeline stages of one card each (PP N x TP1, no peer access). 1..6 are legal.
// Throws serve::OptionError (the server prints it and exits 2) for every option the runtime cannot honour; the list is the Qwen lessons applied: refuse at load,
// never run a path that was not built (a drafter, vision, LoRA, int8-v4 KV, a context past what the forward proves, a hot count with no RAM tier).
void check_options(const serve::Options &o, const model::ModelConfig &cfg);

// The memory plan as serve::MemPlan JSON (--plan), from the checkpoint config and the options alone: no device, no model load.
// Same numbers as xenithium-ds41-pipe --plan (make_pipe_plan), with the RAM expert tier in cold_gib.
std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view arch_id);

// Does a rendered prompt end inside the reasoning block (the generation prompt's "<think>")? The server must start the output parser in the reasoning state from THIS,
// not from chat_template_kwargs.enable_thinking: reasoning_effort "none" and kwargs thinking_mode turn thinking off in the template without touching that flag
// (Qwen4 c161 had the same pair of settings disagree). "</think>" at the end = chat mode, content from the first token.
bool prompt_opens_reasoning(std::string_view prompt);

// c792: <｜end▁of▁sentence｜> of every DeepSeek-V4.x tokenizer. The stop set for the engine process when the model folder gives none (no generation_config.json
// in the installed folder: the engine then got an empty stop set and every reply ran to max_tokens).
constexpr int32_t kDeepseekEos = 1;
std::vector<int32_t> engine_stop_ids(const std::vector<int32_t> &eos);

// The warning for a finished reply with no content and no tool call after tool_choice "none" dropped a call (issue #10): empty text is a client-visible failure.
std::string empty_reply_warning(bool tool_choice_none, bool call_dropped, bool content_empty);

}  // namespace xenithium::arch::ds41
