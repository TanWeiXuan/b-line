// c113x: how a chat request's reasoning fields become the template's options, shared by the server and the offline
// token-comparison tool (xenithium-render-tokens) so both run exactly the same code.
//   * request-level reasoning_effort overrides chat_template_kwargs.reasoning_effort unless null / "auto";
//   * {"reasoning":{"effort":X}} (OpenRouter style, Hermes) stands in for it when it is not set (vLLM patch 0012);
//   * a top-level effort also sets enable_thinking = (effort != "none") when the request did not pass enable_thinking;
//   * production's template switches thinking off for an effort of none/off/false/0/disabled (any case) and "off wins"
//     over enable_thinking=true, so the output parser and the budget follow it.
#pragma once
#include "xenithium/server/thinking_budget.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server {

// Fills opt.reasoning_effort (alias_storage keeps an aliased value alive); returns the effective enable_thinking value
// (nullptr = unset). The caller sets opt.enable_thinking = text::flag_of(result).
inline const json::Value *chat_reasoning_options(const json::Value &r, const json::Value *kw, text::ChatOptions &opt,
                                                 json::Value &alias_storage) {
  using json::Value;
  static const Value kTrue = Value::boolean(true), kFalse = Value::boolean(false);
  const Value *et = kw ? kw->get("enable_thinking") : nullptr;
  if (et && et->is_null()) et = nullptr;  // JSON null = unset (must not keep et non-null and desync thinking() vs flag_of())
  opt.reasoning_effort = kw ? kw->get("reasoning_effort") : nullptr;
  const Value *top = r.get("reasoning_effort");
  if (!top || top->is_null() || (top->is_string() && thinking_lower_trim(top->str) == "auto")) {
    top = nullptr;
    bool aliased = false;
    const std::string ae = request_effort(r, &aliased);
    if (aliased) {
      alias_storage = Value::string(ae);
      top = &alias_storage;
    }
  }
  if (top) {
    opt.reasoning_effort = top;
    if (!et) et = &kTrue;
  }
  if (opt.reasoning_effort && !opt.reasoning_effort->is_null()) {
    const Value *ev = opt.reasoning_effort;
    const bool off = ev->is_string() ? thinking_effort_off(thinking_lower_trim(ev->str))
                                     : ((ev->is_number() && ev->num == 0) || (ev->is_bool() && !ev->b));
    if (off) et = &kFalse;
  }
  return et;
}

}  // namespace xenithium::server
