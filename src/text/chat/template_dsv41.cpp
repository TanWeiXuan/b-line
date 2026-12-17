// Xenithium · DeepSeek-V4.1's chat template rendered by hand (c360, ds41-ready; text only; no image parts).
// The reference is the checkpoint's own chat_template.jinja (275 lines) and DeepSeek's dsv41_encoding.py (encode_messages); tests/data/ds41/gen_chat_golden.py
// writes the golden text with the python encoder, tests/test_chat_dsv41.cpp compares this renderer AND the Jinja interpreter's render of the checkpoint template.
// Our port on Niluthon's Xenithium (Apache-2.0); the template and the encoder are DeepSeek's (MIT).
//
// What the Qwen work taught that is applied here:
//  * spans (c178/c181): everything the template writes is scaffold (control tokens parsed), everything a client sent (system / user text, tool results, reasoning,
//    tool schemas, argument values) is DATA (plain text): a tool result that contains "<｜User｜>" must not become a control token.
//  * tool_choice "none" renders WITHOUT the tools (rc4 43fc463; issue #10: with them in the prompt the model still wrote a call, the parser dropped it, the reply was empty).
//  * a user message holding only tool results does not start a turn (the jinja's state.last_user), so assistant reasoning before it is dropped / kept like the template does.
//  * every request error is a 400 string, never an exception out of the renderer.
#include <algorithm>

#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {
constexpr std::string_view mBos = "<｜begin▁of▁sentence｜>", mEos = "<｜end▁of▁sentence｜>", mSys = "<｜System｜>", mUser = "<｜User｜>", mAsst = "<｜Assistant｜>";
constexpr std::string_view mThink = "<think>", mThinkEnd = "</think>";
constexpr std::string_view mCalls = "<｜DSML｜ calls>", mCallsEnd = "</｜DSML｜ calls>";

constexpr std::string_view mToolsHead =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n"
    "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
constexpr std::string_view mToolsTail = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

struct Block {
  bool result = false;  // a tool_result block (else text)
  std::string text, id;
};
struct Turn {
  std::string role;  // system / user / assistant
  std::string content;
  std::vector<Block> blocks;  // user turns
  bool blocks_set = false;
  const Message *src = nullptr;
  bool tools = false;  // the request's tools ride on this (system) turn
};

int effort_budget(const Value *e, std::string &err) {
  if (!e || e->is_null()) return 75;
  if (e->is_string()) {
    if (e->str == "low") return 50;
    if (e->str == "high") return 75;
    if (e->str == "max") return 100;
  } else if (e->is_int() && e->num >= 1 && e->num <= 100) {
    return static_cast<int>(e->num);
  }
  std::string shown;
  py_str(*e, shown, true);
  err = "Invalid reasoning effort: " + shown + ", should be int within [1,100] or one of \"low\", \"high\", \"max\"";
  return -1;
}
}  // namespace

bool render_template_dsv41(const std::vector<Message> &msgs_in, const std::vector<Value> *tools, const text::ChatOptions &opt, std::string &out, std::string &err) {
  using text::Flag;
  out.clear();
  std::vector<text::TextSpan> *spans = opt.spans;
  if (spans) spans->clear();
  // c681 (1214 encoding.py tokenize_prompt, DS-PLAYBOOK 17): only the template's control tokens (BOS / EOS, System / User / Assistant, <think> / </think> and
  // "｜DSML｜") are ids of their own; every other byte between two of them, the template's own ASCII scaffold included, is ONE literal run with no added-token
  // matching. A scaffold fragment that was a span of its own made the tokenizer pre-split a BPE piece at the span edge ('"' + 'lookup' instead of '"lookup',
  // '>' + 'ok' instead of '>ok'): the ids differed from the reference's, and the model was trained on the reference's.
  auto ctl = [&](std::string_view t) {  // a control token: a scaffold span
    if (t.empty()) return;
    if (spans) spans->push_back({out.size(), true});
    out.append(t);
  };
  auto lit = [&](std::string_view t) {  // literal text (client data and template scaffold alike); neighbours coalesce into one span
    if (t.empty()) return;
    if (spans && (spans->empty() || spans->back().special)) spans->push_back({out.size(), false});
    out.append(t);
  };
  auto dt = lit;
  auto sp = [&](std::string_view t) {  // template scaffold text: literal, except the "｜DSML｜" / "<think>" / "</think>" tokens inside it (the tools block names them)
    constexpr std::string_view kCtl[] = {"｜DSML｜", "<think>", "</think>"};
    for (;;) {
      size_t at = std::string_view::npos, len = 0;
      for (std::string_view k : kCtl)
        if (const size_t f = t.find(k); f < at) at = f, len = k.size();
      if (at == std::string_view::npos) break;
      lit(t.substr(0, at));
      ctl(t.substr(at, len));
      t.remove_prefix(at + len);
    }
    lit(t);
  };

  // ---- modes: thinking (kwargs thinking_mode > enable_thinking > effort "none" = off > on), drop_thinking, effort budget
  bool thinking = true;
  const Value *eff = opt.reasoning_effort && !opt.reasoning_effort->is_null() ? opt.reasoning_effort : nullptr;
  if (opt.enable_thinking == Flag::yes) thinking = true;
  else if (opt.enable_thinking == Flag::no) thinking = false;
  else if (eff && eff->is_string() && eff->str == "none") thinking = false;
  bool drop_thinking = true;
  if (opt.kwargs && opt.kwargs->is_object()) {
    if (const Value *m = opt.kwargs->get("thinking_mode"); m && m->is_string()) {
      if (m->str != "thinking" && m->str != "chat") return fail(err, "Invalid thinking_mode `" + m->str + "`, should be \"chat\" or \"thinking\"");
      thinking = m->str == "thinking";
    }
    if (const Value *d = opt.kwargs->get("drop_thinking"); d && d->is_bool()) drop_thinking = d->b;
  }
  int budget = 75;
  if (eff && !(eff->is_string() && eff->str == "none")) {
    budget = effort_budget(eff, err);
    if (budget < 0) return false;
  } else if (!eff) {
    budget = 75;
  }

  // ---- 1. merge tool results and consecutive user turns into user turns of blocks
  std::vector<Turn> turns;
  for (const Message &m : msgs_in) {
    const std::string role = m.role == "developer" ? "system" : m.role;
    if (role == "tool") {
      Block b;
      b.result = true;
      b.text = m.content();
      if (m.tool_call_id && m.tool_call_id->is_string()) b.id = m.tool_call_id->str;
      if (!turns.empty() && turns.back().role == "user") turns.back().blocks.push_back(std::move(b));
      else {
        Turn t;
        t.role = "user";
        t.blocks_set = true;
        t.blocks.push_back(std::move(b));
        turns.push_back(std::move(t));
      }
    } else if (role == "user") {
      Block b;
      b.text = m.content();
      if (!turns.empty() && turns.back().role == "user") turns.back().blocks.push_back(std::move(b));
      else {
        Turn t;
        t.role = "user";
        t.blocks_set = true;
        t.blocks.push_back(std::move(b));
        t.src = &m;
        turns.push_back(std::move(t));
      }
    } else if (role == "system" || role == "assistant") {
      Turn t;
      t.role = role;
      t.content = m.content();
      t.src = &m;
      turns.push_back(std::move(t));
    } else {
      return fail(err, "Unknown role: " + m.role);
    }
  }
  // ---- top-level tools ride on a leading system turn, or on a new empty one
  const bool have_tools = tools && !tools->empty();
  if (have_tools) {
    if (!turns.empty() && turns[0].role == "system") turns[0].tools = true;
    else {
      Turn t;
      t.role = "system";
      t.tools = true;
      turns.insert(turns.begin(), std::move(t));
    }
  }
  if (turns.empty()) return fail(err, "messages: at least one message is required");

  // ---- 2. tool results in the order of the preceding assistant's calls (stable; an unknown id sorts first, as the template's idx = 0)
  {
    std::vector<std::string> ids;
    for (Turn &t : turns) {
      if (t.role == "assistant" && t.src && !t.src->calls.empty()) {
        ids.clear();
        for (const ToolCall &c : t.src->calls) ids.push_back(c.id);
      } else if (t.role == "user") {
        std::vector<size_t> pos;
        std::vector<std::pair<int, Block>> res;
        for (size_t i = 0; i < t.blocks.size(); ++i)
          if (t.blocks[i].result) {
            int order = 0;
            for (size_t k = 0; k < ids.size(); ++k)
              if (!ids[k].empty() && ids[k] == t.blocks[i].id) order = static_cast<int>(k);
            pos.push_back(i);
            res.push_back({order, t.blocks[i]});
          }
        if (res.size() > 1) {
          std::stable_sort(res.begin(), res.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
          for (size_t k = 0; k < pos.size(); ++k) t.blocks[pos[k]] = res[k].second;
        }
      }
    }
  }

  // ---- 3. which turn is the last "user" (system turns after the first count; a user turn of tool results only does not)
  int last_user = -1;
  for (size_t i = 0; i < turns.size(); ++i) {
    bool starts = turns[i].role == "system" && i > 0;
    if (turns[i].role == "user") {
      starts = turns[i].blocks.empty();
      for (const Block &b : turns[i].blocks) starts |= !b.result;
    }
    if (starts) last_user = static_cast<int>(i);
  }
  const bool eff_drop = drop_thinking && !have_tools;

  // ---- 4. render
  ctl(mBos);
  for (size_t i = 0; i < turns.size(); ++i) {
    const Turn &t = turns[i];
    if (i == 0 && (thinking || t.role == "system")) ctl(mSys);
    if (i == 0 && thinking) sp("Reasoning Effort: " + std::to_string(budget) + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
    if (t.role == "system") {
      if (i > 0) ctl(mSys);
      dt(t.content);
      if (t.tools) {
        sp("\n\n");
        sp(mToolsHead);
        bool first = true;
        for (const Value &tool : *tools) {  // normalised {type: function, function: {...}}: the template renders the function object
          if (!first) sp("\n");
          first = false;
          std::string js;
          const Value *fn = tool.get("function");
          json::write(fn && fn->is_object() ? *fn : tool, js, json::Style::python);
          dt(js);
        }
        sp(mToolsTail);
      }
    } else if (t.role == "user") {
      ctl(mUser);
      for (size_t k = 0; k < t.blocks.size(); ++k) {
        if (k) sp("\n\n");
        if (t.blocks[k].result) {
          sp("<tool_result>");
          dt(t.blocks[k].text);
          sp("</tool_result>");
        } else {
          dt(t.blocks[k].text);
        }
      }
    } else {  // assistant
      if (thinking && (!eff_drop || static_cast<int>(i) > last_user)) {
        if (t.src && t.src->reasoning) {
          std::string rc;
          py_str(*t.src->reasoning, rc, true);
          if (t.src->reasoning->is_string()) rc = t.src->reasoning->str;
          dt(rc);
        }
        ctl(mThinkEnd);
      }
      dt(t.content);
      if (t.src && !t.src->calls.empty()) {
        sp("\n\n");
        sp(mCalls);
        sp("\n");
        for (size_t c = 0; c < t.src->calls.size(); ++c) {
          const ToolCall &call = t.src->calls[c];
          if (c) sp("\n");
          sp("<｜DSML｜ invoke name=\"");
          dt(call.name);
          sp("\">\n");
          bool firstp = true;
          if (call.args.is_object())
            for (const auto &kv : call.args.obj) {
              if (!firstp) sp("\n");
              firstp = false;
              sp("<｜DSML｜ parameter name=\"");
              dt(kv.first);
              sp(kv.second.is_string() ? "\" string=\"true\">" : "\" string=\"false\">");
              if (kv.second.is_string()) dt(kv.second.str);
              else {
                std::string js;
                json::write(kv.second, js, json::Style::python);
                dt(js);
              }
              sp("</｜DSML｜ parameter>");
            }
          sp("\n</｜DSML｜ invoke>");
        }
        sp("\n");
        sp(mCallsEnd);
      }
      ctl(mEos);
    }
    // the generation prompt: after the last turn or before an assistant turn, when this turn is a user / mid-conversation system turn
    const bool last = i + 1 == turns.size();
    if (last || turns[i + 1].role == "assistant")
      if ((t.role == "user" || (t.role == "system" && i > 0)) && (opt.add_generation_prompt || !last)) {
        ctl(mAsst);
        ctl(thinking && (!eff_drop || static_cast<int>(i) >= last_user) ? mThink : mThinkEnd);
      }
  }
  return true;
}

}  // namespace xenithium::text::chat::detail
