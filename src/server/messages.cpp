// Xenithium · the Anthropic Messages API over the chat path: the content-block -> message rules, the finished
// message, the streaming events (see messages.hpp).
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/server/messages.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>

namespace xenithium::server::messages {

namespace {

using json::Value;

std::string random_id(const char *prefix) {
  thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char *abc = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  std::string s = prefix;
  for (int i = 0; i < 24; ++i) s += abc[rng() % 62];
  return s;
}

bool fail(std::string &err, std::string &param, std::string m, std::string p) {
  err = std::move(m);
  param = std::move(p);
  return false;
}

// adjacent text blocks of one message: joined with a blank line
void join(std::string &run, const std::string &t) {
  if (!run.empty() && !t.empty()) run += "\n\n";
  run += t;
}

Value text_part(std::string t) {
  Value p = Value::object();
  p.set("type", Value::string("text"));
  p.set("text", Value::string(t));
  return p;
}

// An image block -> the chat image_url part. false + why.
bool image_part(const Value &b, Value &part, std::string &why) {
  const Value *src = b.get_object("source");
  const std::string *type = src ? src->get_string("type") : nullptr;
  std::string url;
  if (type && *type == "base64") {
    const std::string *mt = src->get_string("media_type"), *data = src->get_string("data");
    if (!mt || !data) return why = "an image's base64 source needs media_type and data", false;
    url = "data:" + *mt + ";base64," + *data;
  } else if (type && *type == "url") {
    const std::string *u = src->get_string("url");
    if (!u) return why = "an image's url source needs a url", false;
    url = *u;
  } else {
    return why = "an image's source type must be base64 or url", false;
  }
  Value iu = Value::object();
  iu.set("url", Value::string(url));
  part = Value::object();
  part.set("type", Value::string("image_url"));
  part.set("image_url", std::move(iu));
  return true;
}

// A document block with a text source (plain text, or content blocks of text) -> its text. false + why.
bool document_text(const Value &b, std::string &out, std::string &why) {
  const Value *src = b.get_object("source");
  const std::string *type = src ? src->get_string("type") : nullptr;
  std::string body;
  if (type && *type == "text" && src->get_string("data")) {
    body = *src->get_string("data");
  } else if (type && *type == "content" && src->get_array("content")) {
    for (const Value &c : src->get_array("content")->arr)
      if (const std::string *t = c.is_object() ? c.get_string("text") : nullptr) join(body, *t);
  } else {
    return why = "document blocks are served as text only (a text or content source); PDF and file sources are not supported", false;
  }
  out.clear();
  if (const std::string *title = b.get_string("title"); title && !title->empty()) out = *title + "\n\n";
  out += body;
  return true;
}

const char *kNoImages = "[image omitted: this server takes no image input]";

}  // namespace

std::string map_effort(const std::string &effort, const std::vector<std::string_view> &efforts) {
  static const std::pair<const char *, int> ranks[] = {{"minimal", 0}, {"low", 1}, {"medium", 2}, {"high", 3}, {"xhigh", 4}, {"max", 5}};
  auto rank = [](std::string_view e) {
    for (const auto &[n, r] : ranks)
      if (e == n) return r;
    return -1;
  };
  // a format that names no tiers (DeepSeek-V4.1: low / high / max or 1-100, others ignore the field): the API's own
  // three steps, so medium -> high and xhigh -> max
  static const std::vector<std::string_view> api_scale = {"low", "high", "max"};
  const std::vector<std::string_view> &list = efforts.empty() ? api_scale : efforts;
  const int want = rank(effort);
  if (want < 0) return effort;
  for (std::string_view e : list)
    if (e == effort) return effort;
  std::string best;
  int best_d = 1 << 20, best_r = -1;
  for (std::string_view e : list) {
    const int r = rank(e);
    if (r < 0) continue;  // off / none: never a mapping target
    const int d = std::abs(r - want);
    if (d < best_d || (d == best_d && r > best_r)) best = std::string(e), best_d = d, best_r = r;
  }
  return best.empty() ? effort : best;
}

bool to_chat(const Value &r, Value &chat, std::string &err, std::string &param, const Options &opt) {
  chat = Value::object();
  if (const Value *v = r.get("mcp_servers"); v && v->is_array() && !v->arr.empty())
    return fail(err, param, "mcp_servers is not supported: connect MCP servers in the client", "mcp_servers");
  if (const Value *v = r.get("container"); v && !v->is_null()) return fail(err, param, "containers are not supported", "container");

  Value messages = Value::array();
  if (const Value *sys = r.get("system"); sys && !sys->is_null()) {
    std::string s;
    if (sys->is_string()) {
      s = sys->str;
    } else if (sys->is_array()) {
      for (size_t i = 0; i < sys->arr.size(); ++i) {
        const Value &b = sys->arr[i];
        const std::string *type = b.is_object() ? b.get_string("type") : nullptr;
        const std::string *t = b.is_object() ? b.get_string("text") : nullptr;
        if (!type || *type != "text" || !t) return fail(err, param, "system." + std::to_string(i) + ": system blocks must be text blocks", "system");
        join(s, *t);
      }
    } else {
      return fail(err, param, "system must be a string or a list of text blocks", "system");
    }
    if (!s.empty()) {
      Value m = Value::object();
      m.set("role", Value::string("system"));
      m.set("content", Value::string(s));
      messages.push(std::move(m));
    }
  }

  const Value *msgs = r.get("messages");
  if (!msgs || msgs->is_null()) return fail(err, param, "messages: Field required", "messages");
  if (!msgs->is_array() || msgs->arr.empty()) return fail(err, param, "messages must be a non-empty list", "messages");
  for (size_t i = 0; i < msgs->arr.size(); ++i) {
    const Value &m = msgs->arr[i];
    const std::string where = "messages." + std::to_string(i);
    const std::string *role = m.is_object() ? m.get_string("role") : nullptr;
    if (!role || (*role != "user" && *role != "assistant" && *role != "system"))
      return fail(err, param, where + ".role: must be \"user\", \"assistant\" or \"system\"", "messages");
    const Value *content = m.get("content");
    if (!content || !(content->is_string() || content->is_array()))
      return fail(err, param, where + ".content: must be a string or a list of content blocks", "messages");
    if (*role == "system") {  // a system message inside messages (the mid-conversation system beta)
      std::string s;
      if (content->is_string()) s = content->str;
      else
        for (size_t k = 0; k < content->arr.size(); ++k) {
          const Value &b = content->arr[k];
          const std::string *type = b.is_object() ? b.get_string("type") : nullptr;
          const std::string *t = b.is_object() ? b.get_string("text") : nullptr;
          if (!type || *type != "text" || !t) return fail(err, param, where + ".content." + std::to_string(k) + ": system blocks must be text blocks", "messages");
          join(s, *t);
        }
      if (s.empty()) continue;
      const std::string *first = messages.arr.empty() ? nullptr : messages.arr[0].get_string("role");
      if (messages.arr.empty() || (messages.arr.size() == 1 && first && *first == "system")) {  // before the conversation: the system prompt
        if (messages.arr.empty()) {
          Value o = Value::object();
          o.set("role", Value::string("system"));
          o.set("content", Value::string(s));
          messages.push(std::move(o));
        } else {
          std::string all = *messages.arr[0].get_string("content");
          join(all, s);
          messages.arr[0].set("content", Value::string(all));
        }
        continue;
      }
      // later on: the chat templates take a system message only first, so it joins the user turn it follows (or starts
      // one) as a reminder, as Anthropic clients themselves do where the beta is off
      const std::string note = "<system-reminder>\n" + s + "\n</system-reminder>";
      Value &last = messages.arr.back();
      const std::string *lr = last.get_string("role");
      Value *lc = last.get("content");
      if (lr && *lr == "user" && lc && lc->is_string()) {
        std::string all = lc->str;
        join(all, note);
        last.set("content", Value::string(all));
      } else if (lr && *lr == "user" && lc && lc->is_array()) {
        lc->push(text_part(note));
      } else {
        Value o = Value::object();
        o.set("role", Value::string("user"));
        o.set("content", Value::string(note));
        messages.push(std::move(o));
      }
      continue;
    }
    if (*role == "assistant" && i + 1 == msgs->arr.size())
      return fail(err, param,
                  where + ": a final assistant message (prefill) is not supported by this server; end the conversation with a user message",
                  "messages");
    if (content->is_string()) {
      Value o = Value::object();
      o.set("role", Value::string(*role));
      o.set("content", *content);
      messages.push(std::move(o));
      continue;
    }
    if (*role == "assistant") {
      std::string text, reasoning;
      Value calls = Value::array();
      for (size_t k = 0; k < content->arr.size(); ++k) {
        const Value &b = content->arr[k];
        const std::string bw = where + ".content." + std::to_string(k);
        const std::string *type = b.is_object() ? b.get_string("type") : nullptr;
        if (!type) return fail(err, param, bw + ": a content block needs a type", "messages");
        if (*type == "text") {
          if (const std::string *t = b.get_string("text")) join(text, *t);
        } else if (*type == "thinking") {
          if (const std::string *t = b.get_string("thinking")) join(reasoning, *t);
        } else if (*type == "redacted_thinking") {
          continue;
        } else if (*type == "tool_use") {
          const std::string *id = b.get_string("id"), *name = b.get_string("name");
          if (!id || !name) return fail(err, param, bw + ": a tool_use block needs id and name", "messages");
          const Value *input = b.get("input");
          Value fn = Value::object();
          fn.set("name", Value::string(*name));
          fn.set("arguments", Value::string(input && !input->is_null() ? json::dump(*input, json::Style::python) : std::string("{}")));
          Value tc = Value::object();
          tc.set("id", Value::string(*id));
          tc.set("type", Value::string("function"));
          tc.set("function", std::move(fn));
          calls.push(std::move(tc));
        } else {
          return fail(err, param, bw + ": content block type '" + *type + "' is not supported in an assistant message", "messages");
        }
      }
      Value o = Value::object();
      o.set("role", Value::string("assistant"));
      o.set("content", text.empty() && !calls.arr.empty() ? Value() : Value::string(text));
      if (!reasoning.empty()) o.set("reasoning", Value::string(reasoning));
      if (!calls.arr.empty()) o.set("tool_calls", std::move(calls));
      messages.push(std::move(o));
      continue;
    }
    // a user turn: its tool results first (as tool messages), then the rest as one user message
    std::vector<Value> results, result_images;
    Value parts = Value::array();
    std::string run;
    bool media = false;
    for (size_t k = 0; k < content->arr.size(); ++k) {
      const Value &b = content->arr[k];
      const std::string bw = where + ".content." + std::to_string(k);
      const std::string *type = b.is_object() ? b.get_string("type") : nullptr;
      if (!type) return fail(err, param, bw + ": a content block needs a type", "messages");
      std::string why;
      if (*type == "text") {
        if (const std::string *t = b.get_string("text")) join(run, *t);
      } else if (*type == "image") {
        Value part;
        if (!image_part(b, part, why)) return fail(err, param, bw + ": " + why, "messages");
        if (!run.empty()) parts.push(text_part(run)), run.clear();
        parts.push(std::move(part));
        media = true;
      } else if (*type == "document") {
        std::string t;
        if (!document_text(b, t, why)) return fail(err, param, bw + ": " + why, "messages");
        join(run, t);
      } else if (*type == "tool_result") {
        const std::string *id = b.get_string("tool_use_id");
        if (!id) return fail(err, param, bw + ": a tool_result block needs tool_use_id", "messages");
        std::string out;
        const Value *c = b.get("content");
        if (c && c->is_string()) {
          out = c->str;
        } else if (c && c->is_array()) {
          for (const Value &cb : c->arr) {
            const std::string *ct = cb.is_object() ? cb.get_string("type") : nullptr;
            if (ct && *ct == "text" && cb.get_string("text")) {
              join(out, *cb.get_string("text"));
            } else if (ct && *ct == "image") {
              Value part;
              if (opt.images && image_part(cb, part, why)) {
                result_images.push_back(std::move(part));
                join(out, "[image " + std::to_string(result_images.size()) + " attached in the next user message]");
              } else {
                join(out, opt.images ? "[image omitted: " + why + "]" : std::string(kNoImages));
              }
            } else if (ct && *ct == "document") {
              std::string t;
              join(out, document_text(cb, t, why) ? t : "[document omitted: " + why + "]");
            } else {
              join(out, "[" + (ct ? *ct : std::string("unknown")) + " block omitted]");
            }
          }
        } else if (c && !c->is_null()) {
          return fail(err, param, bw + ".content: must be a string or a list of content blocks", "messages");
        }
        Value tm = Value::object();
        tm.set("role", Value::string("tool"));
        tm.set("content", Value::string(out));
        tm.set("tool_call_id", Value::string(*id));
        results.push_back(std::move(tm));
      } else {
        return fail(err, param, bw + ": content block type '" + *type + "' is not supported in a user message", "messages");
      }
    }
    for (Value &tm : results) messages.push(std::move(tm));
    if (!result_images.empty() || media) {
      Value all = Value::array();
      for (Value &im : result_images) all.push(std::move(im));
      for (Value &p : parts.arr) all.push(std::move(p));
      if (!run.empty()) all.push(text_part(run));
      Value o = Value::object();
      o.set("role", Value::string("user"));
      o.set("content", std::move(all));
      messages.push(std::move(o));
    } else if (!run.empty() || results.empty()) {
      Value o = Value::object();
      o.set("role", Value::string("user"));
      o.set("content", Value::string(run));
      messages.push(std::move(o));
    }
  }
  chat.set("messages", std::move(messages));

  if (const Value *tools = r.get("tools"); tools && !tools->is_null()) {
    if (!tools->is_array()) return fail(err, param, "tools must be a list", "tools");
    Value out = Value::array();
    for (size_t i = 0; i < tools->arr.size(); ++i) {
      const Value &t = tools->arr[i];
      if (!t.is_object()) return fail(err, param, "tools." + std::to_string(i) + ": a tool must be an object", "tools");
      if (const std::string *type = t.get_string("type"); type && *type != "custom")
        return fail(err, param, "tools." + std::to_string(i) + ": tool type '" + *type + "' is not supported: only client tools (name, input_schema) are served",
                    "tools");
      const std::string *name = t.get_string("name");
      if (!name) return fail(err, param, "tools." + std::to_string(i) + ": a tool needs a name", "tools");
      Value fn = Value::object();
      fn.set("name", Value::string(*name));
      if (const std::string *d = t.get_string("description")) fn.set("description", Value::string(*d));
      if (const Value *s = t.get_object("input_schema")) {
        fn.set("parameters", *s);
      } else {
        Value s0 = Value::object();
        s0.set("type", Value::string("object"));
        s0.set("properties", Value::object());
        fn.set("parameters", std::move(s0));
      }
      Value ct = Value::object();
      ct.set("type", Value::string("function"));
      ct.set("function", std::move(fn));
      out.push(std::move(ct));
    }
    if (!out.arr.empty()) chat.set("tools", std::move(out));
  }
  if (const Value *tc = r.get("tool_choice"); tc && !tc->is_null()) {
    const std::string *type = tc->is_object() ? tc->get_string("type") : nullptr;
    if (!type) return fail(err, param, "tool_choice must be an object with a type (auto, any, tool or none)", "tool_choice");
    if (*type == "any") {
      chat.set("tool_choice", Value::string("required"));
    } else if (*type == "none") {
      chat.set("tool_choice", Value::string("none"));
    } else if (*type == "tool") {
      const std::string *name = tc->get_string("name");
      if (!name) return fail(err, param, "tool_choice: type tool needs a name", "tool_choice");
      Value fn = Value::object();
      fn.set("name", Value::string(*name));
      Value o = Value::object();
      o.set("type", Value::string("function"));
      o.set("function", std::move(fn));
      chat.set("tool_choice", std::move(o));
    } else if (*type != "auto") {
      return fail(err, param, "tool_choice type must be auto, any, tool or none", "tool_choice");
    }
    if (const Value *d = tc->get("disable_parallel_tool_use"); d && d->is_bool() && d->b) chat.set("parallel_tool_calls", Value::boolean(false));
  }

  bool thinking_off = false, thinking_set = false;
  if (const Value *th = r.get("thinking"); th && !th->is_null()) {
    const std::string *type = th->is_object() ? th->get_string("type") : nullptr;
    if (!type) return fail(err, param, "thinking must be an object with a type (enabled, adaptive or disabled)", "thinking");
    if (*type == "enabled") {
      chat.set("enable_thinking", Value::boolean(true));
      if (const Value *b = th->get("budget_tokens"); b && !b->is_null()) {
        if (!b->is_int() || b->num < 0) return fail(err, param, "thinking.budget_tokens must be a non-negative integer", "thinking");
        chat.set("thinking_token_budget", Value::integer(static_cast<int64_t>(b->num)));
      }
    } else if (*type == "adaptive") {
      chat.set("enable_thinking", Value::boolean(true));
    } else if (*type == "disabled") {
      chat.set("enable_thinking", Value::boolean(false));
      thinking_off = true;
    } else {
      return fail(err, param, "thinking.type must be enabled, adaptive or disabled", "thinking");
    }
    thinking_set = true;
  }
  const Value *oc = r.get_object("output_config");
  if (oc) {
    if (const Value *e = oc->get("effort"); e && !e->is_null()) {
      if (!e->is_string()) return fail(err, param, "output_config.effort must be a string", "output_config");
      if (!thinking_off) chat.set("reasoning_effort", Value::string(map_effort(e->str, opt.efforts)));
    }
  }
  const Value *fmt = oc ? oc->get("format") : nullptr;
  if (!fmt || fmt->is_null()) fmt = r.get("output_format");  // the structured-outputs beta's name
  if (fmt && !fmt->is_null()) {
    const std::string *type = fmt->is_object() ? fmt->get_string("type") : nullptr;
    const Value *schema = fmt->is_object() ? fmt->get_object("schema") : nullptr;
    if (!type || *type != "json_schema" || !schema) return fail(err, param, "the output format must be {\"type\": \"json_schema\", \"schema\": {...}}", "output_config");
    Value js = Value::object();
    js.set("name", Value::string("output"));
    js.set("schema", *schema);
    js.set("strict", Value::boolean(true));
    Value rf = Value::object();
    rf.set("type", Value::string("json_schema"));
    rf.set("json_schema", std::move(js));
    chat.set("response_format", std::move(rf));
  }

  if (const Value *v = r.get("max_tokens")) chat.set("max_tokens", *v);
  if (const Value *v = r.get("stop_sequences"); v && !v->is_null()) {
    if (!v->is_array()) return fail(err, param, "stop_sequences must be a list of strings", "stop_sequences");
    for (const Value &s : v->arr)
      if (!s.is_string()) return fail(err, param, "stop_sequences must be a list of strings", "stop_sequences");
    if (!v->arr.empty()) chat.set("stop", *v);
  }
  for (const char *k : {"model", "stream", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
                        "seed", "ignore_eos", "logit_bias", "chat_template_kwargs", "skip_special_tokens", "min_tokens", "repetition_detection"})
    if (const Value *v = r.get(k)) chat.set(k, *v);
  if (!thinking_set)  // B-Line's own thinking fields, when the API's are absent
    for (const char *k : {"enable_thinking", "thinking_token_budget"})
      if (const Value *v = r.get(k)) chat.set(k, *v);
  if (!chat.get("reasoning_effort") && !thinking_off)
    if (const Value *v = r.get("reasoning_effort")) chat.set("reasoning_effort", *v);
  return true;
}

bool shows_thinking(const Value &r) {
  if (const Value *th = r.get_object("thinking")) {
    const std::string *type = th->get_string("type");
    return !type || *type != "disabled";
  }
  auto on = [](const Value *o) {
    if (!o) return false;
    const Value *et = o->get("enable_thinking");
    const Value *re = o->get("reasoning_effort");
    return (et && et->is_bool() && et->b) || (re && !re->is_null());
  };
  return on(&r) || on(r.get_object("chat_template_kwargs"));
}

const char *error_type(int status) {
  switch (status) {
    case 401: return "authentication_error";
    case 403: return "permission_error";
    case 404: return "not_found_error";
    case 413: return "request_too_large";
    case 429: return "rate_limit_error";
    case 503:
    case 529: return "overloaded_error";
    default: return status >= 500 ? "api_error" : "invalid_request_error";
  }
}

std::string error_body(int status, std::string_view message) {
  Value e = Value::object();
  e.set("type", Value::string(error_type(status)));
  e.set("message", Value::string(message));
  Value o = Value::object();
  o.set("type", Value::string("error"));
  o.set("error", std::move(e));
  return json::dump(o);
}

const char *stop_reason(const char *finish, bool has_calls, bool stop_sequence, bool context_capped) {
  if (std::strcmp(finish, "length") == 0) return context_capped ? "model_context_window_exceeded" : "max_tokens";
  if (has_calls) return "tool_use";
  if (stop_sequence) return "stop_sequence";
  return "end_turn";
}

std::string signature(std::string_view thinking) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a over the block's text: opaque, stable
  for (unsigned char ch : thinking) h = (h ^ ch) * 1099511628211ull;
  static const char *hex = "0123456789abcdef";
  std::string s = "bline1.";
  for (int i = 60; i >= 0; i -= 4) s += hex[(h >> i) & 15];
  return s;
}

json::Value usage(long long input, long long cached, long long output) {
  Value u = Value::object();
  u.set("input_tokens", Value::integer(input - cached));
  u.set("cache_creation_input_tokens", Value::integer(0));
  u.set("cache_read_input_tokens", Value::integer(cached));
  u.set("output_tokens", Value::integer(output));
  return u;
}

std::string message_json(const std::string &id, const std::string &model, const std::string &reasoning, const std::string &content,
                         const std::vector<Call> &calls, const char *stop_reason_v, const std::string *stop_sequence, const json::Value &usage_v) {
  Value blocks = Value::array();
  if (!reasoning.empty()) {
    Value b = Value::object();
    b.set("type", Value::string("thinking"));
    b.set("thinking", Value::string(reasoning));
    b.set("signature", Value::string(signature(reasoning)));
    blocks.push(std::move(b));
  }
  if (!content.empty()) {
    Value b = Value::object();
    b.set("type", Value::string("text"));
    b.set("text", Value::string(content));
    blocks.push(std::move(b));
  }
  for (const Call &c : calls) {
    Value input;
    if (!json::parse(c.arguments, input) || !input.is_object()) input = Value::object();
    Value b = Value::object();
    b.set("type", Value::string("tool_use"));
    b.set("id", Value::string(random_id("toolu_")));
    b.set("name", Value::string(c.name));
    b.set("input", std::move(input));
    blocks.push(std::move(b));
  }
  Value o = Value::object();
  o.set("id", Value::string(id));
  o.set("type", Value::string("message"));
  o.set("role", Value::string("assistant"));
  o.set("model", Value::string(model));
  o.set("content", std::move(blocks));
  o.set("stop_reason", Value::string(stop_reason_v));
  o.set("stop_sequence", stop_sequence ? Value::string(*stop_sequence) : Value());
  o.set("usage", usage_v);
  return json::dump(o);
}

// ---- streaming

void Stream::emit(const char *type, json::Value ev, std::string &sse) {
  Value o = Value::object();
  o.set("type", Value::string(type));  // first, as the API writes it
  for (auto &m : ev.obj) o.set(m.first, std::move(m.second));
  sse += "event: ";
  sse += type;
  sse += "\ndata: ";
  json::write(o, sse);
  sse += "\n\n";
}

void Stream::start(const std::string &id, const std::string &model, long long input_tokens, std::string &sse) {
  Value msg = Value::object();
  msg.set("id", Value::string(id));
  msg.set("type", Value::string("message"));
  msg.set("role", Value::string("assistant"));
  msg.set("model", Value::string(model));
  msg.set("content", Value::array());
  msg.set("stop_reason", Value());
  msg.set("stop_sequence", Value());
  msg.set("usage", usage(input_tokens, 0, 0));
  Value ev = Value::object();
  ev.set("message", std::move(msg));
  emit("message_start", std::move(ev), sse);
  emit("ping", Value::object(), sse);
}

void Stream::open(Block b, json::Value block, std::string &sse) {
  open_ = b;
  ++index_;
  thinking_.clear();
  args_sent_ = false;
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  ev.set("content_block", std::move(block));
  emit("content_block_start", std::move(ev), sse);
}

void Stream::close(std::string &sse) {
  if (open_ == Block::none) return;
  auto delta = [&](Value d) {
    Value ev = Value::object();
    ev.set("index", Value::integer(index_));
    ev.set("delta", std::move(d));
    emit("content_block_delta", std::move(ev), sse);
  };
  if (open_ == Block::thinking) {
    Value d = Value::object();
    d.set("type", Value::string("signature_delta"));
    d.set("signature", Value::string(signature(thinking_)));
    delta(std::move(d));
  } else if (open_ == Block::tool && !args_sent_) {  // a call without arguments: its input is {}
    Value d = Value::object();
    d.set("type", Value::string("input_json_delta"));
    d.set("partial_json", Value::string("{}"));
    delta(std::move(d));
  }
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  emit("content_block_stop", std::move(ev), sse);
  open_ = Block::none;
}

void Stream::thinking(std::string_view text, std::string &sse) {
  if (text.empty()) return;
  if (open_ != Block::thinking) {
    close(sse);
    Value b = Value::object();
    b.set("type", Value::string("thinking"));
    b.set("thinking", Value::string(""));
    b.set("signature", Value::string(""));
    open(Block::thinking, std::move(b), sse);
  }
  thinking_ += text;
  Value d = Value::object();
  d.set("type", Value::string("thinking_delta"));
  d.set("thinking", Value::string(text));
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  ev.set("delta", std::move(d));
  emit("content_block_delta", std::move(ev), sse);
}

void Stream::text(std::string_view text, std::string &sse) {
  if (text.empty()) return;  // no block is opened for an empty delta
  if (open_ != Block::text) {
    close(sse);
    Value b = Value::object();
    b.set("type", Value::string("text"));
    b.set("text", Value::string(""));
    open(Block::text, std::move(b), sse);
  }
  Value d = Value::object();
  d.set("type", Value::string("text_delta"));
  d.set("text", Value::string(text));
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  ev.set("delta", std::move(d));
  emit("content_block_delta", std::move(ev), sse);
}

void Stream::tool_start(std::string_view name, std::string &sse) {
  close(sse);
  Value b = Value::object();
  b.set("type", Value::string("tool_use"));
  b.set("id", Value::string(random_id("toolu_")));
  b.set("name", Value::string(name));
  b.set("input", Value::object());
  open(Block::tool, std::move(b), sse);
}

void Stream::tool_args(std::string_view args, std::string &sse) {
  if (open_ != Block::tool || args.empty()) return;
  args_sent_ = true;
  Value d = Value::object();
  d.set("type", Value::string("input_json_delta"));
  d.set("partial_json", Value::string(args));
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  ev.set("delta", std::move(d));
  emit("content_block_delta", std::move(ev), sse);
}

void Stream::finish(const char *stop_reason_v, const std::string *stop_sequence, const json::Value &usage_v, std::string &sse) {
  close(sse);
  Value d = Value::object();
  d.set("stop_reason", Value::string(stop_reason_v));
  d.set("stop_sequence", stop_sequence ? Value::string(*stop_sequence) : Value());
  Value ev = Value::object();
  ev.set("delta", std::move(d));
  ev.set("usage", usage_v);
  emit("message_delta", std::move(ev), sse);
  emit("message_stop", Value::object(), sse);
}

void Stream::error(int status, std::string_view message, std::string &sse) {
  Value e = Value::object();
  e.set("type", Value::string(error_type(status)));
  e.set("message", Value::string(message));
  Value ev = Value::object();
  ev.set("error", std::move(e));
  emit("error", std::move(ev), sse);
}

}  // namespace xenithium::server::messages
