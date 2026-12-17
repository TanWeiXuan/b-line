// Xenithium · the Anthropic Messages API (POST /v1/messages, POST /v1/messages/count_tokens) on top of the chat path,
// so Anthropic-API clients (coding tools, the anthropic SDKs) can use the served model. Stateless, like /v1/responses:
// a request is translated into the chat request it means and served by the chat machinery (template, images, parsers,
// thinking budget, forced tool calls, structured output); its output is written back as Anthropic content blocks
// (thinking, text, tool_use) or, streaming, as the API's events (message_start, content_block_start / _delta / _stop,
// message_delta, message_stop). Translation rules:
//   * system (a string or text blocks) -> one system message; adjacent text blocks of one message are joined with a
//     blank line (the chat templates print a message's text parts with no separator); a system message inside messages
//     (the mid-conversation system beta Claude Code uses) joins the system prompt when no turn came before it, else the
//     user turn it follows (or a new one) as <system-reminder> text: the templates take a system message only first;
//   * user blocks: text, image (base64 / url -> image_url), document with a text source -> text; tool_result blocks ->
//     tool messages (in their order, before the rest of that user turn); a tool_result's image goes into the user turn
//     after the results when the server takes images, else it becomes a short note in the result;
//   * assistant blocks: text -> content, thinking -> reasoning, redacted_thinking dropped, tool_use -> tool_calls
//     (input -> arguments as JSON); a final assistant message (prefill) is refused: the chat path cannot continue one;
//   * tools {name, description, input_schema} -> function tools; Anthropic-defined tools (a type other than "custom")
//     are refused; tool_choice auto / any / tool / none -> auto / required / named / none; disable_parallel_tool_use ->
//     parallel_tool_calls false;
//   * thinking {type: enabled, budget_tokens} -> enable_thinking + thinking_token_budget; disabled -> enable_thinking
//     false; adaptive -> enable_thinking; absent -> the server's default (as on the OpenAI routes), but the reply then
//     carries no thinking blocks (shows_thinking): a client that did not ask for thinking gets text / tool_use only;
//     output_config.effort -> reasoning_effort (the format's own aliases apply); output_config.format /
//     output_format json_schema -> response_format;
//   * max_tokens, stop_sequences, temperature, top_p, top_k, stream; B-Line extension fields pass through.
// Output: stop_reason end_turn / max_tokens / stop_sequence (+ the matched string) / tool_use /
// model_context_window_exceeded (the server shortened max_tokens to the context room left); usage input_tokens =
// prompt tokens not served by the prefix cache, cache_read_input_tokens = the ones it served. Errors use the API's
// shape {"type":"error","error":{"type":...,"message":...}}.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::server::messages {

struct Options {
  bool images = false;  // the server takes image input (a tool_result's image moves into the user turn)
  // the chat format's reasoning efforts (ChatFormat::reasoning_efforts): an output_config.effort the format does not
  // name maps to the nearest one it does (low < medium < high < xhigh < max, a tie to the higher); a format that names
  // none gets low / high / max (DeepSeek-V4.1's words; the formats without tiers ignore the field)
  std::vector<std::string_view> efforts;
};

// The Messages request -> the chat completions request it means. false + err / param (a 400 invalid_request_error).
bool to_chat(const json::Value &req, json::Value &chat, std::string &err, std::string &param, const Options &opt);

// output_config.effort -> the format's effort (see Options::efforts)
std::string map_effort(const std::string &effort, const std::vector<std::string_view> &efforts);

// Whether the reply carries thinking blocks: the request has a thinking param that is not disabled, or B-Line's own
// enable_thinking: true / reasoning_effort fields (top level or chat_template_kwargs). The model's reasoning tokens
// still count in usage.output_tokens when the blocks are left out.
bool shows_thinking(const json::Value &req);

// The Anthropic error type of an HTTP status (400 invalid_request_error ... 503 overloaded_error).
const char *error_type(int status);
// {"type":"error","error":{"type":<error_type(status)>,"message":...}}
std::string error_body(int status, std::string_view message);

// The stop_reason of a finished message from the chat finish reason ("stop", "length", "tool_calls", "repetition",
// "abort"), whether calls were returned, whether a request stop string ended it and whether max_tokens was the
// context room the server shortened it to.
const char *stop_reason(const char *finish, bool has_calls, bool stop_sequence, bool context_capped);

// The opaque signature written on a thinking block (the server checks none on input).
std::string signature(std::string_view thinking);

struct Call {
  std::string name, arguments;  // arguments: the chat call's JSON text
};

// usage: input = every prompt token; cached = the ones the prefix cache served.
json::Value usage(long long input, long long cached, long long output);

// A finished message (non-streaming). stop_sequence: the matched string, or nullptr.
std::string message_json(const std::string &id, const std::string &model, const std::string &reasoning, const std::string &content,
                         const std::vector<Call> &calls, const char *stop_reason, const std::string *stop_sequence, const json::Value &usage);

// The streaming output: one content block open at a time (a change of kind or of tool call closes the open block).
// Each call appends SSE events ("event: <type>\ndata: {...}\n\n") to sse.
class Stream {
 public:
  // message_start (usage: every prompt token as input_tokens until message_delta splits off the cached ones) + ping
  void start(const std::string &id, const std::string &model, long long input_tokens, std::string &sse);
  void thinking(std::string_view text, std::string &sse);
  void text(std::string_view text, std::string &sse);
  void tool_start(std::string_view name, std::string &sse);
  void tool_args(std::string_view args, std::string &sse);
  // closes the open block, then message_delta (stop_reason, stop_sequence, the final usage) and message_stop
  void finish(const char *stop_reason, const std::string *stop_sequence, const json::Value &usage, std::string &sse);
  void error(int status, std::string_view message, std::string &sse);
  int blocks() const { return index_ + 1; }

 private:
  enum class Block { none, thinking, text, tool } open_ = Block::none;
  int index_ = -1;
  std::string thinking_;  // the open thinking block's text (its signature)
  bool args_sent_ = false;  // the open tool_use block got an input_json_delta
  void emit(const char *type, json::Value ev, std::string &sse);
  void open(Block b, json::Value block, std::string &sse);
  void close(std::string &sse);
};

}  // namespace xenithium::server::messages
