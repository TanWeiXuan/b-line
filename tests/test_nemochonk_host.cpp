// No weights or device required. Exercise the production registry, renderer
// and tool-call parser, including bytes split inside control tokens.
#include "xenithium/model/arch.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/util/json.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace xenithium;

static void check(bool condition, const char *what) {
  if (!condition) throw std::runtime_error(what);
}

int main() try {
  const auto &entries = model::arch_registry();
  check(std::count_if(entries.begin(), entries.end(), [](const auto &a) {
          return a.id == "nemochonk" && a.model_type == "nemochonk";
        }) == 1, "missing or duplicate architecture");
  auto f = text::open_chat_format("nemochonk");
  check(f && f->native_spans() && f->default_reasoning_effort() == "high", "chat defaults");
  json::Value messages, tools;
  check(json::parse(R"([{"role":"user","content":"Check /app/π.py"}])", messages), "request");
  check(json::parse(R"([{"type":"function","function":{"name":"read_file"}}])", tools), "schema");
  std::string prompt, err;
  text::ChatOptions options;
  check(f->render(messages, nullptr, options, prompt, err), "render");
  check(prompt == R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Check /app/π.py[/INST])",
        "Tekken v15 prompt");
  options.enable_thinking = text::Flag::no;
  check(!f->render(messages, nullptr, options, prompt, err), "unsupported reasoning mode");

  const std::string answer = R"([THINK]x[/THINK][TOOL_CALLS]read_file[ARGS]{"path":"[TOOL_CALLS]}"} </s>)";
  for (size_t n = 1; n <= answer.size(); ++n) {
    auto parser = f->parser(false, &tools);
    std::vector<text::Delta> out;
    for (size_t i = 0; i < answer.size(); i += n) parser->feed(answer.substr(i, n), out);
    parser->finish(out);
    parser->finish(out);
    check(parser->tool_calls() == 1 && out.size() == 3, "delta count");
    check(out[0].kind == text::Delta::reasoning && out[0].text == "x", "reasoning");
    check(out[1].kind == text::Delta::tool_start && out[1].text == "read_file", "tool name");
    check(out[2].kind == text::Delta::tool_args && out[2].text == R"({"path":"[TOOL_CALLS]}"})", "arguments");
  }
  for (auto bad : {"[TOOL_CALLS]read_file[ARGS]{", "[TOOL_CALLS]other[ARGS]{}", "[TOOL_CALLS]read_file[ARGS][]"}) {
    auto parser = f->parser(false, &tools);
    std::vector<text::Delta> out;
    parser->feed(bad, out);
    parser->finish(out);
    check(parser->tool_calls() == 0 && out.empty(), "unsafe call emitted");
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
