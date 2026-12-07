// xenithium-render-tokens: the prompt a chat request becomes in the server, offline (c113x). Host only: no GPU, no model
// weights - the checkpoint directory is read for config.json + tokenizer.json only.
// xenithium-render-tokens --model DIR --template FILE --cases FILE --out FILE [--images] [--flat]
// q38-sec: ids are built with the server's markup guard (ChatOptions::spans + Tokenizer::encode_guarded: added-token text
// inside request data stays text); --flat = the old whole-string Tokenizer::encode (= the server's --markup-guard 0).
// cases: a JSON array of {"name", "request": {the /v1/chat/completions body}}. out: a JSON array of
// {"name", "ok", "err", "text", "ids", "thinking"} where text is the rendered prompt string and ids its token ids, built by
// the very code the server runs (chat_reasoning_options -> ChatFormat::render -> Tokenizer::encode). Image parts stay one
// placeholder token (the server expands it to the image's own token count afterwards).
// Exit: 0 written, 2 usage / I/O error.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/server/chat_request.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace json = xenithium::json;
namespace text = xenithium::text;

static bool read_file(const std::string &p, std::string &s) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  s = ss.str();
  return true;
}

int main(int argc, char **argv) {
  std::string model, tmpl = "auto", cases, out;
  bool images = true, flat = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) std::exit(2);
      return argv[++i];
    };
    if (a == "--model") model = val();
    else if (a == "--template") tmpl = val();
    else if (a == "--cases") cases = val();
    else if (a == "--out") out = val();
    else if (a == "--no-images") images = false;
    else if (a == "--images") images = true;
    else if (a == "--flat") flat = true;
    else {
      std::fprintf(stderr, "usage: xenithium-render-tokens --model DIR --template FILE --cases FILE --out FILE [--no-images] [--flat]\n");
      return 2;
    }
  }
  if (model.empty() || cases.empty() || out.empty()) return std::fprintf(stderr, "missing --model/--cases/--out\n"), 2;
  try {
    const auto mcfg = xenithium::model::ModelConfig::load(model);
    const auto arch = xenithium::model::open_arch(mcfg);
    std::string note;
    auto fmt = text::open_chat_format(arch->id(), model, tmpl, &note);
    if (!fmt) return std::fprintf(stderr, "chat format: %s\n", note.c_str()), 2;
    std::fprintf(stderr, "render-tokens: arch %s, %s\n", std::string(arch->id()).c_str(), note.c_str());
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(model, err)) return std::fprintf(stderr, "tokenizer: %s\n", err.c_str()), 2;
    const std::vector<std::string> guard = tok.added_texts();
    std::fprintf(stderr, "render-tokens: markup guard %s\n", flat ? "off (--flat)" : "on");
    std::string src;
    json::Value in;
    if (!read_file(cases, src)) return std::fprintf(stderr, "cases: cannot read %s\n", cases.c_str()), 2;
    if (!json::parse(src, in, &err)) return std::fprintf(stderr, "cases: %s\n", err.c_str()), 2;
    if (!in.is_array()) return std::fprintf(stderr, "cases: root JSON value must be an array\n"), 2;
    json::Value res = json::Value::array();
    for (const auto &c : in.arr) {
      json::Value o = json::Value::object();
      const std::string *name = c.get_string("name");
      o.set("name", json::Value::string(name ? *name : ""));
      const json::Value *r = c.get("request");
      const json::Value *messages = r ? r->get("messages") : nullptr;
      if (!messages) { o.set("ok", json::Value::boolean(false)); o.set("err", json::Value::string("no messages")); res.arr.push_back(o); continue; }
      text::ChatOptions opt;
      const json::Value *kw = r->get_object("chat_template_kwargs");
      json::Value alias;
      const json::Value *et = xenithium::server::chat_reasoning_options(*r, kw, opt, alias);
      opt.enable_thinking = text::flag_of(et);
      opt.preserve_thinking = text::flag_of(kw ? kw->get("preserve_thinking") : nullptr);
      opt.kwargs = kw;
      opt.images = images;
      std::vector<text::TextSpan> spans;
      if (!flat) opt.spans = &spans, opt.guard = &guard;
      const json::Value *tools = r->get("tools");
      if (tools && (!tools->is_array() || tools->arr.empty())) tools = nullptr;
      std::string rendered, rerr;
      const bool ok = fmt->render(*messages, tools, opt, rendered, rerr);
      o.set("ok", json::Value::boolean(ok));
      o.set("thinking", json::Value::boolean(fmt->thinking(et)));
      if (ok) {
        o.set("text", json::Value::string(rendered));
        json::Value ids = json::Value::array();
        for (int32_t t : flat ? tok.encode(rendered) : tok.encode_guarded(rendered, spans)) ids.arr.push_back(json::Value::integer(t));
        o.set("ids", ids);
        // q38-sec: the data spans of the text, as [begin, end) byte pairs (empty: no request text needed the guard)
        json::Value ds = json::Value::array();
        for (size_t k = 0; k < spans.size(); ++k)
          if (!spans[k].special) {
            json::Value pr = json::Value::array();
            pr.arr.push_back(json::Value::integer(static_cast<int64_t>(spans[k].begin)));
            pr.arr.push_back(json::Value::integer(static_cast<int64_t>(k + 1 < spans.size() ? spans[k + 1].begin : rendered.size())));
            ds.arr.push_back(pr);
          }
        o.set("data_spans", ds);
      } else {
        o.set("err", json::Value::string(rerr));
      }
      res.arr.push_back(o);
    }
    std::string s;
    json::write(res, s);
    std::ofstream f(out, std::ios::binary);
    f << s << "\n";
    if (!f || !f.flush()) return std::fprintf(stderr, "render-tokens: write %s failed\n", out.c_str()), 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "render-tokens: %s\n", e.what());
    return 2;
  }
  return 0;
}
