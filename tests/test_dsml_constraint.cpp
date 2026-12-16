// c762: the DSML call constraint (text::compile_dsml_call_constraint) for DeepSeek-V4.1's tool_choice "required" / a named function, on the
// real 1214 tokenizer: the call blocks the template renders (one call, parallel calls, every argument type, nested JSON, raw text with
// markup-like bytes, a tool without parameters, a tool without "properties", reasoning before </think>) are accepted token by token and
// may end there; plain text, an unknown / other tool, a missing required parameter, a duplicate, the wrong string="true|false" form,
// an enum miss, a JSON type error, the "</｜DSML｜" cut inside a value, a second call in single mode, an early EOS and text after the
// block are refused at the right token. A random walk under the masks never meets an empty mask, and every block it completes is
// parsed by the dsv41 parser into calls of the request's tools with their required arguments and typed values. The wire form
// round-trips through text::WireConstraints (the engine process side), a foreign vocabulary fingerprint is refused.
// The tokenizer is the checkpoint's tokenizer.json (not in the repository): DS41_TOKENIZER_DIR, else ~/claude-jobs/c666-dsv41-1214-prep/ref-1214; without it the gate SKIPs.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "xenithium/text/chat.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;
namespace J = xenithium::json;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

const std::string D = "｜DSML｜";
const std::string EOS = "<｜end▁of▁sentence｜>";

std::string param(const std::string &k, const std::string &v, bool str) { return "<" + D + " parameter name=\"" + k + "\" string=\"" + (str ? "true" : "false") + "\">" + v + "</" + D + " parameter>"; }
// the template's invoke: name, ">\n", parameters joined by "\n", "\n</invoke>"
std::string invoke(const std::string &name, const std::vector<std::string> &ps) {
  std::string s = "<" + D + " invoke name=\"" + name + "\">\n";
  for (size_t i = 0; i < ps.size(); ++i) s += (i ? "\n" : "") + ps[i];
  return s + "\n</" + D + " invoke>";
}
std::string block(const std::vector<std::string> &inv, const std::string &lead = "\n\n") {
  std::string s = lead + "<" + D + " calls>\n";
  for (size_t i = 0; i < inv.size(); ++i) s += inv[i] + (i + 1 < inv.size() ? "\n" : "");
  return s + "\n</" + D + " calls>";
}

const char *kTools = R"([
 {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}},
 {"type":"function","function":{"name":"add","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}},
 {"type":"function","function":{"name":"multiply","parameters":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}}},
 {"type":"function","function":{"name":"search_docs","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}},"required":["query"]}}},
 {"type":"function","function":{"name":"set_flag","parameters":{"type":"object","properties":{"name":{"type":"string"},"value":{"type":"boolean"}},"required":["name","value"]}}},
 {"type":"function","function":{"name":"book_room","parameters":{"type":"object","properties":{"room":{"type":"string"},"slot":{"type":"object","properties":{"day":{"type":"string"},"hour":{"type":"integer"}},"required":["day","hour"]}},"required":["room","slot"]}}},
 {"type":"function","function":{"name":"echo","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}},
 {"type":"function","function":{"name":"ping"}},
 {"type":"function","function":{"name":"anything","parameters":{"type":"object"}}},
 {"type":"function","function":{"name":"note","parameters":{"type":"object","properties":{"body":{"type":["string","null"]},"level":{"anyOf":[{"type":"integer"},{"type":"string"}]}}}}},
 {"type":"function","function":{"name":"set_date","parameters":{"type":"object","properties":{"date":{"type":"string","pattern":"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},"tag":{"type":"string","maxLength":3}},"required":["date"]}}}
])";

struct Ctx {
  const text::Tokenizer *tok;
  int32_t eos;
};

text::WalkResult walk(const Ctx &c, const core::ConstraintSpec &s, const std::string &text, bool with_eos = true) {
  std::vector<int32_t> ids = c.tok->encode(text);
  if (with_eos) ids.push_back(c.eos);
  return text::walk_constraint(s, ids);
}
// the index of the token where `marker` starts in the encoded text (the first token whose decoded prefix reaches it)
int token_at(const Ctx &c, const std::string &text, const std::string &marker) {
  const size_t at = text.find(marker);
  std::vector<int32_t> ids = c.tok->encode(text);
  std::string sofar;
  for (size_t i = 0; i < ids.size(); ++i) {
    c.tok->decode_piece(ids[i], sofar, false);
    if (sofar.size() > at) return static_cast<int>(i);
  }
  return -1;
}

bool accepted(const text::WalkResult &r) { return r.first_rejected < 0 && r.complete; }

const J::Value *schema_of(const J::Value &tools, const std::string &name) {
  for (const J::Value &t : tools.arr)
    if (*t.get("function")->get_string("name") == name) return t.get("function")->get("parameters");
  return nullptr;
}
bool type_ok(const J::Value &v, const J::Value &s) {
  if (const J::Value *e = s.get_array("enum")) {
    for (const J::Value &x : e->arr)
      if (J::dump(x) == J::dump(v)) return true;
    return false;
  }
  const J::Value *t = s.get("type");
  auto one = [&](const std::string &ty) {
    if (ty == "string") return v.is_string();
    if (ty == "integer") return v.is_int();
    if (ty == "number") return v.is_number();
    if (ty == "boolean") return v.is_bool();
    if (ty == "array") return v.is_array();
    if (ty == "object") return v.is_object();
    if (ty == "null") return v.is_null();
    return true;
  };
  if (t && t->is_string()) return one(t->str);
  if (t && t->is_array()) {
    for (const J::Value &x : t->arr)
      if (one(x.str)) return true;
    return false;
  }
  return true;
}
}  // namespace

int main() {
  std::string tokdir = std::getenv("DS41_TOKENIZER_DIR") ? std::getenv("DS41_TOKENIZER_DIR") : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/claude-jobs/c666-dsv41-1214-prep/ref-1214";
  if (!std::filesystem::exists(tokdir + "/tokenizer.json")) {
    std::printf("dsml-constraint: SKIP (no DeepSeek tokenizer.json in %s; set DS41_TOKENIZER_DIR)\n", tokdir.c_str());
    return 0;
  }
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) {
    std::printf("FAIL  tokenizer load: %s\n", err.c_str());
    return 1;
  }
  const int32_t eos = tok.token_id(EOS), think_end = tok.token_id("</think>");
  check(eos == 1 && think_end > 0 && tok.token_id(D) > 0, "tokenizer: EOS 1, </think> and ｜DSML｜ are ids");
  const Ctx C{&tok, eos};
  const auto t0 = std::chrono::steady_clock::now();
  auto vocab = text::ConstraintVocab::build(tok, 129280, {eos});
  const double vocab_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  J::Value tools;
  check(J::parse(kTools, tools), "tools parse");
  auto chat = text::open_chat_format("deepseek41");
  check(chat != nullptr && chat->dsml_calls(), "the deepseek41 format asks for the DSML call constraint");

  auto spec = text::compile_dsml_call_constraint(tools, false, vocab, -1, err);
  check(spec != nullptr, "compile (required, several calls): " + err);
  J::Value one = J::Value::array();
  one.push(tools.arr[3]);  // search_docs
  auto named = text::compile_dsml_call_constraint(one, true, vocab, -1, err);
  check(named != nullptr, "compile (named search_docs): " + err);
  auto single = text::compile_dsml_call_constraint(tools, true, vocab, -1, err);
  check(single != nullptr, "compile (required, parallel_tool_calls false)");
  auto thinking = text::compile_dsml_call_constraint(tools, false, vocab, think_end, err);
  check(thinking != nullptr, "compile (after </think>)");
  if (!spec || !named || !single || !thinking) return 1;

  // ---- 1. accepted: the template's own call blocks
  const std::string w_paris = invoke("get_weather", {param("city", "Paris", true)});
  struct Ok {
    const char *what;
    std::string text;
  };
  const std::vector<Ok> oks = {
      {"one call", block({w_paris})},
      {"no leading newlines", block({w_paris}, "")},
      {"parallel calls (two tools, enum value)", block({invoke("get_weather", {param("city", "Tokyo", true), param("unit", "celsius", true)}), invoke("add", {param("a", "12", false), param("b", "-30", false)})})},
      {"parameters in another order than the schema", block({invoke("get_weather", {param("unit", "fahrenheit", true), param("city", "Lima", true)})})},
      {"array + integer (python-style JSON)", block({invoke("search_docs", {param("query", "Paris", true), param("limit", "3", false), param("tags", "[\"a\", \"b c\"]", false)})})},
      {"nested object", block({invoke("book_room", {param("room", "Blue", true), param("slot", "{\"day\": \"Mon\", \"hour\": 9}", false)})})},
      {"boolean", block({invoke("set_flag", {param("name", "beta", true), param("value", "false", false)})})},
      {"numbers with fraction / exponent", block({invoke("multiply", {param("a", "2.5", false), param("b", "-3e2", false)})})},
      {"raw text: quotes, newlines, </div>, <, unicode",
       block({invoke("echo", {param("text", "He said \"hi\"\n<div>x</div> a<b & ｜ é 東京 \\n done", true)})})},
      {"empty raw text", block({invoke("echo", {param("text", "", true)})})},
      {"a tool without parameters", block({invoke("ping", {})})},
      {"a tool without properties: any names, both forms", block({invoke("anything", {param("x", "1", false), param("y z", "free text", true)})})},
      {"type list: raw and JSON forms; anyOf: the JSON form", block({invoke("note", {param("body", "null", false), param("level", "\"high\"", false)})})},
      {"type list: the raw form", block({invoke("note", {param("body", "free text", true), param("level", "3", false)})})},
      {"a pattern / maxLength string: the JSON form, checked", block({invoke("set_date", {param("date", "\"2026-12-15\"", false), param("tag", "\"abc\"", false)})})},
      {"three calls", block({w_paris, invoke("ping", {}), invoke("echo", {param("text", "ok", true)})})},
  };
  for (const Ok &o : oks) {
    const auto r = walk(C, *spec, o.text);
    check(accepted(r), std::string("accepted: ") + o.what + " (rejected at token " + std::to_string(r.first_rejected) + ", complete " + std::to_string(r.complete) + ")");
  }
  check(accepted(walk(C, *named, block({invoke("search_docs", {param("query", "Paris", true)})}))), "named: the named tool's call");
  check(accepted(walk(C, *single, block({w_paris}))), "single: one call");
  check(accepted(walk(C, *thinking, "The user wants Paris. I may write <tags> and \"quotes\" here.</think>" + block({w_paris}))), "after </think>: free reasoning, then the call");

  // ---- 2. refused at the right token
  struct Bad {
    const char *what;
    const core::ConstraintSpec *s;
    std::string text, at;  // at: the text where the refusal must land ("" = anywhere; "$" = the EOS)
  };
  const std::string pre = "\n\n<" + D + " calls>\n";
  const std::vector<Bad> bads = {
      {"plain text", spec.get(), "Hello! How can I help?", "Hello"},
      {"an unknown tool", spec.get(), block({invoke("get_time", {})}), "time"},
      {"named: another tool", named.get(), block({w_paris}), "get_weather"},
      {"a missing required parameter", spec.get(), block({invoke("get_weather", {param("unit", "celsius", true)})}), "/" + D + " invoke"},
      {"a duplicate parameter", spec.get(), block({invoke("get_weather", {param("city", "A", true), param("city", "B", true)})}), "city\" string=\"true\">B"},
      {"an integer written as raw text", spec.get(), block({invoke("add", {param("a", "1", true), param("b", "2", false)})}), "true\">1"},
      {"a string written as JSON", spec.get(), block({invoke("echo", {param("text", "\"x\"", false)})}), "false\">\"x"},
      {"an enum miss", spec.get(), block({invoke("get_weather", {param("city", "Oslo", true), param("unit", "kelvin", true)})}), "kelvin"},
      {"a JSON type error", spec.get(), block({invoke("add", {param("a", "\"5\"", false), param("b", "2", false)})}), "\"5\""},
      {"the cut inside raw text", spec.get(), block({invoke("echo", {param("text", "a</" + D + " invoke>b", true)})}), "invoke>b"},
      {"a second call in single mode", single.get(), block({w_paris, invoke("ping", {})}), D + " invoke name=\"ping"},
      {"an EOS inside the block", spec.get(), pre + "<" + D + " invoke name=\"ping\">\n\n</" + D + " invoke>", "$"},
      {"text after the block", spec.get(), block({w_paris}) + "\nDone.", "\nDone."},
      {"an unknown parameter", spec.get(), block({invoke("get_weather", {param("city", "x", true), param("loud", "true", false)})}), "loud"},
      {"anyOf written as raw text (unchecked: refused)", spec.get(), block({invoke("note", {param("level", "high", true)})}), "true\">high"},
      {"a pattern string written as raw text (unchecked: refused)", spec.get(), block({invoke("set_date", {param("date", "2026-12-15", true)})}), "true\">2026"},
      {"a pattern miss", spec.get(), block({invoke("set_date", {param("date", "\"12/15\"", false)})}), "/15"},
      {"a maxLength miss", spec.get(), block({invoke("set_date", {param("date", "\"2026-12-15\"", false), param("tag", "\"abcd\"", false)})}), "d\"</"},
      {"a used-up tool takes no more parameters", spec.get(), block({invoke("echo", {param("text", "x", true), param("text", "y", true)})}), D + " parameter name=\"text\" string=\"true\">y"},
  };
  for (const Bad &b : bads) {
    const auto r = walk(C, *b.s, b.text);
    const int ntok = static_cast<int>(tok.encode(b.text).size());
    int want = -2;
    if (b.at == "$") want = ntok;
    else if (!b.at.empty()) want = token_at(C, b.text, b.at);
    // the marker starts at the first byte the grammar refuses: the walk stops at the token holding it
    const bool where = want == -2 || r.first_rejected == want;
    check(r.first_rejected >= 0 && where, std::string("refused: ") + b.what + " (at token " + std::to_string(r.first_rejected) + ", expected " + std::to_string(want) + ")");
  }

  // ---- 3. random walks under the masks: never an empty mask; every finished block parses into valid calls
  {
    std::mt19937_64 rng(762);
    const int32_t dsml = tok.token_id(D), lt_slash = tok.token_id("</");
    int finished = 0, dead = 0, bad_parse = 0, bad_utf8 = 0, overflow = 0, walks = 300, tokens = 0;
    std::set<std::string> names_seen;
    const auto tw = std::chrono::steady_clock::now();
    for (int w = 0; w < walks; ++w) {
      const core::ConstraintSpec &s = (w % 4 == 3) ? *single : *spec;
      auto c = s.start();
      std::vector<int32_t> out;
      bool done = false;
      for (int step = 0; step < 600 && !done; ++step) {
        const uint64_t *m = c->allowed();
        std::vector<int32_t> al;
        for (int64_t i = 0; i < 129280; ++i)
          if ((m[i >> 6] >> (i & 63)) & 1) al.push_back(static_cast<int32_t>(i));
        if (al.empty()) {
          ++dead;
          break;
        }
        int32_t pick = -1;
        auto has = [&](int32_t t) { return t >= 0 && std::binary_search(al.begin(), al.end(), t); };
        const unsigned r = static_cast<unsigned>(rng() % 100);
        std::string tail;
        if (!out.empty()) tok.decode_piece(out.back(), tail, false);
        if (has(eos)) pick = eos;
        else if (al.size() > 64 && tail.size() >= 2 && tail.compare(tail.size() - 2, 2, "</") == 0 && has(dsml) && r < 90) pick = dsml;  // a value's end
        else if (al.size() > 64 && r < 15 && has(lt_slash)) pick = lt_slash;
        else if (al.size() > 64 && r < 45) {  // inside a value: lean towards the bytes that end things
          std::vector<int32_t> closing;
          for (int32_t t : al) {
            std::string b;
            tok.decode_piece(t, b, false);
            if (!b.empty() && (b[0] == '"' || b[0] == '}' || b[0] == ']')) closing.push_back(t);
          }
          if (!closing.empty()) pick = closing[rng() % closing.size()];
        }
        if (pick < 0) {  // else short tokens, so values stay short
          std::vector<int32_t> shortl;
          for (size_t k = 0; k < 64 && shortl.empty(); ++k) {
            const int32_t t = al[rng() % al.size()];
            std::string b;
            tok.decode_piece(t, b, false);
            if (b.size() <= 3 || al.size() < 200) shortl.push_back(t);
          }
          pick = shortl.empty() ? al[rng() % al.size()] : shortl[0];
        }
        c->accept(pick);
        ++tokens;
        if (pick == eos) done = true;
        else out.push_back(pick);
      }
      if (!done) continue;
      ++finished;
      std::string text;
      for (int32_t t : out) tok.decode_piece(t, text, false);
      // random byte-level tokens can leave a UTF-8 sequence unfinished inside a value; the JSON automaton (as Qwen's) does not check
      // UTF-8 in strings, and the parser then keeps such a JSON value as text: counted, not judged
      bool utf8 = true;
      for (size_t i = 0, len = 0; i < text.size() && utf8; i += len) utf8 = text::utf8_at(text, i, len) == text::Utf8::complete;
      if (!utf8) {
        ++bad_utf8;
        continue;
      }
      auto p = chat->parser(false, &tools);
      std::vector<text::Delta> ds;
      p->feed(text, ds);
      p->finish(ds);
      std::vector<std::pair<std::string, std::string>> calls;
      std::string content;
      for (const auto &d : ds) {
        if (d.kind == text::Delta::tool_start) calls.push_back({d.text, ""});
        else if (d.kind == text::Delta::tool_args && !calls.empty()) calls.back().second += d.text;
        else if (d.kind == text::Delta::content) content += d.text;
      }
      bool ok = !calls.empty() && (w % 4 != 3 || calls.size() == 1) && content.find_first_not_of(" \n") == std::string::npos;
      for (const auto &[nm, args] : calls) {
        names_seen.insert(nm);
        const J::Value *sc = schema_of(tools, nm);
        J::Value a;
        if (args.find("Infinity") != std::string::npos || args.find("NaN") != std::string::npos) {  // a JSON number past the double range (e.g. 1e830049): the grammar allows 24 exponent digits as Qwen's does
          ++overflow;
          continue;
        }
        if (!J::parse(args, a) || !a.is_object()) {
          ok = false;
          continue;
        }
        const J::Value *props = sc ? sc->get_object("properties") : nullptr;
        if (sc && !props && sc->get("type")) continue;  // "anything": free
        if (const J::Value *req = sc ? sc->get_array("required") : nullptr)
          for (const J::Value &r : req->arr) ok &= a.get(r.str) != nullptr;
        for (const auto &m : a.obj) {
          const J::Value *ps = props ? props->get(m.first) : nullptr;
          // a JSON number past the double range (1e400: the grammar's digits, not a value) comes back as its text
          const bool huge = m.second.is_string() && !m.second.str.empty() && m.second.str.find_first_not_of("0123456789.eE+-") == std::string::npos;
          ok &= ps != nullptr && (type_ok(m.second, *ps) || huge);
        }
      }
      if (!ok) {
        ++bad_parse;
        if (bad_parse <= 3) {
          std::string shown, cs;
          J::write_string(text, shown);
          for (const auto &[nm, args] : calls) cs += nm + " " + args + "; ";
          J::write_string(content, cs);
          std::printf("      walk %d parsed badly: calls %s\n        text %s\n", w, cs.c_str(), shown.c_str());
        }
      }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
    std::printf("      random walks: %d of %d finished a block (%d with a broken UTF-8 sequence, %d calls with a number past the double range: not judged), %d tokens, %zu tools called, %.0f ms (%.3f ms / token incl. the 129280-bit scan)\n",
                finished, walks, bad_utf8, overflow, tokens, names_seen.size(), ms, tokens ? ms / tokens : 0.0);
    check(dead == 0, "random walks: no empty mask (" + std::to_string(dead) + " dead ends)");
    check(finished - bad_utf8 >= walks / 4, "random walks: at least a quarter finish a judged block (" + std::to_string(finished - bad_utf8) + ")");
    check(bad_parse == 0, "random walks: every finished block parses into calls of the tools, required arguments present, values of the schema's types (" + std::to_string(bad_parse) + " bad)");
    check(names_seen.size() >= 7, "random walks: most tools get called (" + std::to_string(names_seen.size()) + ")");
  }

  // ---- 4. the wire form: an engine process compiles the same constraint (WireConstraints), and the token masks agree
  {
    J::Value w;
    check(J::parse(spec->wire(), w) && w.get_string("kind") && *w.get_string("kind") == "dsml", "wire: kind dsml");
    text::WireConstraints wc(tok);
    std::string e2;
    auto again = wc.get(w, e2);
    check(again != nullptr, "wire: compiled again on the receiving side: " + e2);
    if (again) {
      int same = 0, n = 0;
      for (const Ok &o : oks) {
        ++n;
        const auto a = walk(C, *spec, o.text), b = walk(C, *again, o.text);
        same += a.first_rejected == b.first_rejected && a.complete == b.complete;
      }
      for (const Bad &b : bads)
        if (b.s == spec.get()) {
          ++n;
          const auto x = walk(C, *spec, b.text), y = walk(C, *again, b.text);
          same += x.first_rejected == y.first_rejected && x.complete == y.complete;
        }
      check(same == n, "wire: the received constraint accepts / refuses exactly as the sender's (" + std::to_string(same) + "/" + std::to_string(n) + ")");
      check(wc.get(w, e2) == again, "wire: the second request with the same tools reuses the compiled spec (and its masks)");
    }
    J::Value bad = w;
    bad.set("fp", J::Value::string("0000000000000000"));
    check(!wc.get(bad, e2) && e2.find("tokenizer differs") != std::string::npos, "wire: a foreign vocabulary fingerprint is refused: " + e2);
    J::Value schema;
    J::parse(R"({"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]})", schema);
    auto js = text::compile_json_constraint(schema, false, vocab, -1, e2);
    J::Value jw;
    check(js && J::parse(js->wire(), jw) && *jw.get_string("kind") == "json", "wire: a JSON schema constraint has a wire form too");
    auto js2 = js ? wc.get(jw, e2) : nullptr;
    check(js2 && accepted(walk(C, *js2, "{\"answer\": 42}")) && walk(C, *js2, "{\"answer\": \"x\"}").first_rejected >= 0, "wire: the received JSON constraint accepts / refuses as the schema says");
  }

  // ---- 5. what a mask costs (the engine pays it per token on a constrained request)
  {
    const std::string text = block({invoke("search_docs", {param("query", "hotels in Paris near the river", true), param("limit", "5", false), param("tags", "[\"travel\", \"paris\"]", false)})});
    auto fresh = text::compile_dsml_call_constraint(tools, false, vocab, -1, err);
    const auto a = std::chrono::steady_clock::now();
    const auto r1 = walk(C, *fresh, text);
    const double first = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    const auto b = std::chrono::steady_clock::now();
    const auto r2 = walk(C, *fresh, text);
    const double second = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b).count();
    const int n = static_cast<int>(tok.encode(text).size()) + 1;
    std::printf("      cost: vocabulary build %.0f ms; a %d-token call: first walk %.1f ms (%d masks computed, %.2f ms / token), same tools again %.2f ms (%d computed, %.3f ms / token)\n",
                vocab_ms, n, first, r1.masks_computed, first / n, second, r2.masks_computed, second / n);
    check(accepted(r1) && accepted(r2) && r2.masks_computed == 0, "cost: the second request with the same tools computes no mask");
    check(first / n < 5.0, "cost: under 5 ms / token on the first request (a decode step is ~25 ms)");
    check(second / n < 0.05, "cost: under 0.05 ms / token once the masks are cached");
  }

  // ---- 6. refused at compile (the 400 the client sees)
  {
    J::Value t;
    J::parse(R"([{"type":"function","function":{"name":"bad\"name"}}])", t);
    check(!text::compile_dsml_call_constraint(t, false, vocab, -1, err) && err.find("cannot be written") != std::string::npos, "compile: a tool name with '\"' is refused: " + err);
    J::parse(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"string"}},"required":["b"]}}}])", t);
    check(!text::compile_dsml_call_constraint(t, false, vocab, -1, err) && err.find("required property 'b'") != std::string::npos, "compile: a required name not in properties is refused: " + err);
    std::string many = R"([{"type":"function","function":{"name":"wide","parameters":{"type":"object","properties":{)";
    for (int i = 0; i < 65; ++i) many += (i ? "," : "") + std::string("\"p") + std::to_string(i) + "\":{\"type\":\"integer\"}";
    J::parse(many + "}}}}]", t);
    check(!text::compile_dsml_call_constraint(t, false, vocab, -1, err) && err.find("more than 64") != std::string::npos, "compile: a tool with 65 parameters is refused: " + err);
    J::parse(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":false}}}}])", t);
    check(!text::compile_dsml_call_constraint(t, false, vocab, -1, err) && err.find("false schema") != std::string::npos, "compile: a false property schema is refused (not taken as 'anything'): " + err);
    J::parse("[{\"type\":\"function\",\"function\":{\"name\":\"" + std::string(1100, 'n') + "\"}}]", t);
    check(!text::compile_dsml_call_constraint(t, false, vocab, -1, err) && err.find("longer than 1024") != std::string::npos, "compile: a tool name over 1024 bytes is refused: " + err);
    J::parse(R"([{"type":"function","function":{"description":"no name"}}])", t);
    check(!text::compile_dsml_call_constraint(t, false, vocab, -1, err), "compile: no named tool is refused: " + err);
  }

  // ---- c791: lazy mode (tool_choice auto): free text until the calls opener, then the call block is constrained
  {
    auto lazy = text::compile_dsml_call_constraint(tools, false, vocab, -1, err, true);
    check(lazy != nullptr, "lazy: compile: " + err);
    if (lazy) {
      const std::string plain1 = "Hello! The capital of France is Paris.\n\nI can <b>help</b> with \"more\" - tell me. 東京";
      check(accepted(walk(C, *lazy, plain1)), "lazy: plain text is accepted and may end");
      check(accepted(walk(C, *lazy, "")) || walk(C, *lazy, "", true).first_rejected < 0, "lazy: an empty reply is accepted");
      check(accepted(walk(C, *lazy, "Mentioning <" + D + " not-calls> and < and <" + D + " calls without the closing bracket")), "lazy: a near-miss of the opener stays free text");
      check(accepted(walk(C, *lazy, "Sure, booking it.\n\n<" + D + " calls>\n" + block({w_paris}, "").substr(("<" + D + " calls>\n").size()))), "lazy: free text, then a valid call");
      check(accepted(walk(C, *lazy, block({invoke("book_room", {param("room", "Aurora", true), param("slot", "{\"day\": \"Tuesday\", \"hour\": 14}", false)})}))), "lazy: the nested-object call (the c791 case) is accepted");
      const std::string garbled = "\n\n<" + D + " calls>\n<" + D + " invoke name=\"book_room\">\n<" + D + " parameter name=\"room\" string=\"true\">Aurora</" + D +
                                  " parameter>\n<" + D + " parameter name=\"slot\" string=\"false\">{\"day\" string=\"false\">\"Tuesday\"}</" + D + " parameter>\n</" + D + " invoke>\n</" + D + " calls>";
      const auto rg = walk(C, *lazy, garbled);
      check(rg.first_rejected >= 0 && token_at(C, garbled, "string=\"false\">\"Tuesday") >= 0 && rg.first_rejected <= token_at(C, garbled, "\"Tuesday\"}"),
            "lazy: the garbled nested value `{\"day\" string=...` is refused inside the JSON value (rejected at token " + std::to_string(rg.first_rejected) + ")");
      check(!accepted(walk(C, *lazy, block({invoke("get_time", {})}))), "lazy: after the opener an unknown tool is refused");
      check(!accepted(walk(C, *lazy, block({w_paris}) + "extra text")), "lazy: text after the closed block is refused");
      {  // the bars' special-chars case: quotes, backslash, <b>, &, accents, CJK in a raw string value
        const std::string txt = "He said \"hi\" \\ then <b>left</b> & caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E";
        const auto r1 = walk(C, *lazy, block({invoke("echo", {param("text", txt, true)})}));
        check(accepted(r1), "lazy: special-chars call accepted (rejected at token " + std::to_string(r1.first_rejected) + ")");
        const auto r2 = walk(C, *spec, block({invoke("echo", {param("text", txt, true)})}));
        check(accepted(r2), "required: special-chars call accepted (rejected at token " + std::to_string(r2.first_rejected) + ")");
      }
      // plain text: no mask at all (every token allowed, the engine's free path)
      auto st = lazy->start();
      int nulls = 0, n = 0;
      bool never_masked = true;
      for (int32_t id : tok.encode(plain1)) {
        const uint64_t *m = st->allowed();
        ++n;
        if (!m) ++nulls;
        else if (!((m[static_cast<size_t>(id) >> 6] >> (id & 63)) & 1)) never_masked = false;
        st->accept(id);
      }
      check(never_masked && nulls >= n - 3, "lazy: plain text sees no mask (" + std::to_string(nulls) + " of " + std::to_string(n) + " steps unmasked, only a '<' in flight has one) and no token is refused");
      // thinking: free until </think>, then lazy
      auto lt = text::compile_dsml_call_constraint(tools, false, vocab, think_end, err, true);
      check(lt && accepted(walk(C, *lt, "Let me think <" + D + " calls> maybe.</think>Hello there.")), "lazy + thinking: reasoning is free, the reply is free text");
      check(lt && accepted(walk(C, *lt, "plan</think>" + block({w_paris}))), "lazy + thinking: a call after </think>");
      // the wire form carries the mode
      text::WireConstraints wc(tok);
      J::Value w;
      std::string werr;
      check(J::parse(lazy->wire(), w) && w.get("lazy") && wc.get(w, werr) != nullptr, "lazy: wire round-trip " + werr);
      auto back = wc.get(w, werr);
      check(back && accepted(walk(C, *back, plain1)) && !accepted(walk(C, *back, block({invoke("get_time", {})}))), "lazy: the wire-compiled spec behaves the same");
    }
  }

  std::printf("dsml-constraint: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
