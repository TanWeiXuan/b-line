// DeepSeek-V4.1 through B-Line's own server, end to end on the host (no card): the real 1214 tokenizer, the dsv41 chat format and its DSML parser, the server's
// OpenAI routes (/v1/chat/completions, plain and streamed), RemoteGenEngine, and a fake engine process on loopback that answers with token ids. Proves what a client
// sees for parallel tool calls: message.tool_calls (several, in order, with ids and typed arguments), the streamed tool_calls deltas with their indexes, finish
// reason tool_calls, reasoning_content, tool results sent back out of order, tool_choice none, and the prompt ids the engine got.
// The tokenizer is the checkpoint's tokenizer.json (6 MB, not in the repository): DS41_TOKENIZER_DIR, else ~/claude-jobs/c666-dsv41-1214-prep/ref-1214; without it the gate SKIPs.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/remote_gen_engine.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/http.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;
namespace J = xenithium::json;
namespace fs = std::filesystem;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

const std::string D = "｜DSML｜";
const std::string EOS = "<｜end▁of▁sentence｜>";

// ---- the fake engine process: answers every /v1/generate with the ids of `script` (set by the test), records the prompt ids -----------------------------------------
struct FakeEngine {
  int srv = -1, port = 0;
  std::thread th;
  std::atomic<bool> stop{false};
  std::mutex mu;
  std::string script;                 // text the "model" writes (the EOS goes at its end)
  bool ndjson = false;
  std::vector<int32_t> last_prompt;
  const text::Tokenizer* tok = nullptr;
  // c762: constrained requests, as the real engine process: /health says "constraints":true, a request's "constraint" is compiled with
  // text::WireConstraints and every token is checked against its mask. The "model" writes `script` while its tokens are allowed; at the
  // first refused token it goes on with `fallback` when that starts with what was written so far (a model that wanted to chat and is
  // held to a call), else it stops and the refusal is counted.
  bool constraints_on = true;
  std::string fallback;
  std::string last_constraint;  // the wire form of the last request's constraint ("" = none)
  int refused = 0, switched = 0;
  std::unique_ptr<text::WireConstraints> wc;

  bool start() {
    srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(srv, 8) != 0) return false;
    socklen_t l = sizeof a;
    ::getsockname(srv, reinterpret_cast<sockaddr*>(&a), &l);
    port = ntohs(a.sin_port);
    th = std::thread([this] { run(); });
    return true;
  }
  ~FakeEngine() {
    stop = true;
    if (srv >= 0) ::shutdown(srv, SHUT_RDWR);
    if (th.joinable()) th.join();
    if (srv >= 0) ::close(srv);
  }
  static void put(int fd, const std::string& s) { (void)::send(fd, s.data(), s.size(), MSG_NOSIGNAL); }
  static std::string http(const std::string& body) {
    return "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
  }
  static std::string ids_json(const std::vector<int32_t>& v, size_t b, size_t e) {
    std::string s = "[";
    for (size_t i = b; i < e; ++i) s += (i > b ? "," : "") + std::to_string(v[i]);
    return s + "]";
  }
  void run() {
    while (!stop) {
      const int c = ::accept(srv, nullptr, nullptr);
      if (c < 0) return;
      std::string req;
      char buf[16384];
      size_t hdr = std::string::npos, need = 0;
      for (;;) {
        const ssize_t n = ::recv(c, buf, sizeof buf, 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));
        if (hdr == std::string::npos && (hdr = req.find("\r\n\r\n")) != std::string::npos) {
          const size_t cl = req.find("Content-Length: ");
          need = hdr + 4 + (cl != std::string::npos ? static_cast<size_t>(std::atol(req.c_str() + cl + 16)) : 0);
        }
        if (hdr != std::string::npos && req.size() >= need) break;
      }
      if (req.rfind("GET /health", 0) == 0) {
        put(c, http(constraints_on ? "{\"ok\":true,\"loaded\":true,\"constraints\":true}" : "{\"ok\":true,\"loaded\":true}"));
      } else if (req.rfind("POST /v1/generate", 0) == 0) {
        J::Value v;
        J::parse(req.substr(hdr + 4), v);
        std::vector<int32_t> prompt;
        for (const J::Value& x : v.get_array("prompt_ids")->arr) prompt.push_back(static_cast<int32_t>(x.num));
        std::string text, alt;
        bool nd;
        {
          std::lock_guard<std::mutex> lk(mu);
          last_prompt = prompt;
          text = script;
          alt = fallback;
          nd = ndjson;
        }
        std::vector<int32_t> out = tok->encode(text);
        out.push_back(tok->token_id(EOS));
        if (const J::Value* cv = v.get("constraint")) {  // c762
          std::string cerr;
          if (!wc) wc = std::make_unique<text::WireConstraints>(*tok);
          auto spec = wc->get(*cv, cerr);
          {
            std::lock_guard<std::mutex> lk(mu);
            last_constraint = J::dump(*cv);
          }
          if (!spec) {
            J::Value er = J::Value::object();
            er.set("ok", J::Value::boolean(false));
            er.set("error", J::Value::string(cerr));
            const std::string eb = J::dump(er);
            put(c, "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " + std::to_string(eb.size()) + "\r\n\r\n" + eb);
            ::close(c);
            continue;
          }
          auto tc = spec->start();
          std::vector<int32_t> alt_ids = tok->encode(alt);
          alt_ids.push_back(tok->token_id(EOS));
          std::vector<int32_t> kept;
          const std::vector<int32_t>* src = &out;
          for (size_t i = 0; i < src->size(); ++i) {
            const int32_t t = (*src)[i];
            const uint64_t* m = tc->allowed();
            bool any = false;  // an empty mask is ignored (core::Sampler::prepare, the engine's c762::pick)
            for (size_t wd = 0; m && wd < (129280 + 63) / 64 && !any; ++wd) any = m[wd] != 0;
            if (any && !((m[static_cast<size_t>(t) >> 6] >> (t & 63)) & 1)) {
              if (src == &out && !alt.empty() && alt_ids.size() > i && std::equal(kept.begin(), kept.end(), alt_ids.begin())) {
                src = &alt_ids;
                ++switched;
                --i;
                continue;
              }
              ++refused;
              {
                std::string sofar, piece;
                for (int32_t k : kept) tok->decode_piece(k, sofar, false);
                tok->decode_piece(t, piece, false);
                std::printf("      fake engine: token %d (%s) refused after %zu tokens: ...%s\n", t, piece.c_str(), kept.size(), sofar.substr(sofar.size() > 120 ? sofar.size() - 120 : 0).c_str());
              }
              kept.push_back(tok->token_id(EOS));
              break;
            }
            tc->accept(t);
            kept.push_back(t);
          }
          out = kept;
        } else {
          std::lock_guard<std::mutex> lk(mu);
          last_constraint.clear();
        }
        if (nd) {
          put(c, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n");
          for (size_t i = 0; i < out.size(); i += 7) {
            put(c, "{\"ids\":" + ids_json(out, i, std::min(out.size(), i + 7)) + "}\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          put(c, "{\"done\":true,\"ok\":true,\"finish_reason\":\"eos\",\"prompt_tokens\":" + std::to_string(prompt.size()) + "}\n");
        } else {
          put(c, http("{\"ok\":true,\"output_ids\":" + ids_json(out, 0, out.size()) + ",\"finish_reason\":\"eos\",\"prompt_tokens\":" + std::to_string(prompt.size()) + "}"));
        }
      } else {
        put(c, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      }
      ::close(c);
    }
  }
};

std::string param(const std::string& k, const std::string& v, bool str) { return "<" + D + " parameter name=\"" + k + "\" string=\"" + (str ? "true" : "false") + "\">" + v + "</" + D + " parameter>"; }
std::string invoke(const std::string& name, const std::string& body) { return "<" + D + " invoke name=\"" + name + "\">\n" + body + "\n</" + D + " invoke>"; }
std::string calls_block(const std::vector<std::string>& inv) {
  std::string s = "\n\n<" + D + " calls>\n";
  for (size_t i = 0; i < inv.size(); ++i) s += inv[i] + (i + 1 < inv.size() ? "\n" : "");
  return s + "\n</" + D + " calls>";
}

const char* kTools = R"([{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
 {"type":"function","function":{"name":"get_time","description":"Current time","parameters":{"type":"object","properties":{}}}}])";

std::vector<std::string> sse_data(const std::string& body) {
  std::vector<std::string> r;
  size_t i = 0;
  while (i < body.size()) {
    const size_t e = body.find("\n\n", i);
    const std::string blk = body.substr(i, e == std::string::npos ? std::string::npos : e - i);
    if (blk.rfind("data: ", 0) == 0) r.push_back(blk.substr(6));
    if (e == std::string::npos) break;
    i = e + 2;
  }
  return r;
}
}  // namespace

int main() {
  std::string tokdir = std::getenv("DS41_TOKENIZER_DIR") ? std::getenv("DS41_TOKENIZER_DIR") : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/claude-jobs/c666-dsv41-1214-prep/ref-1214";
  if (!fs::exists(tokdir + "/tokenizer.json")) {
    std::printf("ds41-bridge-e2e: SKIP (no DeepSeek tokenizer.json in %s; set DS41_TOKENIZER_DIR)\n", tokdir.c_str());
    return 0;
  }
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) {
    std::printf("FAIL  tokenizer load: %s\n", err.c_str());
    return 1;
  }
  auto chat = text::open_chat_format("deepseek41");
  check(chat != nullptr, "the deepseek41 chat format is registered");
  if (!chat) return 1;

  // 0. the tokenizer and the chat prompt against the reference: plain text ids from the checkpoint's own tokenizer (Hugging Face `tokenizers`), and whole chat prompts
  // as 1214's encoding.tokenize_prompt makes them (control tokens by id, every byte between them one literal run) - the way the server tokenizes (encode_spans)
  {
    auto slurp = [](const std::string& path) {
      std::ifstream f(path, std::ios::binary);
      std::ostringstream o;
      o << f.rdbuf();
      return o.str();
    };
    const std::string src = XENITHIUM_SOURCE_DIR;
    J::Value tg, cg;
    check(J::parse(slurp(src + "/tests/data/ds41/tokenizer_golden_dsv41.json"), tg) && J::parse(slurp(src + "/tests/data/ds41/chat_spans_golden_dsv41.json"), cg), "tokenizer goldens load");
    int bad = 0, n = 0;
    for (const J::Value& c : tg.get_array("cases")->arr) {
      std::vector<int32_t> want;
      for (const J::Value& x : c.get_array("ids")->arr) want.push_back(static_cast<int32_t>(x.num));
      ++n;
      if (tok.encode(*c.get_string("text")) != want) {  // added tokens are matched, as HF does
        ++bad;
        std::printf("FAIL  tokenizer: ids differ for %s\n", [&] { std::string o; J::write_string(*c.get_string("text"), o); return o.substr(0, 80); }().c_str());
      }
    }
    check(bad == 0, "tokenizer: the ids of " + std::to_string(n) + " texts equal the Hugging Face tokenizer's (code, digits, CJK, Cyrillic, marks, emoji, punctuation + letters, newlines)");
    bad = 0;
    n = 0;
    for (const J::Value& c : cg.get_array("cases")->arr) {
      text::ChatOptions opt;
      J::Value kw = J::Value::object();
      if (const J::Value* k = c.get("kwargs"))
        for (const auto& m : k->obj) kw.set(m.first, m.second);
      opt.enable_thinking = text::flag_of(kw.get("enable_thinking"));
      opt.reasoning_effort = c.get("reasoning_effort");
      opt.kwargs = &kw;
      std::vector<text::TextSpan> spans;
      opt.spans = &spans;
      std::string out, e2;
      std::vector<int32_t> want;
      for (const J::Value& x : c.get_array("ids")->arr) want.push_back(static_cast<int32_t>(x.num));
      ++n;
      if (!chat->render(*c.get("messages"), c.get("tools"), opt, out, e2) || tok.encode_spans(out, spans) != want) {
        ++bad;
        std::printf("FAIL  chat prompt ids differ from tokenize_prompt: %s\n", c.get_string("name")->c_str());
      }
    }
    check(bad == 0, "chat prompts: " + std::to_string(n) + " conversations (tools, parallel calls, results, thinking on / off) tokenize to exactly 1214's tokenize_prompt ids");
  }

  FakeEngine fe;
  fe.tok = &tok;
  check(fe.start(), "fake engine listens");
  core::RemoteGenConfig rc;
  rc.model.name = "deepseek-v4.1-flash-1214";
  rc.model.max_model_len = 2047;
  rc.port = fe.port;
  rc.eos_ids = {tok.token_id(EOS)};
  rc.max_prompt = 2048;
  rc.health_poll_ms = 50;
  rc.health_probe_s = 0.2;  // c762: /health ("constraints") is read again quickly
  core::RemoteGenEngine engine(rc);

  server::Config cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.sse_keepalive_ms = 0;
  cfg.eos_ids = rc.eos_ids;  // as tools/server/main.cpp (the constraints' EOS ids)
  cfg.vocab = 129280;        // the model's vocabulary (deepseek41 config.json), as the remote backend reports it
  server::Server srv(cfg, engine, tok, chat.get());
  check(srv.listen(err), "server listens: " + err);
  engine.start(srv.sink());
  const std::string base = "http://127.0.0.1:" + std::to_string(srv.port());
  std::thread srv_thread([&] { srv.run(); });
  auto post = [&](const std::string& body) { return http::request("POST", base + "/v1/chat/completions", body, 30); };
  auto msg_of = [&](const std::string& body, J::Value& root) -> const J::Value* {
    if (!J::parse(body, root) || !root.get_array("choices") || root.get_array("choices")->arr.empty()) return nullptr;
    return root.get_array("choices")->arr[0].get("message");
  };
  const std::string tools = std::string(",\"tools\":") + kTools;

  // 1. three parallel calls (one with no argument), thinking on: reasoning, content, three tool_calls, finish tool_calls
  {
    fe.script = "need three things</think>Let me check.\n" + calls_block({invoke("get_weather", param("city", "Paris", true)),
                                                                        invoke("get_weather", param("city", "Rome", true) + "\n" + param("days", "3", false)), invoke("get_time", "")});
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Weather in Paris, Rome and the time?"}],"max_tokens":400,"parallel_tool_calls":true)" + tools + "}");
    J::Value root;
    const J::Value* m = msg_of(r.body, root);
    check(r.status == 200 && m, "parallel: 200 with a message (" + std::to_string(r.status) + ")");
    if (m) {
      const J::Value* tc = m->get_array("tool_calls");
      check(tc && tc->arr.size() == 3, "parallel: three tool_calls in one message");
      if (tc && tc->arr.size() == 3) {
        auto nm = [&](int i) { return *tc->arr[i].get("function")->get_string("name"); };
        auto ar = [&](int i) {
          J::Value a;
          J::parse(*tc->arr[i].get("function")->get_string("arguments"), a);
          return J::dump(a);
        };
        check(nm(0) == "get_weather" && nm(1) == "get_weather" && nm(2) == "get_time", "parallel: names in the order the model wrote them");
        check(ar(0) == "{\"city\":\"Paris\"}" && ar(1) == "{\"city\":\"Rome\",\"days\":3}" && ar(2) == "{}", "parallel: typed arguments (days is an integer, the last call has none)");
        std::set<std::string> ids;
        for (const J::Value& t : tc->arr) ids.insert(*t.get_string("id"));
        check(ids.size() == 3, "parallel: three distinct call ids");
      }
      check(m->get_string("content") && m->get_string("content")->find("Let me check.") != std::string::npos && m->get_string("content")->find("invoke") == std::string::npos,
            "parallel: content is the words before the block, no markup");
      const std::string* rs = m->get_string("reasoning_content") ? m->get_string("reasoning_content") : m->get_string("reasoning");
      check(rs && *rs == "need three things", "parallel: the reasoning is separate");
    }
    check(root.get_array("choices")->arr[0].get_string("finish_reason") && *root.get_array("choices")->arr[0].get_string("finish_reason") == "tool_calls", "parallel: finish_reason tool_calls");
    const J::Value* u = root.get("usage");
    check(u && u->get("completion_tokens") && u->get("completion_tokens")->num > 20, "parallel: usage counts the completion tokens");
    // the prompt the engine got: BOS, system, thinking effort, tools, user, assistant + <think>; DSML tokens are ids, not text
    std::vector<int32_t> p;
    {
      std::lock_guard<std::mutex> lk(fe.mu);
      p = fe.last_prompt;
    }
    check(!p.empty() && p.front() == tok.token_id("<｜begin▁of▁sentence｜>") && p.back() == tok.token_id("<think>"), "prompt ids: start with BOS and end inside <think>");
    check(std::count(p.begin(), p.end(), tok.token_id("｜DSML｜")) >= 8, "prompt ids: the tools block carries the DSML control tokens as ids");
  }

  // 2. the same, streamed over NDJSON from the engine and SSE to the client: tool_calls deltas with indexes 0..2
  {
    fe.ndjson = true;
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","stream":true,"messages":[{"role":"user","content":"Weather in Paris, Rome and the time?"}],"max_tokens":400)" + tools + "}");
    check(r.status == 200, "stream: 200");
    std::vector<std::string> ev = sse_data(r.body);
    check(!ev.empty() && ev.back() == "[DONE]", "stream: ends with [DONE]");
    std::map<int, std::string> name, args;
    std::string finish, content;
    for (const std::string& d : ev) {
      J::Value v;
      if (d == "[DONE]" || !J::parse(d, v) || !v.get_array("choices") || v.get_array("choices")->arr.empty()) continue;
      const J::Value& ch = v.get_array("choices")->arr[0];
      if (const std::string* f = ch.get_string("finish_reason")) finish = *f;
      const J::Value* dl = ch.get("delta");
      if (!dl) continue;
      if (const std::string* c = dl->get_string("content")) content += *c;
      if (const J::Value* tcs = dl->get_array("tool_calls"))
        for (const J::Value& t : tcs->arr) {
          const int idx = static_cast<int>(t.get("index")->num);
          if (const J::Value* f = t.get("function")) {
            if (const std::string* n = f->get_string("name")) name[idx] += *n;
            if (const std::string* a = f->get_string("arguments")) args[idx] += *a;
          }
        }
    }
    check(name.size() == 3 && name[0] == "get_weather" && name[1] == "get_weather" && name[2] == "get_time", "stream: three tool calls at indexes 0, 1, 2 with their names");
    J::Value a1;
    check(J::parse(args[1], a1) && J::dump(a1) == "{\"city\":\"Rome\",\"days\":3}", "stream: the arguments of call 1 add up to its JSON");
    check(finish == "tool_calls", "stream: finish_reason tool_calls");
    check(content.find("invoke") == std::string::npos && content.find("calls>") == std::string::npos, "stream: no DSML markup leaks into content");
    fe.ndjson = false;
  }

  // 3. tool results sent back out of order: the prompt carries them in the order of the calls, as <tool_result> blocks; the model answers in plain text
  {
    fe.script = "</think>Paris sunny, Rome rainy, time 12:00.";
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Weather in Paris, Rome and the time?"},
      {"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},
        {"id":"b","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}},{"id":"c","type":"function","function":{"name":"get_time","arguments":"{}"}}]},
      {"role":"tool","tool_call_id":"c","content":"12:00"},{"role":"tool","tool_call_id":"a","content":"sunny"},{"role":"tool","tool_call_id":"b","content":"rainy"}],"max_tokens":200)" + tools + "}");
    J::Value root;
    const J::Value* m = msg_of(r.body, root);
    check(r.status == 200 && m && m->get_string("content") && m->get_string("content")->find("12:00") != std::string::npos, "tool results: the answer comes back");
    check(root.get_array("choices") && *root.get_array("choices")->arr[0].get_string("finish_reason") == "stop", "tool results: finish_reason stop (the EOS is not text)");
    std::vector<int32_t> p;
    {
      std::lock_guard<std::mutex> lk(fe.mu);
      p = fe.last_prompt;
    }
    const std::string seen = tok.decode(p, false);
    const size_t a = seen.find("<tool_result>sunny</tool_result>"), b = seen.find("<tool_result>rainy</tool_result>"), c = seen.find("<tool_result>12:00</tool_result>");
    check(a != std::string::npos && b != std::string::npos && c != std::string::npos && a < b && b < c, "tool results: the engine got the three results in the order of the calls (a, b, c), not the order they were sent");
  }

  // 4. tool_choice none: the template renders no tools (rc4 43fc463, issue #10: with them in the prompt the model still wrote a call and the reply came back empty),
  // so no call is parsed; text the model writes anyway stays plain content (the stricter drop of call markup is the parser-level raw mode, tested in ds41-chat-dsv41)
  {
    fe.script = "</think>Done.";
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","tool_choice":"none","messages":[{"role":"user","content":"hi"}],"max_tokens":200)" + tools + "}");
    J::Value root;
    const J::Value* m = msg_of(r.body, root);
    check(r.status == 200 && m && (!m->get_array("tool_calls") || m->get_array("tool_calls")->arr.empty()) && m->get_string("content") && *m->get_string("content") == "Done.",
          "tool_choice none: no tool_calls, the answer is the content: " + r.body.substr(0, 300));
    std::vector<int32_t> p;
    {
      std::lock_guard<std::mutex> lk(fe.mu);
      p = fe.last_prompt;
    }
    check(tok.decode(p, false).find("## Tools") == std::string::npos, "tool_choice none: the prompt has no tools block");
  }

  // 6. c762: tool_choice "required", thinking on (the default): the server sends the DSML call constraint (both tools, one or more calls, after
  // </think>); the engine masks every pick; the reply is the call, finish_reason tool_calls, the reasoning kept
  auto constraint_of = [&]() {
    J::Value w;
    std::lock_guard<std::mutex> lk(fe.mu);
    if (!fe.last_constraint.empty()) J::parse(fe.last_constraint, w);
    return w;
  };
  {
    fe.refused = fe.switched = 0;
    fe.script = "The user wants the weather.</think>" + calls_block({invoke("get_weather", param("city", "Paris", true))});
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","tool_choice":"required","messages":[{"role":"user","content":"Weather in Paris?"}],"max_tokens":300)" + tools + "}");
    J::Value root;
    const J::Value* m = msg_of(r.body, root);
    const J::Value* tc = m ? m->get_array("tool_calls") : nullptr;
    J::Value a0;
    check(r.status == 200 && tc && tc->arr.size() == 1 && *tc->arr[0].get("function")->get_string("name") == "get_weather" &&
              J::parse(*tc->arr[0].get("function")->get_string("arguments"), a0) && J::dump(a0) == "{\"city\":\"Paris\"}",
          "required: 200, one get_weather call with its argument: " + r.body.substr(0, 300));
    check(root.get_array("choices") && *root.get_array("choices")->arr[0].get_string("finish_reason") == "tool_calls", "required: finish_reason tool_calls");
    const std::string* rs = m ? (m->get_string("reasoning_content") ? m->get_string("reasoning_content") : m->get_string("reasoning")) : nullptr;
    check(rs && *rs == "The user wants the weather.", "required: the reasoning is kept (thinking stays on, the constraint starts after </think>)");
    const J::Value w = constraint_of();
    check(w.get_string("kind") && *w.get_string("kind") == "dsml" && w.get_array("tools") && w.get_array("tools")->arr.size() == 2 && w.get("single") && !w.get("single")->b &&
              w.get("start_after") && w.get("start_after")->num == tok.token_id("</think>"),
          "required: the engine got the DSML constraint (2 tools, one or more calls, after </think>): " + fe.last_constraint.substr(0, 200));
    check(fe.refused == 0 && fe.switched == 0, "required: every token of the model's call was allowed");
  }

  // 7. a model that wants to chat: after </think> its "Hello!" is refused at the first token and it is held to a call (the fallback text)
  {
    fe.refused = fe.switched = 0;
    fe.script = "</think>Hello! How can I help you today?";
    fe.fallback = "</think>" + calls_block({invoke("get_time", "")});
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","tool_choice":"required","messages":[{"role":"user","content":"Hello there."}],"max_tokens":300)" + tools + "}");
    fe.fallback.clear();
    J::Value root;
    const J::Value* m = msg_of(r.body, root);
    const J::Value* tc = m ? m->get_array("tool_calls") : nullptr;
    check(r.status == 200 && tc && tc->arr.size() == 1 && *tc->arr[0].get("function")->get_string("name") == "get_time", "required, chatty model: a get_time call: " + r.body.substr(0, 300));
    check(fe.switched == 1 && fe.refused == 0, "required, chatty model: the plain text was refused at its first token (switched " + std::to_string(fe.switched) + ")");
    check(m && (!m->get_string("content") || m->get_string("content")->find("Hello") == std::string::npos), "required, chatty model: no chat text in content");
  }

  // 8. a named function, streamed: only that tool is rendered and allowed, one call, finish_reason stop (as the JSON form)
  {
    fe.ndjson = true;
    fe.refused = fe.switched = 0;
    fe.script = "</think>" + calls_block({invoke("get_weather", param("city", "Rome", true) + "\n" + param("days", "2", false))});
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","stream":true,"tool_choice":{"type":"function","function":{"name":"get_weather"}},"messages":[{"role":"user","content":"Rome for two days"}],"max_tokens":300)" +
                        tools + "}");
    std::map<int, std::string> name, args;
    std::string finish;
    for (const std::string& d : sse_data(r.body)) {
      J::Value v;
      if (d == "[DONE]" || !J::parse(d, v) || !v.get_array("choices") || v.get_array("choices")->arr.empty()) continue;
      const J::Value& ch = v.get_array("choices")->arr[0];
      if (const std::string* f = ch.get_string("finish_reason")) finish = *f;
      if (const J::Value* dl = ch.get("delta"))
        if (const J::Value* tcs = dl->get_array("tool_calls"))
          for (const J::Value& t : tcs->arr)
            if (const J::Value* f = t.get("function")) {
              const int idx = static_cast<int>(t.get("index")->num);
              if (const std::string* n = f->get_string("name")) name[idx] += *n;
              if (const std::string* a = f->get_string("arguments")) args[idx] += *a;
            }
    }
    J::Value a0;
    check(r.status == 200 && name.size() == 1 && name[0] == "get_weather" && J::parse(args[0], a0) && J::dump(a0) == "{\"city\":\"Rome\",\"days\":2}",
          "named, stream: one get_weather call with typed arguments");
    check(finish == "stop", "named, stream: finish_reason stop (got " + finish + ")");
    const J::Value w = constraint_of();
    check(w.get_array("tools") && w.get_array("tools")->arr.size() == 1 && w.get("single") && w.get("single")->b, "named: the constraint holds only that tool, one call");
    std::vector<int32_t> p;
    {
      std::lock_guard<std::mutex> lk(fe.mu);
      p = fe.last_prompt;
    }
    const std::string seen = tok.decode(p, false);
    check(seen.find("get_weather") != std::string::npos && seen.find("get_time") == std::string::npos, "named: only the named tool is in the prompt");
    fe.ndjson = false;
  }

  // 9. structured output (response_format json_schema) reaches the DeepSeek engine too (the JSON constraint's wire form)
  {
    fe.script = "</think>{\"answer\": 4}";
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"2+2? JSON"}],"max_tokens":100,"response_format":{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]}}}})");
    J::Value root;
    const J::Value* m = msg_of(r.body, root);
    check(r.status == 200 && m && m->get_string("content") && *m->get_string("content") == "{\"answer\": 4}", "json_schema: the content is the JSON: " + r.body.substr(0, 300));
    const J::Value w = constraint_of();
    check(w.get_string("kind") && *w.get_string("kind") == "json", "json_schema: the engine got the JSON constraint");
  }

  // 10. an engine process that does not compile constraints (no "constraints":true on /health): a clear 400, nothing sent
  {
    fe.constraints_on = false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));  // RemoteGenEngine re-reads /health (health_probe_s 0.2 here)
    const auto r = post(R"({"model":"deepseek-v4.1-flash-1214","tool_choice":"required","messages":[{"role":"user","content":"hi"}],"max_tokens":50)" + tools + "}");
    check(r.status == 400 && r.body.find("does not apply constraints") != std::string::npos, "old engine: tool_choice required is a 400 that says why (" + std::to_string(r.status) + "): " + r.body.substr(0, 200));
    fe.constraints_on = true;  // (the next cases send no constraint)
  }

  // 5. a prompt that does not fit the engine's one-go limit is a clean 400, not a hang
  {
    std::string big;
    for (int i = 0; i < 2500; ++i) big += "word" + std::to_string(i) + " ";
    const auto r = post("{\"model\":\"deepseek-v4.1-flash-1214\",\"messages\":[{\"role\":\"user\",\"content\":\"" + big + "\"}],\"max_tokens\":8}");
    check(r.status == 400 && r.body.find("tokens") != std::string::npos, "an over-long prompt is a 400 that names the limit (got " + std::to_string(r.status) + ")");
  }

  srv.stop();
  srv_thread.join();
  engine.stop();
  std::printf("ds41-bridge-e2e: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
