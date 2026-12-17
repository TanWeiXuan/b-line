// RemoteGenEngine gate (host only): the DeepSeek engine process is faked in-process on a loopback port. Covers the request body, plain JSON and
// NDJSON-streamed answers (tokens, stop token flag, finish reasons), a refused request, a request that does not fit, an unreachable engine,
// cancel of a queued and of a running request, FIFO order on a one-request-at-a-time engine, structured output / logprobs refused, the loopback rule.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/remote_gen_engine.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;
using core::Event;
using core::Finish;
namespace J = xenithium::json;

namespace {
int g_fail = 0, g_pass = 0;
void check(bool ok, const std::string& what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("[FAIL] %s\n", what.c_str());
  }
}

// ---- the fake engine process --------------------------------------------------------------------------------------------------------
struct Fake {
  int srv = -1, port = 0;
  std::thread th;
  std::atomic<bool> stop{false};
  std::mutex mu;
  std::vector<std::string> bodies;  // POST /v1/generate bodies in arrival order
  std::string mode = "json";         // json | ndjson | refuse | badjson | slow
  std::atomic<int> slow_ms{0};

  bool start() {
    srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (::bind(srv, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(srv, 8) != 0) return false;
    socklen_t l = sizeof a;
    ::getsockname(srv, reinterpret_cast<sockaddr*>(&a), &l);
    port = ntohs(a.sin_port);
    th = std::thread([this] { run(); });
    return true;
  }
  ~Fake() {
    stop = true;
    if (srv >= 0) ::shutdown(srv, SHUT_RDWR);
    if (th.joinable()) th.join();
    if (srv >= 0) ::close(srv);
  }
  static void send_str(int fd, const std::string& s) { (void)::send(fd, s.data(), s.size(), MSG_NOSIGNAL); }
  static std::string http(int code, const std::string& body, const char* type = "application/json") {
    return "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : " Bad Request") + "\r\nContent-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\nConnection: close\r\n\r\n" + body;
  }
  void run() {
    while (!stop) {
      const int c = ::accept(srv, nullptr, nullptr);
      if (c < 0) return;
      std::string req;
      char buf[8192];
      size_t need = 0, hdr = std::string::npos;
      for (;;) {
        const ssize_t n = ::recv(c, buf, sizeof buf, 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));
        if (hdr == std::string::npos) {
          hdr = req.find("\r\n\r\n");
          if (hdr != std::string::npos) {
            const size_t cl = req.find("Content-Length: ");
            need = hdr + 4 + (cl != std::string::npos ? static_cast<size_t>(std::atol(req.c_str() + cl + 16)) : 0);
          }
        }
        if (hdr != std::string::npos && req.size() >= need) break;
      }
      if (req.rfind("GET /health", 0) == 0) {
        send_str(c, http(200, "{\"ok\":true,\"loaded\":true}"));
      } else if (req.rfind("POST /v1/generate", 0) == 0) {
        const std::string body = req.substr(hdr + 4);
        std::string m;
        {
          std::lock_guard<std::mutex> lk(mu);
          bodies.push_back(body);
          m = mode;
        }
        J::Value v;
        J::parse(body, v);
        const int maxt = static_cast<int>(v.get("max_tokens")->num);
        std::vector<int> out;
        for (int i = 0; i < std::min(maxt, 5); ++i) out.push_back(100 + i);
        const bool eos = maxt > 5;  // asks for more than it gives: the model stopped on its own
        if (eos) out.push_back(1);
        auto ids = [&](const std::vector<int>& x) {
          std::string s = "[";
          for (size_t i = 0; i < x.size(); ++i) s += (i ? "," : "") + std::to_string(x[i]);
          return s + "]";
        };
        const std::string fin = eos ? "eos" : "length";
        if (slow_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow_ms.load()));
        if (m == "refuse") send_str(c, http(400, "{\"ok\":false,\"error\":\"prompt length reaches or exceeds max_ctx\"}"));
        else if (m == "badjson") send_str(c, http(200, "not json"));
        else if (m == "ndjson") {
          send_str(c, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n");
          send_str(c, "{\"ids\":" + ids({out.begin(), out.begin() + 2}) + "}\n");
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          send_str(c, "{\"ids\":" + ids({out.begin() + 2, out.end()}) + "}\n");
          send_str(c, "{\"done\":true,\"ok\":true,\"finish_reason\":\"" + fin + "\",\"prompt_tokens\":7}\n");
        } else
          send_str(c, http(200, "{\"ok\":true,\"output_ids\":" + ids(out) + ",\"finish_reason\":\"" + fin + "\",\"prompt_tokens\":7}"));
      } else {
        send_str(c, http(404, "{\"ok\":false}"));
      }
      ::close(c);
    }
  }
};

// ---- the sink ---------------------------------------------------------------------------------------------------------------------
struct Sink : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<Event> ev;
  void on_events(const Event* e, size_t n) override {
    {
      std::lock_guard<std::mutex> lk(mu);
      ev.insert(ev.end(), e, e + n);
    }
    cv.notify_all();
  }
  bool wait_finish(uint64_t id, int ms = 5000) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] {
      for (const Event& e : ev)
        if (e.id == id && e.finish != Finish::none) return true;
      return false;
    });
  }
  std::vector<int> tokens(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    std::vector<int> t;
    for (const Event& e : ev)
      if (e.id == id)
        for (int i = 0; i < e.n; ++i) t.push_back(e.tokens[i]);
    return t;
  }
  Event last(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    Event r;
    for (const Event& e : ev)
      if (e.id == id) r = e;
    return r;
  }
  int finals(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    int n = 0;
    for (const Event& e : ev)
      if (e.id == id && e.finish != Finish::none) ++n;
    return n;
  }
  bool stop_flag(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    for (const Event& e : ev)
      if (e.id == id && e.stop_token) return true;
    return false;
  }
};

core::RemoteGenConfig cfg_for(int port) {
  core::RemoteGenConfig c;
  c.model.name = "deepseek-test";
  c.model.max_model_len = 2047;
  c.port = port;
  c.eos_ids = {1};
  c.max_prompt = 2048;
  c.health_poll_ms = 50;
  return c;
}

core::SamplingParams sp(int max_tokens, float temp = 0.0f) {
  core::SamplingParams p;
  p.max_tokens = max_tokens;
  p.temperature = temp;
  return p;
}
}  // namespace

int main() {
  Fake fk;
  check(fk.start(), "fake engine listens");

  // request body
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    core::SamplingParams p = sp(9, 0.6f);
    p.top_p = 0.95f;
    p.has_seed = true;
    p.seed = 77;
    p.stop_token_ids = {5, 1};
    J::Value v;
    check(J::parse(e.request_body(42, {10, 11, 12}, p), v), "request body is JSON");
    check(v.get_string("id") && *v.get_string("id") == "42", "body: id");
    check(v.get_array("prompt_ids") && v.get_array("prompt_ids")->arr.size() == 3, "body: prompt ids");
    check(v.get("max_tokens")->num == 9 && v.get("seed")->num == 77, "body: max_tokens and seed");
    check(v.get("temperature")->num > 0.59 && v.get("temperature")->num < 0.61 && v.get("top_p")->num > 0.94, "body: sampling");
    const J::Value* st = v.get_array("stop_ids");
    check(st && st->arr.size() == 2 && st->arr[0].num == 1 && st->arr[1].num == 5, "body: stop ids = eos + request's, no duplicates");
    check(v.get("stream") && v.get("stream")->b, "body: asks for streaming");
    core::SamplingParams q = sp(4);
    q.ignore_eos = true;
    J::Value w;
    J::parse(e.request_body(1, {1}, q), w);
    check(w.get_array("stop_ids") && w.get_array("stop_ids")->arr.empty(), "body: ignore_eos sends no eos id");
  }

  // plain JSON answer, finish length
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    e.submit(1, {10, 11, 12}, sp(4));
    check(s.wait_finish(1), "json: finished");
    check(s.tokens(1) == std::vector<int>({100, 101, 102, 103}), "json: tokens");
    check(s.last(1).finish == Finish::length && !s.stop_flag(1), "json: finish length, no stop token");
    check(s.finals(1) == 1, "json: exactly one final event");
    core::Stats st = e.stats();
    check(st.requests_finished == 1 && st.generation_tokens == 4 && st.prompt_tokens == 3, "json: stats counters");
    check(st.waiting == 0 && st.running == 0, "json: nothing left running or waiting");
    e.stop();
  }
  // eos
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    e.submit(2, {10}, sp(50));
    check(s.wait_finish(2), "eos: finished");
    check(s.tokens(2).size() == 6 && s.tokens(2).back() == 1, "eos: five tokens and the stop token");
    check(s.last(2).finish == Finish::stop && s.stop_flag(2), "eos: finish stop, the stop token is flagged");
    e.stop();
  }
  // ndjson stream
  {
    std::lock_guard<std::mutex> lk(fk.mu);
    fk.mode = "ndjson";
  }
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    e.submit(3, {10, 11}, sp(50));
    check(s.wait_finish(3), "ndjson: finished");
    check(s.tokens(3) == std::vector<int>({100, 101, 102, 103, 104, 1}), "ndjson: all tokens, in order");
    check(s.last(3).finish == Finish::stop && s.stop_flag(3), "ndjson: eos finish and stop flag");
    {
      std::lock_guard<std::mutex> lk(s.mu);
      int token_events = 0;
      for (const Event& x : s.ev)
        if (x.id == 3 && x.n > 0) ++token_events;
      check(token_events >= 2, "ndjson: the tokens arrived in more than one event (streamed)");
    }
    e.stop();
  }
  // refused by the engine
  {
    std::lock_guard<std::mutex> lk(fk.mu);
    fk.mode = "refuse";
  }
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    e.submit(4, {10}, sp(4));
    check(s.wait_finish(4), "refuse: finished");
    check(s.last(4).finish == Finish::error && s.last(4).error.find("max_ctx") != std::string::npos && s.last(4).error_status == 400, "refuse: error 400 with the engine's words");
    e.stop();
  }
  {
    std::lock_guard<std::mutex> lk(fk.mu);
    fk.mode = "badjson";
  }
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    e.submit(5, {10}, sp(4));
    check(s.wait_finish(5) && s.last(5).finish == Finish::error, "badjson: an error, not a hang");
    e.stop();
  }
  {
    std::lock_guard<std::mutex> lk(fk.mu);
    fk.mode = "json";
  }
  // does not fit / unsupported
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    e.submit(6, std::vector<int32_t>(3000, 7), sp(4));
    check(s.wait_finish(6) && s.last(6).finish == Finish::error && s.last(6).error_status == 400 && s.last(6).error.find("3000") != std::string::npos, "too long: 400 naming the count");
    core::SamplingParams lp = sp(4);
    lp.logprobs = 2;
    e.submit(7, {1, 2}, lp);
    check(s.wait_finish(7) && s.last(7).error_status == 400, "logprobs refused with 400");
    e.stop();
    check(e.stats().waiting == 0, "refused requests do not stay counted as waiting");
  }
  // unreachable
  {
    int dead_port;
    {
      Fake tmp;
      tmp.start();
      dead_port = tmp.port;
    }
    core::RemoteGenEngine e(cfg_for(dead_port));
    Sink s;
    e.start(&s);
    check(!e.ready(), "unreachable: not ready");
    e.submit(8, {1, 2}, sp(4));
    check(s.wait_finish(8) && s.last(8).finish == Finish::error && s.last(8).error.find("not reachable") != std::string::npos, "unreachable: a clear error");
    e.stop();
  }
  // ready after health
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    bool ok = false;
    for (int i = 0; i < 100 && !ok; ++i) {
      ok = e.ready();
      if (!ok) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    check(ok, "health: ready once the engine answers /health");
    e.stop();
  }
  // FIFO + cancel (queued and running)
  fk.slow_ms = 300;
  {
    core::RemoteGenEngine e(cfg_for(fk.port));
    Sink s;
    e.start(&s);
    {
      std::lock_guard<std::mutex> lk(fk.mu);
      fk.bodies.clear();
    }
    e.submit(10, {1}, sp(2));
    e.submit(11, {2}, sp(2));
    e.submit(12, {3}, sp(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));  // 10 is running, 11 and 12 queue
    e.cancel(11);
    e.cancel(10);
    check(s.wait_finish(11, 1000) && s.last(11).finish == Finish::cancelled, "cancel: a queued request ends cancelled at once");
    check(s.wait_finish(10, 1000) && s.last(10).finish == Finish::cancelled, "cancel: a running request ends cancelled at once");
    check(s.wait_finish(12, 5000) && s.last(12).finish == Finish::length, "cancel: the one behind still runs");
    check(s.finals(10) == 1 && s.finals(11) == 1 && s.finals(12) == 1, "cancel: one final event each");
    check(s.tokens(10).empty() && s.tokens(11).empty(), "cancel: nothing leaks after the cancelled final event");
    {
      std::lock_guard<std::mutex> lk(fk.mu);
      check(fk.bodies.size() >= 2, "cancel: the engine got the first and the third");
      if (fk.bodies.size() >= 2) {
        J::Value a, b;
        J::parse(fk.bodies[0], a);
        J::parse(fk.bodies[fk.bodies.size() - 1], b);
        check(*a.get_string("id") == "10" && *b.get_string("id") == "12", "FIFO: 10 first, 12 last (11 was cancelled before it started)");
      }
    }
    e.cancel(999);  // unknown id: no-op
    e.stop();
  }
  fk.slow_ms = 0;
  // loopback rule
  {
    bool threw = false;
    try {
      core::RemoteGenConfig c = cfg_for(1);
      c.host = "192.168.0.10";
      core::RemoteGenEngine e(c);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "a non-loopback engine address is refused");
  }
  std::printf("remote-gen-engine: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
