#include "xenithium/core/remote_gen_engine.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

#include "xenithium/util/json.hpp"

namespace xenithium::core {

namespace J = xenithium::json;
using clock_t_ = std::chrono::steady_clock;

namespace {

double secs(clock_t_::time_point a, clock_t_::time_point b) { return std::chrono::duration<double>(b - a).count(); }

bool loopback(const std::string& h) { return h == "127.0.0.1" || h == "localhost" || h == "::1"; }

// Connects to host:port (IPv4 loopback) with a timeout; -1 on failure.
int connect_to(const std::string& host, int port, int timeout_ms) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, host == "localhost" || host == "::1" ? "127.0.0.1" : host.c_str(), &a.sin_addr);
  timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    ::close(fd);
    return -1;
  }
  timeval none{0, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &none, sizeof none);
  return fd;
}

bool send_all(int fd, const std::string& s) {
  size_t off = 0;
  while (off < s.size()) {
    const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

// One buffered reader over a socket: lines and exact byte counts, until the peer closes.
struct Reader {
  explicit Reader(int f) : fd(f) {}
  int fd;
  std::string buf;
  bool eof = false;
  bool fill() {
    if (eof) return false;
    char tmp[16384];
    const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n < 0 && errno == EINTR) return fill();
    if (n <= 0) {
      eof = true;
      return false;
    }
    buf.append(tmp, static_cast<size_t>(n));
    return true;
  }
  bool line(std::string& out) {
    for (;;) {
      const size_t p = buf.find('\n');
      if (p != std::string::npos) {
        out = buf.substr(0, p);
        if (!out.empty() && out.back() == '\r') out.pop_back();
        buf.erase(0, p + 1);
        return true;
      }
      if (!fill()) {
        if (buf.empty()) return false;
        out.swap(buf);
        buf.clear();
        return true;
      }
    }
  }
  bool bytes(size_t n, std::string& out) {
    while (buf.size() < n)
      if (!fill()) return false;
    out = buf.substr(0, n);
    buf.erase(0, n);
    return true;
  }
  std::string rest() {
    while (fill()) {
    }
    std::string r;
    r.swap(buf);
    return r;
  }
};

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

}  // namespace

RemoteGenEngine::RemoteGenEngine(RemoteGenConfig cfg) : cfg_(std::move(cfg)) {
  if (!loopback(cfg_.host)) throw std::invalid_argument("RemoteGenEngine: the DeepSeek engine process has no authentication; its address must be loopback, not " + cfg_.host);
  stats_.slots = 1;
}

RemoteGenEngine::~RemoteGenEngine() { stop(); }

std::string RemoteGenEngine::request_body(uint64_t id, const std::vector<int32_t>& prompt, const SamplingParams& p) const {
  J::Value v = J::Value::object();
  v.set("id", J::Value::string(std::to_string(id)));
  J::Value ids = J::Value::array();
  for (int32_t t : prompt) ids.push(J::Value::integer(t));
  v.set("prompt_ids", std::move(ids));
  v.set("max_tokens", J::Value::integer(std::max(1, p.max_tokens)));
  v.set("temperature", J::Value::real(p.temperature > 0.0f ? p.temperature : 0.0));
  v.set("top_p", J::Value::real(p.top_p > 0.0f ? p.top_p : 1.0));
  if (p.top_k > 0) v.set("top_k", J::Value::integer(p.top_k));  // c810: the engine applies it (top_k first, then top_p); 0 = off, so it is left out
  v.set("seed", J::Value::integer(static_cast<int64_t>(p.has_seed ? p.seed : (0x9E3779B97F4A7C15ull * (id + 1)) >> 11)));
  J::Value stops = J::Value::array();
  std::vector<int32_t> all = cfg_.eos_ids;
  for (int32_t t : p.stop_token_ids)
    if (std::find(all.begin(), all.end(), t) == all.end()) all.push_back(t);
  if (p.ignore_eos) all = p.stop_token_ids;
  for (int32_t t : all) stops.push(J::Value::integer(t));
  v.set("stop_ids", std::move(stops));
  if (cfg_.stream) v.set("stream", J::Value::boolean(true));
  if (p.constraint) {  // c762: the grammar's wire form; the engine process compiles it against its own tokenizer and masks every pick
    J::Value cw;
    if (J::parse(p.constraint->wire(), cw) && cw.is_object()) v.set("constraint", std::move(cw));
    else v.set("constraint", J::Value::string("unreadable wire form"));  // never decoded unconstrained: the engine refuses a non-object (400)
  }
  return J::dump(v);
}

bool RemoteGenEngine::probe_health() {
  const int fd = connect_to(cfg_.host, cfg_.port, cfg_.connect_timeout_ms);
  if (fd < 0) {
    constraints_.store(false);  // c762: fail closed: constraints go out only after a good /health that says so
    return false;
  }
  timeval tv{3, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  bool ok = false;
  if (send_all(fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")) {
    Reader r(fd);
    const std::string all = r.rest();
    ok = all.find(" 200") != std::string::npos && all.find("\"ok\":true") != std::string::npos;
    // c762 + c783 fix: fail closed on a refused connect or an ANSWER that does not say constraints:true. NO answer at all (the single-threaded engine is busy
    // generating and cannot serve /health within the 3 s timeout) leaves the last good value: a busy engine is not an engine without constraints.
    if (!all.empty()) constraints_.store(ok && cfg_.constraints && all.find("\"constraints\":true") != std::string::npos);
  }
  // (a failed send keeps the last value too: same reason)
  ::close(fd);
  return ok;
}

void RemoteGenEngine::start(EventSink* sink) {
  sink_ = sink;
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = false;
  }
  loop_thread_ = std::thread([this] { loop(); });
  http_thread_ = std::thread([this] { http_loop(); });
}

void RemoteGenEngine::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ && !loop_thread_.joinable() && !http_thread_.joinable()) return;
    stop_ = true;
  }
  const int fd = cur_fd_.load();
  if (fd >= 0) ::shutdown(fd, SHUT_RDWR);  // unblocks a running request's read
  cv_.notify_all();
  qcv_.notify_all();
  if (loop_thread_.joinable()) loop_thread_.join();
  if (http_thread_.joinable()) http_thread_.join();
}

void RemoteGenEngine::submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams& params) {
  {
    std::lock_guard<std::mutex> sl(stats_mu_);
    stats_.waiting++;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    submits_.push_back({id, std::move(prompt), params, clock_t_::now()});
  }
  cv_.notify_one();
}

void RemoteGenEngine::cancel(uint64_t id) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    cancels_.push_back(id);
  }
  cv_.notify_one();
}

Stats RemoteGenEngine::stats() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  return stats_;
}

void RemoteGenEngine::post(Msg m) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    inbox_.push_back(std::move(m));
  }
  cv_.notify_one();
}

// ---- the HTTP thread: one request at a time ------------------------------------------------------------------------------------------

void RemoteGenEngine::http_loop() {
  for (;;) {
    Job j;
    {
      std::unique_lock<std::mutex> lk(mu_);
      qcv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (stop_) return;
      j = std::move(queue_.front());
      queue_.pop_front();
    }
    run_job(j);
    cur_fd_.store(-1);
    cur_id_.store(0);
  }
}

void RemoteGenEngine::run_job(const Job& j) {
  auto fail = [&](const std::string& why, int status) {
    Msg m;
    m.kind = Msg::failed;
    m.id = j.id;
    m.error = why;
    m.status = status;
    post(std::move(m));
  };
  const int fd = connect_to(cfg_.host, cfg_.port, cfg_.connect_timeout_ms);
  if (fd < 0) {
    healthy_.store(false);
    fail("the DeepSeek engine process is not reachable on " + cfg_.host + ":" + std::to_string(cfg_.port), 503);
    return;
  }
  cur_id_.store(j.id);
  cur_fd_.store(fd);
  const std::string body = request_body(j.id, j.prompt, j.params);
  const std::string req = "POST /v1/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
  if (!send_all(fd, req)) {
    cur_fd_.store(-1);
    ::close(fd);
    fail("sending the request to the DeepSeek engine process failed", 503);
    return;
  }
  Reader r(fd);
  std::string line;
  if (!r.line(line) || line.rfind("HTTP/", 0) != 0) {
    cur_fd_.store(-1);
    ::close(fd);
    fail("the DeepSeek engine process closed the connection without an answer", 502);
    return;
  }
  int status = 0;
  {
    const size_t sp = line.find(' ');
    if (sp != std::string::npos) status = std::atoi(line.c_str() + sp + 1);
  }
  bool ndjson = false;
  long content_length = -1;
  while (r.line(line) && !line.empty()) {
    const size_t c = line.find(':');
    if (c == std::string::npos) continue;
    const std::string k = lower(line.substr(0, c));
    std::string v = line.substr(c + 1);
    while (!v.empty() && v.front() == ' ') v.erase(v.begin());
    if (k == "content-type" && lower(v).find("ndjson") != std::string::npos) ndjson = true;
    if (k == "content-length") content_length = std::atol(v.c_str());
  }

  auto handle_final = [&](const J::Value& v) {  // the plain reply, or the stream's last line
    const J::Value* okv = v.get("ok");
    if (status >= 400 || (okv && okv->is_bool() && !okv->b)) {
      const std::string* e = v.get_string("error");
      fail(e ? *e : "the DeepSeek engine process refused the request (HTTP " + std::to_string(status) + ")", status >= 400 && status < 500 ? status : 0);
      return;
    }
    Msg m;
    m.kind = Msg::done;
    m.id = j.id;
    if (const J::Value* ids = v.get_array("output_ids")) {
      m.kind = Msg::tokens;
      for (const J::Value& x : ids->arr)
        if (x.is_int()) m.ids.push_back(static_cast<int32_t>(std::stoll(x.str)));
      if (!m.ids.empty()) post(m);
      m = Msg{};
      m.kind = Msg::done;
      m.id = j.id;
    }
    if (const std::string* f = v.get_string("finish_reason")) m.finish = *f;
    if (const J::Value* pt = v.get("prompt_tokens"); pt && pt->is_number()) m.prompt_tokens = static_cast<int>(pt->num);
    post(std::move(m));
  };

  bool finished = false;
  if (ndjson && status < 400) {
    while (r.line(line)) {
      if (line.empty()) continue;
      J::Value v;
      if (!J::parse(line, v)) continue;
      if (const J::Value* ids = v.get_array("ids")) {
        Msg m;
        m.kind = Msg::tokens;
        m.id = j.id;
        for (const J::Value& x : ids->arr)
          if (x.is_int()) m.ids.push_back(static_cast<int32_t>(std::stoll(x.str)));
        if (!m.ids.empty()) post(std::move(m));
        continue;
      }
      if (const J::Value* d = v.get("done"); d && d->is_bool() && d->b) {
        finished = true;
        v.erase("output_ids");  // the stream carried them already
        handle_final(v);
        break;
      }
      const J::Value* okv = v.get("ok");
      if (okv && okv->is_bool() && !okv->b) {
        finished = true;
        handle_final(v);
        break;
      }
    }
    if (!finished) fail("the DeepSeek engine process ended the stream early", 502);
  } else {
    std::string text;
    if (content_length >= 0) {
      if (!r.bytes(static_cast<size_t>(content_length), text)) text = r.rest();
    } else {
      text = r.rest();
    }
    J::Value v;
    std::string err;
    if (!J::parse(text, v, &err) || !v.is_object()) fail("the DeepSeek engine process sent a reply that is not JSON", 502);
    else handle_final(v);
  }
  cur_fd_.store(-1);
  ::close(fd);
}

// ---- the engine thread ---------------------------------------------------------------------------------------------------------------

void RemoteGenEngine::loop() {
  std::vector<Job> submits;
  std::vector<uint64_t> cancels;
  std::vector<Msg> msgs;
  std::vector<Event> events;
  auto last_probe = clock_t_::now() - std::chrono::hours(1);
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait_for(lk, std::chrono::milliseconds(cfg_.health_poll_ms),
                   [&] { return stop_ || !submits_.empty() || !cancels_.empty() || !inbox_.empty(); });
      if (stop_) return;
      submits.swap(submits_);
      cancels.swap(cancels_);
      msgs.swap(inbox_);
    }
    if (!healthy_.load() || secs(last_probe, clock_t_::now()) > cfg_.health_probe_s) {
      healthy_.store(probe_health());
      last_probe = clock_t_::now();
    }
    events.clear();
    const auto now = clock_t_::now();

    for (Job& j : submits) {
      Live l;
      l.t_submit = j.t_submit;
      l.prompt_len = static_cast<int>(j.prompt.size());
      if (!j.params.ignore_eos) l.stops = cfg_.eos_ids;
      l.stops.insert(l.stops.end(), j.params.stop_token_ids.begin(), j.params.stop_token_ids.end());
      const bool bad_prompt = cfg_.max_prompt > 0 && static_cast<int64_t>(j.prompt.size()) > cfg_.max_prompt;
      const bool too_long = cfg_.model.max_model_len > 0 && static_cast<int64_t>(j.prompt.size()) >= cfg_.model.max_model_len;
      // c762: a constraint goes to an engine process that compiles it ("constraints":true on /health) in its wire form
      const bool no_constraint = j.params.constraint && (!constraints_.load() || j.params.constraint->wire().empty());
      const bool unsupported = no_constraint || j.params.logprobs >= 0 || j.params.prompt_logprobs >= 0;
      if (bad_prompt || too_long || unsupported) {
        Event e;
        e.id = j.id;
        e.finish = Finish::error;
        e.error_status = 400;
        e.error = no_constraint ? "this DeepSeek engine process does not apply constraints (structured output, tool_choice \"required\" or a named function): "
                                  "it needs an engine build that reports \"constraints\":true on /health (one that finds the model's tokenizer.json)"
                  : unsupported ? "the DeepSeek engine returns tokens only: logprobs are not available for this model"
                  : bad_prompt ? "the prompt has " + std::to_string(j.prompt.size()) + " tokens; this DeepSeek engine reads at most " + std::to_string(cfg_.max_prompt) +
                                     " tokens in one go (its --max-rows)"
                               : "the prompt has " + std::to_string(j.prompt.size()) + " tokens; the context is " + std::to_string(cfg_.model.max_model_len);
        events.push_back(std::move(e));
        std::lock_guard<std::mutex> sl(stats_mu_);
        stats_.waiting--;
        stats_.finished_by[static_cast<int>(Finish::error)]++;
        continue;
      }
      live_[j.id] = l;
      {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(std::move(j));
      }
      qcv_.notify_one();
    }
    submits.clear();

    for (uint64_t id : cancels) {
      auto it = live_.find(id);
      if (it == live_.end()) continue;
      bool was_queued = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        const auto q = std::find_if(queue_.begin(), queue_.end(), [&](const Job& x) { return x.id == id; });
        if (q != queue_.end()) {
          queue_.erase(q);
          was_queued = true;
        }
      }
      if (!was_queued) {
        dead_.insert(id);
        if (cur_id_.load() == id) {
          const int fd = cur_fd_.load();
          if (fd >= 0) ::shutdown(fd, SHUT_RDWR);  // stop reading; the engine process finishes its run
        }
      }
      {
        std::lock_guard<std::mutex> sl(stats_mu_);
        if (it->second.started) stats_.running = stats_.running ? stats_.running - 1 : 0;
        else stats_.waiting = stats_.waiting ? stats_.waiting - 1 : 0;
        stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
      }
      Event e;
      e.id = id;
      e.finish = Finish::cancelled;
      events.push_back(std::move(e));
      live_.erase(it);
    }
    cancels.clear();

    for (Msg& m : msgs) {
      auto it = live_.find(m.id);
      if (it == live_.end()) {  // cancelled (or finished) already
        if (m.kind != Msg::tokens) dead_.erase(m.id);
        continue;
      }
      Live& l = it->second;
      if (!l.started) {
        l.started = true;
        l.t_start = now;
        std::lock_guard<std::mutex> sl(stats_mu_);
        stats_.waiting = stats_.waiting ? stats_.waiting - 1 : 0;
        stats_.running = 1;
        stats_.queue_time.observe(secs(l.t_submit, now));
      }
      if (m.kind == Msg::tokens) {
        size_t off = 0;
        while (off < m.ids.size()) {
          Event e;
          e.id = m.id;
          const size_t n = std::min<size_t>(Event::kMaxTokens, m.ids.size() - off);
          for (size_t i = 0; i < n; ++i) e.tokens[i] = m.ids[off + i];
          e.n = static_cast<uint8_t>(n);
          // the engine process stops on the ids we sent: a last token in that set is the stop token (counted, not text)
          e.stop_token = off + n == m.ids.size() && std::find(l.stops.begin(), l.stops.end(), e.tokens[n - 1]) != l.stops.end();
          off += n;
          events.push_back(std::move(e));
        }
        if (l.generated == 0 && !m.ids.empty()) {
          l.t_first = now;
          std::lock_guard<std::mutex> sl(stats_mu_);
          stats_.ttft.observe(secs(l.t_submit, now));
          stats_.prefill_time.observe(secs(l.t_start, now));
        } else if (!m.ids.empty()) {
          std::lock_guard<std::mutex> sl(stats_mu_);
          stats_.itl.observe(secs(l.t_last, now));
        }
        l.t_last = now;
        l.generated += static_cast<int>(m.ids.size());
        {
          std::lock_guard<std::mutex> sl(stats_mu_);
          stats_.generation_tokens += m.ids.size();
        }
        continue;
      }
      Finish f = Finish::stop;
      Event e;
      e.id = m.id;
      if (m.kind == Msg::failed) {
        f = Finish::error;
        e.error = m.error;
        e.error_status = static_cast<uint16_t>(m.status);
      } else if (m.finish == "length" || m.finish == "max_ctx") {
        f = Finish::length;
      } else {
        f = Finish::stop;  // "eos": the stop token went out with the last tokens event
      }
      e.finish = f;
      events.push_back(std::move(e));
      {
        std::lock_guard<std::mutex> sl(stats_mu_);
        stats_.running = 0;
        stats_.requests_finished++;
        stats_.prompt_tokens += static_cast<uint64_t>(l.prompt_len);
        stats_.finished_by[static_cast<int>(f)]++;
        stats_.e2e.observe(secs(l.t_submit, now));
        stats_.prompt_len.observe(l.prompt_len);
        stats_.generation_len.observe(l.generated);
        if (l.generated > 1) stats_.tpot.observe(secs(l.t_first, now) / (l.generated - 1));
      }
      live_.erase(it);
    }
    msgs.clear();

    if (!events.empty() && sink_) sink_->on_events(events.data(), events.size());
  }
}

}  // namespace xenithium::core
