// RemoteGenEngine: a core::Engine that runs each request on a separate generation process over loopback HTTP.
//
// It is the seam between B-Line's server (chat format, tool calls, auth, /ui, metrics: everything above the engine) and the
// DeepSeek-V4.1-Flash engine process (xenithium-ds41-1214[-iq], tools/ds41_serve), which takes token ids and returns token ids:
//   POST /v1/generate {"id", "prompt_ids", "max_tokens", "temperature", "top_p", "seed", "stop_ids", "stream"?}
//     -> {"ok":true, "output_ids":[...], "finish_reason":"eos"|"length"|"max_ctx", "prompt_tokens", ...}
//   With "stream":true an engine that supports it answers application/x-ndjson, one JSON object per line:
//     {"ids":[...]} for new tokens, then a last {"done":true,"finish_reason":..., "ok":true}. An engine that ignores "stream"
//     answers the plain JSON above and the tokens then arrive in one piece when the request is done.
//   GET /health -> {"ok":true,"loaded":true,...}
//   c762: a request with a constraint (SamplingParams::constraint: structured output, tool_choice required / named) carries
//   "constraint": its wire form (core::ConstraintSpec::wire); it is sent only to an engine whose /health says "constraints":true
//   (text::WireConstraints compiles it there and every pick is masked), else the request is refused with a 400 as before.
// The generation process runs one request at a time (its pipeline has one slot per card set), so requests queue here, in arrival
// order. A cancelled request ends at once for its caller; the generation process finishes the run it started (it has no abort).
// Loopback only: the address must be 127.0.0.1 / ::1 / localhost (the engine process has no authentication).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 weights and reference code are MIT.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xenithium/core/engine.hpp"

namespace xenithium::core {

struct RemoteGenConfig {
  ModelInfo model;                 // served name, max_model_len (the engine's --ctx), generation_config defaults
  std::string host = "127.0.0.1";  // loopback only
  int port = 0;
  std::vector<int32_t> eos_ids;    // sent as stop_ids with the request's own
  int32_t max_prompt = 0;          // the engine's --max-rows (one prefill call); 0 = no check here
  int connect_timeout_ms = 3000;
  int health_poll_ms = 1000;
  bool stream = true;              // ask for NDJSON streaming
  double health_probe_s = 10.0;    // /health is read again after this long (its "constraints" too; the gates shorten it)
  bool constraints = true;         // c762: false = never send a constraint (the 400 as before c762), whatever /health says (XEN_DS41_CONSTRAINTS=0)
};

class RemoteGenEngine final : public Engine {
 public:
  explicit RemoteGenEngine(RemoteGenConfig cfg);
  ~RemoteGenEngine() override;

  void start(EventSink* sink) override;
  void stop() override;
  void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams& params) override;
  void cancel(uint64_t id) override;
  Stats stats() const override;
  const ModelInfo& model() const override { return cfg_.model; }
  bool ready() const override { return healthy_.load(); }

  // The request body for one submit (a pure function of the config; the host gate reads it).
  std::string request_body(uint64_t id, const std::vector<int32_t>& prompt, const SamplingParams& p) const;

 private:
  struct Job {
    uint64_t id;
    std::vector<int32_t> prompt;
    SamplingParams params;
    std::chrono::steady_clock::time_point t_submit;
  };
  // What the HTTP thread reports to the loop thread (the only one that calls the sink).
  struct Msg {
    enum Kind { tokens, done, failed } kind = tokens;
    uint64_t id = 0;
    std::vector<int32_t> ids;
    std::string finish;  // the engine's finish_reason
    std::string error;
    int status = 0;
    int prompt_tokens = 0;
  };

  void loop();       // engine thread: submits / cancels / the http thread's messages -> events
  void http_loop();  // runs the queued jobs one at a time
  void run_job(const Job& j);
  void post(Msg m);
  bool probe_health();

  RemoteGenConfig cfg_;
  EventSink* sink_ = nullptr;
  std::thread loop_thread_, http_thread_;
  std::atomic<bool> healthy_{false};
  std::atomic<bool> constraints_{false};  // c762: the engine process compiles sent constraints ("constraints":true on /health)
  std::atomic<int> cur_fd_{-1};  // the http thread's open socket, shut down when its request is cancelled
  std::atomic<uint64_t> cur_id_{0};

  mutable std::mutex mu_;  // submits_, cancels_, inbox_, queue_, stop_
  std::condition_variable cv_, qcv_;
  bool stop_ = false;
  std::vector<Job> submits_;   // from submit(): the loop thread picks them up
  std::vector<uint64_t> cancels_;
  std::vector<Msg> inbox_;     // from the http thread
  std::deque<Job> queue_;      // waiting for the engine process (the loop thread fills it, the http thread drains it)

  struct Live {
    std::chrono::steady_clock::time_point t_submit, t_start{}, t_first{}, t_last{};
    int generated = 0;
    int prompt_len = 0;
    bool started = false;
    std::vector<int32_t> stops;
  };
  std::unordered_map<uint64_t, Live> live_;  // loop thread only
  std::unordered_set<uint64_t> dead_;        // cancelled while running: drop what the http thread still sends

  mutable std::mutex stats_mu_;
  Stats stats_;
};

}  // namespace xenithium::core
