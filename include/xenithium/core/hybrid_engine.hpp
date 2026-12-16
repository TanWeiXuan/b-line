// c810: one core::Engine in front of two: the step bridge's BatchEngine (8 slots, one decode row per user, plain decode) and a RemoteGenEngine (the DeepSeek
// engine's /v1/generate: drafting, trees, lookup, the on-card sampled verify). A request that arrives while NOTHING else is active and fits the fast path
// (prompt <= fast_max_prompt, no penalties / logit bias / logprobs, no thinking budget to enforce) goes to the fast engine; every other request goes to the
// batch engine. The engine process is single threaded, so a fast request occupies it until it ends and the batch engine's calls wait their turn on the loopback
// socket (nothing is lost: the step bridge's own HTTP timeout is an hour). The fast path starts only when the batch engine has no live request, so its use of slot 0
// never meets a step-bridge session (a step-bridge slot is re-begun by the next request that gets it).
#pragma once

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "xenithium/core/engine.hpp"

namespace xenithium::core {

class HybridEngine final : public Engine {
 public:
  struct Config {
    // 0 = no limit. main.cpp sets the context length (agents send 20K-100K+ prompts); a lower value routes longer prompts to the step bridge.
    size_t fast_max_prompt = 8192;
    bool log_routing = true;  // one stderr line per request: which engine got it (a routing failure must never be invisible)
    bool engine_thinking_budget = false;  // the server runs with --thinking-budget > 0: a request that must be cut at a reasoning budget goes to the batch engine (the fast engine has no budget)
  };
  HybridEngine(std::unique_ptr<Engine> batch, std::unique_ptr<Engine> fast, Config cfg) : batch_(std::move(batch)), fast_(std::move(fast)), cfg_(cfg), fwd_(*this) {}

  void start(EventSink* sink) override {
    sink_ = sink;
    batch_->start(&fwd_);
    fast_->start(&fwd_);
  }
  void stop() override {
    fast_->stop();
    batch_->stop();
  }
  void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams& p) override {
    bool use_fast = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      use_fast = active_ == 0 && (cfg_.fast_max_prompt == 0 || prompt.size() <= cfg_.fast_max_prompt) && p.logprobs < 0 && p.prompt_logprobs < 0 && p.logit_bias.empty() && p.repetition_penalty == 1.0f &&
                 p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f && p.min_p == 0.0f && !(p.reasoning_open && (p.thinking_budget >= 0 || (p.thinking_budget == -2 && cfg_.engine_thinking_budget)));
      route_[id] = use_fast;
      ++active_;
      if (use_fast) ++fast_n_; else ++batch_n_;
    }
    if (cfg_.log_routing) std::fprintf(stderr, "hybrid: request %llu (%zu prompt tokens) -> %s (fast %llu, step bridge %llu so far)\n", static_cast<unsigned long long>(id), prompt.size(), use_fast ? "drafting engine" : "step bridge",
                                       static_cast<unsigned long long>(fast_requests()), static_cast<unsigned long long>(batch_requests()));
    try {
      (use_fast ? fast_ : batch_)->submit(id, std::move(prompt), p);
    } catch (...) {  // the engine refused it: nothing will ever finish this id, so give its slot in the accounting back
      std::lock_guard<std::mutex> lk(mu_);
      if (route_.erase(id) && active_ > 0) --active_;
      throw;
    }
  }
  void cancel(uint64_t id) override {
    bool fast = false, known = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = route_.find(id);
      if (it != route_.end()) known = true, fast = it->second;
    }
    if (known) (fast ? fast_ : batch_)->cancel(id);
  }
  Stats stats() const override {
    Stats s = batch_->stats();
    const Stats f = fast_->stats();
    s.running += f.running;
    s.waiting += f.waiting;
    s.prompt_tokens += f.prompt_tokens;
    s.generation_tokens += f.generation_tokens;
    s.requests_finished += f.requests_finished;
    return s;
  }
  const ModelInfo& model() const override { return batch_->model(); }
  bool ready() const override { return batch_->ready() && fast_->ready(); }
  uint64_t fast_requests() const { std::lock_guard<std::mutex> lk(mu_); return fast_n_; }
  uint64_t batch_requests() const { std::lock_guard<std::mutex> lk(mu_); return batch_n_; }

 private:
  struct Fwd final : EventSink {
    explicit Fwd(HybridEngine& h) : h_(h) {}
    void on_events(const Event* ev, size_t n) override {
      {
        std::lock_guard<std::mutex> lk(h_.mu_);
        for (size_t i = 0; i < n; ++i)
          if (ev[i].finish != Finish::none && h_.route_.erase(ev[i].id) && h_.active_ > 0) --h_.active_;
      }
      std::lock_guard<std::mutex> sl(h_.sink_mu_);  // the two engines' threads reach the one sink one at a time
      h_.sink_->on_events(ev, n);
    }
    HybridEngine& h_;
  };
  std::unique_ptr<Engine> batch_, fast_;
  Config cfg_;
  Fwd fwd_;
  EventSink* sink_ = nullptr;
  mutable std::mutex mu_;
  std::mutex sink_mu_;
  std::unordered_map<uint64_t, bool> route_;  // id -> on the fast engine
  int active_ = 0;
  uint64_t fast_n_ = 0, batch_n_ = 0;
};

}  // namespace xenithium::core
