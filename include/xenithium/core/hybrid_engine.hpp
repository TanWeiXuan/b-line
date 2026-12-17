// c810: one core::Engine in front of two: the step bridge's BatchEngine (8 slots, one decode row per user, plain decode) and a RemoteGenEngine (the DeepSeek
// engine's /v1/generate: drafting, trees, lookup, the on-card sampled verify). A request that arrives while NOTHING else is active and fits the fast path
// (prompt <= fast_max_prompt, no penalties / logit bias / logprobs, no thinking budget to enforce) goes to the fast engine; every other request goes to the
// batch engine. The engine process is single threaded and both engines use its slot 0 (the drafting engine reads / writes sts[0] with its own Engram history;
// a step-bridge request is begun, prefilled and stepped on a slot, slot 0 included), so the two must never hold the engine process at the same time.
// c831: a fast request starts only when nothing is active; and a request routed to the step bridge while a fast request runs is held here until that
// request's finish event arrives (submitting it at once let the step bridge's begin(slot 0) reach the engine before the fast request's /v1/generate and
// its prefill(0) after it: the fast call moved sts[0] while the bridge's Engram history stayed at the prompt it had pushed -> "Engram token history is at
// X but the call starts at Y" under mixed traffic; c826-stress batch 47, c826-gates speed pass). A step-bridge slot is re-begun by the next request that
// gets it, so once the fast request has ended the bridge can take slot 0 safely.
#pragma once

#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/core/engine.hpp"

namespace xenithium::core {

class HybridEngine final : public Engine {
 public:
  struct Config {
    // 0 = no limit. main.cpp sets the context length (agents send 20K-100K+ prompts); a lower value routes longer prompts to the step bridge.
    size_t fast_max_prompt = 8192;
    bool log_routing = true;  // one stderr line per request: which engine got it (a routing failure must never be invisible)
    // c809 prefix reuse: both engines cache a conversation's earlier turns (the drafting engine on slot 0 only, the step bridge in B-Line's prefix cache), and neither knows the other's.
    // A lone request whose prompt continues a recent step-bridge prompt by at least sticky_min tokens, and by sticky_margin more than it continues the drafting engine's last prompt,
    // goes to the step bridge (its cache holds that prefix: turn 2 reads only the new rows; the drafting engine would read all of it again). 0 = never (always the fast engine).
    size_t sticky_min = 1024, sticky_margin = 1024;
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
    bool use_fast = false, drop = false, defer = false;
    size_t np = 0;
    size_t lf = 0, lb = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      np = prompt.size();
      if (active_ == 0 && cfg_.sticky_min > 0) {
        lf = lcp(prompt, fast_hist_);
        for (const auto& h : batch_hist_) lb = std::max(lb, lcp(prompt, h));
      }
      const bool sticky_batch = lb >= cfg_.sticky_min && cfg_.sticky_min > 0 && lb > lf + cfg_.sticky_margin;
      use_fast = active_ == 0 && !sticky_batch && (cfg_.fast_max_prompt == 0 || prompt.size() <= cfg_.fast_max_prompt) && p.logprobs < 0 && p.prompt_logprobs < 0 && p.logit_bias.empty() && p.repetition_penalty == 1.0f &&
                 p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f && p.min_p == 0.0f && !(p.reasoning_open && (p.thinking_budget >= 0 || (p.thinking_budget == -2 && cfg_.engine_thinking_budget)));
      route_[id] = use_fast;
      ++active_;
      if (use_fast) {
        ++fast_n_;
        drop = batch_dirty_;
        batch_dirty_ = false;
        fast_hist_ = prompt;
        fast_live_ = true;
      } else {
        ++batch_n_;
        batch_dirty_ = true;
        fast_hist_.clear();  // the step bridge may place a request on slot 0: the drafting engine's session is gone with it
        batch_hist_.push_back(prompt);
        while (batch_hist_.size() > 8) batch_hist_.pop_front();
        if (fast_live_) {  // c831: the drafting engine holds the engine process's slot 0; this request waits for its finish event (below)
          pending_.push_back({id, std::move(prompt), p});
          defer = true;
        }
      }
    }
    if (cfg_.log_routing) std::fprintf(stderr, "hybrid: request %llu (%zu prompt tokens) -> %s (fast %llu, step bridge %llu so far; continues fast %zu / step bridge %zu tokens)\n", static_cast<unsigned long long>(id), np,
                                       use_fast ? "drafting engine" : "step bridge", static_cast<unsigned long long>(fast_requests()), static_cast<unsigned long long>(batch_requests()), lf, lb);
    try {
      if (defer) return;  // c831: handed to the step bridge when the fast request's finish event arrives (Fwd::on_events)
      if (drop) batch_->drop_slot_cache(0);  // the drafting engine writes slot 0's sequence: the step bridge's cached prefix of that slot (live state, snapshots) is no longer true
      (use_fast ? fast_ : batch_)->submit(id, std::move(prompt), p);
    } catch (...) {  // the engine refused it: nothing will ever finish this id, so give its slot in the accounting back
      std::lock_guard<std::mutex> lk(mu_);
      if (route_.erase(id) && active_ > 0) --active_;
      if (use_fast) fast_live_ = false;  // (a fast request starts only when pending_ is empty)
      throw;
    }
  }
  void cancel(uint64_t id) override {
    bool fast = false, known = false, held = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = route_.find(id);
      if (it != route_.end()) {
        if (!it->second) {
          const auto p = std::find_if(pending_.begin(), pending_.end(), [id](const Pending& x) { return x.id == id; });
          if (p != pending_.end()) {  // c831: still held here (the step bridge never saw it): cancel it out of the hold queue
            pending_.erase(p);
            route_.erase(it);
            if (active_ > 0) --active_;
            held = true;
          }
        }
        if (!held) known = true, fast = it->second;
      }
    }
    if (held) {  // as the engines do: one cancelled finish event for the id
      Event e;
      e.id = id;
      e.finish = Finish::cancelled;
      fwd_.on_events(&e, 1);
      return;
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
      std::deque<Pending> held;  // c831: step-bridge requests held while the fast request ran; go to the batch engine now
      {
        std::lock_guard<std::mutex> lk(h_.mu_);
        bool fast_done = false;
        for (size_t i = 0; i < n; ++i) {
          if (ev[i].finish == Finish::none) continue;
          const auto it = h_.route_.find(ev[i].id);
          if (it == h_.route_.end()) continue;
          const bool was_fast = it->second;
          h_.route_.erase(it);
          if (h_.active_ > 0) --h_.active_;
          if (was_fast) fast_done = true;
        }
        if (fast_done && h_.fast_live_) {
          h_.fast_live_ = false;
          held.swap(h_.pending_);  // still counted in active_: no new fast request can start before they finish
        }
      }
      for (auto& q : held) {  // before the fast request's own event reaches the sink: the bridge starts in arrival order
        try {
          h_.batch_->submit(q.id, std::move(q.prompt), q.p);
        } catch (...) {  // a refused submit must not lose the fast request's finish event
          {
            std::lock_guard<std::mutex> lk(h_.mu_);
            if (h_.route_.erase(q.id) && h_.active_ > 0) --h_.active_;
          }
          Event e;
          e.id = q.id;
          e.finish = Finish::error;
          e.error = "the step bridge refused a held request";
          e.error_status = 500;
          {
            std::lock_guard<std::mutex> sl(h_.sink_mu_);
            h_.sink_->on_events(&e, 1);
          }
        }
      }
      std::lock_guard<std::mutex> sl(h_.sink_mu_);  // the two engines' threads reach the one sink one at a time
      h_.sink_->on_events(ev, n);
    }
    HybridEngine& h_;
  };
  static size_t lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t n = std::min(a.size(), b.size()), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
  }
  std::unique_ptr<Engine> batch_, fast_;
  Config cfg_;
  Fwd fwd_;
  EventSink* sink_ = nullptr;
  mutable std::mutex mu_;
  std::mutex sink_mu_;
  struct Pending {  // c831: a step-bridge request held while a fast request runs
    uint64_t id = 0;
    std::vector<int32_t> prompt;
    SamplingParams p;
  };
  std::unordered_map<uint64_t, bool> route_;  // id -> on the fast engine
  int active_ = 0;
  bool fast_live_ = false;                    // c831: a fast request is live on the engine process's slot 0; the step bridge must wait
  std::deque<Pending> pending_;               // c831: step-bridge requests that arrived while it was
  bool batch_dirty_ = false;  // the step bridge ran since the last drop of its slot-0 cache
  std::vector<int32_t> fast_hist_;            // c809: the last prompt the drafting engine read (its session on slot 0)
  std::deque<std::vector<int32_t>> batch_hist_;  // c809: the last prompts the step bridge read
  uint64_t fast_n_ = 0, batch_n_ = 0;
};

}  // namespace xenithium::core
