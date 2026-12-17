// c810 host gate: core::HybridEngine routing (a lone fitting request -> the fast engine; concurrent / long / penalised / logprob requests -> the batch engine; the
// fast path is used again when everything has finished; cancel reaches the engine that holds the request).
// c831: a step-bridge request that arrives while a fast request runs is held until that fast request ends (the two engines never use the engine process's slot 0
// at the same time); cancel and a refused submit keep the accounting right.
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "xenithium/core/hybrid_engine.hpp"

using namespace xenithium::core;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Fake final : Engine {
  explicit Fake(const char *n) : name(n) {}
  const char *name; EventSink *sink = nullptr; std::vector<uint64_t> got, cancelled; ModelInfo mi;
  void start(EventSink *s) override { sink = s; }
  void stop() override {}
  bool throw_next = false;
  void submit(uint64_t id, std::vector<int32_t>, const SamplingParams &) override { if (throw_next) { throw_next = false; throw std::runtime_error("refused"); } got.push_back(id); }
  void cancel(uint64_t id) override { cancelled.push_back(id); }
  Stats stats() const override { return {}; }
  const ModelInfo &model() const override { return mi; }
  std::vector<int> drops;
  void drop_slot_cache(int slot) override { drops.push_back(slot); }
  void finish(uint64_t id) { Event e; e.id = id; e.finish = Finish::stop; sink->on_events(&e, 1); }
};
struct Sink final : EventSink { int n = 0, fin = 0; void on_events(const Event *e, size_t k) override { n += static_cast<int>(k); for (size_t i = 0; i < k; ++i) fin += e[i].finish != Finish::none; } };

int main() {
  auto b = std::make_unique<Fake>("batch"); auto f = std::make_unique<Fake>("fast");
  Fake *B = b.get(), *F = f.get();
  HybridEngine::Config cfg; cfg.fast_max_prompt = 100; cfg.log_routing = false;
  HybridEngine h(std::move(b), std::move(f), cfg);
  Sink sink; h.start(&sink);
  SamplingParams p;
  h.submit(1, std::vector<int32_t>(10), p);          // lone -> fast
  h.submit(2, std::vector<int32_t>(10), p);          // concurrent -> step bridge, held while 1 runs (c831)
  h.submit(3, std::vector<int32_t>(10), p);          // concurrent -> step bridge, held
  CHECK(F->got == std::vector<uint64_t>{1} && B->got.empty());  // c831: nothing reached the step bridge while the fast request held slot 0
  h.cancel(2); h.cancel(1);
  CHECK(B->cancelled.empty() && F->cancelled == std::vector<uint64_t>{1});  // 2 was still held here: cancelled without a step-bridge call
  F->finish(1);
  CHECK(B->got == std::vector<uint64_t>{3});         // the fast request's finish event releases the held request to the step bridge
  B->finish(3);
  CHECK(sink.fin == 3);
  h.submit(4, std::vector<int32_t>(10), p); CHECK(F->got.back() == 4);   // idle again -> fast
  F->finish(4);
  h.submit(5, std::vector<int32_t>(500), p); CHECK(B->got.back() == 5); B->finish(5);       // long prompt
  SamplingParams q = p; q.repetition_penalty = 1.1f;
  h.submit(6, std::vector<int32_t>(10), q); CHECK(B->got.back() == 6); B->finish(6);       // penalty
  q = p; q.logprobs = 2;
  h.submit(7, std::vector<int32_t>(10), q); CHECK(B->got.back() == 7); B->finish(7);       // logprobs
  h.submit(8, std::vector<int32_t>(10), p); CHECK(F->got.back() == 8); F->finish(8);
  {  // a submit that throws gives its accounting back: the next lone request still goes to the fast engine
    F->throw_next = true;
    bool threw = false;
    try { h.submit(20, std::vector<int32_t>(10), p); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    h.submit(21, std::vector<int32_t>(10), p); CHECK(F->got.back() == 21); F->finish(21);
    // 2 concurrent -> the second waits for the fast one, then both finish (quiesce) -> a lone request is fast again (batch -> fast)
    h.submit(30, std::vector<int32_t>(10), p); h.submit(31, std::vector<int32_t>(10), p);
    CHECK(F->got.back() == 30 && B->got.back() == 7);  // 31 is held until 30 finishes
    F->finish(30); CHECK(B->got.back() == 31); B->finish(31);
    h.submit(32, std::vector<int32_t>(10), p); CHECK(F->got.back() == 32); F->finish(32);
    // a cancelled request releases its slot through its finish event
    h.submit(40, std::vector<int32_t>(10), p); h.cancel(40); F->finish(40);
    h.submit(41, std::vector<int32_t>(10), p); CHECK(F->got.back() == 41); F->finish(41);
  }
  {  // fast_max_prompt 0 = no limit; a long prompt then still goes to the fast engine
    auto b2 = std::make_unique<Fake>("b2"); auto f2 = std::make_unique<Fake>("f2"); Fake *F2 = f2.get();
    HybridEngine::Config c2; c2.fast_max_prompt = 0;
    HybridEngine h2(std::move(b2), std::move(f2), c2); Sink s2; h2.start(&s2);
    h2.submit(1, std::vector<int32_t>(40000), p); CHECK(F2->got == std::vector<uint64_t>{1});
  }
  {  // c809 prefix reuse: the step bridge's slot-0 cache is dropped before the drafting engine runs after the step bridge did; a lone request that continues a step-bridge prompt goes to the step bridge
    auto b3 = std::make_unique<Fake>("b3"); auto f3 = std::make_unique<Fake>("f3"); Fake *B3 = b3.get(), *F3 = f3.get();
    HybridEngine::Config c3; c3.fast_max_prompt = 0; c3.log_routing = false; c3.sticky_min = 100; c3.sticky_margin = 50;
    HybridEngine h3(std::move(b3), std::move(f3), c3); Sink s3; h3.start(&s3);
    auto prompt = [](int n, int32_t seed) { std::vector<int32_t> v(static_cast<size_t>(n)); for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = seed + i; return v; };
    h3.submit(1, prompt(300, 1000), p); CHECK(F3->got.back() == 1 && B3->drops.empty()); F3->finish(1);         // first lone request: fast, nothing to drop
    h3.submit(2, prompt(400, 1000), p); CHECK(F3->got.back() == 2 && B3->drops.empty()); F3->finish(2);         // turn 2 of the same conversation: fast again (its session is on slot 0)
    h3.submit(3, prompt(300, 5000), p); h3.submit(4, prompt(300, 9000), p);                                      // two concurrent: the first is lone -> fast, the second -> step bridge
    CHECK(F3->got.back() == 3 && B3->got.empty()); F3->finish(3); CHECK(B3->got.back() == 4); B3->finish(4);    // c831: 4 is released when 3 finishes
    h3.submit(5, prompt(300, 9000), p); CHECK(B3->got.back() == 5);                                              // continues the step-bridge prompt (300 tokens) and not the fast one: step bridge
    B3->finish(5);
    h3.submit(6, prompt(300, 20000), p); CHECK(F3->got.back() == 6 && B3->drops == std::vector<int>{0}); F3->finish(6);  // a new conversation after step bridge use: fast, with slot 0's cache dropped first
    h3.submit(7, prompt(350, 20000), p); CHECK(F3->got.back() == 7 && B3->drops.size() == 1); F3->finish(7);    // nothing ran on the step bridge since: no second drop
  }
  {  // c831: the fast request and the step bridge never hold the engine process at once. The shared slot 0 model: the fast call writes sts[0] (pos 434);
     // a step bridge request does begin(0) + prefill(0) with its own Engram history (the prompt's tokens) and fails when sts[0] moved in between
     // ("Engram token history is at X but the call starts at Y"). Before c831 the bridge was submitted while the fast request was still live.
    struct Slot0 {
      int pos = 0, fast_pos = 0, hist = 0, fast_live = 0;
      bool overlap = false;
    } s0;
    struct SlotFast final : Engine {
      explicit SlotFast(Slot0 &s) : s(s) {}
      Slot0 &s; ModelInfo mi; EventSink *sink = nullptr; std::vector<uint64_t> got;
      void start(EventSink *k) override { sink = k; }
      void stop() override {}
      void submit(uint64_t id, std::vector<int32_t>, const SamplingParams &) override { s.fast_live = 1; s.fast_pos = 434; s.pos = 434; got.push_back(id); }  // /v1/generate on slot 0
      void cancel(uint64_t) override {}
      Stats stats() const override { return {}; }
      const ModelInfo &model() const override { return mi; }
      void finish(uint64_t id) { s.fast_live = 0; Event e; e.id = id; e.finish = Finish::stop; sink->on_events(&e, 1); }
    };
    struct SlotBatch final : Engine {
      explicit SlotBatch(Slot0 &s) : s(s) {}
      Slot0 &s; ModelInfo mi; std::vector<uint64_t> got; EventSink *sink = nullptr;
      void start(EventSink *k) override { sink = k; }
      void stop() override {}
      void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams &) override {
        const int n = static_cast<int>(prompt.size());
        if (s.fast_live) s.overlap = true;             // c831: the old code reached begin(0) while the fast request still held it
        s.pos = s.fast_live ? s.fast_pos : 0;          // begin(0): position 0 unless a fast call wrote slot 0 after it
        s.hist = n;                                    // the bridge's Engram history for the prompt it is about to prefill
        if (s.hist != s.pos + n) s.overlap = true;     // the prefill's own check: "at n, the call starts at pos"
        got.push_back(id);
      }
      void cancel(uint64_t id) override { got.push_back(id); }
      Stats stats() const override { return {}; }
      const ModelInfo &model() const override { return mi; }
      void finish(uint64_t id) { Event e; e.id = id; e.finish = Finish::stop; sink->on_events(&e, 1); }
    };
    auto sf = std::make_unique<SlotFast>(s0);
    auto sb = std::make_unique<SlotBatch>(s0);
    SlotFast *SF = sf.get(); SlotBatch *SB = sb.get();
    HybridEngine::Config c4; c4.fast_max_prompt = 0; c4.log_routing = false;
    HybridEngine h4(std::move(sb), std::move(sf), c4); Sink s4; h4.start(&s4);
    h4.submit(1, std::vector<int32_t>(35), p);         // lone -> fast: holds slot 0 at pos 434 until it ends
    h4.submit(2, std::vector<int32_t>(38), p);         // arrives while it runs -> step bridge
    h4.submit(3, std::vector<int32_t>(37), p);
    CHECK(SF->got == std::vector<uint64_t>{1} && SB->got.empty() && !s0.overlap);  // c831: the bridge's begin(0)/prefill(0) wait for the fast finish
    SF->finish(1);
    CHECK(SB->got == (std::vector<uint64_t>{2, 3}) && !s0.overlap);  // released in arrival order, slot 0 re-begun at position 0: no "call starts at 434"
    SB->finish(2); SB->finish(3);
    h4.submit(4, std::vector<int32_t>(35), p);         // idle again -> fast
    CHECK(SF->got.back() == 4); SF->finish(4);
  }
  std::printf(fails ? "hybrid_engine_host: %d FAILED\n" : "hybrid_engine_host: all passed\n", fails);
  return fails ? 1 : 0;
}
