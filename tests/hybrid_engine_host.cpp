// c810 host gate: core::HybridEngine routing (a lone fitting request -> the fast engine; concurrent / long / penalised / logprob requests -> the batch engine; the
// fast path is used again when everything has finished; cancel reaches the engine that holds the request).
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
  h.submit(2, std::vector<int32_t>(10), p);          // concurrent -> batch
  h.submit(3, std::vector<int32_t>(10), p);          // concurrent -> batch
  CHECK(F->got == std::vector<uint64_t>{1} && B->got == (std::vector<uint64_t>{2, 3}));
  h.cancel(2); h.cancel(1);
  CHECK(B->cancelled == std::vector<uint64_t>{2} && F->cancelled == std::vector<uint64_t>{1});
  F->finish(1); B->finish(2); B->finish(3);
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
    // 2 concurrent -> both finish (quiesce) -> a lone request is fast again (batch -> fast)
    h.submit(30, std::vector<int32_t>(10), p); h.submit(31, std::vector<int32_t>(10), p); CHECK(F->got.back() == 30 && B->got.back() == 31);
    F->finish(30); B->finish(31);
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
  std::printf(fails ? "hybrid_engine_host: %d FAILED\n" : "hybrid_engine_host: all passed\n", fails);
  return fails ? 1 : 0;
}
