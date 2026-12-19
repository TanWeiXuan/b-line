#pragma once
#include "prefill.hpp"
#include <chrono>
#include <cstdio>
#include <sycl/sycl.hpp>

namespace xenithium::nemochonk {
// Per submission thread, including the prompt pipeline's async producer.
// Never enable profiling queues for cross-device events on Xe.
struct PrefillTrace {
  using Clock = std::chrono::steady_clock;
  static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  enum Link { dense, gdp, experts, stage, count };
  struct Copy {
    size_t bytes = 0, calls = 0;
    double elapsed = 0;
  };
  Copy links[count]{};
  bool sync = false;
  int cpu_jobs = 0;
  double join_ms = 0;
  size_t cpu_bytes = 0, staged_bytes = 0;
  int uploads = 0, hits = 0, hit_routes = 0, fills = 0;
  double stage_ms = 0;

  void report(int card, int pos, int rows) const {
    std::fprintf(stderr, "NemoChonk prefill_batch card=%d pos=%d rows=%d sync=%d cpu_jobs=%d join_ms=%.4f "
                         "cpu_bytes=%zu uploads=%d staged_bytes=%zu stage_ms=%.4f hits=%d hit_routes=%d fills=%d\n",
                 card, pos, rows, sync, cpu_jobs, join_ms, cpu_bytes, uploads, staged_bytes, stage_ms,
                 hits, hit_routes, fills);
    constexpr const char *names[] = {"dense", "gdp", "experts", "stage"};
    for (int i = 0; i < count; ++i) {
      const auto &c = links[i];
      if (c.calls)
        std::fprintf(stderr, "NemoChonk prefill_copy card=%d pos=%d link=%s calls=%zu bytes=%zu ms=%.4f\n",
                     card, pos, names[i], c.calls, c.bytes, sync ? c.elapsed : -1.);
    }
  }
};

inline thread_local PrefillTrace *prompt_trace = nullptr;
struct TraceScope {
  PrefillTrace *saved = prompt_trace;
  explicit TraceScope(PrefillTrace *p) { prompt_trace = p; }
  ~TraceScope() { prompt_trace = saved; }
};

template <typename... Deps>
inline sycl::event peer_copy(PrefillTrace::Link link, sycl::queue &dst, void *to, const void *from, size_t bytes,
                             const Deps &...deps) {
  if (prompt_trace) {
    auto &c = prompt_trace->links[link];
    ++c.calls;
    c.bytes += bytes;
    if (prompt_trace->sync) {
      // An isolated wall-time diagnostic. Exclude prior work on either
      // queue, at the cost of losing the normal copy/compute overlap.
      (sycl::event(deps).wait_and_throw(), ...);
      dst.wait_and_throw();
      auto start = PrefillTrace::Clock::now();
      auto done = dst.memcpy(to, from, bytes);
      done.wait_and_throw();
      c.elapsed += PrefillTrace::ms(start);
      return done;
    }
  }
  return dst.memcpy(to, from, bytes, deps...);
}
} // namespace xenithium::nemochonk
