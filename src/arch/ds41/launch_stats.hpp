// c694: tiny env-gated (XEN_DS41_LAUNCH_STATS=1) launch counter for the before/after decode measurements.
// Counts host kernel-launch calls on the decode path (a graph capture counts the kernels it records; a graph replay is counted
// separately by Forward as one graph submission). Default off: note_launch() is a predicted-not-taken branch on a static bool.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace xenithium::arch::ds41 {

inline std::atomic<uint64_t> g_kernel_launches{0};
inline thread_local uint64_t tl_launches = 0;  // c721: this thread's own count (the TP4 stage threads run concurrently)

inline bool launch_stats_enabled() {
  static const bool v = [] {
    const char *e = std::getenv("XEN_DS41_LAUNCH_STATS");
    return e && *e && e[0] != '0';
  }();
  return v;
}

inline void note_launch(uint64_t n = 1) {
  if (launch_stats_enabled()) {
    g_kernel_launches.fetch_add(n, std::memory_order_relaxed);
    tl_launches += n;
  }
}
inline uint64_t launch_count() { return g_kernel_launches.load(std::memory_order_relaxed); }
inline uint64_t launch_count_thread() { return tl_launches; }
inline void launch_reset() { g_kernel_launches.store(0, std::memory_order_relaxed); }

}  // namespace xenithium::arch::ds41
