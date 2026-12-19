#pragma once
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <map>
#include <string>
#include <vector>

namespace xenithium::nemochonk {

// One collector per queue and phase. Only the thread submitting to that queue
// may record events. Bound the number of retained Level Zero event handles.
class KernelTimes {
  struct Total {
    size_t calls = 0;
    uint64_t ns = 0;
  };
  std::map<std::string, Total> totals;
  struct Pending {
    Total *total;
    sycl::event event;
  };
  std::vector<Pending> pending;

  void drain() {
    using namespace sycl::info::event_profiling;
    for (auto &p : pending) {
      const auto begin = p.event.get_profiling_info<command_start>();
      const auto end = p.event.get_profiling_info<command_end>();
      if (end < begin)
        throw std::runtime_error("invalid NemoChonk kernel timestamps");
      p.total->ns += end - begin;
      ++p.total->calls;
    }
    pending.clear();
  }

public:
  // Retain the event returned by the kernel. Asking for a queue's last
  // event may time a lightweight marker instead of the submitted work.
  void add(const sycl::event &ev, const std::string &name) {
    pending.push_back({&totals[name], ev});
    if (pending.size() >= 2048)
      drain();
  }
  void report(int card, const char *phase) noexcept {
    try {
      drain();
      for (const auto &[name, t] : totals)
        std::fprintf(stderr, "NemoChonk kernel %s card=%d op=%s calls=%zu ms=%.6f\n", phase, card, name.c_str(),
                     t.calls, t.ns / 1e6);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "NemoChonk incomplete kernel profile card=%d phase=%s: %s\n", card, phase, e.what());
    }
  }
};
} // namespace xenithium::nemochonk
