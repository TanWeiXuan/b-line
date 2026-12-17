// c749: the fused undo kernel of Forward::rollback, shared with the one-card test (tests/ds41_rollback_card.cpp).
// tasks[3 * t] = dst address, [3 * t + 1] = src address, [3 * t + 2] = number of 32-bit words. Every task is copied completely: a strided word loop over the
// 512 work items of the task (no assumption on the size), and the host side refuses unaligned or non-multiple-of-4 copies before it builds the list.
#pragma once
#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

namespace xenithium::arch::ds41 {

class C749RollbackK;

inline void rollback_task_check(const void *dst, const void *src, int64_t bytes) {
  if (bytes <= 0 || bytes % 4 != 0 || reinterpret_cast<uintptr_t>(dst) % 4 != 0 || reinterpret_cast<uintptr_t>(src) % 4 != 0)
    throw std::runtime_error("rollback task: bytes must be a positive multiple of 4 and both addresses 4-byte aligned");
}

inline void run_rollback_tasks(sycl::queue &q, const int64_t *tk, int nt) {
  q.parallel_for<C749RollbackK>(sycl::range<2>(static_cast<size_t>(nt), 512), [=](sycl::id<2> id) {
    const int64_t t = static_cast<int64_t>(id[0]) * 3;
    uint32_t *d = reinterpret_cast<uint32_t *>(static_cast<intptr_t>(tk[t]));
    const uint32_t *s = reinterpret_cast<const uint32_t *>(static_cast<intptr_t>(tk[t + 1]));
    const int64_t words = tk[t + 2];
    for (int64_t w = static_cast<int64_t>(id[1]); w < words; w += 512) d[w] = s[w];
  });
}

}  // namespace xenithium::arch::ds41
