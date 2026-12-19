#pragma once
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <sycl/sycl.hpp>

namespace xenithium::nemochonk {
class KernelTimes;
struct StagedTile {
  static constexpr int width = 8;
  int slot, count, routes[width];
};
// The native prediction block always has a single row. All pointers refer
// to device USM on one in-order queue. Keep the checkpoint's 17-byte groups.
struct MtpExperts {
  static bool enabled() {
    const char *v = std::getenv("XEN_NEMO_MTP_GPU");
    return v && std::string_view(v) == "1";
  }
  const uint8_t *up, *down;
  float *hidden, *projected;
  static constexpr size_t stack_bytes = 512ull * 4096 * 408;
  static constexpr size_t scratch_bytes = 10 * (4096 + 768) * sizeof(float);
  // Sparse target blocks reuse the native MXFP4 arithmetic. A negative
  // map entry assigns that route to host_moe instead.
  sycl::event hot_raw(sycl::queue &q, const float *input, const int *ids, const int *map, int rows, bool first) const;
  void project_hot(sycl::queue &q, const float *input, const int *ids, const int *map, int rows,
                   KernelTimes *events) const;
  // One packed expert is shared by up to eight routes. Hidden rows
  // are local to the current tile wave, outputs use original route IDs.
  void staged(sycl::queue &q, const float *input, const StagedTile *tiles, int count, KernelTimes *events) const;
  void step(sycl::queue &q, const float *input, const int *ids, const float *weights, float *output,
            KernelTimes *events = nullptr) const;
};
} // namespace xenithium::nemochonk
