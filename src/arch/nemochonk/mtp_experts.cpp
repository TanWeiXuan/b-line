#include "mtp_experts.hpp"
#include "events.hpp"
#include <limits>

namespace xenithium::nemochonk {
namespace {
// Twice the E2M1 magnitudes in ascending code order, packed low to high.
// Multiplication by 0.5 is exact. Retain the sign bit even on zero.
inline float decode(unsigned code) {
  const unsigned magnitude = (0xc8643210u >> (4 * (code & 7))) & 15;
  return (code & 8 ? -0.5f : 0.5f) * float(magnitude);
}

template <bool Up, bool Activate = Up>
sycl::event project(sycl::queue &q, const uint8_t *stack, const int *ids, const float *input, float *output,
                    const int *map = nullptr, int rows = 1) {
  constexpr int n = Up ? 4096 : 768, k = Up ? 768 : 4096;
  constexpr int lanes = 16;
  // One SIMD16 subgroup per output row. The two planes are 16 positions
  // apart in GGML (not adjacent nibbles in logical input order).
  return q.parallel_for(sycl::nd_range<1>(rows * 10 * n * lanes, 128),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int index = it.get_group_linear_id() * 8 + sg.get_group_linear_id();
    const int route = index / n;
    unsigned expert = ids[route];
    if (expert >= 512) {
      if (!lane)
        output[index] = std::numeric_limits<float>::quiet_NaN();
      return;
    }
    if (map) {
      const int slot = map[expert];
      if (slot < 0)
        return;
      expert = slot;
    }
    auto x = input + (Up ? route / 10 : route) * k;
    auto p = stack + (expert * n + index % n) * (k / 32 * 17);
    float acc = 0;
#pragma unroll 4
    for (int j = 0; j < k; j += 32, p += 17) {
      const unsigned pair = p[1 + lane];
      const float scale = sycl::bit_cast<float>(unsigned(p[0]) << 23);
      float v = sycl::fma(decode(pair), x[j + lane], decode(pair >> 4) * x[j + lane + 16]);
      acc = sycl::fma(v, scale, acc);
    }
    for (int offset = 8; offset > 0; offset /= 2)
      acc += sycl::permute_group_by_xor(sg, acc, offset);
    if (!lane) {
      if constexpr (Activate) {
        float v = acc <= 0.f ? 0.f : 16.f * sycl::tanh(acc * (1.f / 16.f));
        acc = v * v;
      }
      output[index] = acc;
    }
  });
}

// Compact prefill worklist. Do not launch the entire batch again for each
// weight slab. The lane mapping and XOR tree match the resident operator.
template <bool Up>
sycl::event staged_projection(sycl::queue &q, const uint8_t *stack, const StagedTile *tiles, int count,
                              const float *input, float *output) {
  constexpr int n = Up ? 4096 : 768, k = Up ? 768 : 4096, lanes = 16, m = StagedTile::width;
  return q.parallel_for(sycl::nd_range<1>(count * n * lanes, 128),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int index = it.get_group_linear_id() * 8 + sg.get_group_linear_id();
    const int tile = index / n, col = index % n;
    const auto &work = tiles[tile];
    auto p = stack + (work.slot * n + col) * (k / 32 * 17);
    float acc[m] = {};
    for (int j = 0; j < k; j += 32, p += 17) {
      const unsigned pair = p[1 + lane];
      const float lo = decode(pair), hi = decode(pair >> 4);
      const float scale = sycl::bit_cast<float>(unsigned(p[0]) << 23);
#pragma unroll
      for (int r = 0; r < m; ++r) {
        if (r < work.count) {
          const int row = Up ? work.routes[r] / 10 : tile * m + r;
          auto *x = input + row * k + j + lane;
          acc[r] = sycl::fma(sycl::fma(lo, x[0], hi * x[16]), scale, acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < m; ++r) {
      if (r < work.count) {
        float v = acc[r];
        for (int offset = 8; offset > 0; offset /= 2)
          v += sycl::permute_group_by_xor(sg, v, offset);
        if (!lane) {
          if constexpr (Up) {
            v = v <= 0.f ? 0.f : 16.f * sycl::tanh(v * (1.f / 16.f));
            v *= v;
          }
          output[(Up ? tile * m + r : work.routes[r]) * n + col] = v;
        }
      }
    }
  });
}
} // namespace
sycl::event MtpExperts::hot_raw(sycl::queue &q, const float *input, const int *ids, const int *map,
                                int rows, bool first) const {
  return first ? project<true, false>(q, up, ids, input, hidden, map, rows)
               : project<false>(q, down, ids, hidden, projected, map, rows);
}
void MtpExperts::project_hot(sycl::queue &q, const float *input, const int *ids, const int *map, int rows,
                             KernelTimes *events) const {
  auto first = project<true>(q, up, ids, input, hidden, map, rows);
  auto last = project<false>(q, down, ids, hidden, projected, map, rows);
  if (events) {
    events->add(first, "expert_hot_up");
    events->add(last, "expert_hot_down");
  }
}
void MtpExperts::staged(sycl::queue &q, const float *input, const StagedTile *tiles, int count,
                        KernelTimes *events) const {
  auto a = staged_projection<true>(q, up, tiles, count, input, hidden);
  auto b = staged_projection<false>(q, down, tiles, count, hidden, projected);
  if (events) {
    events->add(a, "expert_stage_up");
    events->add(b, "expert_stage_down");
  }
}
void MtpExperts::step(sycl::queue &q, const float *input, const int *ids, const float *weights, float *output,
                      KernelTimes *events) const {
  auto ev_up = project<true>(q, up, ids, input, hidden);
  if (events)
    events->add(ev_up, "expert_up");
  auto ev_down = project<false>(q, down, ids, hidden, projected);
  if (events)
    events->add(ev_down, "expert_down");
  auto *values = projected;
  auto ev_reduce = q.parallel_for(sycl::range<1>(768), [=](sycl::id<1> j) {
    float sum = 0;
    for (int r = 0; r < 10; ++r)
      sum = sycl::fma(weights[r], values[r * 768 + j], sum);
    output[j] = sum;
  });
  if (events)
    events->add(ev_reduce, "expert_reduce");
}
} // namespace xenithium::nemochonk
