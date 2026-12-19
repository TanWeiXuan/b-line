#pragma once
#include "layer.hpp"
#include "mtp_experts.hpp"
#include <algorithm>
#include <array>
#include <optional>

namespace xenithium::nemochonk {
// One bounded pair of slabs per physical pipeline stage, shared across CPU
// layers. Keep original GGML E2M1 groups. Only router IDs leave the card.
template <int slots, int experts> struct StagingSlabs {
  static_assert(slots > 0 && experts > 0 && experts <= 512);
  static constexpr size_t bytes = MtpExperts::stack_bytes / 512;
  static constexpr size_t scratch(int rows) {
    return 2 * (2 * slots * bytes + 512 * sizeof(int)) + rows * MtpExperts::scratch_bytes;
  }
  struct Slab {
    uint8_t *up, *down;
    int *map;
    std::array<int, 512> host;
    std::optional<sycl::event> uploaded, consumed;
  };
  Layer storage;
  sycl::queue copy;
  Slab slabs[2];
  float *hidden, *values;

  StagingSlabs(sycl::queue &q, int capacity)
      : storage(q, -1, 0), copy(q.get_context(), q.get_device(), sycl::property::queue::in_order{}) {
    for (auto &s : slabs) {
      s.up = storage.alloc<uint8_t>(slots * bytes);
      s.down = storage.alloc<uint8_t>(slots * bytes);
      s.map = storage.alloc<int>(512);
    }
    hidden = storage.alloc<float>(capacity * 10 * 4096);
    values = storage.alloc<float>(capacity * 10 * 768);
  }
  ~StagingSlabs() {
    copy.wait();
    storage.q.wait();
  }

  void run(Layer &l, const int *ids, int *host_ids, const float *input, const float *weights, float *out, int rows) {
    auto stack = [&](const char *name) {
      const auto &t = l.tensors.at(name);
      if (t.bytes != bytes * experts || t.experts != experts)
        throw std::logic_error("invalid prefill MXFP4 stack");
      return static_cast<const uint8_t *>(t.data);
    };
    const auto *up = stack("ffn_up_exps.weight"), *down = stack("ffn_down_exps.weight");
    auto &q = l.q;
    q.memcpy(host_ids, ids, rows * 10 * sizeof(int)).wait_and_throw();
    std::array<bool, 512> selected{};
    for (int i = 0; i < rows * 10; ++i) {
      if (unsigned(host_ids[i]) >= experts)
        throw std::runtime_error("invalid staged expert ID");
      selected[host_ids[i]] = true;
    }
    std::array<int, 512> order;
    int count = 0;
    for (int i = 0; i < 512; ++i)
      if (selected[i])
        order[count++] = i;
    for (int first = 0; first < count; first += slots) {
      auto &s = slabs[(first / slots) % 2];
      // Host and device maps have different lifetimes. Only the copy
      // queue waits for the previous consumer of this weight slab.
      if (s.uploaded)
        s.uploaded->wait_and_throw();
      if (s.consumed)
        copy.ext_oneapi_submit_barrier({*s.consumed});
      s.host.fill(-1);
      const int n = std::min(slots, count - first);
      for (int i = 0; i < n; ++i)
        s.host[order[first + i]] = i;
      for (int i = 0, end; i < n; i = end) {
        const int id = order[first + i];
        end = i + 1;
        while (end < n && order[first + end] == id + end - i)
          ++end;
        copy.memcpy(s.up + i * bytes, up + id * bytes, (end - i) * bytes);
        copy.memcpy(s.down + i * bytes, down + id * bytes, (end - i) * bytes);
      }
      s.uploaded = copy.memcpy(s.map, s.host.data(), s.host.size() * sizeof(int));
      q.ext_oneapi_submit_barrier({*s.uploaded});
      MtpExperts{s.up, s.down, hidden, values}.project_hot(q, input, ids, s.map, rows, l.events);
      s.consumed = q.ext_oneapi_submit_barrier();
    }
    // Each route was written by exactly one wave. Reduce in router order.
    auto *projected = values;
    l.record(q.parallel_for(sycl::range<1>(rows * 768), [=](sycl::id<1> j) {
      float sum = 0;
      for (int r = 0; r < 10; ++r) {
        const int i = (j[0] / 768) * 10 + r;
        sum = sycl::fma(weights[i], projected[i * 768 + j[0] % 768], sum);
      }
      out[j] = sum;
    }), "expert_stage_reduce");
  }
};
using PrefillStage = StagingSlabs<64, 512>;
} // namespace xenithium::nemochonk
