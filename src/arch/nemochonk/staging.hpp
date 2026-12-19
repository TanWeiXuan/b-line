#pragma once
#include "layer.hpp"
#include "prefill_trace.hpp"
#include "mtp_experts.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <optional>

namespace xenithium::nemochonk {
// One bounded pair of slabs per physical pipeline stage, shared across CPU
// layers. Keep original GGML E2M1 groups. Only router IDs leave the card.
template <int slots, int experts> struct StagingSlabs {
  static_assert(slots > 0 && experts > 0 && experts <= 512);
  static constexpr size_t bytes = MtpExperts::stack_bytes / 512;
  static constexpr int wave = 128; // at most 1024 hidden rows, regardless of routing skew
  static constexpr int max_tiles(int rows) { return rows * 10 / StagedTile::width + slots; }
  static constexpr size_t slab_bytes(int rows) {
    return 2 * slots * bytes + max_tiles(rows) * sizeof(StagedTile);
  }
  static constexpr size_t scratch(int rows) {
    return 2 * slab_bytes(rows) +
           (wave * StagedTile::width * 4096 + rows * 10 * 768) * sizeof(float);
  }
  struct Slab {
    uint8_t *device, *upload;
    std::vector<StagedTile> host;
    std::optional<sycl::event> uploaded, consumed;
  };
  int capacity;
  Layer storage;
  sycl::queue copy;
  Slab slabs[2];
  float *hidden, *values;

  StagingSlabs(sycl::queue &q, int capacity)
      : capacity(capacity), storage(q, -1, 0), copy(q.get_context(), q.get_device(), sycl::property::queue::in_order{}) {
    for (auto &s : slabs) {
      s.device = storage.alloc<uint8_t>(slab_bytes(capacity));
      s.upload = sycl::malloc_host<uint8_t>(slab_bytes(capacity), q);
      if (!s.upload)
        throw std::bad_alloc();
      storage.owned.push_back(s.upload);
      s.host.reserve(max_tiles(capacity));
    }
    hidden = storage.alloc<float>(wave * StagedTile::width * 4096);
    values = storage.alloc<float>(capacity * 10 * 768);
  }
  ~StagingSlabs() {
    copy.wait();
    storage.q.wait();
  }

  void run(Layer &l, const int *ids, int *host_ids, const float *input, const float *weights, float *out, int rows) {
    if (rows < 1 || rows > capacity || storage.q != l.q)
      throw std::invalid_argument("bad staged rows or queue");
    const auto start = prompt_trace ? PrefillTrace::Clock::now() : PrefillTrace::Clock::time_point{};
    auto stack = [&](const char *name) {
      const auto &t = l.tensors.at(name);
      if (t.bytes != bytes * experts || t.experts != experts)
        throw std::logic_error("invalid prefill MXFP4 stack");
      return static_cast<const uint8_t *>(t.data);
    };
    const auto *up = stack("ffn_up_exps.weight"), *down = stack("ffn_down_exps.weight");
    auto &q = l.q;
    q.memcpy(host_ids, ids, rows * 10 * sizeof(int)).wait_and_throw();
    // One pass builds stable linked lists without scanning every route
    // for every expert. Reverse insertion retains ascending route order.
    std::array<int, experts> head;
    head.fill(-1);
    std::vector<int> next(rows * 10);
    for (int i = rows * 10 - 1; i >= 0; --i) {
      if (unsigned(host_ids[i]) >= experts)
        throw std::runtime_error("invalid staged expert ID");
      next[i] = head[host_ids[i]];
      head[host_ids[i]] = i;
    }
    std::array<int, 512> order;
    int count = 0;
    for (int i = 0; i < experts; ++i)
      if (head[i] >= 0)
        order[count++] = i;
    for (int first = 0; first < count; first += slots) {
      auto &s = slabs[(first / slots) % 2];
      // Host and device worklists have different lifetimes. Only the copy
      // queue waits for the previous consumer of this weight slab.
      if (s.uploaded)
        s.uploaded->wait_and_throw();
      if (s.consumed)
        copy.ext_oneapi_submit_barrier({*s.consumed});
      s.host.clear();
      const int n = std::min(slots, count - first);
      for (int i = 0; i < n; ++i) {
        for (int j = head[order[first + i]]; j >= 0;) {
          StagedTile tile{i, 0, {}};
          while (j >= 0 && tile.count < StagedTile::width) {
            tile.routes[tile.count++] = j;
            j = next[j];
          }
          s.host.push_back(tile);
        }
      }
      // Never submit the mapped GGUF pages directly to the copy engine.
      // Pack only the live matrices and route tiles into one host USM
      // allocation. The upload event protects it until the DMA completes.
      static_assert(bytes % alignof(StagedTile) == 0);
      const size_t plane = n * bytes;
      for (int i = 0; i < n; ++i) {
        const int id = order[first + i];
        std::memcpy(s.upload + i * bytes, up + id * bytes, bytes);
        std::memcpy(s.upload + plane + i * bytes, down + id * bytes, bytes);
      }
      const size_t metadata = s.host.size() * sizeof(StagedTile);
      std::memcpy(s.upload + 2 * plane, s.host.data(), metadata);
      if (prompt_trace) {
        prompt_trace->uploads += n;
        prompt_trace->staged_bytes += 2 * plane + metadata;
      }
      s.uploaded = copy.memcpy(s.device, s.upload, 2 * plane + metadata);
      q.ext_oneapi_submit_barrier({*s.uploaded});
      const int length = static_cast<int>(s.host.size());
      auto *tiles = reinterpret_cast<const StagedTile *>(s.device + 2 * plane);
      MtpExperts device{s.device, s.device + plane, hidden, values};
      for (int j = 0; j < length; j += wave)
        device.staged(q, input, tiles + j, std::min(wave, length - j), l.events);
      s.consumed = q.ext_oneapi_submit_barrier();
    }
    if (prompt_trace) {
      if (prompt_trace->sync)
        q.wait_and_throw();
      prompt_trace->stage_ms += PrefillTrace::ms(start);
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
using PrefillStage = StagingSlabs<16, 512>;
} // namespace xenithium::nemochonk
