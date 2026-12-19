// NemoChonk Nano: the routed latent branch only (dense projections, shared FFN,
// router and post-aggregation RMS norm belong to the surrounding block).
#pragma once

#include <memory>
#include <string>
#include <sycl/sycl.hpp>

namespace xenithium::nemochonk {

class KernelTimes;
struct StageScratch;
struct Experts {
  // Load both 512-expert stacks from signed g128 .i4 files, verifying their
  // SHA-256 digests during upload. The queue must be in order.
  Experts(sycl::queue &q, const std::string &up_path, const std::string &down_path, const std::string &up_sha256,
          const std::string &down_sha256, sycl::queue *peer = nullptr, bool whole = false,
          StageScratch *pool = nullptr, StageScratch *peer_pool = nullptr, bool switch_ep = false);
  // Pair layers on opposite devices. Exchange the upper 256 experts in
  // bounded tiles. Repeating the exchange restores both contiguous stacks.
  static constexpr size_t exchange_tile = 16 * 1024 * 1024;
  void exchange(Experts &other, sycl::queue &left, sycl::queue &right, uint8_t *tmp_left, uint8_t *tmp_right);
  ~Experts();
  Experts(const Experts &) = delete;
  Experts &operator=(const Experts &) = delete;

  // One to the configured row capacity. All arguments are device-accessible USM on the same queue.
  // ids[10] are indices in [0,512). weights[10] already include the router's
  // normalization and routed scale. latent[768] and out[768] may alias.
  void step(const float *latent, const int *ids, const float *weights, float *out, int rows = 1,
            KernelTimes *events = nullptr, KernelTimes *peer_events = nullptr, bool prefill = false);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_, peer_;
  bool whole_, switch_ep_;
};

} // namespace xenithium::nemochonk
