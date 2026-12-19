// Xenithium · muse arch: the B70 (SYCL) forward of Muse-Glimmer-1.5-30B, text only, from the B-Line
// `muse-text-w4g32` pack (dense W4 ct_zp g32 asymmetric weights). See gpu_kernels.hpp for the arithmetic.
// Changed in 2026 by nxtlvltech: new file for the GPU path (not upstream; see NOTICE, CHANGES.md).
//
// Scope (M2 first pass): one Arc Pro B70, one sequence, F32 activations and F32 KV, greedy decode; the
// prompt runs as one causal chunk (prefill_chunk rows per launch: the W4 GEMV keeps one weight read per 16
// rows). The vision encoder, the DFlash-2 drafter and server/serving integration are not here.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/muse/config.hpp"

namespace xenithium::arch::muse {

struct GpuOptions {
  int64_t max_context = 8192;  // KV rows: the 13 global layers hold max_context rows, the 39 local layers a 2048 ring
  int prefill_chunk = 64;      // prompt rows per causal chunk (1 = token-at-a-time)
  bool quiet = false;
};

struct GpuStats {
  double load_seconds = 0.0;
  size_t weight_bytes = 0;  // resident weight bytes on the card
  size_t device_bytes = 0;  // all device allocations (weights + KV + scratch)
  int64_t kv_bytes = 0;
  int64_t parameters = 0;
  int layers = 0, local_layers = 0, global_layers = 0;
  std::string format;
};

class GpuModel {
 public:
  static GpuModel open(const std::string &model_dir, const GpuOptions &opts = {});
  ~GpuModel();
  GpuModel(GpuModel &&) noexcept;
  GpuModel &operator=(GpuModel &&) noexcept;
  GpuModel(const GpuModel &) = delete;
  GpuModel &operator=(const GpuModel &) = delete;

  const Config &config() const;
  const GpuStats &stats() const;

  // Drop the sequence state (KV cache contents are overwritten before they are read again; position -> 0).
  void reset();
  int64_t position() const;

  // Feed `tokens` through the cached forward; returns one full-vocab logits row per token (softcap applied).
  // Prompt tokens are processed in causal chunks of prefill_chunk rows; a single token is the decode path.
  std::vector<std::vector<float>> forward(const std::vector<int32_t> &tokens);
  static int32_t argmax(const std::vector<float> &logits);

  // Host-only check of the pack's tensor names, shapes and dtypes against the graph (no device needed).
  static std::vector<std::string> validate(const std::string &model_dir);

 private:
  struct Impl;
  explicit GpuModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::muse
