// Xenithium · muse arch: the host forward of Muse-Glimmer-1.5-30B (M1 / CPU preview).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// Scope, matching the text-only reference graph (HF transformers `MuseGlimmerForConditionalGeneration` and
// llama.cpp `src/models/muse-glimmer.cpp`):
//   - text only: the ViT-G/14 perception encoder, image/video tokens and the DFlash-2 drafter are not run;
//   - dense causal transformer: 52 layers, [Local, Local, Local, Global] x 13; local layers use a 2048-token
//     sliding window and RoPE (theta 500000), the 13 global layers are full causal and NoPE;
//   - gated GQA attention (32 Q / 2 KV heads, head_dim 128): per-head scaleless RMSNorm on Q (scaled by
//     qk_scale_factor 3.87) and K, sigmoid(gate_proj(h)) applied to the attention output before o_proj;
//   - SwiGLU FFN; CenteredRMSNorm (1 + weight) around attention and FFN, eps 1e-5 / 1e-8; a weight-less
//     RMSNorm on the embeddings; final RMSNorm; lm_head scaled by output_multiplier then tanh-softcapped at 20;
//   - F32 arithmetic over the checkpoint's trained BF16 values (the INT4 checkpoint is dequantized with the
//     spec's (q + offset) * scale -> BF16), F32 KV cache, greedy decode only.
// Not in M1: the INT4 serving recipe (dynamic per-token symmetric INT8 activations, INT4 group-32 global KV),
// sampling, batching, a paged KV cache, vision. The trained 4-bit weights are exact; those serving choices
// trade a little quality for speed and belong to the device port.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/muse/config.hpp"

namespace xenithium::arch::muse {

struct ModelOptions {
  int threads = 0;              // 0 = hardware_concurrency
  int64_t max_context = 8192;   // KV rows for the 13 global layers (local layers cap at sliding_window)
};

struct ModelStats {
  double load_seconds = 0.0;
  size_t weight_bytes = 0;
  int64_t parameters = 0;
  std::string format;  // "int4" | "bf16"
  int layers = 0, local_layers = 0, global_layers = 0;
  int64_t kv_bytes = 0;
};

class Model {
 public:
  static Model open(const std::string &model_dir, const ModelOptions &opts = {});
  ~Model();
  Model(Model &&) noexcept;
  Model &operator=(Model &&) noexcept;
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  const Config &config() const;
  const ModelOptions &options() const;
  const ModelStats &stats() const;

  // Drop all sequence state (KV cache, position).
  void reset();
  int64_t position() const;

  // Feed `tokens` through the cached forward. forward() returns the last token's logits; forward_all()
  // returns one [vocab] row per token (teacher forcing), for logit comparison.
  std::vector<float> forward(const std::vector<int32_t> &tokens);
  std::vector<std::vector<float>> forward_all(const std::vector<int32_t> &tokens);

  static int32_t argmax(const std::vector<float> &logits);

  // Validate the checkpoint directory against this port (names, shapes, dtypes).
  static std::vector<std::string> validate(const std::string &model_dir);

 private:
  struct Impl;
  explicit Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::muse
