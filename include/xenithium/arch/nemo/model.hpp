// Xenithium · nemo arch: the host reference forward (width 3072, 40 blocks, wide residual).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// M1 scope, matching what llama.cpp PR #35028 implements for this architecture:
//   - text only (the vision tower is not loaded);
//   - the 8 full-attention layers run DENSE causal MQA over <= 2048 tokens (llama.cpp does
//     not implement the sparse indexer either: it clamps the context to dsa.topk and needs
//     dsa.fp8_kv_cache only for the sparse path).  The indexer weights and the 4-bit KV
//     cache are M2 work; the indexer's "full"/"off" sharing pattern is parsed and kept;
//   - the MTP layers are not run.
// Within that scope the arithmetic is the reference's: F32 activations and accumulation,
// BF16 weights rounded exactly as stored, MXFP4 experts decoded to their exact values,
// llama.cpp's F16 KV cache by default (ModelOptions::kv_f16), clamped squared ReLU
// relu(16*tanh(x/16))^2 for every FFN, NORMALIZED_SIGMOID routing with the bias added in
// score space, and the 3-Householder delta-product GDP recurrence.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/nemo/config.hpp"

namespace xenithium::arch::nemo {

struct ModelOptions {
  int threads = 0;            // 0 = hardware_concurrency
  bool kv_f16 = true;         // round K/V to F16, the reference's default KV cache
  bool preload_experts = false;  // keep the 48 GB of MXFP4 expert bytes in RAM
  int64_t max_context = 2048; // dense attention limit (== dsa.topk in the reference)
  // The reference GGUF of this model is not BF16: its dense matrices (attention, FFN, shared
  // and latent projections, embeddings, output) are Q8_0, its norms/biases F32 and the
  // retention diagonals F16, and only the routed experts keep MXFP4. q8_dense emulates that
  // Q8_0 from the original BF16 (ggml quantize_row_q8_0_ref: d=amax/127, q=roundf(x/d), F16
  // scale) and rounds the retention factors to F16, so a logit comparison against the
  // reference measures the ported arithmetic and not the weight format. Leave it off for the
  // BF16 path (the quality path; what the M2 pack is built from).
  bool q8_dense = false;
  // Reference-mode expert override: a directory with layers.<hf>.experts.bin files (see
  // tools/nemo-forward/ref_experts_from_gguf.py). When a layer has one, its routed experts
  // are read from there instead of the checkpoint. Used to compare against the reference
  // GGUF, whose routed experts for 7 MoE layers are re-encoded relative to the original.
  std::string expert_override_dir;
};

struct ModelStats {
  double load_seconds = 0.0;
  size_t dense_bytes = 0;   // non-expert weights resident (BF16/F32 stored)
  size_t expert_bytes = 0;  // MXFP4 expert bytes (always counted; resident when preloaded)
  int64_t parameters = 0;   // total checkpoint parameters the loader accounts for
  int blocks = 0, gdp_layers = 0, full_layers = 0, moe_layers = 0, dense_layers = 0;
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

  // Drop all sequence state (GDP recurrence/conv, KV cache, position).
  void reset();
  int position() const;

  // Token ids in, logits out. forward() returns the last token's logits; forward_all()
  // returns one [vocab] row per input token (teacher forcing), for logit comparison.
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

}  // namespace xenithium::arch::nemo
