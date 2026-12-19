// Xenithium · muse arch: Muse-Glimmer-1.5-30B — config (dense causal transformer, gated GQA attention,
// [Local, Local, Local, Global] x 13, RoPE on the local layers only, SwiGLU FFN).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// M1 scope (host reference forward, the compatibility/CPU preview): text-only. The ViT-G/14 perception
// encoder (50 layers, ~1.8B), the image/video token paths, the DFlash-2 drafter and the trained INT4
// serving recipe (INT8 activations, INT4 group-32 global KV) are not run; the weights are dequantized
// to the trained BF16 values and the arithmetic is full-precision F32 (the "full-precision reference"
// weights, per the model card). See model.hpp for the exact graph.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::arch::muse {

struct Config {
  int hidden = 6656;
  int layers = 52;
  int heads = 32;
  int kv_heads = 2;
  int head_dim = 128;
  int intermediate = 19968;
  int vocab = 202048;
  int sliding_window = 2048;
  // One flag per layer: 1 = sliding-window attention (2048) with RoPE; 0 = global causal attention, no RoPE.
  // The checkpoint's `layer_types` / `layer_rope_theta` carry the same pattern ([L,L,L,G] x 13).
  std::vector<uint8_t> local;
  int n_local = 0, n_global = 0;
  float rope_theta = 500000.0f;
  float rms_eps = 1e-5f;       // input_layernorm / pre_feedforward_layernorm / qk_norm / embed_norm / final norm
  float post_norm_eps = 1e-8f; // post_attention_layernorm / post_feedforward_layernorm
  float qk_scale = 3.87f;      // Q <- per-head scaleless RMSNorm(Q) * qk_scale; K <- per-head scaleless RMSNorm(K)
  float logit_softcap = 20.0f; // logits = softcap * tanh(logits * output_multiplier / softcap)
  float output_multiplier = 0.19611613513818404f;
  int32_t bos_token_id = 200000, eos_token_id = 200001, pad_token_id = 200018;
  bool tied_embeddings = false;

  static Config load(const std::string &model_dir);
  static Config parse(const std::string &json_text);
};

}  // namespace xenithium::arch::muse
