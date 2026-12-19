// Xenithium · nemo arch: the Mistral-format params.json of a hybrid GDP / sparse-MQA MoE model.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// The checkpoint is Mistral's own layout (params.json + consolidated-*.safetensors), not a
// config.json: the shape of the model is a 72-character pattern of sublayers, and every
// weight name is a sublayer index into that pattern. Sub-layer symbols:
//   mixer  'M' = GDP linear attention, '*' = full (sparse MQA) attention
//   FFN    '-' = dense clamped-ReLU2 MLP, 'E' = latent shortcut MoE
// A block is one mixer and at most one FFN. Two naming quirks the checkpoint keeps:
//   - a dense FFN owns the sublayer index after its mixer ('-'), while a MoE FFN's tensors
//     live at the mixer's own index ('E' itself has no tensors);
//   - the 72 pattern positions collapse to 40 block ids, which are what GGUF/llama.cpp use.
// This module keeps the checkpoint's 72 sublayer indices (hf_*) and derives the block list.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::arch::nemo {

enum class Mixer : uint8_t { gdp, full };
enum class Ffn : uint8_t { none, dense, moe };

// One decoder block: a mixer and (optionally) the FFN that follows it.
struct Block {
  Mixer mixer = Mixer::gdp;
  Ffn ffn = Ffn::none;
  int hf_mixer = -1;  // sublayer index of the mixer's tensors (attention.*, attention_norm, attention_connection)
  int hf_ffn = -1;    // sublayer index of the FFN's tensors (-1 for none; == hf_mixer for a MoE FFN)
};

struct Gdp {
  int qk_heads = 24;      // n_qk_heads == n_v_heads
  int v_heads = 24;
  int qk_dim = 128;       // qk_head_dim
  int v_dim = 64;         // v_head_dim
  int conv_kernel = 4;
  int householder = 3;    // num_householder: the number of rank-1 updates per token
};

struct Dsa {
  int topk = 2048;
  int heads = 4;
  int head_dim = 128;
  double norm_eps = 1e-6;
  bool fp8_indexer = true;
  bool fp8_kv_cache = true;
  std::vector<std::string> sharing;  // per sublayer: full | shared | off
};

struct Moe {
  int experts = 512;
  int topk = 10;
  int hidden = 4096;       // expert_hidden_dim
  int shared = 1;          // num_shared_experts (each of expert_hidden_dim, so shared width is shared*hidden)
  int latent = 768;        // expert_latent_dim
  double routed_scale = 3.16;
  bool norm_topk = true;   // NORMALIZED_SIGMOID: top-k weights / sum, then * routed_scale
  bool bias_on_logits = false;  // router_bias_space "logit" (true) or "score" (false)
  bool use_bias = true;
  bool shortcut = true;    // shortcut_moe_pos1
};

struct Config {
  int dim = 3072;
  int n_sublayers = 72;   // n_layers: the pattern length
  int head_dim = 256;
  int n_heads = 16;
  int n_kv_heads = 1;     // MQA: every full-attention layer has one KV head
  int vocab = 262144;
  int dense_ffn = 12288;  // hidden_dim
  int n_streams = 3;      // wide_residual.num_residuals
  double norm_eps = 1e-5; // rms_norm_eps (norms, engine)
  double max_forget = 0.1;
  double clamp_scale = 16.0;  // squared_relu_tanh_clamp_scale
  bool tied_embeddings = false;
  bool unemb_logits_fp32 = true;
  Gdp gdp;
  Dsa dsa;
  Moe moe;
  std::vector<Block> blocks;  // 40 decoder blocks
  int n_gdp = 0, n_full = 0, n_moe = 0, n_dense = 0;

  // Parse params.json (the Mistral format). Throws std::runtime_error("nemo config: ...") on
  // anything this port does not support, so a checkpoint that differs fails at open, not at step 3.
  static Config parse(const std::string &params_json_text);
  static Config load(const std::string &model_dir);
};

}  // namespace xenithium::arch::nemo
