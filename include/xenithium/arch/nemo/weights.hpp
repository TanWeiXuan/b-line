// Xenithium · nemo arch: reading the Mistral consolidated checkpoint and its MXFP4 experts.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// What the checkpoint holds (safetensors headers, 4 shards):
//   - dense / attention / shared / router weights: BF16 (a few F32 vectors: router_biases).
//   - routed experts: MXFP4, packed as two tensors per (expert, projection):
//       experts.{e}.w1.weight       U8 [hidden, latent/2]   element 2i in the low nibble, 2i+1 in the high
//       experts.{e}.w1.weight_scale U8 [hidden, latent/32]  one E8M0 biased exponent per 32 elements
//     (w2 is [latent, hidden/2] / [latent, hidden/32]).  The same layout and E2M1 code table
//     llama.cpp's block_mxfp4 uses, so the dequant per element is exact.
//   - *.qscale_weight tensors: the FP8 serving scales of the projections. The BF16 weight is
//     the ground truth llama.cpp loads (its BF16 converter drops the scales), so this port
//     ignores them; they are the input of the M2 quant pack, not of the M1 forward.
#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/arch/nemo/config.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::nemo {

// A [rows, cols] BF16 matrix exactly as the checkpoint stores it (row-major). Kept as
// BF16 bits: half the RAM of a float copy, and the dot products round each weight the same
// way the reference's BF16 mul_mat does. With ModelOptions::q8_dense the loader replaces the
// bits by the dequantised Q8_0 values in `f32` (the reference GGUF's dense weight format).
struct Bf16Matrix {
  int rows = 0, cols = 0;
  std::vector<uint16_t> bits;
  std::vector<float> f32;          // non-empty: dequantised Q8_0 (q8_dense), used for the embedding rows
  std::vector<int8_t> q8;          // Q8_0 codes (q8_dense): the reference matmul's integer side
  std::vector<uint16_t> q8_scale;  // Q8_0 F16 block scales [rows][cols/32]
};

inline float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  __builtin_memcpy(&f, &u, sizeof f);
  return f;
}

// The OCP MX E2M1 code table, doubled (llama.cpp's kvalues_mxfp4 convention); the E8M0
// exponent decodes to half its biased power, so d * kvalue is the true value:
//   d = 2^(e-128) for e >= 2, 2^-127 for e == 1, 2^-128 for e == 0.
constexpr float kMxfp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float e8m0_to_f32(uint8_t e) {
  const uint32_t bits = e < 2 ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
  float f;
  __builtin_memcpy(&f, &bits, sizeof f);
  return f;
}

// Decode `cols` values of one MXFP4 row from its packed bytes and scale bytes.
void mxfp4_row(const uint8_t *packed, int cols, const uint8_t *scale, float *out);

// Everything the checkpoint catalog offers.
class CheckpointReader {
 public:
  explicit CheckpointReader(const std::string &dir);

  const model::Checkpoint &catalog() const { return ck_; }
  bool has(std::string_view name) const { return ck_.find(name) != nullptr; }
  const model::TensorInfo &info(std::string_view name) const { return ck_.at(name); }

  // Whole tensor, raw bytes as stored.
  std::vector<uint8_t> read_bytes(std::string_view name) const;
  // Whole tensor as float (BF16 or F32 source); throws on other dtypes.
  std::vector<float> read_f32(std::string_view name) const;
  // Whole BF16 tensor; throws when the source is not BF16.
  std::vector<uint16_t> read_bf16(std::string_view name) const;
  // Read `bytes` at `offset` inside a tensor (for the experts: never load all 48 GB).
  void pread(std::string_view name, uint64_t offset, size_t bytes, void *dst) const;

 private:
  int shard_fd(uint32_t shard) const;

  model::Checkpoint ck_;
  mutable std::vector<int> fds_;
};

// One routed expert's two MXFP4 projections, decoded to F32 on demand:
//   w1: [hidden, latent]  (up),  w2: [latent, hidden]  (down).
struct ExpertMxfp4 {
  int hidden = 0, latent = 0;
  std::vector<uint8_t> w1, w1_scale, w2, w2_scale;
  void read(const CheckpointReader &r, int hf_layer, int expert);
  // Reference-mode override: one file per MoE layer holding all experts in the original
  // checkpoint's packed layout (see tools/nemo-forward/ref_experts_from_gguf.py).
  void read_override(const std::string &path, int expert, int n_experts, int hidden, int latent);
  void dequant_w1(std::vector<float> &out) const;
  void dequant_w2(std::vector<float> &out) const;
};

// Check every tensor the M1 (dense-attention, text-only) forward reads: names, ranks,
// shapes, dtypes. Returns the human-readable problems (empty = the checkpoint fits this
// port). Does not read payload bytes beyond the headers.
std::vector<std::string> validate_checkpoint(const Config &cfg, const CheckpointReader &r);

}  // namespace xenithium::arch::nemo
