// Xenithium · deepseek41: tensor names and the expected-tensor plan (what the released checkpoint holds, per layer role).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/model/dtype.hpp"

namespace xenithium::arch::deepseek41 {

struct TensorSpec {
  std::string name;
  model::DType dtype = model::DType::unknown;  // unknown = not checked (external tensors)
  std::vector<int64_t> shape;
  bool external = false;  // not in the shards on disk (Engram, shards 47-48)
};

// "layers.L." for a backbone layer, "mtp.I." for MTP layer L = layers + I
std::string layer_prefix(const Config &c, int layer);

// Every tensor a layer holds, without the routed experts (those are expert_tensors).
std::vector<TensorSpec> layer_tensors(const Config &c, const std::vector<LayerRole> &roles, int layer);
// One routed expert's six tensors: w1, w3 (I8 fp4 [inter, D/2] + E8M0 [inter, D/32]) and w2.
std::vector<TensorSpec> expert_tensors(const Config &c, int layer, int expert);
// embed, head, norm and the MTP top-level tensors (main_proj, main_norm, norm, markov / confidence heads).
std::vector<TensorSpec> top_tensors(const Config &c);
// Engram's tensors per engram layer: not on disk as safetensors here (shards 47-48), shapes from the config only.
std::vector<TensorSpec> engram_tensors(const Config &c);

// Everything the engine loads (no vision), in order; experts included. ~96 thousand entries for the full model.
std::vector<TensorSpec> all_tensors(const Config &c, bool with_experts = true);

}  // namespace xenithium::arch::deepseek41
