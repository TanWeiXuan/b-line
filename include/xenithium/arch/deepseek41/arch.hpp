// Xenithium · arch module "deepseek41" registry entry (see config.hpp for the model). Host only in M1.
#pragma once

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::deepseek41 {

inline constexpr const char *kId = "deepseek41";

// Tensors the released checkpoint names that the text engine does not serve: vision tower, aligner, image delimiters.
bool is_vision_tensor(std::string_view name);

model::ArchEntry entry();

}  // namespace xenithium::arch::deepseek41
