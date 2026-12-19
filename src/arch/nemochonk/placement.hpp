#pragma once
#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace xenithium::nemochonk {

// Model-local names have already had the blk.N. prefix removed.
inline bool int8_projection(std::string_view key, bool bf16, int n, bool int8) {
  return int8 && bf16 && n % 16 == 0 && !key.starts_with("indexer.") && key.find("_shexp") == key.npos;
}

inline size_t dense_bytes(std::string_view key, bool bf16, int n, int experts, size_t bytes, bool int8) {
  if (experts > 1 || key == "token_embd.weight")
    return 0; // expert placement is accounted separately, embedding stays on the host
  return int8_projection(key, bf16, n, int8) ? bytes / 2 + n * sizeof(float) : bytes;
}

struct Placement {
  int gpu_blocks = 0;
  std::array<size_t, 2> hot{}, hot_scratch{};
  std::array<size_t, 2> dense{};
};

// Read and authenticate the same small indices as the loader, without mapping
// any weights or creating a device queue.
Placement plan_placement(const std::string &dir, const std::string &mtp);

} // namespace xenithium::nemochonk
