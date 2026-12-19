#pragma once
#include <cstdlib>
#include <string_view>
#include <stdexcept>

namespace xenithium::nemochonk {
inline constexpr int kMaxRows = 128;

inline int configured_bin_rows() {
  const char *v = std::getenv("XEN_NEMO_BIN_ROWS");
  if (!v || std::string_view(v) == "4")
    return 4;
  if (std::string_view(v) == "8")
    return 8;
  if (std::string_view(v) == "16")
    return 16;
  throw std::invalid_argument("XEN_NEMO_BIN_ROWS must be 4, 8 or 16");
}

inline int configured_prefill_rows() {
  const char *value = std::getenv("XEN_NEMO_BATCH");
  if (!value)
    return 32;
  char *end = nullptr;
  const long n = std::strtol(value, &end, 10);
  if (*end || n < 1 || n > kMaxRows)
    throw std::invalid_argument("XEN_NEMO_BATCH must be 1..128");
  return static_cast<int>(n);
}
} // namespace xenithium::nemochonk
