// Xenithium · pure-CPU decode tuning parsers and policy helpers for qwen38 (host-testable, no SYCL dependency).
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::qwen38 {

// Compiled default for Model::dec_by_owner(rows) on TP4 (matches model.hpp kDecOwnerMinRows).
inline constexpr int kDefaultDecOwnerMinRows = 6;
inline constexpr int kMinDecOwnerMinRows = 4;                  // kernels::kOwnerMinRows (every card owns >= 1 row)
inline constexpr int kMaxDecOwnerMinRows = kernels::kMaxRows + 1;  // 129 disables rows-by-owner up to 128-row steps

// Resolve DFlash2 drafter bf16 wire: unset / empty follows `decode_wire_bf16`, explicit "0" / "1" overrides.
inline bool resolve_dflash_wire_bf16(bool decode_wire_bf16, const char *env_val) {
  if (!env_val || env_val[0] == '\0') return decode_wire_bf16;
  const std::string_view sv(env_val);
  if (sv == "0") return false;
  if (sv == "1") return true;
  throw std::invalid_argument("XEN_DFLASH_WIRE_BF16=" + std::string(sv) + ": use 0 or 1 (unset follows --decode-wire)");
}

// Strict 0/1 parser for qwen38 decode env switches (nullptr / empty / "0" -> false; "1" -> true; else throws).
inline bool parse_dec_flag(const char *name, const char *value) {
  if (!value || value[0] == '\0' || std::string_view(value) == "0") return false;
  if (std::string_view(value) == "1") return true;
  throw std::invalid_argument(std::string(name) + "=" + value + ": use 0 (the default, also when empty) or 1");
}

// Parse XEN_DEC_OWNER_MIN_ROWS: unset/empty -> kDefaultDecOwnerMinRows (6); integer in [4, 129] (e.g. 12, 16).
inline int parse_dec_owner_min_rows(const char *value) {
  if (!value || value[0] == '\0') return kDefaultDecOwnerMinRows;
  if (value[0] < '0' || value[0] > '9')
    throw std::invalid_argument("XEN_DEC_OWNER_MIN_ROWS=" + std::string(value) + ": integer rows in " +
                                std::to_string(kMinDecOwnerMinRows) + ".." + std::to_string(kMaxDecOwnerMinRows));
  char *end = nullptr;
  const long long n = std::strtoll(value, &end, 10);
  if (end == value || *end != '\0' || n < kMinDecOwnerMinRows || n > kMaxDecOwnerMinRows)
    throw std::invalid_argument("XEN_DEC_OWNER_MIN_ROWS=" + std::string(value) + ": integer rows in " +
                                std::to_string(kMinDecOwnerMinRows) + ".." + std::to_string(kMaxDecOwnerMinRows));
  return static_cast<int>(n);
}

inline bool dec_by_owner_for(int cards, int rows, int min_rows) { return cards == 4 && rows >= min_rows; }

// XEN_DEC_SKIP_FINAL_RES_SHARE: safe to skip final 4-stream residual owner_share only when MTP drafter is absent.
inline bool should_skip_final_res_share(bool requested, bool has_mtp) { return requested && !has_mtp; }

// XEN_HC_PAIR_NORM: max decode rows where fused pair/quad all-reduce + HC combine+norm runs (32 items/WG:
// TP4 <= 16 rows = <= 512 HW threads keeps full co-residency with zero deadlock risk; TP2 <= 32 rows).
inline constexpr int kPairNormMaxRowsTp4 = 16;
inline constexpr int kPairNormMaxRowsTp2 = 32;
inline constexpr int hc_pair_norm_max_rows(int cards) { return cards == 4 ? kPairNormMaxRowsTp4 : kPairNormMaxRowsTp2; }

}  // namespace xenithium::arch::qwen38
