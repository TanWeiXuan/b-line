// Xenithium · ds41: the ONE switch of the V8 XF4 routed-expert layout (c499 RESULT-TUNED.md; measured faster on a B70, bit-identical).
// XEN_DS41_XF4_V8=1 (default OFF; "1" exactly; DS41_XF4_V8=1 is accepted too) flips three things together, read once per process:
//   (1) the slot layout: repack_expert_xf4 / slice_expert_slot write the e8m0 scales re-laid [k/128][n][4 sub-blocks] (= [k/128][n/16][lane 16][4]),
//       same bytes permuted, same slot size;
//   (2) the GPU kernels: moe_gate_up / moe_down use xf4_col_groups_v8 (one aligned uint32 scale read per lane per 128-k group);
//   (3) the CPU expert kernel (cpu_experts.cpp) reads the same re-laid scales.
// Plain host code (no SYCL). Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace xenithium::ds41::xf4_v8 {

inline bool env_on() {
  const char *e = std::getenv("XEN_DS41_XF4_V8");
  if (!e || !*e) e = std::getenv("DS41_XF4_V8");
  return e && e[0] == '1' && e[1] == '\0';
}

// Read the environment once per process.
inline bool enabled() {
  static const bool on = env_on();
  return on;
}

// v8 < 0: the process switch; 0 / 1: forced (tests).
inline bool resolve(int v8) { return v8 < 0 ? enabled() : v8 != 0; }

// The re-layout of one matrix's e8m0 scales: n columns x `groups` 128-k groups of four 32-k sub-blocks.
// [g][sb][n] -> [g][col][sb]; in memory [k/128][n/16][lane][4] since col = tile * 16 + lane. A pure byte permutation (same size).
inline void relayout(const uint8_t *in, uint8_t *out, int64_t n, int64_t groups) {
  for (int64_t g = 0; g < groups; ++g)
    for (int64_t col = 0; col < n; ++col)
      for (int64_t sb = 0; sb < 4; ++sb) out[(g * n + col) * 4 + sb] = in[(g * 4 + sb) * n + col];
}
inline void relayout_inverse(const uint8_t *in, uint8_t *out, int64_t n, int64_t groups) {
  for (int64_t g = 0; g < groups; ++g)
    for (int64_t col = 0; col < n; ++col)
      for (int64_t sb = 0; sb < 4; ++sb) out[(g * 4 + sb) * n + col] = in[(g * n + col) * 4 + sb];
}

}  // namespace xenithium::ds41::xf4_v8
