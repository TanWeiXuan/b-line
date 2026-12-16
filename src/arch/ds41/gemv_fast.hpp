// Xenithium · ds41: the switch of the c542 GEMV kernels (src/kernels/ds41/gemv.cpp, host twin src/arch/ds41/gemv_twin.hpp). Plain host code (no SYCL).
//
// XEN_DS41_GEMV: default ON -- unset / "" / anything but "0" runs the sub-group GEMV kernels for gemm_bf16, gemm_bf16_grouped and the bf16 shared
// expert; "0" keeps the old one-work-group-per-output kernels for A/B. The new kernels fix the per-output summation order (see gemv_twin.hpp), so
// their result does not depend on `rows`; it differs from the old kernels' (reduce_over_group) in the last fp32 bits. "Not proven on a card" until a
// B70 window runs it. Read once per process.
//
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdlib>
#include <string>

namespace xenithium::ds41::gemv_fast {

inline bool enabled() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_DS41_GEMV");
    return !(e && *e && std::string(e) == "0");
  }();
  return on;
}

}  // namespace xenithium::ds41::gemv_fast
