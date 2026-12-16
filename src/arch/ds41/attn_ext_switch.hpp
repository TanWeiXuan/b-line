// Xenithium · ds41 (c754): the switch of the DPAS split-K MLA decode attention (src/kernels/ds41/attn_core_mla.cpp). Plain host code (no SYCL).
// XEN_DS41_EXT_ATTN: default OFF; only "1" turns it on. On (TP4 with exactly 16 heads per card): decode (R = 1), verify (R <= 16) and the DSpark drafter blocks run
// attn_core_mla instead of the core kernels; NOT bit-identical (DPAS summation order, 16-key tiles): the gate is the full-model KL / top-1 run (c754).
#pragma once

#include <cstdlib>
#include <string>

namespace xenithium::ds41::ext_attn {

inline bool enabled() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_DS41_EXT_ATTN");
    return e && std::string(e) == "1";
  }();
  return on;
}

}  // namespace xenithium::ds41::ext_attn
