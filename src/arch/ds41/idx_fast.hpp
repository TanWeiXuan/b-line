// Xenithium · ds41: the switch of the c509 fast indexer (src/kernels/ds41/attn_index_fast.cpp, host twins in
// src/arch/ds41/attn_index_fast_cpu.cpp). Plain host code (no SYCL): the forward (src/arch/ds41/forward.cpp), the scratch
// sizing (src/arch/ds41/runtime_plan.cpp) and the host gate (tests/ds41_indexer_fast.cpp) all read it.
//
// XEN_DS41_IDX_FAST: default ON — unset / "" / anything but "0" runs the fast kernels; "0" keeps the old kernels
// (attn_idx_score / attn_idx_select / attn_idx_block_select) for A/B. The fast path is bit-identical to the old one
// (host gate tests/ds41_indexer_fast.cpp, c509 shapes); "not proven on a card" until a B70 window runs it.
//
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdlib>
#include <string>

namespace xenithium::ds41::idx_fast {

// XEN_DS41_IDX_FAST: unset / "" = on (default), "0" = off (old kernels), anything else = on.
inline bool enabled() {
  const char *e = std::getenv("XEN_DS41_IDX_FAST");
  return !(e && *e && std::string(e) == "0");
}

}  // namespace xenithium::ds41::idx_fast