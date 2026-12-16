// Xenithium · ds41: the switch of the XF4 fast routed-expert kernels (xf4_col_groups_fast in src/kernels/ds41/moe_body.hpp, used by
// moe_gate_up / moe_down in src/kernels/ds41/moe.cpp). Plain host code (no SYCL).
//
// XEN_DS41_MOE_FAST: default OFF (c542 card result): "1" runs the fast column, anything else keeps xf4_col_groups. The fast column is
// bit-identical to the old one (host gate tests/ds41_moe_fast_test.cpp; card: same greedy ids, decode-vs-prefill bit-identical) but SLOWER
// on a B70: 4 cards gate/up 16.7 -> 19.6 ms and down 6.1 -> 7.4 ms a token (run-20261211T010100Z-c542-moef-m3c vs ...004730Z-c542-exp-m3c).
//
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdlib>
#include <string>

namespace xenithium::ds41::moe_fast {

// Read the environment once per process.
inline bool enabled() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_DS41_MOE_FAST");
    return e && *e && std::string(e) == "1";
  }();
  return on;
}

}  // namespace xenithium::ds41::moe_fast
