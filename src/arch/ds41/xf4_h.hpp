// Xenithium · ds41: the switch of the fp16-decode XF4 routed-expert column (xf4_col_groups_h / xf4_col2_groups_h in src/kernels/ds41/moe_body.hpp).
// XEN_DS41_XF4_H=1 (default OFF; "1" exactly), read once per process. It needs the V8 scale layout (XEN_DS41_XF4_V8=1); without V8 it stays off.
// When on it wins over V8 / fast in moe_gate_up / moe_down / the grouped kernels (runtime branch inside the same kernels). Same bits as V8.
// Plain host code (no SYCL). Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdlib>

#include "xf4_v8.hpp"

namespace xenithium::ds41::xf4_h {

inline bool env_on() {
  const char *e = std::getenv("XEN_DS41_XF4_H");
  return e && e[0] == '1' && e[1] == '\0';
}

inline bool enabled() {
  static const bool on = env_on() && xenithium::ds41::xf4_v8::enabled();
  return on;
}

}  // namespace xenithium::ds41::xf4_h
