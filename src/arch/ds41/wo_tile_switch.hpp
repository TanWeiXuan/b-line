// Xenithium · ds41 (c731): the switch of the tile-contiguous wo_a / wo_b decode kernels (src/kernels/ds41/wo_tile.cpp). Plain host code (no SYCL).
// XEN_DS41_WO_TILE: default OFF; only "1" turns it on. On: load-time repack of attn.wo_a / attn.wo_b (fp8 + scales) and decode calls (rows <= 8) go
// through wo_tile_gemv; output bit identical to the default kernels (MEASURED one card, real layers 0-3, R = 1,2,3,4,8). Read once per process.
#pragma once

#include <cstdlib>
#include <string>

namespace xenithium::ds41::wo_tile {

inline bool enabled() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_DS41_WO_TILE");
    return e && std::string(e) == "1";
  }();
  return on;
}

// c786: XEN_DS41_WO_TILE_MAXROWS = 8 limits one wo_tile launch to 8 rows (the pre-c757 split: a 9th row costs a second pass over the weights); any other value / unset = 16 (default).
inline int max_rows() {
  static const int n = [] {
    const char *e = std::getenv("XEN_DS41_WO_TILE_MAXROWS");
    return (e && std::string(e) == "8") ? 8 : 16;
  }();
  return n;
}

}  // namespace xenithium::ds41::wo_tile
