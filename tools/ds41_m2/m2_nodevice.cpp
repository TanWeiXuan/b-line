// Xenithium · ds41 M2 runner: the host-only build's stand-ins for the device part. This binary has no SYCL and no Level Zero in it at all.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <cstdio>

#include "m2_common.hpp"

namespace m2 {
bool device_build() { return false; }
size_t core_slm_bytes() { return 0; }
int run_device(const Options &) {
  std::fprintf(stderr, "xenithium-ds41-m2: this is the host-only build (no device code). Use the SYCL build for a GPU run; --dry-run and --selftest work here.\n");
  return 3;
}
}  // namespace m2
