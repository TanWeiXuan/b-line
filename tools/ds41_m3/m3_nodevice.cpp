// Xenithium · ds41 M3 runner: the host-only build's stand-ins for the device part. This binary has no SYCL and no Level Zero in it at
// all: --dry-run and --selftest run from it, and a GPU mode refuses instead of half-running. Our port on Niluthon's Xenithium
// (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT.
#include <cstdio>
#include <string>

#if __has_include("m3_common.hpp")
#include "m3_common.hpp"  // the host sub-task's shared header (Options)
#define M3_HAVE_COMMON_HPP 1
#endif
#include "m3_device_iface.hpp"  // this sub-task's own header: the same interfaces the device build uses

namespace m3 {

bool device_build() { return false; }
size_t core_slm_bytes() { return 0; }

int run_device(const Options &o) {
  std::string err;
  const std::vector<StageCard> st = stage_order(o.pci, o.stages, err);
  if (st.empty()) {
    std::fprintf(stderr, "xenithium-ds41-m3: REFUSED, no device was opened: %s\n", err.c_str());
    return 3;
  }
  std::fprintf(stderr,
               "xenithium-ds41-m3: this is the host-only build (no device code): the stage order of --pci (%zu cards) was checked and "
               "nothing else. Use the SYCL build for a GPU run; --dry-run and --selftest work here.\n",
               st.size());
  return 3;
}

}  // namespace m3