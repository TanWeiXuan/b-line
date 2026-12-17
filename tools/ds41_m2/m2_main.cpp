// xenithium-ds41-m2: the M2 window runner. ONE card, layers 0 and 2 + head of the converted DeepSeek-V4.1-Flash, golden prompts, every tap
// the forward emits compared with the torch golden, a PASS/FAIL table. --dry-run / --selftest never open a device.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT, see NOTICE.
#include <cstdio>

#include "m2_common.hpp"
#include "expert_pool.hpp"  // InPlaceForbidden (gap row 6b): the typed error the expert pool raises when DS41_FORBID_IN_PLACE=1

int main(int argc, char **argv) {
  m2::Options o;
  std::string err;
  if (m2::parse_args(argc, argv, o, err) != 0) {
    if (!err.empty()) std::fprintf(stderr, "xenithium-ds41-m2: %s\n", err.c_str());
    std::fputs(m2::usage_text().c_str(), stderr);
    return 2;
  }
  try {
    if (o.selftest) return m2::selftest();
    if (o.dry_run) return m2::dry_run(o);
    return m2::run_device(o);
  } catch (const xenithium::arch::ds41::InPlaceForbidden &e) {
    // The pool refused to read host RAM in place: the first card windows must evict or stop, never degrade into a PCIe read. Same family as the
    // SLM stop above (m2_device.cpp): the card cannot serve this window, so 4, not 5. e.layer() / e.expert() / e.free_slots() carry the numbers.
    std::fprintf(stderr, "xenithium-ds41-m2: %s\n", e.what());
    std::fprintf(stderr, "xenithium-ds41-m2: exit 4, in-place host read forbidden (layer %d expert %d, %lld free slots of %lld); no card work was done\n",
                 e.layer(), e.expert(), static_cast<long long>(e.free_slots()), static_cast<long long>(e.slots()));
    return 4;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "xenithium-ds41-m2: %s\n", e.what());
    return 5;
  }
}
