// xenithium-ds41-m3: the DeepSeek-V4.1-Flash whole-model runner. --dry-run and --selftest never open a device; a real run is the device
// twin (m3_device.cpp), which is the only code in this tool that touches a card. Exit codes as m2: 0 pass, 1 a numerics miss (the hardware
// is clean), 2 usage, 3 refused, 4 the SLM is too small or the expert pool refused an in-place host read, 5 an error.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT, see NOTICE.
#include <cstdio>

#include "expert_pool.hpp"  // InPlaceForbidden (gap row 6b): the typed error the expert pool raises when --forbid-in-place is set
#include "m3_common.hpp"

int main(int argc, char **argv) {
  m3::Options o;
  std::string err;
  if (m3::parse_args(argc, argv, o, err) != 0) {
    if (!err.empty()) std::fprintf(stderr, "xenithium-ds41-m3: %s\n", err.c_str());
    std::fputs(m3::usage_text().c_str(), stderr);
    return 2;
  }
  try {
    if (o.selftest) return m3::selftest();
    if (o.dry_run) return m3::dry_run(o);
    // ---- a real run: every refusal happens here, before anything can open a card -----------------------------------------------------------------
    const m3::Guard g = m3::guard_env(o);
    if (!g.ok) {
      std::fprintf(stderr, "xenithium-ds41-m3: REFUSED, no device was opened: %s\n", g.why.c_str());
      return 3;
    }
    const std::string root = m3::ds_work_root();
    if (!m3::under_root(o.out_dir, root)) {
      std::fprintf(stderr, "xenithium-ds41-m3: REFUSED, no device was opened: --out %s is not under %s (DS_WORK); the root disk is 90 %% full and a run "
                           "writes the report, the logits and the taps there\n",
                   o.out_dir.c_str(), root.c_str());
      return 3;
    }
    return m3::run_device(o);
  } catch (const xenithium::arch::ds41::InPlaceForbidden &e) {
    // The pool refused to read host RAM in place: the card cannot serve this window, so 4, not 5 (same family as the SLM stop).
    // e.layer() / e.expert() / e.free_slots() / e.slots() carry the numbers; no card work was done.
    std::fprintf(stderr, "xenithium-ds41-m3: %s\n", e.what());
    std::fprintf(stderr, "xenithium-ds41-m3: exit 4, in-place host read forbidden (layer %d expert %d, %lld free slots of %lld); no card work was done\n",
                 e.layer(), e.expert(), static_cast<long long>(e.free_slots()), static_cast<long long>(e.slots()));
    return 4;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "xenithium-ds41-m3: %s\n", e.what());
    return 5;
  }
}
