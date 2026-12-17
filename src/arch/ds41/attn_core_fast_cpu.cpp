// Xenithium · ds41: the CPU path (host emulation) of the fast attention core kernels (src/kernels/ds41/attn_core_fast.cpp,
// phase code src/arch/ds41/attn_core_fast.hpp). Same phase order as the device code - each phase runs for li = 0 .. 255
// and then the next phase runs, which is what the device's "phase, group_barrier" does - so one host gate
// (tests/ds41_core_fast.cpp) can prove the fast core is bit-identical to the old core's CPU twin (attn_cpu.cpp core_cpu).
// Pure host C++ (no SYCL, no device), built -ffp-contract=off (sources.cmake): no fma contraction anywhere, so the
// mul-then-add order of the phases is the order the bits come from. Our port on Xenithium (Niluthon, Apache-2.0).
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "attn_args.hpp"
#include "attn_core_fast.hpp"

namespace xenithium::ds41::attn {

void core_fast_cpu(const CoreArgs &a) {
  auto L = std::make_unique<FastCoreSlm>();
  std::vector<FastCoreReg> R(kFWG);
  const int64_t per_wg_o = kHG * kD;
  for (int t = 0; t < a.tokens; ++t) {
    const TokDesc d = core_desc(a, t);
    const int T = core_tiles(d);
    for (int hg = 0; hg < a.hgroups; ++hg)
      for (int sp = 0; sp < a.nsplit; ++sp) {
        const int64_t g = (static_cast<int64_t>(t) * a.hgroups + hg) * a.nsplit + sp;
        const uint16_t *q = a.q + (static_cast<int64_t>(t) * a.hgroups + hg) * per_wg_o;
        for (int li = 0; li < kFWG; ++li) fast_core_init(*L, R[li], li, q);
        const int t0 = sp * T / a.nsplit, t1 = (sp + 1) * T / a.nsplit;
        for (int lt = t0; lt < t1; ++lt) {
          const int key0 = core_tile_key0(d, lt);
          // the kernel's order (attn_core_fast.cpp): the 64-key tile loaded once, then scores, the split softmax
          // (max / exp / ordered sum) and P V over the keys 0 .. 63
          for (int li = 0; li < kFWG; ++li) fast_core_load(*L, li, d, key0);
          for (int li = 0; li < kFWG; ++li) fast_core_scores(*L, li, a.scale);
          for (int li = 0; li < kFWG; ++li) fast_core_softmax_max(*L, li);
          for (int li = 0; li < kFWG; ++li) fast_core_softmax_exp(*L, li, a.round_p);
          for (int li = 0; li < kFWG; ++li) fast_core_softmax_sum(*L, li);
          for (int li = 0; li < kFWG; ++li) fast_core_pv(*L, R[li], li);
        }
        for (int li = 0; li < kFWG; ++li)
          fast_core_store(*L, R[li], li, a.part_o + g * per_wg_o, a.part_m + g * kHG, a.part_l + g * kHG);
      }
    if (a.part_only) continue;  // c715: token split, the merge runs over every card's partials
    MergeOpts mo;
    mo.inverse_rope = a.inv_rope;
    mo.fq_fp8 = a.fq_o;
    // host study switch for the D2 candidates (never read by the device launchers), as core_cpu: XEN_DS41_MERGE_ORDER = ref | legacy | pre | post
    if (const char *e = std::getenv("XEN_DS41_MERGE_ORDER")) {
      const std::string m = e;
      mo.round_pre = (m == "ref" || m == "pre");
      mo.round_post = (m == "ref" || m == "post");
    }
    for (int hg = 0; hg < a.hgroups; ++hg) {
      const int64_t g0 = (static_cast<int64_t>(t) * a.hgroups + hg) * a.nsplit;
      for (int li = 0; li < kWG; ++li)
        merge_item(li, a.nsplit, a.part_o + g0 * per_wg_o, a.part_m + g0 * kHG, a.part_l + g0 * kHG, static_cast<int>(per_wg_o), a.sink + hg * kHG, a.inv, d.pos, mo,
                   a.out + (static_cast<int64_t>(t) * a.hgroups + hg) * per_wg_o);
    }
  }
}

}  // namespace xenithium::ds41::attn