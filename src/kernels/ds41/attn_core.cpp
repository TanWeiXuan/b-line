// Xenithium · ds41 attention core kernels: split-K partial pass and merge (see src/arch/ds41/attn_core.hpp for the phase code and
// the work-group layout). Compile-only: not run on a card. Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>
#include "arch/ds41/launch_stats.hpp"

#include "attn.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
class AttnCorePartK;
class AttnCoreMergeK;
}  // namespace

sycl::event attn_core(sycl::queue &q, const A::CoreArgs &args) {
  ::xenithium::arch::ds41::note_launch(2);
  using namespace A;
  if (args.tokens < 1 || args.hgroups < 1 || args.nsplit < 1 || args.nsplit > kMaxSplit) throw std::invalid_argument("attn_core: bad tokens / hgroups / nsplit");
  if (!args.q || !args.pos || !args.win || !args.part_o || !args.part_m || !args.part_l || (!args.part_only && (!args.sink || !args.inv || !args.out))) throw std::invalid_argument("attn_core: missing buffer");
  if (args.cid && (!args.ncid || args.cid_w < 1 || !(args.pool || args.poolq))) throw std::invalid_argument("attn_core: cid needs ncid, cid_w and pool");
  if (q.get_device().get_info<sycl::info::device::local_mem_size>() < kCoreSlmBytes) throw std::runtime_error("attn_core: device SLM smaller than the core tile (needs ~53 KB)");
  const CoreArgs a = args;
  const size_t groups = static_cast<size_t>(a.tokens) * a.hgroups * a.nsplit;
  const sycl::event e = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<CoreSlm, 0> slm(h);
    h.parallel_for<AttnCorePartK>(sycl::nd_range<1>(groups * kWG, kWG), [=](sycl::nd_item<1> it) {
      CoreSlm &L = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));
      const int sp = static_cast<int>(g % a.nsplit);
      const int64_t th = g / a.nsplit;  // token * hgroups + head group
      const int t = static_cast<int>(th / a.hgroups);
      const TokDesc d = core_desc(a, t);
      const int T = core_tiles(d);
      CoreReg R;
      core_init(L, R, li, a.q + th * (kHG * kD));
      sycl::group_barrier(grp);
      const int t0 = sp * T / a.nsplit, t1 = (sp + 1) * T / a.nsplit;
      for (int lt = t0; lt < t1; ++lt) {
        const int key0 = core_tile_key0(d, lt);
        // 32-key K buffer: sub-tile 1 and 0 for the scores, P V on sub 0 (resident), reload sub 1 for its P V. Same bits as one 64-key tile.
        core_load(L, li, d, key0, 1);
        sycl::group_barrier(grp);
        core_scores(L, li, a.scale, 1);
        sycl::group_barrier(grp);
        core_load(L, li, d, key0, 0);
        sycl::group_barrier(grp);
        core_scores(L, li, a.scale, 0);
        sycl::group_barrier(grp);
        core_softmax(L, li);
        sycl::group_barrier(grp);
        core_pv(L, R, li, a.round_p, 0);
        sycl::group_barrier(grp);
        core_load(L, li, d, key0, 1);
        sycl::group_barrier(grp);
        core_pv(L, R, li, a.round_p, 1);
        sycl::group_barrier(grp);  // the next tile's load overwrites K and P
      }
      core_store(L, R, li, a.part_o + g * (kHG * kD), a.part_m + g * kHG, a.part_l + g * kHG);
    });
  });
  if (a.part_only) return e;
  const size_t mgroups = static_cast<size_t>(a.tokens) * a.hgroups;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(e);
    h.parallel_for<AttnCoreMergeK>(sycl::nd_range<1>(mgroups * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t th = static_cast<int64_t>(it.get_group(0));
      const int t = static_cast<int>(th / a.hgroups), hg = static_cast<int>(th % a.hgroups);
      const int64_t g0 = th * a.nsplit;
      MergeOpts mo;
      mo.inverse_rope = a.inv_rope;
      mo.fq_fp8 = a.fq_o;
      merge_item(li, a.nsplit, a.part_o + g0 * (kHG * kD), a.part_m + g0 * kHG, a.part_l + g0 * kHG, kHG * kD, a.sink + hg * kHG, a.inv, a.pos[t], mo, a.out + th * (kHG * kD));
    });
  });
}

}  // namespace xenithium::kernels::ds41
