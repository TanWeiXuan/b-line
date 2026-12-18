// Xenithium · ds41 fast attention core kernels (ds-22 port of the c501b harness kernel src/attn_core_fast.cpp there):
// split-K partial pass with the fast mapping (work-group 256 = 2 dims x 16 heads per item, 32 private accumulators,
// the 64-key K = V tile loaded once and shared by all 16 heads; phase code in src/arch/ds41/attn_core_fast.hpp) and
// the merge (the old merge_item, unchanged). Selected by default; XEN_DS41_CORE_FAST=0 keeps the old attn_core
// (src/kernels/ds41/attn_core.cpp) for A/B (switch: src/arch/ds41/attn_core_fast.hpp core_fast::enabled).
// Compile-only: not run on a card. Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>
#include "arch/ds41/launch_stats.hpp"

#include "attn.hpp"
#include "ds41/attn_core_xmx.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
class AttnCorePartFastK;
class AttnCoreMergeFastK;
}  // namespace

sycl::event attn_core_fast(sycl::queue &q, const A::CoreArgs &args) {
  ::xenithium::arch::ds41::note_launch(2);
  using namespace A;
  if (args.tokens < 1 || args.hgroups < 1 || args.nsplit < 1 || args.nsplit > kMaxSplit) throw std::invalid_argument("attn_core_fast: bad tokens / hgroups / nsplit");
  if (!args.q || !args.pos || !args.win || !args.part_o || !args.part_m || !args.part_l || (!args.part_only && (!args.sink || !args.inv || !args.out))) throw std::invalid_argument("attn_core_fast: missing buffer");
  if (args.cid && (!args.ncid || args.cid_w < 1 || !(args.pool || args.poolq))) throw std::invalid_argument("attn_core_fast: cid needs ncid, cid_w and pool");
  if (!(core_xmx_enabled() && core_xmx_supported(args)) && q.get_device().get_info<sycl::info::device::local_mem_size>() < kCoreFastSlmBytes)
    throw std::runtime_error("attn_core_fast: device SLM smaller than the fast core tile (needs ~90 KB)");
  CoreArgs a = args;
  // c840: XEN_DS41_CORE_XMX=1 puts the prefill part kernel on bf16 DPAS (attn_core_xmx.cpp); the merge below is shared.
  // With the XMX part kernel the call runs ONE split: the work-group loads its 16 KB q once and walks all tiles; the c840 card bench at the
  // 1M prompt shape (R=512, hg=1, 640 keys) measured 3.50x at split 1 vs 2.44x at the forward's split 5 (and split 10: 1.79x). The partials
  // scratch is sized for the forward's core_split (5), so one split only writes/reads its first entries; the merge uses the same count.
  const bool xmx = core_xmx_enabled() && core_xmx_supported(a);
  if (xmx) a.nsplit = 1;
  const size_t groups = static_cast<size_t>(a.tokens) * a.hgroups * a.nsplit;
  const sycl::event e = xmx ? attn_core_xmx_part(q, a) : q.submit([&](sycl::handler &h) {
    sycl::local_accessor<FastCoreSlm, 0> slm(h);
    h.parallel_for<AttnCorePartFastK>(sycl::nd_range<1>(groups * kFWG, kFWG), [=](sycl::nd_item<1> it) {
      FastCoreSlm &L = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));
      const int sp = static_cast<int>(g % a.nsplit);
      const int64_t th = g / a.nsplit;  // token * hgroups + head group
      const int t = static_cast<int>(th / a.hgroups);
      const TokDesc d = core_desc(a, t);
      const int T = core_tiles(d);
      // q (16 heads x 512 bf16) to SLM (padded rows), running state reset, the 32 accumulators cleared
      FastCoreReg R;
      fast_core_init(L, R, li, a.q + th * (kHG * kD));
      sycl::group_barrier(grp);
      const int t0 = sp * T / a.nsplit, t1 = (sp + 1) * T / a.nsplit;
      for (int lt = t0; lt < t1; ++lt) {
        const int key0 = core_tile_key0(d, lt);
        // the 64-key K = V tile to SLM ONCE (shared by all 16 heads), then scores, the split softmax and P V
        fast_core_load(L, li, d, key0);
        sycl::group_barrier(grp);
        fast_core_scores(L, li, a.scale);
        sycl::group_barrier(grp);
        fast_core_softmax_max(L, li);
        sycl::group_barrier(grp);
        fast_core_softmax_exp(L, li, a.round_p);
        sycl::group_barrier(grp);
        fast_core_softmax_sum(L, li);
        sycl::group_barrier(grp);
        fast_core_pv(L, R, li);
        sycl::group_barrier(grp);  // the next tile's load overwrites K and P
      }
      fast_core_store(L, R, li, a.part_o + g * (kHG * kD), a.part_m + g * kHG, a.part_l + g * kHG);
    });
  });
  if (a.part_only) return e;
  const size_t mgroups = static_cast<size_t>(a.tokens) * a.hgroups;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(e);
    h.parallel_for<AttnCoreMergeFastK>(sycl::nd_range<1>(mgroups * kWG, kWG), [=](sycl::nd_item<1> it) {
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
