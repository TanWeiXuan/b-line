// Xenithium · ds41 decode attention core (c733): attn_core_fast with the bit-exact decode changes of src/arch/ds41/attn_core_dec.hpp.
// Same CoreArgs, same partial layout, same output bits as attn_core_fast (card gate tests/ds41_attn_dec_bench.cpp). Variants are TEMPLATE instantiations (a runtime
// `if (var)` inside one kernel spilled registers: 569 us instead of 64, c733 card run v2):
//   VAR bit 1: 16 B SLM vector loads in the score phase (+ exact fma)      bit 2: max + exp fused with a sub-group max reduce, sum by lane 0, 2 fewer barriers per tile
//   (a bit 8 = prefetch of the next tile's rows was measured, c733 card run v6: no gain, slower: not here)
//   VAR bit 4: merge with the rotation table (merge_dec; the separate merge launch). A merge fused into the part kernel by an arrival counter was built and measured
//   (c733 card runs v3/v4): no gain at R=1, a loss at R=3 and nsplit 10, so it is NOT here.
//   LB: K tile load batch (0 = the old per-chunk loop, else rows in flight per item)
// Switch XEN_DS41_ATTN_DEC (default off). Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>

#include "attn.hpp"
#include "arch/ds41/attn_core_dec.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
template <int VAR, int LB> class AttnCoreDecK;
template <int MR> class AttnCoreDecMergeK;

template <int VAR, int LB>
sycl::event launch_part(sycl::queue &q, const A::CoreArgs &a) {
  using namespace A;
  constexpr bool SC = VAR & 1, SOFT = VAR & 2;  // bit 4 = the merge variant (see run<>)
  const size_t groups = static_cast<size_t>(a.tokens) * a.hgroups * a.nsplit;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<FastCoreSlm, 0> slm(h);
    h.parallel_for<AttnCoreDecK<VAR, LB>>(sycl::nd_range<1>(groups * kFWG, kFWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      FastCoreSlm &L = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const auto sg = it.get_sub_group();
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));
      const int sp = static_cast<int>(g % a.nsplit);
      const int64_t th = g / a.nsplit;
      const int t = static_cast<int>(th / a.hgroups);
      const TokDesc d = core_desc(a, t);
      const int T = core_tiles(d);
      FastCoreReg R;
      fast_core_init(L, R, li, a.q + th * (kHG * kD));
      sycl::group_barrier(grp);
      const int t0 = sp * T / a.nsplit, t1 = (sp + 1) * T / a.nsplit;
      for (int lt = t0; lt < t1; ++lt) {
        const int key0 = core_tile_key0(d, lt);
        if constexpr (LB > 0) dec_core_load_nb<LB>(L, li, d, key0);
        else fast_core_load(L, li, d, key0);
        sycl::group_barrier(grp);
        if constexpr (SC) dec_core_scores_vec(L, li, a.scale);
        else dec_core_scores(L, li, a.scale);
        sycl::group_barrier(grp);
        if constexpr (SOFT) {
          // item li = (head hh = li >> 4, keys (li & 15) * 4 .. +4); the 16 lanes of a sub-group are one head. max is exact in any order; p, pT as fast_core_softmax_exp;
          // the sum stays the ordered r = 0 .. 63 chain (lane 0), l / m / alpha as fast_core_softmax_max / _sum.
          const int hh = li >> 4, r0 = (li & 15) * 4;
          float sv[4];
          for (int j = 0; j < 4; ++j) sv[j] = L.s[hh * kTile + r0 + j];
          float mt = fmax_(fmax_(sv[0], sv[1]), fmax_(sv[2], sv[3]));
          mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
          const float mold = L.m[hh];
          const float mn = fmax_(mold, mt);
          for (int j = 0; j < 4; ++j) {
            const float p = mn == kNegInf ? 0.f : fexp(sv[j] - mn);
            L.s[hh * kTile + r0 + j] = p;
            L.pT[(r0 + j) * kHG + hh] = a.round_p ? bfround(p) : p;
          }
          sycl::group_barrier(sg);
          if ((li & 15) == 0) {
            L.mn[hh] = mn;
            L.alpha[hh] = mn == kNegInf ? 1.f : fexp(mold - mn);
            if (mn != kNegInf) {
              float sum = 0.f;  // ordered chain r = 0 .. 63 over 16 float4 loads
              const sycl::float4 *sp = reinterpret_cast<const sycl::float4 *>(&L.s[hh * kTile]);
#pragma unroll
              for (int g4 = 0; g4 < kTile / 4; ++g4) {
                const sycl::float4 v4 = sp[g4];
                sum += v4.x(); sum += v4.y(); sum += v4.z(); sum += v4.w();
              }
              L.l[hh] = L.l[hh] * L.alpha[hh] + sum;
              L.m[hh] = mn;
            }
          }
        } else {
          fast_core_softmax_max(L, li);
          sycl::group_barrier(grp);
          fast_core_softmax_exp(L, li, a.round_p);
          sycl::group_barrier(grp);
          fast_core_softmax_sum(L, li);
        }
        sycl::group_barrier(grp);
        dec_core_pv(L, R, li);
        sycl::group_barrier(grp);
      }
      fast_core_store(L, R, li, a.part_o + g * (kHG * kD), a.part_m + g * kHG, a.part_l + g * kHG);
    });
  });
}

template <int MR>
sycl::event launch_merge(sycl::queue &q, const A::CoreArgs &a, sycl::event dep) {
  using namespace A;
  const size_t mgroups = static_cast<size_t>(a.tokens) * a.hgroups;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(dep);
    sycl::local_accessor<float, 1> tail(sycl::range<1>(MR ? kHG * kRope : 1), h), cs(sycl::range<1>(MR ? kRope : 1), h);
    h.parallel_for<AttnCoreDecMergeK<MR>>(sycl::nd_range<1>(mgroups * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t th = static_cast<int64_t>(it.get_group(0));
      const int t = static_cast<int>(th / a.hgroups), hg = static_cast<int>(th % a.hgroups);
      const int64_t g0 = th * a.nsplit;
      MergeOpts mo;
      mo.inverse_rope = a.inv_rope;
      mo.fq_fp8 = a.fq_o;
      if constexpr (MR) {
        merge_dec(it.get_group(), li, a.nsplit, a.part_o + g0 * (kHG * kD), a.part_m + g0 * kHG, a.part_l + g0 * kHG, kHG * kD, a.sink + hg * kHG, a.inv, a.pos[t], mo, a.out + th * (kHG * kD),
                  &tail[0], &cs[0]);
      } else {
        merge_item(li, a.nsplit, a.part_o + g0 * (kHG * kD), a.part_m + g0 * kHG, a.part_l + g0 * kHG, kHG * kD, a.sink + hg * kHG, a.inv, a.pos[t], mo, a.out + th * (kHG * kD));
      }
    });
  });
}

template <int VAR, int LB>
sycl::event run(sycl::queue &q, const A::CoreArgs &a) {
  const sycl::event e = launch_part<VAR, LB>(q, a);
  return launch_merge<(VAR & 4) ? 1 : 0>(q, a, e);
}
}  // namespace

sycl::event attn_core_dec(sycl::queue &q, const A::CoreArgs &args, int var, int lb) {
  using namespace A;
  if (args.tokens < 1 || args.hgroups < 1 || args.nsplit < 1 || args.nsplit > kMaxSplit) throw std::invalid_argument("attn_core_dec: bad tokens / hgroups / nsplit");
  if (!args.q || !args.pos || !args.win || !args.part_o || !args.part_m || !args.part_l || (!args.sink || !args.inv || !args.out)) throw std::invalid_argument("attn_core_dec: missing buffer");
  if (args.cid && (!args.ncid || args.cid_w < 1 || (!args.pool && !args.poolq))) throw std::invalid_argument("attn_core_dec: cid needs ncid, cid_w and pool");
  if (!args.round_p) return attn_core_fast(q, args);  // P is not bf16: p * v is not exact, keep the mul + add phases
  if (q.get_device().get_info<sycl::info::device::local_mem_size>() < kCoreFastSlmBytes)
    throw std::runtime_error("attn_core_dec: device SLM smaller than the fast core tile (needs ~90 KB)");
  const A::CoreArgs a = args;
#define DEC_CASE(V, LBV) \
  if (var == V && lb == LBV) return run<V, LBV>(q, a);
#define DEC_ROW(V) DEC_CASE(V, 0) DEC_CASE(V, 4)
  // c738: only the variant bits 1 (vector scores), 2 (fused max + exp), 4 (merge rotation table) exist; the old debug bits 16/32/64/128 (skip a phase) are removed
  DEC_ROW(0) DEC_ROW(1) DEC_ROW(3) DEC_ROW(7)
#undef DEC_ROW
#undef DEC_CASE
  throw std::invalid_argument("attn_core_dec: unsupported (var, lb)");
}

}  // namespace xenithium::kernels::ds41
