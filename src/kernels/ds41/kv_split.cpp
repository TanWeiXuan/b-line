// Xenithium · ds41 c715: the cross-card pieces of a token-split KV (every card holds 1/4 of a session's compressed rows).
//   attn_core_merge_parts: flash-decoding merge. Each card ran the core part kernel over ITS rows (CoreArgs::part_only) and produced, per
//     (token, head group), unnormalised partials (acc_s, m_s, l_s) with acc_s = sum_i exp(s_i - m_s) v_i, l_s = sum_i exp(s_i - m_s).
//     With the partials of all cards side by side the result is merge_item: M = max_s m_s, L = exp(sink - M) + sum_s exp(m_s - M) l_s,
//     out = (sum_s exp(m_s - M) acc_s) / L (then the output rounding / inverse rope / fp8 round trip of the core). The sink enters once.
//   attn_idx_topk_merge: exact global top-k of per-card top-k lists (rank = number of candidates that beat it).
// Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>

#include "attn.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
class AttnCoreMergePartsK;
class AttnIdxTopkMergeK;
}  // namespace

sycl::event attn_core_merge_parts(sycl::queue &q, const A::MergePartsArgs &args) {
  using namespace A;
  if (args.tokens < 1 || args.hgroups < 1 || args.nparts < 1) throw std::invalid_argument("attn_core_merge_parts: bad sizes");
  if (!args.part_o || !args.part_m || !args.part_l || !args.sink || !args.inv || !args.pos || !args.out) throw std::invalid_argument("attn_core_merge_parts: missing buffer");
  const MergePartsArgs a = args;
  const size_t mgroups = static_cast<size_t>(a.tokens) * a.hgroups;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<AttnCoreMergePartsK>(sycl::nd_range<1>(mgroups * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t th = static_cast<int64_t>(it.get_group(0));
      const int t = static_cast<int>(th / a.hgroups), hg = static_cast<int>(th % a.hgroups);
      const int64_t g0 = th * a.nparts;
      MergeOpts mo;
      mo.inverse_rope = a.inv_rope;
      mo.fq_fp8 = a.fq_o;
      merge_item(li, a.nparts, a.part_o + g0 * (kHG * kD), a.part_m + g0 * kHG, a.part_l + g0 * kHG, kHG * kD, a.sink + hg * kHG, a.inv, a.pos[t], mo, a.out + th * (kHG * kD));
    });
  });
}

// one 1024-item work-group per token; candidate i wins when fewer than k candidates beat it; the winners are written in ascending id order
// (position among the winners = number of winners with a smaller id). ncand <= 4096 (SLM: id + selected flag per candidate).
sycl::event attn_idx_topk_merge(sycl::queue &q, const A::TopkMergeArgs &args) {
  using namespace A;
  constexpr int kItems = 1024, kMaxCand = 4096;
  if (args.tokens < 1 || args.ncand < 1 || args.ncand > kMaxCand || args.k < 1 || !args.gid || !args.sc || !args.ids || !args.nvalid) throw std::invalid_argument("attn_idx_topk_merge: bad arguments");
  const TopkMergeArgs a = args;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> sid(sycl::range<1>(kMaxCand), h);
    sycl::local_accessor<float, 1> ssc(sycl::range<1>(kMaxCand), h);
    sycl::local_accessor<uint8_t, 1> sel(sycl::range<1>(kMaxCand), h);
    h.parallel_for<AttnIdxTopkMergeK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * kItems, kItems), [=](sycl::nd_item<1> it) {
      const int t = static_cast<int>(it.get_group(0)), li = static_cast<int>(it.get_local_id(0));
      const int32_t *gid = a.gid + static_cast<int64_t>(t) * a.ncand;
      const float *sc = a.sc + static_cast<int64_t>(t) * a.ncand;
      for (int i = li; i < a.ncand; i += kItems) {
        sid[i] = gid[i];
        ssc[i] = sc[i];
      }
      sycl::group_barrier(it.get_group());
      for (int i = li; i < a.ncand; i += kItems) {
        uint8_t w = 0;
        if (sid[i] >= 0) {
          int rank = 0;
          for (int j = 0; j < a.ncand; ++j)
            if (sid[j] >= 0 && (ssc[j] > ssc[i] || (ssc[j] == ssc[i] && sid[j] < sid[i]))) ++rank;
          w = rank < a.k ? 1 : 0;
        }
        sel[i] = w;
      }
      sycl::group_barrier(it.get_group());
      int32_t *out = a.ids + static_cast<int64_t>(t) * a.k;
      for (int j = li; j < a.k; j += kItems) out[j] = -1;
      sycl::group_barrier(it.get_group());
      int mine = 0;
      for (int i = li; i < a.ncand; i += kItems) {
        if (!sel[i]) continue;
        int pos = 0;
        for (int j = 0; j < a.ncand; ++j) pos += sel[j] && sid[j] < sid[i];
        if (pos < a.k) out[pos] = sid[i];
        ++mine;
      }
      const int total = sycl::reduce_over_group(it.get_group(), mine, sycl::plus<int>());
      if (li == 0) a.nvalid[t] = total;
    });
  });
}

}  // namespace xenithium::kernels::ds41
