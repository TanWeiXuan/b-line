// c749: per-row (max, global index, non-finite count) of one card's vocab slice: Qwen's greedy_pick shape (head.cpp:145-155), shared with the one-card test.
// Rule = c673::sample_next_token's scan: non-finite logits are skipped (counted), strict >, the first index wins a tie; no finite logit -> value -inf, index 0x7fffffff.
// out[3 * r] = bits of the max, out[3 * r + 1] = rank * vs + index, out[3 * r + 2] = non-finite count.
#pragma once
#include <sycl/sycl.hpp>

#include <cstdint>

#include "xenithium/util/gumbel.hpp"

namespace xenithium::arch::ds41 {

class C749HeadPickK;
class C810HeadPickGumbelK;

// c810: sampled head pick. Gumbel-max over this card's slice: the largest of logit * inv_t + g(key, pos[row], global token id) wins, so the token is an exact draw from softmax(logits / T)
// (Gumbel-max trick); the draw of output position q depends on (key, q) only, never on the drafts, so a seeded reply does not depend on speculation. The reported value is the noisy score
// (the host merges the cards by the same largest-value rule as the greedy pick). Only full-vocab sampling (top_p = 1, top_k = 0): truncated sampling stays on the host.
struct PickNoise {
  float inv_t = 0.0f;  // 0 = off (greedy pick)
  uint64_t key = 0;
  int64_t pos[16] = {};  // output position of every returned row (<= SeqState::kMaxVerify rows)
};

inline void run_head_pick(sycl::queue &q, const float *logits, int rows, int64_t vs, int rank, int32_t *out) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<C749HeadPickK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 1024, 1024), [=](sycl::nd_item<1> it) {
      const int li = static_cast<int>(it.get_local_id(0));
      const int r = static_cast<int>(it.get_group(0));
      const float *row = logits + static_cast<int64_t>(r) * vs;
      float bv = -INFINITY;
      int bi = 0x7fffffff, nf = 0;
      for (int64_t v = li; v < vs; v += 1024) {
        const float x = row[v];
        if (!sycl::isfinite(x)) {
          ++nf;
          continue;
        }
        if (x > bv) bv = x, bi = static_cast<int>(rank * vs + v);
      }
      const float m = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
      const int idx = sycl::reduce_over_group(it.get_group(), bv == m ? bi : 0x7fffffff, sycl::minimum<int>());
      const int nft = sycl::reduce_over_group(it.get_group(), nf, sycl::plus<int>());
      if (li == 0) {
        out[r * 3] = sycl::bit_cast<int32_t>(m);
        out[r * 3 + 1] = idx;
        out[r * 3 + 2] = nft;
      }
    });
  });
}

inline void run_head_pick_gumbel(sycl::queue &q, const float *logits, int rows, int64_t vs, int rank, int32_t *out, const PickNoise &nz) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<C810HeadPickGumbelK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 1024, 1024), [=](sycl::nd_item<1> it) {
      const int li = static_cast<int>(it.get_local_id(0));
      const int r = static_cast<int>(it.get_group(0));
      const float *row = logits + static_cast<int64_t>(r) * vs;
      const uint64_t pos = static_cast<uint64_t>(nz.pos[r]);
      float bv = -INFINITY;
      int bi = 0x7fffffff, nf = 0;
      for (int64_t v = li; v < vs; v += 1024) {
        const float x = row[v];
        if (!sycl::isfinite(x)) {
          ++nf;
          continue;
        }
        const int gid = static_cast<int>(rank * vs + v);
        const float sc = x * nz.inv_t + xenithium::util::gumbel(nz.key, pos, gid);
        if (sc > bv) bv = sc, bi = gid;
      }
      const float m = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
      const int idx = sycl::reduce_over_group(it.get_group(), bv == m ? bi : 0x7fffffff, sycl::minimum<int>());
      const int nft = sycl::reduce_over_group(it.get_group(), nf, sycl::plus<int>());
      if (li == 0) {
        out[r * 3] = sycl::bit_cast<int32_t>(m);
        out[r * 3 + 1] = idx;
        out[r * 3 + 2] = nft;
      }
    });
  });
}

}  // namespace xenithium::arch::ds41
