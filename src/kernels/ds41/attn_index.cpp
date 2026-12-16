// Xenithium · ds41 indexer kernels: index key, q prep, scores (full row or candidate blocks), candidate-block select (top 2048 blocks of 8),
// and the top-512 select. The selects reuse OUR existing exact work-group top-k (src/kernels/attention/topk_wg.hpp: radix select,
// ties to the lowest index, ascending output, long rows by the floor + candidates form) as QSA does; the scores are new (32 heads,
// per-token weights). Compile-only: not run on a card. Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>
#include "arch/ds41/launch_stats.hpp"

#include "attention/topk_wg.hpp"
#include "attn.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
class AttnIdxKeyK;
class AttnIdxQK;
class AttnIdxScoreK;
class AttnIdxBlockSelK;
class AttnIdxSelK;

namespace T = xenithium::kernels::topk;
constexpr int kSelCand = 4096;  // the floor's candidate list in SLM (topk_long_wg), as QSA

struct SelLocal {
  sycl::local_accessor<uint32_t, 1> hist, ckey;
  sycl::local_accessor<int32_t, 1> sh, cidx;
  explicit SelLocal(sycl::handler &h) : hist(sycl::range<1>(512), h), ckey(sycl::range<1>(kSelCand), h), sh(sycl::range<1>(8), h), cidx(sycl::range<1>(kSelCand), h) {}
  T::SelSlm slm() const { return {&hist[0], &sh[0]}; }
  T::SelCand cand() const { return {&ckey[0], &cidx[0], kSelCand}; }
};
}  // namespace

sycl::event attn_idx_key(sycl::queue &q, const A::IdxKeyArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.f64) throw std::invalid_argument("attn_idx_key: f64 is host only");
  const IdxKeyArgs a = args;
  const bool dyn = a.pos0_dev != nullptr;
  const int ng = dyn ? (a.n + a.ratio - 1) / a.ratio : a.groups;  // c785: n rows (a verify window) complete at most ceil(n / ratio) groups; n == 1: one, as before
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<IdxKeySlm, 0> slm(h);
    h.parallel_for<AttnIdxKeyK>(sycl::nd_range<1>(static_cast<size_t>(ng) * kWG, kWG), [=](sycl::nd_item<1> it) {
      IdxKeySlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0)), g = static_cast<int>(it.get_group(0));
      int64_t j = a.j0 + g;
      if (a.pos0_dev) {  // c694 step graph: fixed 1-group decode launch, pos0 on device; no completed group = no-op
        const int64_t pos0 = *a.pos0_dev;
        const int64_t jb = pos0 / a.ratio;
        const int64_t jfirst = ((jb + 1) * a.ratio - 1 >= pos0) ? jb : jb + 1;
        const int64_t last_end = (pos0 + a.n) / a.ratio;
        const int ngd = last_end > jfirst ? static_cast<int>(last_end - jfirst) : 0;
        if (g >= ngd) return;
        j = jfirst + g;
      }
      idxk_load(S, li, a.latent + static_cast<int64_t>(g) * kD);
      sycl::group_barrier(grp);
      idxk_proj(S, li, a.wk);
      sycl::group_barrier(grp);
      idxk_norm(S, li, a.knorm, a.eps);
      sycl::group_barrier(grp);
      idxk_rope(S, li, a.inv, j * a.ratio, false);
      sycl::group_barrier(grp);
      idxk_quant(S, li, a.fq_fp4);
      sycl::group_barrier(grp);
      a.index_k[j * kIdxDim + li] = f2bf(S.t[li]);
    });
  });
}

sycl::event attn_idx_q(sycl::queue &q, const A::IdxQArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.f64) throw std::invalid_argument("attn_idx_q: f64 is host only");
  const IdxQArgs a = args;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<IdxQSlm, 0> slm(h);
    h.parallel_for<AttnIdxQK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * kIdxHeads * kIdxDim, kIdxDim), [=](sycl::nd_item<1> it) {
      IdxQSlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));  // token * 32 + head
      const int t = static_cast<int>(g / kIdxHeads);
      uint16_t *qr = a.q + g * kIdxDim;
      idxq_load(S, li, qr);
      sycl::group_barrier(grp);
      idxq_rope(S, li, a.inv, a.pos[t], false);
      sycl::group_barrier(grp);
      idxq_quant(S, li, a.fq_fp4);
      sycl::group_barrier(grp);
      qr[li] = f2bf(S.t[li]);
    });
  });
}

// score: work-group = (token, 128 rows)
sycl::event attn_idx_score(sycl::queue &q, const A::IdxScoreArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (!args.q || !args.w || !(args.keys || args.keysq) || !args.visible || !args.score) throw std::invalid_argument("attn_idx_score: missing buffer");
  const IdxScoreArgs a = args;
  const bool cand = a.cblk != nullptr;
  if (cand && (!a.ncblk || a.cblk_w < 1)) throw std::invalid_argument("attn_idx_score: candidate variant needs cblk, cblk_w, ncblk");
  const int rows = a.grid_rows > 0 ? a.grid_rows : (cand ? a.cblk_w * kCandBlock : a.width);  // the launched rows one token scores
  const int tiles = (rows + kWG - 1) / kWG;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<IdxScoreSlm, 0> slm(h);
    h.parallel_for<AttnIdxScoreK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * tiles * kWG, kWG), [=](sycl::nd_item<1> it) {
      IdxScoreSlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));
      const int t = static_cast<int>(g / tiles), gs = static_cast<int>(g % tiles) * kWG, i = gs + li;
      const int vis = a.visible[t], width = a.dyn_width ? vis : a.width;
      if (a.dyn_width) {  // c694 step graph: skip launch-grid rows beyond the real width (no barrier crossed)
        const int active = cand ? a.ncblk[t] * kCandBlock : width;
        if (gs >= active) return;
      }
      idxs_load(S, li, a.q + static_cast<int64_t>(t) * kIdxHeads * kIdxDim, a.w + static_cast<int64_t>(t) * kIdxHeads, a.wscale);
      sycl::group_barrier(it.get_group());
      const uint16_t *keys = a.keys ? a.keys + static_cast<int64_t>(t) * a.keys_tok_stride : nullptr;
      auto score_row = [&](int row) { return keys ? idxs_score(S, keys + static_cast<int64_t>(row) * kIdxDim) : idxs_score_fp4(S, a.keysq + static_cast<int64_t>(row) * kIdxQBytes, a.keyss + static_cast<int64_t>(row) * kIdxSBytes); };
      if (!cand) {
        if (i < width) a.score[static_cast<int64_t>(t) * a.stride + i] = i < vis ? score_row(i) : kNegInf;
      } else if (i < a.ncblk[t] * kCandBlock) {
        const int row = a.cblk[static_cast<int64_t>(t) * a.cblk_w + i / kCandBlock] * kCandBlock + i % kCandBlock;
        a.score[static_cast<int64_t>(t) * a.stride + i] = row < vis ? score_row(row) : kNegInf;
      }
    });
  });
}

// candidate blocks: one 1024-item work-group per token. Block key = best row's key (max of monotone keys), the newest visible block pinned
// (0xFFFFFFFF), blocks with only -inf rows dropped. K = 2048 > the work-group, so the plain topk_wg (kWide counts) instead of the floor form.
sycl::event attn_idx_block_select(sycl::queue &q, const A::BlockSelectArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.blocks < 1 || !args.score || !args.visible || !args.cblk || !args.ncblk) throw std::invalid_argument("attn_idx_block_select: bad arguments");
  const BlockSelectArgs a = args;
  return q.submit([&](sycl::handler &h) {
    const SelLocal loc(h);
    h.parallel_for<AttnIdxBlockSelK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * T::kSelItems, T::kSelItems), [=](sycl::nd_item<1> it) {
      const int t = static_cast<int>(it.get_group(0));
      const float *sc = a.score + static_cast<int64_t>(t) * a.stride;
      const int width = a.dyn_width ? a.visible[t] : a.width;
      const int nb = (width + kCandBlock - 1) / kCandBlock, vis = a.visible[t];
      const int pin = vis >= 1 ? (vis - 1) / kCandBlock : -1;
      const uint32_t ninf = score_key(kNegInf);
      auto key = [=](int b) -> uint32_t {
        if (b == pin) return 0xFFFFFFFFu;
        uint32_t k = ninf;
        for (int j = 0; j < kCandBlock; ++j) {
          const int r = b * kCandBlock + j;
          if (r < width) k = score_key(sc[r]) > k ? score_key(sc[r]) : k;
        }
        return k;
      };
      T::topk_wg<true>(it, loc.slm(), nb, [=](int b) { return key(b) > ninf; }, key, [](int b) { return b; }, a.blocks, a.cblk + static_cast<int64_t>(t) * a.blocks, a.ncblk + t);
    });
  });
}

// top-k: one 1024-item work-group per token over `width` scores (or ncblk * 8 candidate rows); K <= 1024
sycl::event attn_idx_select(sycl::queue &q, const A::SelectArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.topk < 1 || args.topk > T::kSelItems || !args.score || !args.visible || !args.ids || !args.nvalid) throw std::invalid_argument("attn_idx_select: bad arguments");
  const SelectArgs a = args;
  const bool cand = a.cblk != nullptr;
  return q.submit([&](sycl::handler &h) {
    const SelLocal loc(h);
    sycl::local_accessor<int32_t, 0> cnt(h);
    h.parallel_for<AttnIdxSelK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * T::kSelItems, T::kSelItems), [=](sycl::nd_item<1> it) {
      const int t = static_cast<int>(it.get_group(0)), li = static_cast<int>(it.get_local_id(0));
      const float *sc = a.score + static_cast<int64_t>(t) * a.stride;
      const int n = cand ? a.ncblk[t] * kCandBlock : (a.dyn_width ? a.visible[t] : a.width), vis = a.visible[t];
      int32_t *out = a.ids + static_cast<int64_t>(t) * a.topk;
      int32_t *cn = &*cnt.get_multi_ptr<sycl::access::decorated::no>().get();
      T::topk_long_wg(it, loc.slm(), loc.cand(), n, [=](int i) { return score_key(sc[i]); }, [](int i) { return i; }, a.topk, out, cn);
      sycl::group_barrier(it.get_group());
      const int c = *cn;
      int mine = 0;
      for (int j = li; j < a.topk; j += T::kSelItems) {
        int v = -1;
        if (j < c) {
          const int i = out[j];
          const int pos = cand ? a.cblk[static_cast<int64_t>(t) * a.cblk_w + i / kCandBlock] * kCandBlock + i % kCandBlock : i;
          v = pos < vis ? pos : -1;
        }
        out[j] = v;
        mine += v >= 0;
      }
      const int total = sycl::reduce_over_group(it.get_group(), mine, sycl::plus<int>());
      if (li == 0) a.nvalid[t] = total;
    });
  });
}

}  // namespace xenithium::kernels::ds41
