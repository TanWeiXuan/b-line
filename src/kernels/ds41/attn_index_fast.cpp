// Xenithium · ds41 fast indexer kernels: the EXACT (bit-identical) port of the c509 harness (idx_fast.cpp, exact path only —
// no ablation variants, no XMX/DPAS). Same results as attn_idx_score / attn_idx_select / attn_idx_block_select, bit for bit,
// built for the B70:
//  - score: no per-MAC SLM bf16 loads + converts + separate mul/add. q is converted to fp32 once per work-group; each lane
//    owns a key row, loads it with 16 B vectors, converts 32 dims at a time and does fma (EXACT here: bf16 x bf16 fits fp32, so
//    fma == mul then add) in the SAME order as idxs_score (d ascending per head, heads ascending in the epilogue, separate
//    mul + add there). Sub-group 16, work-group 128.
//  - the score kernel also writes per-16-row tile maxima (score keys); the select then needs no pass over the 2-4 MB score
//    row except the few tiles whose max reaches the floor (provable lower bound of the K-th key, as kth_floor in topk_wg.hpp).
//  - block select reads precomputed block keys (+ pin) instead of recomputing 8-row maxima in every radix pass.
// Switch: XEN_DS41_IDX_FAST (src/arch/ds41/idx_fast.hpp), default ON; "0" keeps the old kernels for A/B.
// Compile-only: not run on a card. Host twins of these three: src/arch/ds41/attn_index_fast_cpu.cpp (gate: tests/ds41_indexer_fast.cpp).
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include <stdexcept>
#include "arch/ds41/launch_stats.hpp"

#include "attention/topk_wg.hpp"
#include "attn.hpp"
#include "ds41/id_range_guard.hpp"
#include "ds41/idx_xmx.hpp"

namespace xenithium::kernels::ds41 {
namespace A = xenithium::ds41::attn;
namespace T = xenithium::kernels::topk;
namespace {
class AttnIdxScoreFastK;
class AttnIdxSelFastK;
class AttnIdxBlkFastK;
constexpr int kCapC = 4096;
constexpr int kTileRows = 16;
constexpr int kPasses = 3;
inline float bfl(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
inline float bfh(uint32_t u) { return __builtin_bit_cast(float, u & 0xffff0000u); }
inline uint32_t skey(float f) { return A::score_key(f); }

struct ScoreSlm { alignas(16) float q[A::kIdxHeads * A::kIdxDim]; float w[A::kIdxHeads]; };

struct SelLocal {
  sycl::local_accessor<uint32_t, 1> hist, ckey;
  sycl::local_accessor<int32_t, 1> sh, cidx;
  explicit SelLocal(sycl::handler &h) : hist(sycl::range<1>(512), h), ckey(sycl::range<1>(kCapC), h), sh(sycl::range<1>(8), h), cidx(sycl::range<1>(kCapC), h) {}
  T::SelSlm slm() const { return {&hist[0], &sh[0]}; }
  T::SelCand cand() const { return {&ckey[0], &cidx[0], kCapC}; }
};

// lower bound of the K-th largest of n x 1024 values: radix descent on the values, `passes` x 8 bits (topk_wg's digit scan);
// at least K values are >= the result. With 1 pass this is kth_floor of topk_wg.hpp (one value per item).
inline uint32_t kth_floor_n(sycl::nd_item<1> it, const T::SelSlm &m, const uint32_t *v, int n, int K, int passes) {
  const auto grp = it.get_group();
  const int li = static_cast<int>(it.get_local_id(0)), L = T::kSelItems;
  uint32_t mx = 0, mn = 0xFFFFFFFFu;
  for (int j = 0; j < n; ++j) { mx = v[j] > mx ? v[j] : mx; mn = v[j] < mn ? v[j] : mn; }
  const uint32_t hi = sycl::reduce_over_group(grp, mx, sycl::maximum<uint32_t>());
  const uint32_t lo = sycl::reduce_over_group(grp, mn, sycl::minimum<uint32_t>());
  if (hi == lo) return hi;
  int left = 32 - sycl::clz(hi ^ lo);
  uint32_t prefix = left == 32 ? 0u : (hi >> left) << left;
  int need = K;
  uint32_t *H = m.hist + 256;
  int32_t *S = m.sh + 4;
  const auto sg = it.get_sub_group();
  for (int p = 0; p < passes && left > 0; ++p) {
    const int wdt = left < 8 ? left : 8, shift = left - wdt;
    const uint32_t dmask = (1u << wdt) - 1u, himask = left == 32 ? 0u : ~((1u << left) - 1u);
    for (int i = li; i < 256; i += L) H[i] = 0;
    sycl::group_barrier(grp);
    for (int j = 0; j < n; ++j)
      if ((v[j] & himask) == prefix)
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(H[(v[j] >> shift) & dmask]).fetch_add(1u);
    sycl::group_barrier(grp);
    if (sg.get_group_linear_id() == 0) T::digit_from_top(sg, H, dmask, need, S);
    sycl::group_barrier(grp);
    need -= S[1];
    prefix |= static_cast<uint32_t>(S[0]) << shift;
    left = shift;
  }
  sycl::group_barrier(grp);
  return prefix;
}
// floor from the tile maxima of one token: ng groups (1024 .. 16384, a multiple of 1024, <= Tn) of contiguous tiles, one max per group
inline uint32_t group_floor(sycl::nd_item<1> it, const T::SelSlm &m, const uint32_t *tmt, int Tn, int K, int passes) {
  const int li = static_cast<int>(it.get_local_id(0));
  int ng = (Tn / 1024) * 1024; ng = ng > 16384 ? 16384 : ng;
  const int n = ng / 1024;
  uint32_t v[16];
  for (int j = 0; j < n; ++j) {
    const int gi = li + j * 1024;
    const int g0 = static_cast<int>((static_cast<int64_t>(gi) * Tn) / ng), g1 = static_cast<int>((static_cast<int64_t>(gi + 1) * Tn) / ng);
    uint32_t vm = 0;
    for (int tl = g0; tl < g1; ++tl) { const uint32_t x = tmt[tl]; vm = x > vm ? x : vm; }
    v[j] = vm;
  }
  return kth_floor_n(it, m, v, n, K, passes);
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------
// score. work-group = (token, 128 rows), 128 items, sub-group 16. tm / bm / bk optional (null = skip).
//   tm[t * ((stride+15)/16) + row/16]  = max score key of the 16-row tile
//   bm[...same...]                     = same, but 0xFFFFFFFF for the tile holding the pinned (newest visible) 8-row block
//   bk[t * ((stride+7)/8) + row/8]     = 8-row block key, 0xFFFFFFFF for the pinned block
sycl::event attn_idx_score_fast(sycl::queue &q, const A::IdxScoreArgs &args, uint32_t *tm, uint32_t *bm, uint32_t *bk) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (idx_xmx_enabled() && idx_xmx_supported(args)) return attn_idx_score_xmx(q, args, tm, bm, bk);  // c840: XEN_DS41_IDX_XMX=1, default off (full-row bf16 keys only)
  if (!args.q || !args.w || !(args.keys || args.keysq) || !args.visible || !args.score) throw std::invalid_argument("attn_idx_score_fast: missing buffer");
  const bool cand = args.cblk != nullptr;
  if (cand && (!args.ncblk || args.cblk_w < 1)) throw std::invalid_argument("attn_idx_score_fast: candidate variant needs cblk, cblk_w, ncblk");
  const IdxScoreArgs a = args;
  const int rows = a.grid_rows > 0 ? a.grid_rows : (cand ? a.cblk_w * kCandBlock : a.width);  // the launched rows one token scores
  const int tiles = (rows + 127) / 128;
  const int64_t tmst = (a.stride + 15) / 16, bkst = (a.stride + 7) / 8;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<ScoreSlm, 0> slm(h);
    h.parallel_for<AttnIdxScoreFastK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * tiles * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      ScoreSlm &S = *slm.template get_multi_ptr<sycl::access::decorated::no>().get();
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));
      const int t = static_cast<int>(g / tiles), gs = static_cast<int>(g % tiles) * 128, i = gs + li;
      const int vis = a.visible[t], width = a.dyn_width ? vis : a.width;
      if (a.dyn_width) {  // c694 step graph: launch-grid rows past the real width return before any barrier
        const int active = cand ? a.ncblk[t] * kCandBlock : width;
        if (gs >= active) return;
      }
      {
        const sycl::uint4 *qs = reinterpret_cast<const sycl::uint4 *>(a.q + static_cast<int64_t>(t) * kIdxHeads * kIdxDim);
        for (int j = li; j < kIdxHeads * kIdxDim / 8; j += 128) {
          const sycl::uint4 u = qs[j];
          float *d = &S.q[j * 8];
          d[0] = bfl(u.x()); d[1] = bfh(u.x()); d[2] = bfl(u.y()); d[3] = bfh(u.y());
          d[4] = bfl(u.z()); d[5] = bfh(u.z()); d[6] = bfl(u.w()); d[7] = bfh(u.w());
        }
        if (li < kIdxHeads) S.w[li] = bfround(bf16f(a.w[static_cast<int64_t>(t) * kIdxHeads + li]) * a.wscale);
      }
      sycl::group_barrier(it.get_group());
      int row = -1;  // the key row this lane scores, -1 = none
      if (!cand) { if (i < width) row = i; }
      else if (i < a.ncblk[t] * kCandBlock) row = a.cblk[static_cast<int64_t>(t) * a.cblk_w + i / kCandBlock] * kCandBlock + i % kCandBlock;
      float s = kNegInf;
      if (row >= 0 && row < vis) {
        const sycl::uint4 *kp = a.keys ? reinterpret_cast<const sycl::uint4 *>(a.keys + static_cast<int64_t>(t) * a.keys_tok_stride + static_cast<int64_t>(row) * kIdxDim) : nullptr;
        const uint8_t *kq = a.keysq ? a.keysq + static_cast<int64_t>(row) * kIdxQBytes : nullptr, *ks = a.keysq ? a.keyss + static_cast<int64_t>(row) * kIdxSBytes : nullptr;  // c715 nvfp4 row
        float acc[kIdxHeads];
#pragma unroll
        for (int hh = 0; hh < kIdxHeads; ++hh) acc[hh] = 0.f;
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
          float kf[32];
          if (kq) {  // c715: one e8m0 block of 32 = 16 code bytes + 1 scale byte
            const float sc = e8m0_val(ks[c]);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
              const uint8_t by = kq[c * 16 + j];
              kf[2 * j] = e2m1_val(static_cast<uint8_t>(by & 15)) * sc;
              kf[2 * j + 1] = e2m1_val(static_cast<uint8_t>(by >> 4)) * sc;
            }
          } else {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const sycl::uint4 u = kp[c * 4 + v];
            kf[v * 8 + 0] = bfl(u.x()); kf[v * 8 + 1] = bfh(u.x()); kf[v * 8 + 2] = bfl(u.y()); kf[v * 8 + 3] = bfh(u.y());
            kf[v * 8 + 4] = bfl(u.z()); kf[v * 8 + 5] = bfh(u.z()); kf[v * 8 + 6] = bfl(u.w()); kf[v * 8 + 7] = bfh(u.w());
          }
          }
#pragma unroll
          for (int hh = 0; hh < kIdxHeads; ++hh) {
            float x = acc[hh];
            const sycl::float4 *qp = reinterpret_cast<const sycl::float4 *>(&S.q[hh * kIdxDim + c * 32]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const sycl::float4 qv = qp[j];
              x = sycl::fma(qv.x(), kf[4 * j + 0], x); x = sycl::fma(qv.y(), kf[4 * j + 1], x);
              x = sycl::fma(qv.z(), kf[4 * j + 2], x); x = sycl::fma(qv.w(), kf[4 * j + 3], x);
            }
            acc[hh] = x;
          }
        }
        float sum = 0.f;
#pragma unroll
        for (int hh = 0; hh < kIdxHeads; ++hh) sum += (acc[hh] > 0.f ? acc[hh] : 0.f) * S.w[hh];
        s = sum;
      }
      const bool inrow = !cand ? i < width : (i < a.ncblk[t] * kCandBlock);
      if (inrow) a.score[static_cast<int64_t>(t) * a.stride + i] = s;
      if (tm) {
        const uint32_t ninf = skey(kNegInf);
        const uint32_t key = (!cand && i < width) ? skey(s) : ninf;
        const auto sg = it.get_sub_group();
        const uint32_t m16 = sycl::reduce_over_group(sg, key, sycl::maximum<uint32_t>());
        const int tile16 = i >> 4;
        const int pin = vis >= 1 ? (vis - 1) / kCandBlock : -1;
        if (sg.get_local_linear_id() == 0) {
          tm[static_cast<int64_t>(t) * tmst + tile16] = m16;
          if (bm) bm[static_cast<int64_t>(t) * tmst + tile16] = (pin >= 0 && tile16 == pin / 2) ? 0xFFFFFFFFu : m16;
        }
        if (bk) {
          uint32_t m8 = key;
          m8 = sycl::max(m8, sycl::permute_group_by_xor(sg, m8, 4));
          m8 = sycl::max(m8, sycl::permute_group_by_xor(sg, m8, 2));
          m8 = sycl::max(m8, sycl::permute_group_by_xor(sg, m8, 1));
          if ((li & 7) == 0 && i < width) { const int b = i >> 3; bk[static_cast<int64_t>(t) * bkst + b] = b == pin ? 0xFFFFFFFFu : m8; }
        }
      }
    });
  });
}

// ---------------------------------------------------------------------------------------------------------------------------
// top-k from tile maxima. Exactly attn_idx_select (full row variant). Rows shorter than 16384 take the old path.
sycl::event attn_idx_select_fast(sycl::queue &q, const A::SelectArgs &args, const uint32_t *tm, int *fallbacks) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.cblk) throw std::invalid_argument("attn_idx_select_fast: full row only");
  if (args.topk < 1 || args.topk > T::kSelItems || !args.score || !args.visible || !args.ids || !args.nvalid) throw std::invalid_argument("attn_idx_select_fast: bad arguments");
  const SelectArgs a = args;
  const int64_t tmst = (a.stride + 15) / 16;
  return q.submit([&](sycl::handler &h) {
    const SelLocal loc(h);
    sycl::local_accessor<int32_t, 0> cnt(h);
    h.parallel_for<AttnIdxSelFastK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * T::kSelItems, T::kSelItems), [=](sycl::nd_item<1> it) {
      const int t = static_cast<int>(it.get_group(0)), li = static_cast<int>(it.get_local_id(0));
      const float *sc = a.score + static_cast<int64_t>(t) * a.stride;
      const uint32_t *tmt = tm + static_cast<int64_t>(t) * tmst;
      const int vis = a.visible[t], n = a.dyn_width ? vis : a.width;
      int32_t *out = a.ids + static_cast<int64_t>(t) * a.topk;
      int32_t *cn = &*cnt.get_multi_ptr<sycl::access::decorated::no>().get();
      auto key = [=](int i) { return skey(sc[i]); };
      auto id = [](int i) { return i; };
      const int Tn = (n + kTileRows - 1) / kTileRows;
      bool done = false;
      if (n >= 16384 && a.topk <= T::kSelItems) {
        const uint32_t kfloor = group_floor(it, loc.slm(), tmt, Tn, a.topk, kPasses);
        const int g0 = static_cast<int>((static_cast<int64_t>(li) * Tn) / T::kSelItems), g1 = static_cast<int>((static_cast<int64_t>(li + 1) * Tn) / T::kSelItems);
        const auto grp = it.get_group();
        int c = 0;
        for (int tl = g0; tl < g1; ++tl)
          if (tmt[tl] >= kfloor) { const int r1 = sycl::min(n, (tl + 1) * kTileRows); for (int r = tl * kTileRows; r < r1; ++r) c += key(r) >= kfloor; }
        const int at = sycl::exclusive_scan_over_group(grp, c, sycl::plus<int>());
        const int nc = sycl::reduce_over_group(grp, c, sycl::plus<int>());
        if (nc <= kCapC) {
          const T::SelCand cd = loc.cand();
          int o = at;
          for (int tl = g0; tl < g1; ++tl)
            if (tmt[tl] >= kfloor) { const int r1 = sycl::min(n, (tl + 1) * kTileRows); for (int r = tl * kTileRows; r < r1; ++r) { const uint32_t k = key(r); if (k >= kfloor) { cd.key[o] = k; cd.idx[o] = r; ++o; } } }
          sycl::group_barrier(grp);
          T::topk_wg(it, loc.slm(), nc, [](int) { return true; }, [&](int j) { return cd.key[j]; }, [&](int j) { return cd.idx[j]; }, a.topk, out, cn);
          done = true;
        } else if (li == 0 && fallbacks) {
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*fallbacks).fetch_add(1);
        }
      }
      if (!done) T::topk_long_wg(it, loc.slm(), loc.cand(), n, key, id, a.topk, out, cn);
      sycl::group_barrier(it.get_group());
      const int c = *cn;
      int mine = 0;
      for (int j = li; j < a.topk; j += T::kSelItems) {
        int v = -1;
        if (j < c) { const int i = out[j]; v = i < vis ? i : -1; }
        out[j] = v;
        mine += v >= 0;
      }
      const int total = sycl::reduce_over_group(it.get_group(), mine, sycl::plus<int>());
      if (li == 0) a.nvalid[t] = total;
    });
  });
}

// block select from block keys (bk) and tile maxima with pin (bm). Exactly attn_idx_block_select; fewer than 2048 tiles: plain topk_wg on bk.
sycl::event attn_idx_block_select_fast(sycl::queue &q, const A::BlockSelectArgs &args, const uint32_t *bm, const uint32_t *bk, int *fallbacks) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.blocks < 1 || !args.score || !args.visible || !args.cblk || !args.ncblk) throw std::invalid_argument("attn_idx_block_select_fast: bad arguments");
  const BlockSelectArgs a = args;
  const int64_t tmst = (a.stride + 15) / 16, bkst = (a.stride + 7) / 8;
  return q.submit([&](sycl::handler &h) {
    const SelLocal loc(h);
    h.parallel_for<AttnIdxBlkFastK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * T::kSelItems, T::kSelItems), [=](sycl::nd_item<1> it) {
      const int t = static_cast<int>(it.get_group(0));
      const uint32_t *bmt = bm + static_cast<int64_t>(t) * tmst, *bkt = bk + static_cast<int64_t>(t) * bkst;
      const int width = a.dyn_width ? a.visible[t] : a.width;
      const int nb = (width + kCandBlock - 1) / kCandBlock, Tn = (width + kTileRows - 1) / kTileRows;
      const uint32_t ninf = skey(kNegInf);
      int32_t *out = a.cblk + static_cast<int64_t>(t) * a.blocks;
      auto key = [=](int b) { return bkt[b]; };
      bool done = false;
      if (Tn >= 2048) {
        const int li = static_cast<int>(it.get_local_id(0));
        const uint32_t kfloor = group_floor(it, loc.slm(), bmt, Tn, a.blocks, kPasses);
        const auto grp = it.get_group();
        const int g0 = static_cast<int>((static_cast<int64_t>(li) * Tn) / T::kSelItems), g1 = static_cast<int>((static_cast<int64_t>(li + 1) * Tn) / T::kSelItems);
        int c = 0;
        for (int tl = g0; tl < g1; ++tl)
          if (bmt[tl] >= kfloor) for (int b = tl * 2; b < tl * 2 + 2 && b < nb; ++b) { const uint32_t k = bkt[b]; c += (k > ninf && k >= kfloor); }
        const int at = sycl::exclusive_scan_over_group(grp, c, sycl::plus<int>());
        const int nc = sycl::reduce_over_group(grp, c, sycl::plus<int>());
        if (nc <= kCapC) {
          const T::SelCand cd = loc.cand();
          int o = at;
          for (int tl = g0; tl < g1; ++tl)
            if (bmt[tl] >= kfloor) for (int b = tl * 2; b < tl * 2 + 2 && b < nb; ++b) { const uint32_t k = bkt[b]; if (k > ninf && k >= kfloor) { cd.key[o] = k; cd.idx[o] = b; ++o; } }
          sycl::group_barrier(grp);
          T::topk_wg<true>(it, loc.slm(), nc, [](int) { return true; }, [&](int j) { return cd.key[j]; }, [&](int j) { return cd.idx[j]; }, a.blocks, out, a.ncblk + t);
          done = true;
        } else if (li == 0 && fallbacks) {
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*fallbacks).fetch_add(1);
        }
      }
      if (!done) T::topk_wg<true>(it, loc.slm(), nb, [=](int b) { return key(b) > ninf; }, key, [](int b) { return b; }, a.blocks, out, a.ncblk + t);
    });
  });
}

}  // namespace xenithium::kernels::ds41
