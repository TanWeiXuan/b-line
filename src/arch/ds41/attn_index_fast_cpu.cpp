// Xenithium · ds41: the CPU path (host emulation) of the c509 fast indexer kernels (src/kernels/ds41/attn_index_fast.cpp),
// the same phase order as the device code, so one host gate (tests/ds41_indexer_fast.cpp) can prove the fast path is
// bit-identical to the old kernels' CPU twins (attn_cpu.cpp) on the c509 shapes. Pure host C++ (no SYCL, no device):
//  - idx_score_fast_cpu: q expanded to fp32 once per token (the device reads uint4 and expands with bfl/bfh: the same
//    values), w = bfround(bf16f(w) * wscale) as idxs_load; per key row: 32-dim chunks, fma per head over d ascending
//    (std::fma = sycl::fma; bf16 x bf16 is exact in fp32, so fma == the old separate mul + add), epilogue sum += relu * w
//    with heads ascending and a SEPARATE mul + add (no contraction anywhere: the file is built -ffp-contract=off).
//    Writes the same tile maxima (tm) / pinned tile maxima (bm) / 8-row block keys (bk) the device's sub-group reduces
//    produce (the device's padded lanes score kNegInf = the -inf key, so they never raise a max).
//  - idx_select_fast_cpu: the provable floor (radix descent over the tile maxima, 3 x 8 bits, the same group split),
//    only the tiles whose max reaches the floor scanned, candidates in index order, then the exact top-k the UNCHANGED
//    topk_wg guarantees (ties to the lowest index, ascending). Rows < 16384 or > 4096 candidates (heavy ties): the old
//    full-row path (counted through `fallbacks` when given).
//  - idx_block_select_fast_cpu: the same floor/candidate scheme over the precomputed block keys (the newest visible
//    block is pinned by the score kernel's bk/bm, exactly as the old select pins it); < 2048 tiles: plain over all blocks.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "attn_args.hpp"
#include "attn_comp.hpp"

namespace xenithium::ds41::attn {
namespace {
constexpr int kFastCapC = 4096;     // the device's candidate list cap (kCapC in attn_index_fast.cpp)
constexpr int kFastTileRows = 16;   // tile = the device's 16-item sub-group
constexpr int kFastSelItems = 1024; // the select work-group (T::kSelItems)

// the device's kth_floor_n over ng group maxima (v[gi] = the max of group gi), 3 x 8-bit radix descent with
// topk_wg's digit scan: returns a floor with at least K of the ng values >= it (the K-th value's top bits).
uint32_t fast_kth_floor(const std::vector<uint32_t> &v, int K) {
  uint32_t mx = 0, mn = 0xFFFFFFFFu;
  for (const uint32_t x : v) {
    mx = x > mx ? x : mx;
    mn = x < mn ? x : mn;
  }
  if (mx == mn) return mx;
  int left = 32 - __builtin_clz(mx ^ mn);
  uint32_t prefix = left == 32 ? 0u : (mx >> left) << left;
  int need = K;
  for (int p = 0; p < 3 && left > 0; ++p) {
    const int wdt = left < 8 ? left : 8, shift = left - wdt;
    const uint32_t dmask = (1u << wdt) - 1u, himask = left == 32 ? 0u : ~((1u << left) - 1u);
    std::vector<uint32_t> H(256, 0);
    for (const uint32_t x : v)
      if ((x & himask) == prefix) H[(x >> shift) & dmask]++;
    // digit_from_top: the first bin from the top whose running count reaches `need`
    int cnt = 0, digit = 0, above = 0;
    for (int dg = static_cast<int>(dmask); dg >= 0; --dg) {
      const int prev = cnt;
      cnt += static_cast<int>(H[dg]);
      if (cnt >= need && prev < need) {
        digit = dg;
        above = prev;
        break;
      }
    }
    need -= above;
    prefix |= static_cast<uint32_t>(digit) << shift;
    left = shift;
  }
  return prefix;
}

// the device's group_floor: ng groups (1024 .. 16384, a multiple of 1024, <= Tn) of contiguous tiles, one max per group
uint32_t fast_group_floor(const uint32_t *tmt, int Tn, int K) {
  int ng = (Tn / kFastSelItems) * kFastSelItems;
  ng = ng > 16384 ? 16384 : ng;
  std::vector<uint32_t> v(static_cast<size_t>(ng));
  for (int gi = 0; gi < ng; ++gi) {
    const int g0 = static_cast<int>((static_cast<int64_t>(gi) * Tn) / ng), g1 = static_cast<int>((static_cast<int64_t>(gi + 1) * Tn) / ng);
    uint32_t vm = 0;
    for (int tl = g0; tl < g1; ++tl) vm = tmt[tl] > vm ? tmt[tl] : vm;
    v[static_cast<size_t>(gi)] = vm;
  }
  return fast_kth_floor(v, K);
}

// the exact top-k the unchanged topk_wg implements over (key, idx) pairs: (key desc, idx asc) taken, then ascending by idx
std::vector<int> fast_topk(const std::vector<uint32_t> &key, const std::vector<int> &idx, int K) {
  std::vector<int> o(idx.size());
  for (size_t i = 0; i < idx.size(); ++i) o[i] = static_cast<int>(i);
  auto better = [&](int x, int y) { return key[x] != key[y] ? key[x] > key[y] : idx[x] < idx[y]; };
  if (static_cast<int>(o.size()) > K) {
    std::nth_element(o.begin(), o.begin() + K, o.end(), better);
    o.resize(static_cast<size_t>(K));
  }
  std::sort(o.begin(), o.end(), [&](int x, int y) { return idx[x] < idx[y]; });
  std::vector<int> r;
  r.reserve(o.size());
  for (const int i : o) r.push_back(idx[static_cast<size_t>(i)]);
  return r;
}
}  // namespace

void idx_score_fast_cpu(const IdxScoreArgs &a, uint32_t *tm, uint32_t *bm, uint32_t *bk) {
  if (!a.q || !a.w || !(a.keys || a.keysq) || !a.visible || !a.score) throw std::invalid_argument("idx_score_fast_cpu: missing buffer");
  const bool cand = a.cblk != nullptr;
  if (cand && (!a.ncblk || a.cblk_w < 1)) throw std::invalid_argument("idx_score_fast_cpu: candidate variant needs cblk, cblk_w, ncblk");
  const int64_t tmst = (a.stride + 15) / 16, bkst = (a.stride + 7) / 8;
  for (int t = 0; t < a.tokens; ++t) {
    // the device's SLM: q fp32 (uint4 + bfl/bfh expand the same bf16 pairs) and the idxs_load weight rounding
    std::vector<float> qf(static_cast<size_t>(kIdxHeads) * kIdxDim), w(static_cast<size_t>(kIdxHeads));
    for (int i = 0; i < kIdxHeads * kIdxDim; ++i) qf[static_cast<size_t>(i)] = bf16f(a.q[static_cast<int64_t>(t) * kIdxHeads * kIdxDim + i]);
    for (int h = 0; h < kIdxHeads; ++h) w[static_cast<size_t>(h)] = bfround(bf16f(a.w[static_cast<int64_t>(t) * kIdxHeads + h]) * a.wscale);
    const uint16_t *keys = a.keys ? a.keys + static_cast<int64_t>(t) * a.keys_tok_stride : nullptr;
    float *sc = a.score + static_cast<int64_t>(t) * a.stride;
    const int vis = a.visible[t];
    const int rows = cand ? a.cblk_w * kCandBlock : a.width;
    for (int i = 0; i < rows; ++i) {
      int row = -1;  // the key row this lane scores, -1 = none
      if (!cand) {
        if (i < a.width) row = i;
      } else if (i < a.ncblk[t] * kCandBlock) {
        row = a.cblk[static_cast<int64_t>(t) * a.cblk_w + i / kCandBlock] * kCandBlock + i % kCandBlock;
      }
      float s = kNegInf;
      if (row >= 0 && row < vis) {
        const uint16_t *kp = keys ? keys + static_cast<int64_t>(row) * kIdxDim : nullptr;
        float acc[kIdxHeads];
        for (int h = 0; h < kIdxHeads; ++h) acc[h] = 0.f;
        for (int c = 0; c < 4; ++c) {  // the device's 32-dim chunks (kf[32] per chunk)
          float kf[32];
          if (kp) for (int j = 0; j < 32; ++j) kf[j] = bf16f(kp[c * 32 + j]);
          else for (int j = 0; j < 32; ++j) kf[j] = fp4_dec_elem(a.keysq + static_cast<int64_t>(row) * kIdxQBytes, a.keyss + static_cast<int64_t>(row) * kIdxSBytes, c * 32 + j, 32, false);
          for (int h = 0; h < kIdxHeads; ++h) {
            float x = acc[h];
            for (int j = 0; j < 8; ++j) {  // the device's float4 over the chunk's 32 dims
              const int b = h * kIdxDim + c * 32 + 4 * j;
              x = std::fma(qf[static_cast<size_t>(b + 0)], kf[4 * j + 0], x);
              x = std::fma(qf[static_cast<size_t>(b + 1)], kf[4 * j + 1], x);
              x = std::fma(qf[static_cast<size_t>(b + 2)], kf[4 * j + 2], x);
              x = std::fma(qf[static_cast<size_t>(b + 3)], kf[4 * j + 3], x);
            }
            acc[h] = x;
          }
        }
        float sum = 0.f;
        for (int h = 0; h < kIdxHeads; ++h) sum += (acc[h] > 0.f ? acc[h] : 0.f) * w[static_cast<size_t>(h)];  // separate mul + add, as the device's epilogue
        s = sum;
      }
      sc[i] = s;
    }
    if (tm) {  // the device writes the work-group's whole tile range; the selects read Tn = ceil(width/16) tiles, so the
      const int Tn = (a.width + kFastTileRows - 1) / kFastTileRows;  // unread tail (all-padding tiles) is not materialised
      const int pin = vis >= 1 ? (vis - 1) / kCandBlock : -1;
      for (int tile = 0; tile < Tn; ++tile) {
        uint32_t m16 = 0;
        for (int r = tile * kFastTileRows; r < (tile + 1) * kFastTileRows; ++r)
          if (r < a.width) m16 = std::max(m16, score_key(sc[r]));  // padding lanes: the device's key is the -inf key
        tm[static_cast<int64_t>(t) * tmst + tile] = m16;
        if (bm) bm[static_cast<int64_t>(t) * tmst + tile] = (pin >= 0 && tile == pin / 2) ? 0xFFFFFFFFu : m16;
      }
      if (bk && !cand) {  // the engine only passes bk for full rows (the candidate score passes null); the device's
        const int nb = (a.width + kCandBlock - 1) / kCandBlock;  // cand-mode bk write would index candidate rows, never read
        for (int b = 0; b < nb; ++b) {
          uint32_t m8 = 0;
          for (int r = b * kCandBlock; r < (b + 1) * kCandBlock; ++r)
            if (r < a.width) m8 = std::max(m8, score_key(sc[r]));
          bk[static_cast<int64_t>(t) * bkst + b] = b == pin ? 0xFFFFFFFFu : m8;
        }
      }
    }
  }
}

void idx_select_fast_cpu(const SelectArgs &a, const uint32_t *tm, int *fallbacks) {
  if (a.cblk) throw std::invalid_argument("idx_select_fast_cpu: full row only");
  if (a.topk < 1 || a.topk > kFastSelItems || !a.score || !a.visible || !a.ids || !a.nvalid) throw std::invalid_argument("idx_select_fast_cpu: bad arguments");
  const int64_t tmst = (a.stride + 15) / 16;
  for (int t = 0; t < a.tokens; ++t) {
    const float *sc = a.score + static_cast<int64_t>(t) * a.stride;
    const uint32_t *tmt = tm + static_cast<int64_t>(t) * tmst;
    const int n = a.width, vis = a.visible[t];
    int32_t *out = a.ids + static_cast<int64_t>(t) * a.topk;
    auto key = [&](int i) { return score_key(sc[i]); };
    const int Tn = (n + kFastTileRows - 1) / kFastTileRows;
    std::vector<uint32_t> ckey;
    std::vector<int> cidx;
    bool done = false;
    int npick = 0;  // the device's *cn: how many ids the select wrote (min(candidates, topk) / min(n, topk))
    if (n >= 16384 && a.topk <= kFastSelItems) {
      const uint32_t kfloor = fast_group_floor(tmt, Tn, a.topk);
      for (int tl = 0; tl < Tn; ++tl)  // the device's per-item ranges tile the row in index order: one pass below is the same list
        if (tmt[tl] >= kfloor) {
          const int r1 = std::min(n, (tl + 1) * kFastTileRows);
          for (int r = tl * kFastTileRows; r < r1; ++r)
            if (key(r) >= kfloor) {
              ckey.push_back(key(r));
              cidx.push_back(r);
            }
        }
      if (static_cast<int>(ckey.size()) <= kFastCapC) {
        const std::vector<int> pick = fast_topk(ckey, cidx, a.topk);
        for (size_t j = 0; j < pick.size(); ++j) out[static_cast<size_t>(j)] = pick[j];
        npick = static_cast<int>(pick.size());
        done = true;
      } else if (fallbacks) {
        ++*fallbacks;
      }
    }
    if (!done) {  // the old path: topk_long_wg over the whole row = the exact top-k of all n keys
      std::vector<uint32_t> allkey(static_cast<size_t>(n));
      std::vector<int> allidx(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        allkey[static_cast<size_t>(i)] = key(i);
        allidx[static_cast<size_t>(i)] = i;
      }
      const std::vector<int> pick = fast_topk(allkey, allidx, a.topk);
      for (size_t j = 0; j < pick.size(); ++j) out[static_cast<size_t>(j)] = pick[j];
      npick = static_cast<int>(pick.size());
    }
    // the device's post-loop: ids >= visible -> -1, nvalid = the count of real ids
    const int c = npick;
    int total = 0;
    for (int j = 0; j < a.topk; ++j) {
      int v = -1;
      if (j < c) {
        const int i = out[static_cast<size_t>(j)];
        v = i < vis ? i : -1;
      }
      out[static_cast<size_t>(j)] = v;
      total += v >= 0;
    }
    a.nvalid[t] = total;
  }
}

void idx_block_select_fast_cpu(const BlockSelectArgs &a, const uint32_t *bm, const uint32_t *bk, int *fallbacks) {
  if (a.blocks < 1 || !a.score || !a.visible || !a.cblk || !a.ncblk) throw std::invalid_argument("idx_block_select_fast_cpu: bad arguments");
  const int64_t tmst = (a.stride + 15) / 16, bkst = (a.stride + 7) / 8;
  const uint32_t ninf = score_key(kNegInf);
  for (int t = 0; t < a.tokens; ++t) {
    const uint32_t *bmt = bm + static_cast<int64_t>(t) * tmst, *bkt = bk + static_cast<int64_t>(t) * bkst;
    const int nb = (a.width + kCandBlock - 1) / kCandBlock, Tn = (a.width + kFastTileRows - 1) / kFastTileRows;
    int32_t *out = a.cblk + static_cast<int64_t>(t) * a.blocks;
    std::vector<uint32_t> ckey;
    std::vector<int> cidx;
    bool done = false;
    if (Tn >= 2048) {
      const uint32_t kfloor = fast_group_floor(bmt, Tn, a.blocks);
      for (int tl = 0; tl < Tn; ++tl)
        if (bmt[tl] >= kfloor)
          for (int b = tl * 2; b < tl * 2 + 2 && b < nb; ++b) {
            const uint32_t k = bkt[static_cast<size_t>(b)];
            if (k > ninf && k >= kfloor) {
              ckey.push_back(k);
              cidx.push_back(b);
            }
          }
      if (static_cast<int>(ckey.size()) <= kFastCapC) {
        const std::vector<int> pick = fast_topk(ckey, cidx, a.blocks);
        for (size_t j = 0; j < pick.size(); ++j) out[static_cast<size_t>(j)] = pick[j];
        a.ncblk[t] = static_cast<int32_t>(pick.size());
        done = true;
      } else if (fallbacks) {
        ++*fallbacks;
      }
    }
    if (!done) {  // the device's fallback: plain topk_wg<true> over all blocks, valid = key > the -inf key
      std::vector<uint32_t> allkey(static_cast<size_t>(nb));
      std::vector<int> allidx(static_cast<size_t>(nb));
      for (int b = 0; b < nb; ++b) {
        allkey[static_cast<size_t>(b)] = bkt[static_cast<size_t>(b)];
        allidx[static_cast<size_t>(b)] = b;
      }
      std::vector<uint32_t> vk;
      std::vector<int> vi;
      for (int b = 0; b < nb; ++b)
        if (allkey[static_cast<size_t>(b)] > ninf) {
          vk.push_back(allkey[static_cast<size_t>(b)]);
          vi.push_back(b);
        }
      const std::vector<int> pick = fast_topk(vk, vi, a.blocks);
      for (size_t j = 0; j < pick.size(); ++j) out[static_cast<size_t>(j)] = pick[j];
      a.ncblk[t] = static_cast<int32_t>(pick.size());
    }
  }
}

}  // namespace xenithium::ds41::attn
