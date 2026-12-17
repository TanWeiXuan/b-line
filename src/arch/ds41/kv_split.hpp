// Xenithium · ds41 c715: token-split KV (host arithmetic + exact reference merges). One session's compressed rows are spread over N cards
// (N = 4 on the EP4/TP4 layout), so each card holds 1/N of the pools and the indexer keys: 1M tokens bf16 3.125 GiB -> 0.78 GiB per card,
// nvfp4 0.869 -> 0.217 GiB per card (x 8 sessions = 1.74 GiB).
//
// Ownership: by 64-token PAGE, round robin: page p (tokens 64p .. 64p+63) lives on card p % N. Rows of a ratio-r source: rows_per_page
// rpp = 64 / r, row j is in page j / rpp, local row = (page / N) * rpp + j % rpp. Round robin (not contiguous ranges) keeps the cards
// equally full at every context length and a decode step appends to one card only; a page is also whole 8-row candidate blocks.
//
// Attention (flash-decoding): every card scores the query against ITS selected rows and returns per (token, head) unnormalised partials
// (acc_c, m_c, l_c), acc_c = sum_i exp(s_i - m_c) v_i, l_c = sum_i exp(s_i - m_c), m_c = max_i s_i (-inf and no rows = no partial). The merge is the
// associative log-sum-exp combine: M = max_c m_c; L = exp(sink - M) + sum_c exp(m_c - M) l_c; out = (sum_c exp(m_c - M) acc_c) / L.
// It is exactly the merge the single-card core already does over its tile splits (attn_core.hpp merge_item), only the partials come from other
// cards: real-number identical to the unsplit softmax (the sink counted once), float32 rounding differs only by the order of the sums.
//
// Indexer: every card scores the (replicated) query against ITS key rows and selects its local top-k by (score desc, row asc); the global top-k
// is the top-k of the union by the same order (a row in the global top-k is in the top-k of its own card), ties included.
// Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace xenithium::ds41::split {

struct RowMap {
  int ncards = 4;
  int rpp = 32;  // rows per 64-token page: 64 / ratio
  static RowMap make(int ncards, int ratio) { return {ncards, 64 / ratio}; }
  int owner(int64_t j) const { return static_cast<int>((j / rpp) % ncards); }
  int64_t local(int64_t j) const { return (j / rpp / ncards) * rpp + j % rpp; }
  int64_t global(int card, int64_t lr) const { return ((lr / rpp) * ncards + card) * rpp + lr % rpp; }
  // rows of `card` among the global rows [0, V)
  int64_t local_count(int card, int64_t V) const {
    const int64_t P = V / rpp, rem = V % rpp;
    const int64_t full = P > card ? (P - card + ncards - 1) / ncards : 0;
    return full * rpp + (P % ncards == card ? rem : 0);
  }
  // pool rows one card allocates for `max_ctx` tokens (whole pages, +1 like SeqState)
  int64_t card_rows(int64_t max_ctx) const {
    const int64_t pages = (max_ctx + 63) / 64;
    return (pages + ncards - 1) / ncards * rpp + 1;
  }
};

// bytes per card of one session's pools + index keys over all kv sources (ratios of the sources), `row_bytes` = 1280 bf16 / 356 nvfp4
inline int64_t card_pool_bytes(int ncards, const std::vector<int> &source_ratios, int64_t max_ctx, int64_t row_bytes) {
  int64_t b = 0;
  for (int r : source_ratios) b += RowMap::make(ncards, r).card_rows(max_ctx) * row_bytes;
  return b;
}

// ---- reference merges (double accumulation; the device uses float, tolerance in the gate) -------------------------------------------------
struct Partial {
  std::vector<double> acc;  // [dims]
  double m = -INFINITY, l = 0;
};
// out[d] = merged attention output, `sink` = the head's attention sink logit
inline std::vector<double> lse_merge(const std::vector<Partial> &parts, double sink, int dims) {
  double M = -INFINITY;
  for (const Partial &p : parts) M = std::max(M, p.m);
  std::vector<double> out(static_cast<size_t>(dims), 0.0);
  if (M == -INFINITY) return out;
  double L = std::exp(sink - M);
  for (const Partial &p : parts) {
    if (p.m == -INFINITY) continue;
    const double w = std::exp(p.m - M);
    L += w * p.l;
    for (int d = 0; d < dims; ++d) out[static_cast<size_t>(d)] += w * p.acc[static_cast<size_t>(d)];
  }
  for (double &v : out) v /= L;
  return out;
}
struct Cand {
  int32_t id;  // global row, -1 = empty
  float score;
};
// the k best by (score desc, id asc), ids ascending
inline std::vector<int32_t> topk_merge(std::vector<Cand> c, int k) {
  c.erase(std::remove_if(c.begin(), c.end(), [](const Cand &x) { return x.id < 0; }), c.end());
  std::sort(c.begin(), c.end(), [](const Cand &a, const Cand &b) { return a.score > b.score || (a.score == b.score && a.id < b.id); });
  if (static_cast<int>(c.size()) > k) c.resize(static_cast<size_t>(k));
  std::vector<int32_t> ids;
  for (const Cand &x : c) ids.push_back(x.id);
  std::sort(ids.begin(), ids.end());
  return ids;
}

}  // namespace xenithium::ds41::split
