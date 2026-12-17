// Xenithium · ds41 attention: KV / state layout of the attention ops (DESIGN 1.5). Host-only arithmetic, no device code.
//   (a) window ring: 128 x 512 bf16 per backbone layer, slot = position % 128 (kv_prep writes it, the decode core reads it);
//   (b) compressed rows POOLED BY SOURCE: one pool per kv-source layer {2, 8, 14, 20} (rows of 512), read by every later layer of
//       the same source (layer 3-7 read 2, 8-13 read 8, 14-19 read 14, 20-39 read 20); row j = group j (positions j*r .. j*r+r-1);
//   (c) indexer keys likewise, 128 wide, same row index as (b);
//   (d) compressor running state (ratio 2 sources only): 2 x 512 fp32 for kv and for score.
// Pools are paged in 64-token pages (rows_per_page = 64 / ratio) so the engine's KvPages class can own them.
// Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "attn_core.hpp"

namespace xenithium::ds41::attn {

enum class Fmt : uint8_t { bf16, nvfp4 };  // nvfp4: fp4 e2m1 + e4m3 scale per 16 (kv rows), e8m0 per 32 (index rows)

struct KvLayout {
  static constexpr int kPageTokens = 64;
  int layers = 0;
  std::vector<int> ratio;      // per layer (0 = window only)
  std::vector<int> sources;    // kv-source layers, ascending
  std::vector<int> src_of;     // per layer: index into sources (-1 = none)

  static KvLayout make(const std::vector<int> &compress_ratios, int layers, const std::vector<int> &kv_sources) {
    KvLayout l;
    l.layers = layers;
    l.ratio.assign(compress_ratios.begin(), compress_ratios.begin() + layers);
    l.sources = kv_sources;
    l.src_of.assign(static_cast<size_t>(layers), -1);
    for (int i = 0; i < layers; ++i) {
      if (l.ratio[static_cast<size_t>(i)] == 0) continue;
      for (size_t s = 0; s < l.sources.size(); ++s)
        if (l.sources[s] <= i && l.ratio[static_cast<size_t>(l.sources[s])] == l.ratio[static_cast<size_t>(i)]) l.src_of[static_cast<size_t>(i)] = static_cast<int>(s);
      if (l.src_of[static_cast<size_t>(i)] < 0) throw std::invalid_argument("KvLayout: a compressing layer has no kv source before it");
    }
    return l;
  }
  int src_ratio(int s) const { return ratio[static_cast<size_t>(sources[static_cast<size_t>(s)])]; }
  // rows of source s once `tokens` tokens are in (completed groups)
  int64_t rows(int s, int64_t tokens) const { return tokens / src_ratio(s); }
  int rows_per_page(int s) const { return kPageTokens / src_ratio(s); }
  int64_t pages(int /*s*/, int64_t tokens) const { return (tokens + kPageTokens - 1) / kPageTokens; }
  struct RowAddr {
    int64_t page;
    int in_page;
  };
  RowAddr row_addr(int s, int64_t row) const { return {row / rows_per_page(s), static_cast<int>(row % rows_per_page(s))}; }

  static int64_t kv_row_bytes(Fmt f) { return f == Fmt::bf16 ? kD * 2 : kD / 2 + kD / 16; }                 // 1024 | 288
  static int64_t idx_row_bytes(Fmt f) { return f == Fmt::bf16 ? kIdxDim * 2 : kIdxDim / 2 + kIdxDim / 32; }  // 256 | 68
  int64_t page_bytes(int s, Fmt f) const { return rows_per_page(s) * (kv_row_bytes(f) + idx_row_bytes(f)); }
  static int64_t ring_bytes_per_layer() { return static_cast<int64_t>(kWindow) * kD * 2; }
  int64_t ring_offset(int layer) const { return layer * ring_bytes_per_layer(); }
  int64_t ring_bytes() const { return layers * ring_bytes_per_layer(); }
  int64_t state_bytes() const {  // ratio-2 sources: ratio x 512 x (kv + score) fp32
    int64_t b = 0;
    for (size_t s = 0; s < sources.size(); ++s)
      if (src_ratio(static_cast<int>(s)) > 1) b += static_cast<int64_t>(src_ratio(static_cast<int>(s))) * kD * 4 * 2;
    return b;
  }
  // pool bytes for `tokens` tokens (rounded up to whole pages) plus ring and state
  int64_t sequence_bytes(int64_t tokens, Fmt f) const {
    int64_t b = ring_bytes() + state_bytes();
    for (size_t s = 0; s < sources.size(); ++s) b += pages(static_cast<int>(s), tokens) * page_bytes(static_cast<int>(s), f);
    return b;
  }
  // exact (no page rounding) pool bytes per token, summed over sources
  double pool_bytes_per_token(Fmt f) const {
    double b = 0;
    for (size_t s = 0; s < sources.size(); ++s) b += static_cast<double>(kv_row_bytes(f) + idx_row_bytes(f)) / src_ratio(static_cast<int>(s));
    return b;
  }
};

}  // namespace xenithium::ds41::attn
