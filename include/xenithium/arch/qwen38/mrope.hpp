// Xenithium · qwen38 M-RoPE host side (c109x, XEN_QWEN38_MROPE=1): the rope rows of a prefill chunk that holds image tokens.
//
// Qwen3.8's text model gives a text row at sequence position P the 3-D position (P + d, P + d, P + d) (d <= 0 after an image)
// and the k-th token of an image of gh x gw merged tokens (s + 0, s + k / gw, s + k % gw), s = P - k + d; after the image's
// last token d += max(gh, gw) - tokens (model::Mrope::row, the same rule as qwen35 and the reference's get_rope_index).
// Frequency i takes the h (w) position where i % 3 == 1 (2) inside its section, else t (model::Mrope::pick). The attention q / k
// and the indexer's q use the row's own rope row; a compressed index key the row of its block's FIRST token (kernels::
// qsa_key_rope_row). Rows after the last image are text again: their rope row is the 1-D table's row P + d, which the
// segment record's kSegRope word carries (tier base + d), so only chunks with image ids need rows.
#pragma once

#include <cstdint>
#include <vector>

#include "xenithium/model/vision.hpp"

namespace xenithium::arch::qwen38 {

inline constexpr int kMropeRow = 64;  // bf16 per rope row (cos 32 | sin 32)

// Rope rows of the chunk (ids at positions pos0 ..), d in / out: out[r * 64 ..] for every row. image(id, MropeImage &) -> bool
// names an image id's grid. Returns whether the chunk held an image id (ids >= vocab); when false out is untouched and d
// is unchanged.
template <class ImageFn>
bool mrope_chunk_rows(const model::Mrope &mr, const uint16_t *table, int64_t pos0, const int32_t *ids, int m, int64_t vocab, int64_t &d, ImageFn &&image,
                      std::vector<uint16_t> &out) {
  bool any = false;
  for (int r = 0; r < m && !any; ++r) any = ids[r] >= vocab;
  if (!any) return false;
  out.resize(static_cast<size_t>(m) * kMropeRow);
  model::MropeImage im;
  for (int r = 0; r < m; ++r) {
    const bool img = ids[r] >= vocab && image(ids[r], im);
    int64_t thw[3];
    model::Mrope::row(pos0 + r, d, img ? &im : nullptr, img ? static_cast<int>(ids[r] - im.base) : 0, thw);
    mr.compose(table, kMropeRow, thw, out.data() + static_cast<size_t>(r) * kMropeRow);
  }
  return true;
}

// A snapshot / spill record's aux word: the YaRN tier base (>= 0, 32 bits) with the M-RoPE delta (<= 0) in the high half, so a
// text-only record is the old word.
inline int64_t mrope_pack(int64_t rope_delta, int64_t mrope_d) { return static_cast<int64_t>(static_cast<uint64_t>(mrope_d) << 32 | static_cast<uint32_t>(rope_delta)); }
inline int64_t mrope_unpack_tier(int64_t w) { return static_cast<int64_t>(static_cast<uint32_t>(w)); }
inline int64_t mrope_unpack_d(int64_t w) { return w >> 32; }

}  // namespace xenithium::arch::qwen38
