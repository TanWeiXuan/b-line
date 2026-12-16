// Xenithium · ds41: the two-level (candidate-block) indexer flow of layers 20 .. 39, as plain host code (no SYCL, no device).
//
// DeepSeek-V4.1-Flash's index layers are 2, 8, 14 (full-row top-512), 20 (the candidate source) and 24, 28, 32, 36 (level two):
//   layer 20      scores every visible key row, keeps the 2048 best blocks of 8 rows (block score = best row, the newest visible block
//                 pinned in) as the candidate set, and still takes ITS OWN top-512 from the unmasked scores.
//   layers 24..36 score ONLY the rows of those candidate blocks (<= 16384 rows instead of up to 1M) and take their top-512 from them.
//   the layers between index layers (21-23, 25-27, ...) reuse the ids of the nearest index layer below, nothing to do here.
// The kernels and their CPU twins already exist (attn_idx_score with cblk, attn_idx_block_select, attn_idx_select with cblk); what this header
// adds is the ORDER, the sizes and the carry between layers, written once so the device forward (forward.cpp) and the host tests run the same code:
// the forward fills `Ops` with kernel launches, the host test fills it with the CPU twins and compares with the M1 reference (ref_attn.cpp).
//
// Switch: XEN_DS41_CAND=1 turns the flow on. Default OFF: the forward then still throws for layers 20 and 24+ exactly as before.
//
// Our port on Niluthon's Xenithium (Apache-2.0); the formulas follow the DeepSeek-V4.1 reference model.py (MIT).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>

namespace xenithium::ds41::cand {

constexpr int kBlockRows = 8;  // rows per candidate block (attn kCandBlock; config candidate_block_size)

// XEN_DS41_CAND: unset / "" / "0" = off (default), anything else = on.
inline bool enabled() {
  const char *e = std::getenv("XEN_DS41_CAND");
  return e && *e && std::string(e) != "0";
}

enum class Mode {
  none,    // layer has no indexer of its own (reuses the ids of the layer below)
  full,    // layers 2, 8, 14: score all visible rows, top-k
  source,  // layer 20: as full, plus block select -> candidate carry (its own top-k stays unmasked)
  uses,    // layers 24, 28, 32, 36: score only the carried candidate blocks, top-k among them
};

inline Mode mode_of(bool index_source, bool candidate_source, bool uses_candidates) {
  if (!index_source) return Mode::none;
  if (candidate_source) return Mode::source;
  return uses_candidates ? Mode::uses : Mode::full;
}
inline const char *mode_name(Mode m) {
  switch (m) {
    case Mode::none: return "none";
    case Mode::full: return "full";
    case Mode::source: return "source";
    case Mode::uses: return "uses";
  }
  return "?";
}

// blocks a call keeps: the configured count, or every block when the row has fewer (a short context)
inline int blocks_for(int64_t width, int max_blocks) {
  const int64_t nb = (width + kBlockRows - 1) / kBlockRows;
  return static_cast<int>(nb < max_blocks ? nb : max_blocks);
}
// the score buffer's row stride: a multiple of 8 so that blocks * 8 candidate scores always fit a row that holds `rows` full-row scores
inline int64_t score_stride(int64_t rows) { return (rows + kBlockRows - 1) / kBlockRows * kBlockRows; }

// what layer 20 left for the layers after it in the SAME call (a call = one prefill chunk or one decode step; the forward clears it per call)
struct Carry {
  bool valid = false;
  int blocks = 0;     // cblk row stride = blocks kept at most per token (BlockSelectArgs::blocks)
  int64_t width = 0;  // key rows the source scored
  void clear() { *this = Carry(); }
};

// The five steps, as the caller implements them over its own buffers. `blocks` is the cblk row stride of the call.
struct Ops {
  std::function<void()> score_full;                 // scores of every visible row -> score buffer
  std::function<void(int blocks)> block_select;     // score buffer -> cblk / ncblk (the carry)
  std::function<void(int blocks)> score_cand;       // scores of the carried blocks' rows only -> score buffer (ncblk * 8 per token)
  std::function<void()> select_full;                // top-k over the full row -> ids
  std::function<void(int blocks)> select_cand;      // top-k over the carried blocks' rows -> ids (positions mapped through cblk)
};

// One layer's indexer, in the order the reference runs it. `width` = key rows written so far (> 0), `max_blocks` = config candidate_topk_blocks.
// Throws std::logic_error when a level-two layer has no carry of this call (layer 20 did not run before it, or the row width changed).
inline void indexer_step(Mode m, int64_t width, int max_blocks, Carry &carry, const Ops &ops) {
  switch (m) {
    case Mode::none:
      return;
    case Mode::full:
      ops.score_full();
      ops.select_full();
      return;
    case Mode::source: {
      const int blocks = blocks_for(width, max_blocks);
      ops.score_full();
      ops.block_select(blocks);
      carry.valid = true;
      carry.blocks = blocks;
      carry.width = width;
      ops.select_full();  // the source's own top-k reads the UNMASKED scores
      return;
    }
    case Mode::uses:
      if (!carry.valid) throw std::logic_error("ds41 cand: a level-two index layer ran before the candidate source of this call");
      if (carry.width != width) throw std::logic_error("ds41 cand: the candidate carry was made for " + std::to_string(carry.width) + " rows, this layer scores " + std::to_string(width));
      ops.score_cand(carry.blocks);
      ops.select_cand(carry.blocks);
      return;
  }
}

}  // namespace xenithium::ds41::cand
