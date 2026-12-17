// c774: draft TREES on the DeepSeek-1214 verify path, the host side (no SYCL; tests/ds41_tree_host.cpp).
// Built from B-Line Qwen's draft trees (include/xenithium/kernels/rows.hpp: tree_parent / tree_depth / seg_vpos, the accepted path's K / V moved
// to its slots afterwards like gqa_kv_move): a verify call of n <= kMaxRows rows may be a tree. Row 0 is the root (the last emitted token, not yet
// in the KV), every other row's parent is an earlier row. Row r sits at position pos0 + depth(r) (rope, window, compressor groups, indexer
// visibility) but keeps its PHYSICAL slot pos0 + r for everything a kernel indexes by row (the linear KV rows, the ring copy written after the call,
// the compressor's input rows).
// DeepSeek specifics (no Qwen file has them): the CSA / HCA compressor (ratio 2 pairs, ratio 1 per token) and the lightning indexer read the
// compressed rows of the positions before the row. The rows are split into TILES: tile 0 = the leading chain [0, nc) (row r's parent is r - 1),
// then every row whose parent is not the row before starts a tile (a run of consecutive depths). Tile 0 runs the existing kernels unchanged.
// A branch tile's compressed rows are computed by the same compressor launch on its own rows (start position pos0 + its first depth, the parent's
// row in the ratio-2 state slot), copied to a STASH (pool / index-key rows past the logical rows), and the logical rows get the chain's values back.
// Readers: the indexer of a branch tile scores with the stash keys swapped into the logical rows of its path (then swapped back); the attention
// core reads the stash rows through the selected ids, remapped in place (logical group -> stash row, same list order, so the same bits as a decode).
// After the walk the accepted path is moved into place (ring slots, ratio-2 state, pool / key rows): accept_plan().
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::arch::ds41 {

struct TreeLayout {
  static constexpr int kMaxRows = 16;  // = SeqState::kMaxVerify (4-bit parents in Qwen's tree word; 32-bit ancestor masks here)
  struct Tile {
    int r0 = 0, m = 0;  // rows [r0, r0 + m)
    int d0 = 0;         // depth of row r0 (positions pos0 + d0 ..)
    int parent = -1;    // row r0's parent (-1 for tile 0)
  };
  int n = 0, nc = 0, max_depth = 0;
  int par[kMaxRows] = {}, depth[kMaxRows] = {};
  uint32_t anc[kMaxRows] = {};  // bit a: row a is row r's ancestor or r itself
  std::vector<Tile> tiles;
  bool chain() const { return nc == n; }
  // row r's ancestor-or-self at depth d (d <= depth[r]), -1 when none
  int at_depth(int r, int d) const {
    if (d < 0 || d > depth[r]) return -1;
    while (depth[r] > d) r = par[r];
    return r;
  }
};

inline TreeLayout tree_layout(const int *par, int n) {
  TreeLayout t;
  if (n < 1 || n > TreeLayout::kMaxRows) throw std::invalid_argument("tree_layout: 1.." + std::to_string(TreeLayout::kMaxRows) + " rows");
  if (par[0] != -1) throw std::invalid_argument("tree_layout: row 0 is the root (parent -1)");
  t.n = n;
  for (int r = 0; r < n; ++r) {
    if (r > 0 && (par[r] < 0 || par[r] >= r)) throw std::invalid_argument("tree_layout: row " + std::to_string(r) + "'s parent must be an earlier row");
    t.par[r] = par[r];
    t.depth[r] = r == 0 ? 0 : t.depth[par[r]] + 1;
    t.anc[r] = (r == 0 ? 0u : t.anc[par[r]]) | (1u << r);
    if (t.depth[r] > t.max_depth) t.max_depth = t.depth[r];
  }
  t.nc = 1;
  while (t.nc < n && par[t.nc] == t.nc - 1) ++t.nc;
  for (int r = 0; r < n;) {
    TreeLayout::Tile tl;
    tl.r0 = r;
    tl.d0 = t.depth[r];
    tl.parent = par[r];
    int e = r + 1;
    while (e < n && par[e] == e - 1) ++e;
    tl.m = e - r;
    t.tiles.push_back(tl);
    r = e;
  }
  // siblings must differ: two rows with the same parent at the same position would be the same path twice (the walk takes the first)
  return t;
}

// The group a row completes in a ratio-q compressor (q = 1: every row; q = 2: odd positions), -1 = none.
inline int64_t tree_group_of(const TreeLayout &t, int64_t pos0, int r, int q) {
  const int64_t vp = pos0 + t.depth[r];
  if (q < 1) return -1;
  return (vp + 1) % q == 0 ? (vp + 1) / q - 1 : -1;
}

// The stash rows a reader of row r (or of a tile whose deepest row is r) needs in place of the logical rows: every BRANCH row (>= nc) on r's
// path that completes a group. pairs (logical group, tree row).
struct StashUse {
  int64_t group;
  int row;
};
inline std::vector<StashUse> tree_stash_uses(const TreeLayout &t, int64_t pos0, int r, int q) {
  std::vector<StashUse> u;
  for (int a = t.nc; a < t.n; ++a)
    if ((t.anc[r] >> a) & 1u) {
      const int64_t g = tree_group_of(t, pos0, a, q);
      if (g >= 0) u.push_back({g, a});
    }
  return u;
}

// The parent row whose compressor input a branch tile's ratio-2 launch needs in state slot 0 (its first row completes the parent's group), or -1.
inline int tree_tile_state_row(const TreeLayout &t, int64_t pos0, const TreeLayout::Tile &tl, int q) {
  if (q != 2 || tl.parent < 0 || tl.parent >= t.n) return -1;
  return ((pos0 + tl.d0) % 2 == 1) ? tl.parent : -1;
}

// Greedy walk (Qwen batch_engine): from the root, emit the row's pick; continue with the child whose token is that pick. path[0] = 0.
// picks[r] = the trunk's token at row r; toks[r] = row r's token (row 0's is the fed root). Returns the walked rows (the path); the emitted
// tokens are picks[path[i]] for every i.
inline std::vector<int> tree_walk(const TreeLayout &t, const int32_t *toks, const int32_t *picks) {
  std::vector<int> path{0};
  for (int j = 0;;) {
    const int32_t tok = picks[j];
    int c = -1;
    for (int x = j + 1; x < t.n && c < 0; ++x)
      if (t.par[x] == j && toks[x] == tok) c = x;
    if (c < 0) break;
    path.push_back(c);
    j = c;
  }
  return path;
}

// ---- the accept plan: what Forward::rollback_tree copies, in order ----------------------------------------------------------------------
// One STREAM per layer (copies run in list order; streams are independent). Element offsets:
//   kRing:   ring (dst) <- ring (src)  moves of the path rows to their slots (ascending depth: a move never reads a slot an earlier move wrote)
//   kRsave:  ring (dst) <- rsave (src) the dropped physical rows' slots get their saved rows back (after the moves)
//   kStKv / kStSc: compressor state slot (dst) <- csave kv / score row (src) of the path row at that position (ratio 2 owners)
//   kPool / kKeys: logical pool / index-key row (dst) <- stash row (src) for the branch rows of the path (owners; dst / src in ROWS)
struct TreeCopy {
  enum Kind { kRing, kRsave, kStKv, kStSc, kPool, kKeys };
  Kind kind = kRing;
  int64_t dst = 0, src = 0;  // rows: ring slot / rsave row / state slot / csave row / pool row / stash row (stash_row0 + tree row)
};
inline std::vector<TreeCopy> accept_plan(const TreeLayout &t, int64_t pos0, const int *path, int keep, int ratio, bool owner, bool keys,
                                         int window, int64_t stash_row0) {
  if (keep < 1 || keep > t.n || path[0] != 0) throw std::invalid_argument("accept_plan: the path starts at the root and keeps 1..n rows");
  for (int d = 1; d < keep; ++d)
    if (path[d] <= path[d - 1] || t.par[path[d]] != path[d - 1]) throw std::invalid_argument("accept_plan: not a root path");
  std::vector<TreeCopy> o;
  for (int d = 1; d < keep; ++d)
    if (path[d] != d) o.push_back({TreeCopy::kRing, (pos0 + d) % window, (pos0 + path[d]) % window});
  for (int r = keep; r < t.n; ++r) o.push_back({TreeCopy::kRsave, (pos0 + r) % window, r});
  if (owner && ratio > 1) {
    const int64_t E = pos0 + keep;
    for (int64_t p = E / ratio * ratio; p < E; ++p) {
      if (p < pos0) throw std::runtime_error("accept_plan: a compressor group started before the call (ratio > 2)");
      const int row = path[p - pos0];
      o.push_back({TreeCopy::kStKv, p % ratio, row});
      o.push_back({TreeCopy::kStSc, p % ratio, row});
    }
  }
  if (owner && ratio > 0)
    for (int d = 1; d < keep; ++d) {
      const int a = path[d];
      if (a < t.nc) continue;
      const int64_t g = tree_group_of(t, pos0, a, ratio);
      if (g < 0) continue;
      o.push_back({TreeCopy::kPool, g, stash_row0 + a});
      if (keys) o.push_back({TreeCopy::kKeys, g, stash_row0 + a});
    }
  return o;
}

}  // namespace xenithium::arch::ds41
