// qwen38 merged prefill call: the host-side planner (header only, no SYCL, host-testable).
//
// A prompt call of several sequences (core::StepModel::prefill_begin_many) runs on the model's rows-by-owner path
// (prefill.cpp "a prefill call's rows by owner") with ONE LANE PER SEGMENT: a lane is a contiguous run of the call's rows
// that goes through each mixer and each GDN / QSA call of its own, so the sequence state stays per slot (GDN S / window /
// log by slot and parity, the QSA cache and the KV pages by slot, the PLE ring by slot), and the row-wise work (the HC
// mixers' norms, the MoE: one pass over all lanes' rows, so the expert weights are read once per call instead of once per
// prompt) is batched. The planner decides the rows, the lanes and the slice records; it never touches a device.
//
// A segment's rows are not padded: a lane is exactly one segment (padding rows would run through the GDN scan as tokens).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::arch::qwen38::pfm {

// Segment rows a merged lane may carry. The lower bound keeps every group of two or more at kPfOwnerMinRows (128) rows
// or more in all (the rows-by-owner path's own minimum) and lanes where the sums' sends were measured; the upper bound
// is what the extra lanes' split buffers (lanes past the four of a long call) are sized for.
inline constexpr int kSegMin = 64;
inline constexpr int kSegMax = 128;
inline constexpr int kMaxLanes = 16;  // = Head::kRows / 4: the head holds one row per member

// What the model knows of a slot when it is asked whether a prompt of n tokens may share a call.
struct Check {
  int n = 0;
  int64_t pos = 0, cap = 0;       // the slot's position and the KV capacity
  bool text_only = true;          // every id < vocab (an image's rows carry their own rope: M-RoPE is not wired on this arch)
  bool broken = false;            // a slot a failed call left
  bool pending = false;           // a verify waits for its commit
  bool pf_committed = false;      // the last call on the slot was a prefill call
  int last_rows = 0;              // the rows the last step kept (the GDN replays them in the call's first slice)
  int path = 0;                   // a tree step's kept branch (0 = a chain)
  int gdn_rows = 4;               // kernels::kGdnRows: the most rows the many-row GDN replays
  bool prompt_logprobs = false;   // never merged (the engine does not ask; a model-side guard)
};

// Why a prompt may not share a call (empty = it may). The rule mirrors Model::prefill's own refusals plus the lane limits.
inline std::string refuse(const Check &c) {
  if (c.n < kSegMin || c.n > kSegMax) return "rows outside the lane bounds";
  if (!c.text_only) return "image rows";
  if (c.broken) return "broken slot";
  if (c.pending) return "a verify waits for its commit";
  if (c.pos < 0 || c.pos + c.n > c.cap) return "past the KV capacity";
  if (!c.pf_committed && c.last_rows > c.gdn_rows) return "a step kept more rows than the GDN replays";
  if (!c.pf_committed && c.last_rows > 0 && c.path != 0) return "a tree step kept a branch";
  if (c.prompt_logprobs) return "prompt logprobs";
  return {};
}
inline bool mergeable(const Check &c) { return refuse(c).empty(); }

struct SegIn {
  int slot = 0;
  int n = 0;
  int64_t pos = 0;       // the slot's position (the segment's first row)
  int last_rows = 0;     // pending rows the first slice replays (0 once a prefill call committed)
  int64_t rope = 0;      // the slot's YaRN tier base (qsa.hpp), carried in every slice record
  int gdn_par = 0;       // the slot's GDN parity
};

struct Lane {
  int slot = 0;
  int row0 = 0, m = 0;   // the call's rows [row0, row0 + m)
  int64_t pos = 0;       // absolute position of the lane's first row
  int gp0 = 0;           // the slot's GDN parity as the lane starts
  int accept = 0;        // the first slice's accept count
  int64_t rope = 0;
  int w0 = 0;            // its first slice record in the call's lane records
  int head_row() const { return row0 + m - 1; }  // the row the head reads for this member
  int slices() const { return (m + 3) / 4; }
};

struct Plan {
  std::vector<Lane> lanes;
  int rows = 0;          // the call's rows in all
  int slices = 0;        // the lane records in all
};

// Plan one call. rows_cap: the most rows in a call (min(prefill_chunk, kMaxLanes * kSegMax)). Slots must differ.
// Returns false (and says why in *err) when the group may not share a call.
inline bool plan(const std::vector<SegIn> &in, int rows_cap, Plan &out, std::string *err = nullptr) {
  auto fail = [&](const std::string &why) {
    if (err) *err = why;
    return false;
  };
  out = Plan{};
  if (in.size() < 2) return fail("a merged call has at least two sequences");
  if (in.size() > static_cast<size_t>(kMaxLanes)) return fail("more sequences than lanes");
  int row = 0, w = 0;
  for (size_t i = 0; i < in.size(); ++i) {
    for (size_t j = 0; j < i; ++j)
      if (in[j].slot == in[i].slot) return fail("a slot once per call");
    if (in[i].n < kSegMin || in[i].n > kSegMax) return fail("segment rows outside the lane bounds");
    Lane l;
    l.slot = in[i].slot;
    l.row0 = row;
    l.m = in[i].n;
    l.pos = in[i].pos;
    l.gp0 = in[i].gdn_par;
    l.accept = in[i].last_rows;
    l.rope = in[i].rope;
    l.w0 = w;
    out.lanes.push_back(l);
    row += l.m;
    w += l.slices();
  }
  if (row > rows_cap) return fail("more rows than the call holds");
  out.rows = row;
  out.slices = w;
  return true;
}

// One 4-row slice's record (the kernels' kSegPos / kSegRope / kSegAccept / kSegParity / kSegSlot words, rows.hpp).
struct SliceRec {
  int64_t pos = 0, rope = 0;
  int accept = 0, parity = 0, slot = 0;
};

// The lanes' slice records in lane order: a lane's slice s starts at pos + 4 s; its first slice replays the slot's own
// pending rows (accept), the later ones the 4 rows of the slice before; the parity is the slot's own (one commit).
inline std::vector<SliceRec> lane_records(const Plan &p) {
  std::vector<SliceRec> r;
  for (const Lane &l : p.lanes)
    for (int s = 0; s < l.slices(); ++s) r.push_back({l.pos + 4 * s, l.rope, s > 0 ? 4 : l.accept, l.gp0, l.slot});
  return r;
}

// The host-side PLE rows' context: each member's rows start at its own row0 and read its own slot's n-gram context.
// (The plan only names them; the model advances each slot's context, in lane order.)

// A merged call's bookkeeping per slot once it ran: one commit, so the parity flips once.
struct Done {
  int slot = 0;
  int64_t pos = 0;
  int gdn_par = 0;
};
inline std::vector<Done> after(const Plan &p) {
  std::vector<Done> d;
  for (const Lane &l : p.lanes) d.push_back({l.slot, l.pos + l.m, l.gp0 ^ 1});
  return d;
}

// c110x PF_FUSED: members (one per prompt) grouped into at most kMaxGroups contiguous groups. A group is ONE comm lane
// (one sum / share / wait per module, one out GEMM), its members run their state kernels one after the other on the
// group's rows. The group's rows are the members' rows in order.
inline constexpr int kMaxGroups = 4;  // = the lane buffers of full size (model.cpp: lanes >= kPfLanesMax carry kSegMax rows only)
struct Group {
  int mem0 = 0, mem1 = 0;  // members [mem0, mem1)
  int row0 = 0, m = 0;     // the call's rows [row0, row0 + m)
  int w0 = 0;              // the first member's first slice record
};
// Every member's last position in compressed blocks must stay within the select-free range: the QSA score / select pair
// is tied to one segment, so a fused group may not need it (kQsaTopBlocks = 512 blocks of kQsaCompress = 4 tokens).
inline bool fusable(const Plan &p, int top_blocks = 512, int compress = 4) {
  if (p.lanes.size() < 2) return false;
  for (const Lane &l : p.lanes)
    if ((l.pos + l.m) / compress > top_blocks) return false;
  return true;
}
// Contiguous member ranges with balanced rows: group g ends at the first member boundary whose running row count reaches
// rows * (g + 1) / groups, and every group keeps at least one member. groups is clamped to [1, min(members, kMaxGroups)].
inline std::vector<Group> fuse(const Plan &p, int groups) {
  const int n = static_cast<int>(p.lanes.size());
  groups = std::max(1, std::min({groups, n, kMaxGroups}));
  std::vector<Group> out;
  int i = 0;
  for (int g = 0; g < groups; ++g) {
    Group G;
    G.mem0 = i;
    G.row0 = i < n ? p.lanes[static_cast<size_t>(i)].row0 : p.rows;
    G.w0 = i < n ? p.lanes[static_cast<size_t>(i)].w0 : p.slices;
    const int left = groups - g - 1;  // groups after this one: leave each a member
    const int64_t target = static_cast<int64_t>(p.rows) * (g + 1) / groups;
    int row = G.row0;
    do {
      row += p.lanes[static_cast<size_t>(i)].m;
      ++i;
    } while (i < n - left && row < target);
    if (g == groups - 1) {
      while (i < n) row += p.lanes[static_cast<size_t>(i++)].m;
    }
    G.mem1 = i;
    G.m = row - G.row0;
    out.push_back(G);
  }
  return out;
}

}  // namespace xenithium::arch::qwen38::pfm
