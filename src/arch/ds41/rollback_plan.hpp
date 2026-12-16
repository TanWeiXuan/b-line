// c749: the undo list of Forward::rollback as a pure function (host-testable: tests/ds41_spec_host.cpp). Host-only, no SYCL.
// A verify call fed n rows at pos0 (continuation, pos0 > 0); rollback keeps the first `keep`. For one layer the undo is:
//   ring:  window slot (pos0 + j) % window of every dropped row j in keep..n-1 gets its saved row back (rsave[j]);
//   comp:  (ratio > 1 kv owners) the compressor state a decode of the kept rows alone leaves: for the positions p of the unfinished group
//          [E / ratio * ratio, E), E = pos0 + keep, the state slot p % ratio gets the call's row p - pos0 (kv rows then score rows of csave).
//          A position p < pos0 of that group (the group started before the call) has its row only in the state slot, which the dropped rows may have
//          overwritten and which csave does not hold: this cannot be undone, so the plan THROWS (c742 failed the same way). The model config allows
//          compress ratios 0, 1, 2 only (config.cpp invariant): with ratio 2 the group start is >= pos0 whenever keep >= 1, so the case cannot occur.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::arch::ds41 {

struct UndoCopy {
  enum Kind { kRing, kKv, kScore };
  Kind kind = kRing;
  int64_t dst_elem = 0;  // element offset in the destination (ring: bf16 elements; kv / score state: f32 elements)
  int64_t src_elem = 0;  // element offset in rsave (bf16) or csave (f32)
  int64_t bytes = 0;
};

inline std::vector<UndoCopy> rollback_plan(int64_t pos0, int n, int keep, int ratio, int window, int row_elems, int max_verify) {
  std::vector<UndoCopy> out;
  for (int j = keep; j < n; ++j) out.push_back({UndoCopy::kRing, ((pos0 + j) % window) * row_elems, static_cast<int64_t>(j) * row_elems, static_cast<int64_t>(row_elems) * 2});
  if (ratio > 1) {
    const int64_t E = pos0 + keep;
    for (int64_t p = E / ratio * ratio; p < E; ++p) {
      if (p < pos0) throw std::runtime_error("rollback: the compressor group of position " + std::to_string(p) + " started before the call (ratio " + std::to_string(ratio) + " > 2 is not supported)");
      const int64_t row = p - pos0, sl = p % ratio;
      out.push_back({UndoCopy::kKv, sl * row_elems, row * row_elems, static_cast<int64_t>(row_elems) * 4});
      out.push_back({UndoCopy::kScore, sl * row_elems, (max_verify + row) * row_elems, static_cast<int64_t>(row_elems) * 4});
    }
  }
  return out;
}

// c757: the undo record (SeqState::last_pos0) of a TP4 call exists only when the call takes the verify-window path (Forward::layer_tp4: o_.mtp && cont && n <= kMaxVerify, cont = n > 1 && pos0 > 0):
// then it is the call's start position, else -1 (Forward::rollback then refuses: nothing was saved to rewind to).
inline int64_t undo_record_pos0(bool holds_drafter, int n, int64_t pos, int max_verify) { return (holds_drafter && n > 1 && pos != 0 && n <= max_verify) ? pos : -1; }

}  // namespace xenithium::arch::ds41
