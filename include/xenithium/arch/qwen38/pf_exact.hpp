// qwen38: exact prompt-read switches (header only, no SYCL, host-testable).
//
// Each switch keeps every bit of the prompt's rows (the same logits, the same states as with it off): it moves work
// between the cards or drops work whose result no card reads; it changes no kernel's arithmetic. All default off.
//
// ---- the DFlash 2 drafter's context pass over a prompt's rows, off the first token's path ----
//
// A prompt call ends with the drafter's context pass (DFlash::prefill_ctx: fc over the call's captured features, the
// inter-card sum, the norm, the five K | V projections, the ring writes), queued after the head's pick and before
// anything reads the pick back, so the first token waited for it. XEN_PF_DFLASH_CTX=N, a bit mask, default 0 (as before):
//   1 (after)  The pass of a prompt's LAST call (next_after < 0: its head picks the first token; also merged/fused calls
//              whose members all finish their prompt) is kept, not queued: pf_finish / pf_finish_merged keeps its
//              arguments and the model queues the very same pass (the same rows, borrowed buffers, host-staged split path
//              and wire parity; the parity is taken at finish as before) at the start of the next model call that queues
//              device work (a draft, the next prompt call, a step, a snapshot, a fresh sequence, ...;
//              Model::drafter_ctx_flush). Only the head reads (the pick, the logits, the logprob statistics) run before
//              it, and they read nothing the pass writes. So the first token is read a pass earlier, and the drafter's
//              ring holds the same bits before its first draft, as everything else that reads the ring or the borrowed
//              buffers finds them as before.
//   2 (ring)   A call of more rows than the drafter's ring (DFlash::ring_tokens(): the 2,048 window + two blocks, 2,176)
//              runs the pass on its last ring rows only. The rows before them write the ring entries (position % ring)
//              that rows later in the same pass write again, so no draft, snapshot or later pass reads them; the kept
//              rows' bits do not depend on the rows beside them in the call. Saves ~47 % of every 4,096-row chunk's pass
//              (and cuts host-staged pair_split_rows DMA nearly in half under XEN_P2P_MODE=host).
//   3          both.
// Not for calibration loads.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace xenithium::arch::qwen38 {

struct PfDfCtx {
  bool after = false;  // bit 1
  bool ring = false;   // bit 2
  bool any() const { return after || ring; }
  int mask() const { return (after ? 1 : 0) | (ring ? 2 : 0); }
  bool operator==(const PfDfCtx &) const = default;
};

// What the DFlash context switches did (Model::prefill_dfctx_stats): passes kept past their call's pick, of them queued
// by a later call (drafter_ctx_flush), passes run on the ring's rows only and the rows they did not run.
struct PfDfCtxStats {
  int64_t kept = 0, flushed = 0, ring_calls = 0, ring_rows_skipped = 0;
};

template <class Get>
PfDfCtx pf_dfctx_parse(Get get) {
  PfDfCtx x;
  const char *v = get("XEN_PF_DFLASH_CTX");
  if (v == nullptr) return x;
  char *end = nullptr;
  const long n = std::strtol(v, &end, 10);
  if (end == v || *end != '\0' || n < 0 || n > 3)
    throw std::invalid_argument(std::string("qwen38 model: XEN_PF_DFLASH_CTX=") + v +
                                ": takes 0..3 (1 = the last call's pass after its pick, 2 = the ring's rows only, 3 = both)");
  x.after = (n & 1) != 0;
  x.ring = (n & 2) != 0;
  return x;
}

// What applies on a load: a DFlash drafter loaded, not a calibration load.
inline PfDfCtx pf_dfctx_effective(const PfDfCtx &want, bool dflash, bool calib) {
  if (!dflash || calib) return PfDfCtx{};
  return want;
}

// The rows of an m-row call the pass skips (its first ones): with `ring`, those a later row of the same pass writes again
// (m - ring rows when m > ring), else 0. The pass then runs rows [skip, m) at positions pos0 + skip ...
inline int pf_dfctx_skip(const PfDfCtx &x, int m, int ring) {
  if (!x.ring || ring < 1 || m <= ring) return 0;
  return m - ring;
}

// Whether a single-sequence call's pass is kept past its pick: `after`, and the call's head picks the prompt's next token
// (next_after < 0: the prompt's last call). Calls whose next token is the prompt's own run the pass at once (the next
// call's features overwrite the ones it reads).
inline bool pf_dfctx_keep(const PfDfCtx &x, int32_t next_after) { return x.after && next_after < 0; }

// Whether a merged / fused call's per-member passes are kept past its members' picks: `after` and every member finishes
// its prompt (all_last == true).
inline bool pf_dfctx_keep_merged(const PfDfCtx &x, bool all_last) { return x.after && all_last; }

// ---- TP4 prefill owner-lane cap (XEN_PF_LANES_MAX=0..4) ----
//
// In TP4 prefill (pf_lane_count), chunks of >= 128 rows split by owner into 1 (< 640 rows), 2 (< 2048 rows), or 4
// lanes (>= 2048 rows). Under host-staged inter-card copies (XEN_P2P_MODE=host), fewer lanes mean fewer per-layer
// host barriers and larger contiguous transfers, with the exact same bits (lanes only cut at multiples of kPfLaneAlign).
// XEN_PF_LANES_MAX=N (0 or empty = default; 1..4 = cap lane count at N).
template <class Get>
int pf_lanes_max_parse(Get get) {
  const char *v = get("XEN_PF_LANES_MAX");
  if (v == nullptr) return 0;
  char *end = nullptr;
  const long n = std::strtol(v, &end, 10);
  if (end == v || *end != '\0' || n < 0 || n > 4)
    throw std::invalid_argument(std::string("qwen38 model: XEN_PF_LANES_MAX=") + v + ": takes 0..4 (0 or empty = default)");
  return static_cast<int>(n);
}

inline int pf_tp4_lane_count(int m, int lanes_max, int owner_min = 128, int two_lane = 640, int four_lane = 2048, int k_max = 4) {
  if (m < owner_min) return 0;
  const int base = m < two_lane ? 1 : m < four_lane ? 2 : k_max;
  return lanes_max > 0 && lanes_max < base ? lanes_max : base;
}

}  // namespace xenithium::arch::qwen38
