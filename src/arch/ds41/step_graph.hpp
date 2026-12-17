// c694: decode step graph helpers (pure host). The graph itself lives in forward.cpp (SYCL); the rules that decide
// what shape a captured decode step has and the launch accounting are here so the host tests drive the same code.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>

namespace xenithium::arch::ds41::step_graph {

// XEN_DS41_STEP_GRAPH: unset / empty / "0" = off (the eager path, byte-identical to before); anything else = on.
inline bool env_on(const char *v) { return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0; }
inline bool enabled() { return env_on(std::getenv("XEN_DS41_STEP_GRAPH")); }

// The fixed width (rows) of a decode-step bucket: at least 128, a power of two >= the widest indexer row count
// of the stage at this position. The captured kernels launch this grid and read the real width from the device.
inline int64_t bucket_rows(int64_t width) {
  if (width < 128) width = 128;
  if (width > (int64_t(1) << 30)) return int64_t(1) << 30;
  int64_t b = 1;
  while (b < width) b <<= 1;
  return b;
}

// number of visible compressed rows after position pos0 (R=1 decode): (pos0 + 1) / ratio
inline int64_t decode_width(int64_t pos0, int ratio) { return ratio > 0 ? (pos0 + 1) / ratio : 0; }

// groups completed by a one-token decode at pos0 (matches attn::comp_first_group / comp_groups for n = 1)
inline int decode_comp_groups(int64_t pos0, int ratio) {
  if (ratio < 1) return 0;
  const int64_t j = pos0 / ratio;
  const int64_t j0 = ((j + 1) * ratio - 1 >= pos0) ? j : j + 1;
  const int64_t last_end = (pos0 + 1) / ratio;
  return last_end > j0 ? static_cast<int>(last_end - j0) : 0;
}
// a ratio > 1 layer keeps its unfinished tail group in state when pos0+1 is not a multiple of ratio
inline int decode_comp_tail_rows(int64_t pos0, int ratio) {
  if (ratio < 2) return 0;
  const int64_t end = pos0 + 1, tail = end / ratio * ratio, p0 = tail > pos0 ? tail : pos0;
  return p0 < end ? static_cast<int>(end - p0) : 0;
}
// index-key rows written by a one-token decode at pos0 (always the first completed group, if any)
inline int decode_idxkey_groups(int64_t pos0, int ratio) { return decode_comp_groups(pos0, ratio); }
inline int64_t decode_idxkey_j0(int64_t pos0, int ratio) {
  if (ratio < 1) return 0;
  const int64_t j = pos0 / ratio;
  return ((j + 1) * ratio - 1 >= pos0) ? j : j + 1;
}

// c706: a recorded graph holds the device pointers of ONE SeqState (its KV rings, compressor state, position slots). Replaying it for another
// slot would read and write the wrong sequence. So the recorded graphs are kept PER SeqState (SlotCache), and each one carries its own key.
struct GraphKey {
  bool valid = false, first = false, last = false;
  int64_t bucket = 0;
  bool matches(bool f, bool l, int64_t b) const { return valid && first == f && last == l && bucket == b; }
  void set(bool f, bool l, int64_t b) { valid = true, first = f, last = l, bucket = b; }
  void clear() { valid = false; }
};
template <class T>
class SlotCache {
 public:
  // the entry of `owner` (created empty on first use); references stay valid until clear()
  T &get(const void *owner) {
    auto &p = m_[owner];
    if (!p) p = std::make_unique<T>();
    return *p;
  }
  const T *find(const void *owner) const {
    auto it = m_.find(owner);
    return it == m_.end() ? nullptr : it->second.get();
  }
  template <class F>
  void for_each(F f) {
    for (auto &kv : m_) f(*kv.second);
  }
  template <class F>
  void for_each(F f) const {
    for (auto &kv : m_) f(*kv.second);
  }
  size_t size() const { return m_.size(); }
  void clear() { m_.clear(); }

 private:
  std::unordered_map<const void *, std::unique_ptr<T>> m_;
};

// c785: window sizes (rows) whose recording failed stay eager; every other size keeps its graph. Pure host logic (tested in ds41_step_graph_test).
struct BadSizes {
  uint32_t mask = 0;
  void mark(int n) { if (n >= 0 && n < 32) mask |= 1u << n; }
  bool bad(int n) const { return n >= 0 && n < 32 && ((mask >> n) & 1u); }
};

// launch accounting (host side)
struct Counters {
  uint64_t kernel_launches = 0;  // eager: launcher calls per token; graph: calls made while recording (once per key)
  uint64_t graph_replays = 0;
  uint64_t graph_records = 0;
  uint64_t host_syncs = 0;       // waits in the decode path (picks d2h, logits d2h, handoff)
  void reset() { kernel_launches = graph_replays = graph_records = host_syncs = 0; }
};

}  // namespace xenithium::arch::ds41::step_graph
