// Xenithium · ds41 runtime: the routed-expert pool of the pipeline runtime (M7). Host code, no SYCL, nothing here opens a device.
//
//   ExpertPool  the COLD experts in host RAM (a pinned allocator on octo, HostAllocator in the tests): one slot per (layer, expert, TP rank),
//               already in the layout the kernels read, so a fetch is one contiguous copy over one link. A stage with TP2 keeps one slice
//               of every expert per card: the slice of rank r is the layout of a SMALLER expert (hidden, inter / tp): gate cols [r*nc, (r+1)*nc)
//               then up cols the same, down k rows the same range. The existing kernels run on it unchanged (MoeShape inter = nc, c0 = 0), and the
//               result is bit-identical to the c0 / nc slice of the unsliced expert (same dot order; tested).
//   HotCache    the slab on ONE card: `slots` expert slots, a static pinned hot set (chosen by rank, never evicted) and an LRU tail. Per layer and step,
//               prepare(layer, picks) makes every pick readable by the kernels: resident (hit), fetched into a free / least recently used slot
//               (miss, one h2d copy of one slot), or - when no slot can be freed this step - left at its pinned host address (the kernels read
//               host memory in place over PCIe; slower, never wrong). It keeps one pointer table per layer (the four arrays the moe kernels take)
//               and uploads it when it changed.
//               CacheOptions::forbid_in_place (OFF by default) turns that last case into an error instead: a miss with no slot to free throws
//               InPlaceForbidden (layer, expert, free slots) and nothing is served in place. The first card windows must evict or stop, not read host RAM.
//   ExpertSource  where a slot's bytes come from: the converted store (StoreExpertSource: loader + repack + slice) or a generator in the tests.
//
// No peer access anywhere: a card only ever receives bytes from host memory (HotCache::prepare) and the stage hand-off (stage.hpp).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "device_weights.hpp"

namespace xenithium::arch::ds41 {

// (layer, expert) pair, the key of everything below
struct ExpertKey {
  int layer = 0, expert = 0;
  bool operator<(const ExpertKey &o) const { return layer != o.layer ? layer < o.layer : expert < o.expert; }
  bool operator==(const ExpertKey &o) const { return layer == o.layer && expert == o.expert; }
};

// Slot layout of one TP slice (rank-independent): the layout of an expert of width inter / tp. tp 1 = the unsliced slot.
ExpertSlot slice_slot(int hidden, int inter, int tp, ExpertFmt fmt);

// Slice rank `rank` of tp out of a full slot (ExpertSlot::make(hidden, inter, fmt) layout) into `out` (slice_slot bytes, padding zeroed).
// inter / tp must be a multiple of 128 (int4 g128 groups and the 128-k tile of the down projection). Throws otherwise.
void slice_expert_slot(const uint8_t *full, int hidden, int inter, int tp, int rank, ExpertFmt fmt, uint8_t *out, int v8 = -1);

// c554: EXACT TP slices ("xtp", the all-cards MoE, XEN_DS41_EP4). Rank r of tp holds the gate / up columns [r * nc, (r + 1) * nc) (nc = inter /
// tp; the same gu layout as slice_expert_slot) and the down projection's OUTPUT columns [r * hc, (r + 1) * hc) (hc = hidden / tp) over the WHOLE
// inter k. Every element of act (gate/up + SwiGLU) and of each expert's output is then computed on one card with the unsliced dot order, so
// an all-gather of act (between gate/up and down) and of the routed sum gives the one-card bits (no partial sums, no reduction-order change).
// The existing kernels run unchanged: gate/up as an expert of width nc (MoeShape inter = nc = nc, c0 = 0), down as an expert whose hidden is hc
// (MoeShape hidden = hc, inter = nc = inter). nc and hc must be multiples of 16 (one tile); for 4 cards nc = 576, hc = 1280.
// Slot: gu codes [hidden/128][2*nc/16][1024], gu scales as slice_expert_slot, dn codes [inter/128][hc/16][1024], dn scales [inter/32][hc]
// (xf4; [inter/128][hc][4] with the V8 re-layout; int4 fp16 [inter/128][hc]).
ExpertSlot xtp_slot(int hidden, int inter, int tp, ExpertFmt fmt);
void xtp_slice_expert_slot(const uint8_t *full, int hidden, int inter, int tp, int rank, ExpertFmt fmt, uint8_t *out, int v8 = -1);

// Fills one slice slot. fill_slice may be called from several threads at once.
class ExpertSource {
 public:
  virtual ~ExpertSource() = default;
  virtual void fill_slice(int layer, int expert, int rank, uint8_t *out) = 0;  // slice_slot(...).bytes bytes
  // all tp ranks at once (outs[r] = slice of rank r); the default calls fill_slice per rank, sources that build a full slot override it
  virtual void fill_all(int layer, int expert, int tp, uint8_t *const *outs) {
    for (int r = 0; r < tp; ++r) fill_slice(layer, expert, r, outs[r]);
  }
};

// Full slot (generator or loader) -> slice. `full` writes ExpertSlot::make(hidden, inter, fmt).bytes bytes.
class SlicingSource final : public ExpertSource {
 public:
  using FullFn = std::function<void(int layer, int expert, uint8_t *full)>;
  SlicingSource(int hidden, int inter, int tp, ExpertFmt fmt, FullFn full) : h_(hidden), i_(inter), tp_(tp), fmt_(fmt), full_(std::move(full)) {}
  void fill_slice(int layer, int expert, int rank, uint8_t *out) override;
  void fill_all(int layer, int expert, int tp, uint8_t *const *outs) override;

 private:
  int h_, i_, tp_;
  ExpertFmt fmt_;
  FullFn full_;
};

// The converted store: Loader::load_expert (int4 files) or load_expert_xf4, repack_expert*, slice. `store` must outlive the source.
std::unique_ptr<ExpertSource> make_store_source(const Store &store, int tp, ExpertFmt fmt, bool verify_sha = true);
// c554: ONE xtp rank of the converted store (a pool with tp 1 and PoolOptions::slot = xtp_slot(..., xtp, fmt) holds it): fill_slice / fill_all
// (rank 0, tp 1) write xtp_slice_expert_slot(full, ..., xtp, xrank).
std::unique_ptr<ExpertSource> make_store_source_xtp(const Store &store, int xtp, int xrank, ExpertFmt fmt, bool verify_sha = true);

struct PoolOptions {
  int hidden = 0, inter = 0, tp = 1;
  ExpertSlot slot{};                  // c554: bytes > 0 = the slot layout of one stored rank (e.g. xtp_slot) instead of slice_slot(hidden, inter, tp, fmt)
  ExpertFmt fmt = ExpertFmt::int4;
  int threads = 4;                    // fill threads (octo rule: at most 16)
  int64_t blob_bytes = 1ll << 30;     // one allocation holds at most this many bytes of slots
  int64_t cap_bytes = 0;              // c537 lazy mode: the most slot bytes the pool may hold (all ranks); 0 = no cap. ensure() throws PoolFull above it.
  bool evict = false;                 // c537 lazy mode: at the cap, reuse the slots of the least recently ensured experts (never one this call picked)
                                      // instead of PoolFull. Safe only with a forbid_in_place HotCache: an evicted expert's old table entry is stale
                                      // until its next pick re-pools it, and only picked experts are ever read.
};

// c537: thrown by ExpertPool::ensure when a lazy fill would pass PoolOptions::cap_bytes. Nothing of that call was filled (the check comes first).
class PoolFull : public std::runtime_error {
 public:
  PoolFull(int layer, int64_t need, int64_t held, int64_t cap)
      : std::runtime_error("ds41 expert pool: lazy fill of layer " + std::to_string(layer) + " needs " + std::to_string(need) + " more bytes, the pool holds " +
                           std::to_string(held) + " of a cap of " + std::to_string(cap)) {}
};

class ExpertPool {
 public:
  ExpertPool(DeviceAllocator &host, const PoolOptions &o);
  // Cold experts of one layer: every expert for which keep(expert) is true (default: all) is read through `src` for every rank and stored.
  // The hot ones (keep false) are NOT in host RAM (the card holds them; HotCache::pin reads them from the source).
  void add_layer(int layer, int n_experts, ExpertSource &src, const std::function<bool(int)> &keep = {});
  // c537 (ds-04, m3 stream loader): a LAZY layer. Nothing is read now; ensure() reads an expert the first time a pick names it, into pool blobs
  // carved in order (blob_bytes each), and keeps it for the life of the pool. The kernels never read the pool: HotCache copies a slot to the card.
  void add_layer_lazy(int layer, int n_experts);
  // c537: every pick of a lazy layer (duplicates and negative ids ignored) is in the pool when this returns; the missing ones are read through
  // `src` on `threads` threads (all ranks). Returns how many experts were read. Throws PoolFull (nothing read) when the cap would be passed, and
  // std::runtime_error for a pick outside the layer or a layer that is not lazy. Not thread-safe against itself (one caller at a time).
  int ensure(int layer, const int *picks, int n, ExpertSource &src);
  bool lazy(int layer) const;
  int64_t evicted() const { return lazy_evicted_; }  // c537: experts dropped from the lazy pool to make room (PoolOptions::evict)
  bool has(int layer, int expert) const;
  const uint8_t *slot(int layer, int expert, int rank) const;  // nullptr when not pooled
  int n_experts(int layer) const;
  int64_t pooled(int layer) const;
  int64_t pooled_total() const;
  const ExpertSlot &slice() const { return slice_; }
  const PoolOptions &options() const { return o_; }
  int64_t bytes() const;  // allocated slot bytes over all layers and ranks
  uint8_t *mutable_slot(int layer, int expert, int rank);  // tests only (fault injection)

 private:
  struct LayerPool {
    int n = 0, per_blob = 1;
    std::vector<int> index;                           // expert -> cold index or -1
    std::vector<std::vector<Buffer>> blobs;           // [rank][blob]
    int64_t count = 0;
    bool lazy = false;                                // c537: slots live in the pool-level lazy blobs, addressed by `at`
    std::vector<std::vector<uint8_t *>> at;           // lazy only: [rank][expert] -> slot or nullptr
    std::vector<int64_t> ls;                          // lazy only: expert -> index into lslots_ or -1
  };
  const LayerPool &lp(int layer) const;
  uint8_t *carve();                                   // c537: the next free slot of the lazy blobs (allocates a blob when the last is full)
  DeviceAllocator &host_;
  PoolOptions o_;
  ExpertSlot slice_;
  std::map<int, LayerPool> layers_;
  std::vector<Buffer> lazy_blobs_;                    // c537: shared by every lazy layer and rank
  int64_t lazy_used_ = 0;                             // slots carved from the last lazy blob
  int64_t lazy_bytes_ = 0;                            // slot bytes held by lazy layers (all ranks)
  struct LazySlot {                                   // c537: one carved slot set (every rank) and who holds it
    std::vector<uint8_t *> p;
    int layer = -1, expert = -1;
    int64_t stamp = 0;
  };
  std::vector<LazySlot> lslots_;
  std::vector<int64_t> lfree_;                        // slot sets with no owner (a failed fill)
  int64_t lstamp_ = 0, lazy_evicted_ = 0;
};

struct FetchStats {
  // per unique expert and layer call: hits = resident on the card; misses = not resident (fetched into a slot, or left in place);
  // in_place = the part of the misses that no slot could be freed for (read from host memory by the kernels)
  // With forbid_in_place ON that last case throws instead, so in_place stays 0 for the whole run and the call that threw adds nothing to stats().
  int64_t hits = 0, misses = 0, evictions = 0, in_place = 0;
  int64_t fetched_bytes = 0;                                   // host -> card, whole slots
  int64_t calls = 0;
  int64_t pinned_loads = 0;
  void add(const FetchStats &o) {
    hits += o.hits, misses += o.misses, evictions += o.evictions, in_place += o.in_place, fetched_bytes += o.fetched_bytes, calls += o.calls, pinned_loads += o.pinned_loads;
  }
};

struct CacheOptions {
  int rank = 0;                       // TP rank of the card (selects the slice)
  int64_t slots = 0;                  // slots in the slab (pinned + LRU tail)
  bool upload_tables = true;          // copy the pointer tables through the allocator (false: tests that read the host mirror only)
  bool forbid_in_place = false;       // OFF: a miss with no slot to free is served from host RAM in place. ON: it throws InPlaceForbidden instead.
  int64_t slab_piece_bytes = 1ll << 30;  // c537: the slab is cut in allocations of at most this (Level Zero refuses one allocation above ~4 GiB without
                                         // relaxed limits); a piece holds whole slots, so the slots per piece = max(1, piece / slot bytes)
};

// Thrown by HotCache::prepare when CacheOptions::forbid_in_place is ON and a miss finds no slot to free (no free slot, and every occupied slot is
// pinned or was picked by this very call). The message names the layer, the expert and the number of free slots; the runner turns this into exit
// code 4. Carries the same three numbers as fields, so a caller never has to parse the text.
class InPlaceForbidden : public std::runtime_error {
 public:
  InPlaceForbidden(int layer, int expert, int64_t free_slots, int64_t slots)
      : std::runtime_error("ds41 hot cache: forbid_in_place ON, layer " + std::to_string(layer) + " expert " + std::to_string(expert) + ": " +
                           std::to_string(free_slots) + " free slots of " + std::to_string(slots) + ", in-place host read forbidden"),
        layer_(layer), expert_(expert), free_slots_(free_slots), slots_(slots) {}
  int layer() const { return layer_; }
  int expert() const { return expert_; }
  int64_t free_slots() const { return free_slots_; }
  int64_t slots() const { return slots_; }

 private:
  int layer_;
  int expert_;
  int64_t free_slots_;
  int64_t slots_;
};

class HotCache {
 public:
  // `card`: the card's allocator (slab + pointer tables). `pool` and `layers` (the stage's layers) must outlive the cache.
  HotCache(DeviceAllocator &card, const ExpertPool &pool, const std::vector<int> &layers, const CacheOptions &o);
  // Static hot set: loaded now (src fills the slot, copy_in to the card), never evicted. Needs a free slot per key; call before prepare.
  void pin(ExpertSource &src, const std::vector<ExpertKey> &keys);
  // Make the picks of one layer call readable. Duplicates and negative ids are ignored. Returns the stats of this call.
  FetchStats prepare(int layer, const int *picks, int n);
  // The four pointer arrays of the layer (moe kernels' ExpertTable layout, ExpertPtrs): valid after prepare() for that layer's picks.
  const ExpertPtrs &table(int layer) const;
  // Where the kernels read this expert from now: a slab address (on the card) or a pool address (host, in place). nullptr = not available.
  const uint8_t *slot_ptr(int layer, int expert) const;
  bool resident(int layer, int expert) const;       // on the card (slab)
  bool pinned(int layer, int expert) const;
  int64_t slots() const { return o_.slots; }
  int64_t slot_bytes() const { return slot_.bytes; }
  int64_t pinned_count() const { return static_cast<int64_t>(pinned_.size()); }
  int64_t resident_count() const { return static_cast<int64_t>(res_.size()); }
  int64_t slab_bytes() const;
  const FetchStats &stats() const { return total_; }
  bool slab_contains(const void *p) const;
  void check_invariants() const;  // throws on a broken map / table (tests call it after every step)
  // The in-place switch (CacheOptions::forbid_in_place). OFF by default; the setter exists so a runner that builds the stage first can still turn
  // it on from the environment before the first prepare(). It changes later calls only, never a counter that is already in stats().
  bool forbid_in_place() const { return o_.forbid_in_place; }
  void set_forbid_in_place(bool v) { o_.forbid_in_place = v; }
  int64_t free_slots() const;  // slots of the slab that hold no expert (pinned slots included)
  // c542: ASYNCHRONOUS promotion (the CPU-expert path: a miss runs on the CPU now and is copied into the slab in the background).
  // begin_promote picks a slot for (layer, expert) without copying: a free one, else the least recently used one that is not pinned, not
  // picked by the current call and not pending; its old owner loses residency at once (never read again: forbid_in_place). Returns the slab
  // address the caller copies the pool slot into (on its own queue), or nullptr (already resident / pending, not pooled, nothing freeable).
  // The expert stays NOT resident until finish_promote, which the caller calls once that copy has completed. While pending, the slot is
  // neither free nor evictable, and the pool slot being copied must stay where it is (the caller drains its copies before any pool eviction).
  uint8_t *begin_promote(int layer, int expert);
  void finish_promote(int layer, int expert);
  int64_t pending_count() const { return static_cast<int64_t>(pending_.size()); }
  int64_t promoted() const { return promoted_; }

 private:
  struct LayerTbl {
    int n = 0;
    std::vector<uint8_t *> host;    // mirror: 4 arrays of n pointers (see ExpertPtrs: int4 gu_codes, gu_scales, dn_codes, dn_scales; xf4 gu_codes, dn_codes, gu_s8, dn_s8)
    Buffer dev;                     // the same on the card
    ExpertPtrs ptrs;
    bool dirty = true;
  };
  LayerTbl &tbl(int layer);
  const LayerTbl &tbl(int layer) const;
  void set_entry(int layer, int expert, const uint8_t *slot_base);  // table entries of one expert -> pieces of that slot
  void sync(int layer);
  int64_t take_slot(int layer_now, int64_t step_stamp, bool &evicted);
  DeviceAllocator &card_;
  const ExpertPool &pool_;
  CacheOptions o_;
  ExpertSlot slot_;
  std::vector<int> layers_;
  std::vector<Buffer> slab_;                       // c537: pieces of at most CacheOptions::slab_piece_bytes, whole slots each
  int64_t per_piece_ = 1;                          // slots per piece
  uint8_t *slot_addr(int64_t s) const;
  std::map<ExpertKey, int64_t> res_;               // key -> slot index
  std::vector<ExpertKey> owner_;                   // slot -> key (layer -1: free)
  std::vector<int64_t> last_use_;                  // slot -> stamp
  std::vector<uint8_t> is_pinned_slot_;
  std::vector<uint8_t> pending_slot_;              // c542: slot -> an asynchronous promotion is copying into it
  std::map<ExpertKey, int64_t> pending_;           // c542: key -> slot of a pending promotion
  int64_t promoted_ = 0;
  std::map<ExpertKey, int64_t> pinned_;            // key -> slot
  std::map<int, LayerTbl> tbls_;
  int64_t stamp_ = 0;
  FetchStats total_;
};

// Hot set by rank: the `count` highest scores over all (layer, expert) of `layers` (score[layer index in `layers`][expert], e.g. routing counts or rank.bin
// order), ties by lower layer then lower expert. Deterministic.
std::vector<ExpertKey> select_hot(const std::vector<int> &layers, const std::vector<std::vector<float>> &score, int64_t count);

}  // namespace xenithium::arch::ds41
