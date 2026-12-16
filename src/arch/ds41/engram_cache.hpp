// Xenithium · ds41: the Engram tables on a host with 32-128 GB of RAM (c761). Host only (no SYCL).
//
// Today the two Engram tables (layers 1 and 14, 384,006,168 rows x 264 B each = 2 x 101.4 GB) are read in place by FileRows (engram_rows.hpp): a pread
// per row through the page cache, exactly Qwen's non-resident PLE path (model::RowReader, src/arch/qwen38/ple_table.cpp). On octo the page cache holds both
// tables (~204 GB). On a smaller host the page cache is the only cache: it keeps a whole 4 KiB page for each hot 264 B row (15x the bytes), it cannot be
// bounded, and it competes with everything else.
//
// RowCache (switch XEN_DS41_ENGRAM_CACHE_GIB=<GiB>, unset / 0 = off = FileRows as before) is a bounded hot-row cache in front of the table files:
//   * a set-associative row store of 264 B rows (weight 256 B + scale 8 B), budget in GiB, one cache shared by every stage of the server (TP4 runs the 4
//     stages on the same token rows: they read each row once and the other stages hit or wait for it);
//   * replacement = LFU with set-local aging (SetTable below; cookbook c402: ARC ~= LFU-decay >= LRU on the Qwen PLE stream, chosen again on the
//     DeepSeek Engram stream by tools/ds41/engram_cachesim.cpp, c761 RESULT.md);
//   * misses are read from the table files on a pool of threads (Qwen RowReader's pread pool, retries and slow log). XEN_DS41_ENGRAM_MISS=direct (default)
//     reads with O_DIRECT (page-aligned, the page cache is never filled: the budget is the whole RAM cost), =buffered reads through the page cache as
//     RowReader does;
//   * the rows of a decode / verify step are already read at step start on a helper thread (c749 Forward::engram_prefetch_start); the cache serves them.
// Every row returned is the table's bytes (a hit copies the stored bytes, a miss copies the bytes read), so the forward sees bit-identical rows.
//
// XEN_DS41_ENGRAM_LOG=<path>: the server's stage-0 view appends every looked-up row as one uint32 ((layer slot << 30) | row id) - the ordered row
// stream for the CPU simulator (works with the cache on; off = no file).
//
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engram_rows.hpp"

namespace xenithium::ds41::engram {

// key of a row: ((layer slot + 1) << 32) | row id. Row ids are < 2^32 (checked at open); 0 = empty way.
inline uint64_t row_key(int slot, int64_t id) { return (static_cast<uint64_t>(slot + 1) << 32) | static_cast<uint64_t>(id); }

// ---- the replacement policy (pure logic: the runtime cache and the CPU simulator run the same code) -------------------------------------------------
// rows / ways sets of `ways` ways. Set of a key = high 64 bits of mix(key) * sets (no power-of-two rounding: the whole budget is used).
// LFU with set-local aging: a hit adds 1 to the way's count (saturating at 255); every `age_every` lookups that land in a set halve every count of that
// set (age_every = 2 x ways by default: the c402 half-life of 2 x cache size lookups, per set); a fill takes an empty way, else the way with the lowest
// count, scanning from the set's hand (ties go to the way after the last fill = oldest fill first), and starts at count 1.
class SetTable {
 public:
  SetTable() = default;
  SetTable(uint64_t rows, int ways, int age_every = 0);
  uint64_t sets() const { return sets_; }
  int ways() const { return ways_; }
  uint64_t slots() const { return sets_ * static_cast<uint64_t>(ways_); }
  static uint64_t mix(uint64_t x) {  // splitmix64 finaliser
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
  }
  uint64_t set_of(uint64_t key) const { return static_cast<uint64_t>((static_cast<unsigned __int128>(mix(key)) * sets_) >> 64); }
  // one lookup of the set (the aging clock): every age_every ticks the set's counts halve
  void tick(uint64_t set);
  // the slot (set * ways + way) holding key in its set, or -1 (no side effect)
  int64_t find(uint64_t set, uint64_t key) const;
  void hit(uint64_t slot) {
    if (cnt_[slot] < 255) ++cnt_[slot];
  }
  // the slot a new key of `set` goes to: an empty way, else the lowest count among ways ok(slot) allows; -1 when none is allowed
  template <class Ok>
  int64_t victim(uint64_t set, Ok ok) const;
  int64_t victim(uint64_t set) const {
    return victim(set, [](uint64_t) { return true; });
  }
  void fill(uint64_t slot, uint64_t key) {
    keys_[slot] = key;
    cnt_[slot] = 1;
    hand_[slot / static_cast<uint64_t>(ways_)] = static_cast<uint8_t>((slot % static_cast<uint64_t>(ways_) + 1) % static_cast<uint64_t>(ways_));
  }
  void clear(uint64_t slot) {
    keys_[slot] = 0;
    cnt_[slot] = 0;
  }
  uint64_t key(uint64_t slot) const { return keys_[slot]; }
  uint8_t count(uint64_t slot) const { return cnt_[slot]; }
  static constexpr size_t kMetaBytes = 8 + 1 + 1;  // per way: key + count + the cache's load state (the per-set hand / age bytes are amortised)

 private:
  uint64_t sets_ = 0;
  int ways_ = 0, age_every_ = 0;
  std::vector<uint64_t> keys_;
  std::vector<uint8_t> cnt_, hand_;
  std::vector<uint16_t> age_;
};

template <class Ok>
int64_t SetTable::victim(uint64_t set, Ok ok) const {
  const uint64_t base = set * static_cast<uint64_t>(ways_);
  const int h = hand_[set];
  int64_t best = -1;
  int bc = 256;
  for (int i = 0; i < ways_; ++i) {
    const uint64_t s = base + static_cast<uint64_t>((h + i) % ways_);
    if (keys_[s] == 0) return static_cast<int64_t>(s);
    if (!ok(s)) continue;
    if (cnt_[s] < bc) {
      bc = cnt_[s];
      best = static_cast<int64_t>(s);
    }
  }
  return best;
}

// ---- switches ---------------------------------------------------------------------------------------------------------------------------------------
struct CacheConfig {
  uint64_t budget_bytes = 0;  // XEN_DS41_ENGRAM_CACHE_GIB (GiB, may be fractional); 0 = cache off
  int ways = 16;              // XEN_DS41_ENGRAM_CACHE_WAYS (1..64)
  int age_every = 0;          // XEN_DS41_ENGRAM_CACHE_AGE (lookups per set between halvings; 0 = 2 x ways)
  int miss_threads = 32;      // XEN_DS41_ENGRAM_MISS_THREADS (1..256): parallel reads of the misses of a gather
  bool direct = true;         // XEN_DS41_ENGRAM_MISS=direct (default) | buffered
  bool prefault = true;       // XEN_DS41_ENGRAM_CACHE_PREFAULT=0: do not touch the row store at start (it then faults in while serving)
  uint64_t reserve_bytes = uint64_t{8} << 30;  // MemAvailable must hold the cache + this (XEN_DS41_ENGRAM_CACHE_RESERVE_GIB)
  std::string log_path;       // XEN_DS41_ENGRAM_LOG
  bool on() const { return budget_bytes > 0; }
  static CacheConfig from_env();  // throws std::invalid_argument on a malformed value
  std::string describe() const;
};

// ---- the miss reader: rows straight from the table files ----------------------------------------------------------------------------------------
// One job = n rows of one layer slot into n caller buffers (w 256 B, s 8 B each). Several callers may run jobs at once: the workers serve every queued job,
// and each caller works on its own job too. direct = O_DIRECT reads of the page(s) holding the row, through a per-thread aligned buffer.
class DiskRows {
 public:
  DiskRows(const Plan &p, const Geometry &g, int threads, bool direct);
  ~DiskRows();
  DiskRows(const DiskRows &) = delete;
  DiskRows &operator=(const DiskRows &) = delete;
  int slots() const { return static_cast<int>(files_.size()); }
  int slot_of(int layer) const;  // -1 = no table for this layer
  int layer_of(int slot) const { return files_[static_cast<size_t>(slot)].layer; }
  int64_t rows(int slot) const { return files_[static_cast<size_t>(slot)].rows; }
  bool direct() const { return direct_; }
  // w[i] (row_w bytes at wp[i]) and s[i] (row_s bytes at sp[i]) = row ids[i] of the slot's table. Throws on a failed read after retries.
  void read(int slot, const int64_t *ids, size_t n, uint8_t *const *wp, uint8_t *const *sp);
  // one row on the calling thread (no pool): its weight bytes, then its scale bytes
  void read_one(int slot, int64_t id, uint8_t *w, uint8_t *s, uint8_t *bounce);
  // part 0 = the row's weight bytes (row_w) into dst, part 1 = its scale bytes (row_s)
  void read_part(int slot, int64_t id, int part, uint8_t *dst, uint8_t *bounce);
  uint64_t reads() const { return reads_.load(std::memory_order_relaxed); }
  uint64_t retries() const { return retries_.load(std::memory_order_relaxed); }

 private:
  struct File {
    int layer = 0, fd = -1;
    uint64_t w_off = 0, s_off = 0;
    int64_t rows = 0;
  };
  struct Job {
    int slot = 0;
    const int64_t *ids = nullptr;
    uint8_t *const *wp = nullptr;
    uint8_t *const *sp = nullptr;
    size_t n = 0;
    std::atomic<size_t> next{0}, done{0};
    std::atomic<bool> failed{false};
    std::string err;
    std::mutex mu;
    std::condition_variable cv;
  };
  void work(int t);
  bool run_rows(Job &j, uint8_t *bounce);  // claims and runs reads of j (2 per row: weight, scale); true when this call finished the last one
  void read_span(int fd, uint64_t off, size_t len, uint8_t *dst, uint8_t *bounce);
  std::vector<File> files_;
  Geometry g_;
  bool direct_ = true;
  size_t bounce_bytes_ = 0;
  std::vector<std::thread> workers_;
  std::vector<uint8_t *> bounce_;  // one aligned buffer per worker (index t) + slot workers_.size() unused; callers use their own
  std::mutex qmu_;
  std::condition_variable qcv_;
  std::vector<std::shared_ptr<Job>> queue_;
  bool stop_ = false;
  std::atomic<uint64_t> reads_{0}, retries_{0};
  static constexpr int kRetries = 4;  // per read, pauses 4 / 8 / 16 / 32 ms (RowReader's)
};

// ---- the cache ----------------------------------------------------------------------------------------------------------------------------------
class RowCache {
 public:
  RowCache(const Plan &p, const Geometry &g, const CacheConfig &cfg);
  ~RowCache();
  RowCache(const RowCache &) = delete;
  RowCache &operator=(const RowCache &) = delete;
  // the RowSource contract (engram_flow.hpp), thread-safe: any number of stages / prefetch threads may gather at once
  void gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s);
  int64_t rows(int layer) const;
  const CacheConfig &config() const { return cfg_; }
  uint64_t capacity_rows() const { return tab_.slots(); }
  uint64_t bytes() const { return store_bytes_ + tab_.slots() * SetTable::kMetaBytes; }
  struct Stats {
    uint64_t gathers = 0, lookups = 0, hits = 0, waits = 0, misses = 0, bypass = 0, fills = 0, evictions = 0, disk_reads = 0, retries = 0;
    double gather_ms = 0, max_gather_ms = 0, miss_ms = 0;
  };
  Stats stats() const;
  std::string stats_line() const;
  void set_log(FILE *f) { log_ = f; }  // the logging view's file (owned by the caller)
  void log_rows(int layer, const int64_t *ids, size_t n);

 private:
  struct Lock {
    std::mutex mu;
    std::condition_variable cv;
  };
  Lock &lock_of(uint64_t set) { return locks_[set & (kLocks - 1)]; }
  uint8_t *row_ptr(uint64_t slot) const { return store_ + slot * kRow; }
  static constexpr size_t kRow = 264;  // 256 B e4m3 + 8 B e8m0
  static constexpr uint64_t kLocks = 4096;
  CacheConfig cfg_;
  Geometry g_;
  std::unique_ptr<DiskRows> disk_;
  SetTable tab_;
  std::vector<uint8_t> state_;  // per slot: 0 free / ready, 1 loading (owned by one gather; never evicted, waiters block on its lock's cv)
  uint8_t *store_ = nullptr;
  size_t store_bytes_ = 0;
  std::unique_ptr<Lock[]> locks_;
  std::mutex log_mu_;
  FILE *log_ = nullptr;
  std::atomic<uint64_t> gathers_{0}, lookups_{0}, hits_{0}, waits_{0}, misses_{0}, bypass_{0}, fills_{0}, evictions_{0};
  std::atomic<uint64_t> gather_us_{0}, max_gather_us_{0}, miss_us_{0};
};

// The per-stage RowSource over the shared cache. log = this view writes the XEN_DS41_ENGRAM_LOG stream (the server sets it on stage 0 only: the TP4
// stages look up the same rows).
class CachedRows : public RowSource {
 public:
  CachedRows(RowCache &c, bool log) : c_(c), log_(log) {}
  void gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) override {
    if (log_) c_.log_rows(layer, ids, n);
    c_.gather(layer, ids, n, w, s);
  }
  int64_t rows(int layer) const override { return c_.rows(layer); }

 private:
  RowCache &c_;
  bool log_ = false;
};

// FileRows (the page-cache path) with the XEN_DS41_ENGRAM_LOG stream: the log works with the cache off too.
class LoggedRows : public RowSource {
 public:
  LoggedRows(RowSource &inner, FILE *f, std::vector<int> layers) : in_(inner), f_(f), layers_(std::move(layers)) {}
  void gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) override;
  int64_t rows(int layer) const override { return in_.rows(layer); }

 private:
  RowSource &in_;
  FILE *f_;
  std::vector<int> layers_;  // slot = index of the layer here (Plan::layers order)
};

// append n looked-up rows of `slot` to f (uint32 log words); thread-safe (one process-wide lock)
void write_log(FILE *f, int slot, const int64_t *ids, size_t n);

// encode one looked-up row for the log / simulator: (slot << 30) | id; ids must be < 2^30 (384M rows are)
inline uint32_t log_word(int slot, int64_t id) { return (static_cast<uint32_t>(slot) << 30) | static_cast<uint32_t>(id); }

}  // namespace xenithium::ds41::engram
