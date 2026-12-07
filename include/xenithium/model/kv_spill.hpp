// Xenithium · Tier-2 KV spillover: what the host-RAM prefix tier gives up goes to NVMe instead of being recomputed.
//
// The prefix cache (arch/qwen38/prefix.cpp, core/batch_engine.cpp) keeps a slot's sequence state in pinned host RAM:
// the snapshot's pieces (the GDN state, the conv windows, the indexer rings, the PLE ring) and the slot's KV pages.
// When the RAM store is full, or a parked sequence's pages are handed to another request, that state is dropped today
// and the next turn with the same prompt prefills from token 0. This is the second tier: the bytes go to a directory on
// NVMe and come back on resume, so the work of a whole prompt is not repeated for want of RAM.
//
// Standard file I/O only — open / write / read / fsync / rename, one file per record. No /dev/shm and no host-buffer
// registration with the driver (open() refuses a directory under /dev/shm): the bytes are the caller's own buffer,
// streamed through it, so the tier costs no pinned memory beyond the caller's bounce buffer, survives a restart of the
// server, and is readable by any process afterwards (a spill file is a plain file, not a shared mapping).
//
// A record is `<kind>-<key>.bin`, 80 bytes of header then the payload:
//   magic | version | kind | slot | pos | payload bytes | four words of the caller's metadata | CRC32
// The CRC covers the header and the payload, so a torn header, a truncated file (a crash mid-write on a filesystem
// that keeps the length) and a bit rot all read as a miss, never as half-trusted state.
//
// Writes are atomic: the payload goes to `<final>.tmp.<pid>.<n>`, is fsynced, then rename()d into place. A reader only ever
// opens a whole record; an interrupted write leaves a `.tmp.<pid>` file that no lookup can see and sweep() deletes.
// The cap is applied at the commit, after the .tmp is whole: the filesystem needs room for the cap plus the largest
// record being written (a 258K-token KV image on 4 cards is ~5.8 GB). A write that runs out of room fails and the
// record is dropped (the cold path), and with the background writer the engine stops copying it at its next chunk.
//
// The cap (--kv-spill-gib): bytes over the directory. Every save enforces it, evicting the oldest-written record that
// is not the one just written, until the total fits. A record the store cannot keep is gone: a later load answers a
// miss and the engine takes its cold path (prefill from token 0), which is the behaviour of a store with no Tier-2.
//
// c137x (the 30-35 s all-user pauses of c135 UF): the store is safe to share between the engine thread and one
// KvSpillWriter thread (its catalog and counters sit behind one mutex), the CRC runs eight bytes a step instead of one
// (the same value), and kv_spill_runs / kv_spill_walk plan a KV image's device copies as runs of consecutive pages into a
// large bounce buffer, so a 258K-token image takes about a hundred device waits instead of about a million.
//
// c138x (the c138 review of c137x): keys are the store's (next_key(): above every key it has seen, in this run or in the
// directory it swept), so a key is never reused after a restart; a record rewritten under another kind replaces the old
// file; a KV image and its snapshot (Meta::companion) are kept or evicted by the cap together; the writer cancels a
// dropped record instead of waiting for it, commits on a second thread (fsync no longer holds the staging chunks back),
// packs small pieces into one chunk and unlinks on its own threads.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "xenithium/util/env.hpp"

namespace xenithium::model {

class KvSpill {
 public:
  enum Kind : uint16_t { kSnapshot = 1, kSlotKv = 2 };  // a prefix snapshot; a slot's KV page image
  static constexpr uint32_t kMagic = 0x50534E58;  // "XNSP"
  static constexpr uint16_t kVersion = 1;
  static constexpr size_t kHeaderBytes = 80;

  struct Meta {
    uint64_t key = 0;  // the record's name: unique among live records (a fresh number per spill, never a recycled id)
    uint16_t kind = kSnapshot;
    int32_t slot = -1;
    int64_t pos = 0;                 // the sequence position the state stands at
    int64_t aux[4] = {0, 0, 0, 0};   // the caller's own (a snapshot: rope delta, GDN parity, the PLE cursor, its card count)
    uint64_t bytes = 0;              // payload bytes (set by the store)
    // c138x: the record this one is useless without (a KV image's snapshot record; 0 = none). Held in the catalog only,
    // not in the file: the cap evicts the two together, and a record whose companion is already gone at its commit is
    // not committed (it would resume nothing). The engine's index of what a record means lives in RAM, so a record found
    // in the directory after a restart has no reader anyway: it is the cap's first victim.
    uint64_t companion = 0;

    bool operator==(const Meta &o) const {
      return key == o.key && kind == o.kind && slot == o.slot && pos == o.pos && aux[0] == o.aux[0] && aux[1] == o.aux[1] &&
             aux[2] == o.aux[2] && aux[3] == o.aux[3];
    }
  };

  struct Stats {
    uint64_t saves = 0;        // records written
    uint64_t loads = 0;        // records read back whole
    uint64_t misses = 0;       // loads of a record the store does not hold (or no longer holds)
    uint64_t evictions = 0;    // records the cap removed
    uint64_t crc_failures = 0;  // a file that failed its CRC (a torn write, a truncation, a bit rot): dropped
    uint64_t tmp_swept = 0;    // interrupted .tmp files removed
    // The rename is the commit point, and it is only durable if the directory's entry for the new name is synced too.
    uint64_t dir_syncs = 0;         // the directory fsynced after a rename
    uint64_t dir_sync_failures = 0;  // of them, the open or fsync failed: the record is live, its rename is not crash-durable
    uint64_t bytes = 0;        // payload bytes held now
  };

  KvSpill() = default;
  // The store at `dir`, capped at cap_bytes (0 = uncapped). Creates the directory when missing; refuses one under
  // /dev/shm (this tier is a filesystem tier, not a shared-memory mapping). false + reason otherwise.
  // Opening an open store reopens it (the catalog is rebuilt from the new directory); no KvSpillWriter may be running
  // over it then (Model::spill_init stops its writer first).
  bool open(const std::string &dir, uint64_t cap_bytes, std::string *err);
  // c138x: closed again (the files stay; a later open sweeps them). The same rule: no writer running over it.
  void close();
  bool is_open() const { return open_.load(std::memory_order_acquire); }
  const std::string &dir() const { return dir_; }
  uint64_t cap_bytes() const { return cap_; }
  // c138x: a key no record of this store has had: above every key written in this process and every key found in the
  // directory by sweep() (c137x numbered records from 1 again after a restart, over a directory that still held the old
  // run's 1, 2, ... : a failed write under a reused key left the OLD record readable under it). Never 0.
  uint64_t next_key() {
    std::lock_guard<std::mutex> lk(mu_);
    return ++max_key_;
  }
  // A copy under the store's lock (c137x: a KvSpillWriter thread commits records while the engine reads the counters).
  Stats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
  }

  // A whole payload in one write (a snapshot's pieces copied into the caller's buffer first).
  bool save(const Meta &m, const void *data, size_t bytes, std::string *err);

  // Chunked write: a GiB-scale KV image goes out through the caller's bounce buffer, one chunk at a time, so the tier
  // never needs the whole image in RAM. finish() fsyncs and renames; close() without finish() leaves nothing behind.
  class Out {
   public:
    Out() = default;
    ~Out() { close(); }  // c138x: an exception between open() and finish() leaves no fd and no .tmp behind
    Out(const Out &) = delete;
    Out &operator=(const Out &) = delete;
    bool open(class KvSpill &s, const Meta &m, std::string *err);
    bool write(const void *data, size_t bytes);
    // fsync, rename into place, enforce the cap. c138x: a record whose Meta::companion the store no longer holds is
    // not committed (false, the .tmp removed): its partner is gone and it would resume nothing. Nor is one whose
    // `abandon` flag is set by the time it would enter the catalog (KvSpillWriter: the engine dropped it during its
    // fsync), so it evicts nothing under the cap.
    bool finish(std::string *err, const std::atomic<bool> *abandon = nullptr);
    void close();                   // the file descriptor, and the .tmp when finish() never ran
    bool active() const { return fd_ >= 0; }
    uint64_t written() const { return off_; }

   private:
    class KvSpill *sp_ = nullptr;
    Meta m_;
    int fd_ = -1;
    uint64_t off_ = 0;
    uint32_t crc_ = 0;
    std::string tmp_, final_;
  };

  // Chunked read of one record. open() reads and checks the header; read() fills the caller's buffer with payload bytes
  // (fewer at the end); finish() checks that the whole payload was read and its CRC matched, and drops a file that did not.
  class In {
   public:
    In() = default;
    ~In() { close(); }
    In(const In &) = delete;
    In &operator=(const In &) = delete;
    bool open(class KvSpill &s, uint64_t key, Meta *m, std::string *err);  // false: no such record (or an unreadable one)
    size_t read(void *data, size_t bytes);
    bool finish(std::string *err);
    void close();
    bool active() const { return fd_ >= 0; }

   private:
    class KvSpill *sp_ = nullptr;
    Meta m_;
    int fd_ = -1;
    uint64_t off_ = 0;
    uint32_t want_ = 0;  // the payload CRC the header carries
    uint32_t fold_ = 0;  // the CRC of the bytes read so far
    bool short_read_ = false;  // the file ended before the payload it claims
    std::string path_;
  };

  bool has(uint64_t key) const;                        // the store holds a record with this key
  bool meta(uint64_t key, Meta *m) const;              // its sizes and metadata, without reading the payload
  bool erase(uint64_t key);                            // the record and its file (a miss is not an error)
  // c138x: the record leaves the catalog now (its bytes leave the cap's total) and *path is its file, for the caller to
  // unlink on a thread of its choosing (a multi-GiB unlink is not for the engine thread). false: no such record.
  bool forget(uint64_t key, std::string *path);
  // After a restart: the .tmp files of interrupted writes are removed, the catalog is rebuilt from the directory and
  // the cap is enforced (the newest records are kept: a spill of the same key overwrote an older one). c138x: two files
  // of one key (`1-K.bin` and `2-K.bin`, a key reused under another kind by c137x) keep the newer one and unlink the
  // other, and next_key() moves above every key found.
  void sweep(std::string *err);
  // The cap, applied now (evicting the oldest-written records that are not `keep`). Returns the number removed.
  int enforce_cap(uint64_t keep_key);

  // IEEE 802.3, reflected, raw accumulation (no pre / post inversion). c137x: eight bytes a step (slice-by-8 tables),
  // bit-identical to the bytewise loop it replaces (crc32_bytewise, kept as the gate's reference).
  static uint32_t crc32(uint32_t crc, const void *data, size_t bytes);
  static uint32_t crc32_bytewise(uint32_t crc, const void *data, size_t bytes);

 private:
  struct Entry {
    Meta m;
    uint64_t seq = 0;  // save order (the cap evicts the lowest first)
  };
  std::string path_of(const Meta &m) const;
  bool path_of_key(uint64_t key, std::string *p) const;
  void note_bytes(int64_t delta) { st_.bytes = static_cast<uint64_t>(std::max<int64_t>(0, static_cast<int64_t>(st_.bytes) + delta)); }
  // enforce_cap's body; the caller holds mu_. The victims leave the catalog here; their paths go to *gone, for the
  // caller to unlink once the lock is let go. c138x: a record and its companion leave together, and the companion of
  // keep_key (or a record whose companion is keep_key) is kept with it.
  void cap_victims_locked(uint64_t keep_key, std::vector<std::string> *gone);
  void count(uint64_t Stats::*field) {
    std::lock_guard<std::mutex> lk(mu_);
    ++(st_.*field);
  }

  std::atomic<bool> open_{false};
  std::string dir_;
  uint64_t cap_ = 0;
  uint64_t seq_ = 0;
  uint64_t max_key_ = 0;  // c138x: the highest key written or found (next_key() hands out the next one)
  Stats st_;
  std::unordered_map<uint64_t, Entry> cat_;  // the live records (the directory is the truth; this is its index)
  // c137x: cat_, st_, seq_ and max_key_ behind one lock. dir_ / cap_ / open_ are set by open() / close() while no
  // writer runs over the store.
  mutable std::mutex mu_;
};

// ---- c138x: the spill settings from the environment (Model::spill_init; a host gate checks them) ------------------
//
// XEN_SPILL_BATCH=0 is the c135x page-by-page path (a 4 MiB page bounce, every write on the engine thread). It is the
// kill switch for the batched copies, so it wins over XEN_SPILL_ASYNC=1: the writer is refused with a line saying so
// (c137x logged "page-by-page" and then ran the batched copies anyway, through 1,536 4 MiB staging chunks).
inline constexpr size_t kKvSpillPageBounce = 4u << 20;

inline size_t kv_spill_env_mib(const char *name, size_t def, size_t lo, size_t hi) {  // a MiB count, clamped; def when unset or unreadable
  const char *v = std::getenv(name);
  if (!v || !*v) return def;
  char *end = nullptr;
  const long long x = std::strtoll(v, &end, 10);
  if (end == v || x <= 0) return def;
  return std::clamp<size_t>(static_cast<size_t>(x), lo, hi);
}

struct KvSpillConfig {
  bool batch = true;            // batched device copies (XEN_SPILL_BATCH unset or not "0")
  bool async = false;           // the background writer (XEN_SPILL_ASYNC=1 with batch on)
  bool async_refused = false;   // XEN_SPILL_ASYNC=1 with XEN_SPILL_BATCH=0: no writer
  size_t bounce_bytes = 0;      // the bounce: XEN_SPILL_BOUNCE_MIB (64; 1..1024) batched, kKvSpillPageBounce page by page
  size_t chunk_bytes = 0;       // a staging chunk (the bounce's size, at least 1 MiB)
  size_t stage_chunks = 0;      // the staging chunks asked for: XEN_SPILL_STAGE_MIB (6144; 128..65536) / chunk, at least 2
};

inline KvSpillConfig kv_spill_config_from_env() {
  KvSpillConfig c;
  const char *b = std::getenv("XEN_SPILL_BATCH");
  c.batch = !(b && b[0] == '0' && b[1] == '\0');
  c.bounce_bytes = c.batch ? kv_spill_env_mib("XEN_SPILL_BOUNCE_MIB", 64, 1, 1024) << 20 : kKvSpillPageBounce;
  const bool asked = util::env_flag("XEN_SPILL_ASYNC");
  c.async = asked && c.batch;
  c.async_refused = asked && !c.batch;
  if (c.async) {
    c.chunk_bytes = std::max<size_t>(c.bounce_bytes, 1u << 20);
    c.stage_chunks = std::max<size_t>(2, (kv_spill_env_mib("XEN_SPILL_STAGE_MIB", 6144, 128, 65536) << 20) / c.chunk_bytes);
  }
  return c;
}

// c138x: the staging chunks to keep when the pinned allocation stopped short of `want` (got of them): a quarter of
// them, and at least 8, go back as headroom for the rest of the process (the prefix cache allocates pinned host memory
// as it runs); fewer than 2 left = no writer. All of them when the allocation was whole.
inline size_t kv_spill_stage_keep(size_t got, size_t want) {
  if (got >= want) return got;
  const size_t give = std::max<size_t>(got / 4, 8);
  return got >= give + 2 ? got - give : 0;
}

// ---- c137x: a KV image's device copies, planned as runs (the 30-35 s pauses of c135 UF) ----------------------------
//
// A slot's KV image is, for every card and every page buffer of that card, the bytes of logical pages [0, n) in logical
// order. c135x copied it one page at a time (one device memcpy and one queue wait per page and buffer: ~1.04 M waits for
// a 258K-token image on four cards, 27.6 s measured). The page table is shared by every buffer of every card, and pages a
// sequence reserved together are mostly consecutive physical pages, so the image is planned once as runs of consecutive
// physical pages and streamed through a large bounce buffer: each run's bytes are one copy (split where the bounce fills),
// and the queue is waited once per bounce. The byte order in the record is exactly the page-by-page order.

struct KvSpillRun {
  int32_t phys = 0;   // the run's first physical page
  int32_t count = 0;  // logical pages [first, first + count) are physical pages [phys, phys + count)
};

// Logical pages [0, n) of a slot (page(i) = its physical page i) as runs of consecutive physical pages, in logical order.
template <class PageFn>
std::vector<KvSpillRun> kv_spill_runs(int n, PageFn &&page) {
  std::vector<KvSpillRun> runs;
  for (int i = 0; i < n; ++i) {
    const int32_t p = static_cast<int32_t>(page(i));
    if (!runs.empty() && runs.back().phys + runs.back().count == p) {
      ++runs.back().count;
      continue;
    }
    runs.push_back({p, 1});
  }
  return runs;
}

// Walks one card's image: for every buffer b (per[b] = its bytes per page; 0 = no such buffer, skipped) and every run,
// the run's bytes go through a chunk of `cap` bytes. piece(b, src_off, chunk_off, n): bytes [src_off, src_off + n) of
// buffer b (src_off = page * per[b] + offset) map to bytes [chunk_off, chunk_off + n) of the chunk. flush(fill): the chunk
// holds `fill` bytes, every piece since the previous flush is in it (called when it is full and once at the end when
// anything is left). The concatenation of the flushed chunks is the page-by-page order of the c135x record.
template <class Piece, class Flush>
void kv_spill_walk(const std::vector<size_t> &per, const std::vector<KvSpillRun> &runs, size_t cap, Piece &&piece, Flush &&flush) {
  if (cap == 0) return;
  size_t fill = 0;
  for (size_t b = 0; b < per.size(); ++b) {
    const size_t pb = per[b];
    if (pb == 0) continue;
    for (const KvSpillRun &r : runs) {
      size_t src = static_cast<size_t>(r.phys) * pb, left = static_cast<size_t>(r.count) * pb;
      while (left > 0) {
        const size_t take = std::min(left, cap - fill);
        piece(b, src, fill, take);
        src += take;
        left -= take;
        fill += take;
        if (fill == cap) {
          flush(fill);
          fill = 0;
        }
      }
    }
  }
  if (fill > 0) flush(fill);
}

// ---- c137x: the background record writer (XEN_SPILL_ASYNC=1) ------------------------------------------------------
//
// With the writer, the engine thread only copies a record's bytes into pinned staging chunks and queues them; the
// writer thread does what c135x did on the engine thread while every user waited: write(), the CRC, fsync, rename, the
// directory fsync and the cap's unlinks (measured in c135 UF: 27.6 s of copies + writes and ~6.7 s of fsync and
// commit for one 258K-token image, with no token for anyone). A record is pending from begin() until the writer
// committed or dropped it; a reader (a resume) waits for it first (wait()), so nothing reads a half-written record, and
// a drop cancels it (c138x; c137x waited for the whole write and fsync of a record it then deleted). Backpressure: when
// every chunk is queued, take() blocks until the writer has written one (the only disk time left on the engine thread).
//
// One producer (the engine thread) and one record open at a time: begin, put..., end (or abort). The chunks are the
// caller's (pinned host buffers the model allocated); stop() drains every queued record and joins, after which the
// caller frees them.
//
// c138x: two threads. The data thread writes a record's chunks (write() + CRC) and hands each chunk back as soon as it
// is written; at a record's end it hands the open file to the commit thread, which does the fsync, the rename, the
// directory fsync, the cap and every unlink. c137x did both on one thread, so a 5.8 GB record's ~6.7 s fsync held every
// staging chunk of the record queued behind it, and a burst of long evictions stalled the engine in take() again.
// A dropped record is cancelled, not waited for (drop()): its chunks are handed back unwritten, it never commits, and a
// record dropped after it committed leaves the catalog at once and has its file unlinked on the commit thread.
class KvSpillWriter {
 public:
  KvSpillWriter() = default;
  ~KvSpillWriter() { stop(); }
  KvSpillWriter(const KvSpillWriter &) = delete;
  KvSpillWriter &operator=(const KvSpillWriter &) = delete;

  // The threads over `store` (open) with `chunks` buffers of chunk_bytes each (at least 2). false: not started (or
  // already running).
  bool start(KvSpill &store, std::vector<void *> chunks, size_t chunk_bytes);
  void stop();  // drains (every queued record commits or goes), joins; idempotent
  bool running() const { return running_.load(std::memory_order_acquire); }
  size_t chunk_bytes() const { return chunk_bytes_; }
  size_t chunks() const { return nchunks_; }

  // The engine side of one record.
  bool begin(const KvSpill::Meta &m);                  // m.key becomes pending; false (nothing begun): key 0 or not running
  // c138x review 2: abort() of a record that did not fail cancels it, so its chunks still queued are not written.
  unsigned char *take(double *wait_ms = nullptr);      // a free chunk (blocks while every chunk is queued)
  void put(unsigned char *chunk, size_t bytes);        // the next `bytes` of the open record's payload, in order
  void give_back(unsigned char *chunk);                // a chunk taken and not put
  void end();                                          // the payload is whole: commit in the background
  void abort();                                        // the open record goes (its .tmp too)
  // Copies host bytes into the open record (a snapshot's pinned buffers; the PLE context). c138x: packed into one
  // rolling chunk, so a snapshot's five pieces take ceil(total / chunk) chunks, not one chunk (64 MiB) each.
  void put_bytes(const void *data, size_t bytes, double *wait_ms = nullptr);
  // c138x: the open record `key` already failed on the data thread (open or write: a full disk): the engine stops
  // copying it off the cards and aborts.
  // (review 3: per begin() for the open record, so a key written again after a failure is not taken for failed)
  bool failed(uint64_t key) const {
    if (key == 0) return false;
    if (key == open_key_) return failed_seq_.load(std::memory_order_acquire) == open_seq_;
    return failed_key_.load(std::memory_order_acquire) == key;
  }
  // c138x: the engine is done with record `key`: a pending record is cancelled (never committed; nothing waits), a
  // committed one leaves the catalog now and its file is unlinked on the commit thread. A miss is not an error.
  void drop(uint64_t key);

  bool pending(uint64_t key) const;
  void wait(uint64_t key) const;  // until key is not pending (committed or dropped: the store's has(key) tells which)
  void drain() const;             // until nothing is pending
  // The host gate's hook: while held, the commit thread starts nothing new (a whole record stays pending, so a drop can
  // be raced against it without timing). stop() overrides it. Not used by the server.
  void hold_commits(bool on);

  struct Stats {
    uint64_t records = 0, failed = 0, cancelled = 0, unlinks = 0, bytes = 0;
    uint64_t chunks = 0;  // staging chunks the data thread wrote

    double write_ms = 0, commit_ms = 0, max_commit_ms = 0;  // write() + CRC; fsync + rename + dir fsync + cap
  };
  Stats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
  }

 private:
  struct Op {
    enum Kind { kBegin, kData, kEnd, kAbort } kind = kData;
    KvSpill::Meta m;
    unsigned char *p = nullptr;
    size_t n = 0;
    uint64_t seq = 0;  // the begin() this op belongs to (kBegin / kEnd / kAbort)
  };
  // What the data thread hands the commit thread: a whole record to commit (ok), one to drop (!ok: a failure, a
  // cancel, an abort), or a file to unlink (a committed record the engine dropped).
  struct Commit {
    std::unique_ptr<KvSpill::Out> out;
    uint64_t key = 0, seq = 0, companion = 0;
    bool ok = false;
    double write_ms = 0;
    uint64_t bytes = 0;
    std::string unlink;
  };
  void push(Op op);
  void push_commit(Commit c);
  void flush_part();  // engine side: put_bytes' rolling chunk goes out
  void run_data();
  void run_commit();
  void settle(uint64_t key, uint64_t seq, bool committed, bool cancelled, double write_ms, double commit_ms, uint64_t bytes);
  // A record (key, the sequence of its begin()) the engine dropped; the caller holds mu_.
  bool cancelled_locked(uint64_t key, uint64_t seq) const {
    const auto it = cancel_upto_.find(key);
    return it != cancel_upto_.end() && seq <= it->second;
  }

  KvSpill *store_ = nullptr;
  std::thread data_th_, commit_th_;
  mutable std::mutex mu_;
  mutable std::condition_variable cv_op_, cv_free_, cv_done_, cv_commit_;
  std::deque<Op> ops_;
  std::deque<Commit> commits_;
  std::vector<unsigned char *> free_;
  std::unordered_map<uint64_t, size_t> pending_;  // key -> records of that key not settled yet (c138x: a count, not a set)
  // key -> the newest begin() sequence of that key the engine dropped: a record of the key begun after the drop is not
  // cancelled by it (c138x review 2: a plain set of keys cancelled a re-begun key too)
  std::unordered_map<uint64_t, uint64_t> cancel_upto_;
  uint64_t begin_seq_ = 0;                        // begin()s so far (under mu_)
  uint64_t committing_key_ = 0, committing_seq_ = 0;  // the record in Out::finish on the commit thread (under mu_)
  std::atomic<bool> commit_abandon_{false};       // set by drop() for that record: it does not enter the catalog
  std::atomic<uint64_t> failed_key_{0};           // the last record the data thread could not write
  std::atomic<uint64_t> failed_seq_{0};           // and its begin() sequence
  uint64_t open_key_ = 0, open_seq_ = 0;          // engine side: the record between begin and end / abort (0: none)
  unsigned char *part_ = nullptr;                 // engine side: put_bytes' chunk being filled
  size_t part_fill_ = 0;
  bool stop_data_ = false, stop_commit_ = false, hold_ = false;
  std::atomic<bool> running_{false};
  size_t chunk_bytes_ = 0, nchunks_ = 0;
  Stats st_;
};

// What Tier-2 holds, as the batch engine sees it: a sequence the RAM tier gave up. The engine keeps the tokens behind
// the state (to match a new prompt against, exactly as its parked-slot entries do), the position a resume starts from,
// the YaRN tier, and the store keys of the two byte records: the slot's KV page image and its snapshot.
//
// A detached index rather than fields on the slot: the slot is gone by the time a record matters (its pages went to
// another request, its cache entry was cleared), and a record may be continued onto any slot the next turn lands on.
// Header-only by design: the batch engine (core, xenithium_serve) uses it without linking the byte store below.
class KvSpillIndex {
 public:
  struct Entry {
    std::vector<int32_t> hist;  // the tokens behind the state (the parked sequence's prompt and its reply)
    int64_t pos = 0;            // the position a new request continues from
    int tier = -1;              // the sequence's YaRN tier (a prefix is only reused in its own tier)
    uint64_t kv_key = 0;        // the slot's KV page image on disk (0: the slot kept its pages)
    int64_t kv_tokens = 0;      // the positions that image covers
    uint64_t snap_key = 0;      // the snapshot's bytes on disk (0: a live-state record with no snapshot)
    uint64_t bytes = 0;         // what it costs on disk
    uint64_t tick = 0;          // last use: the index's own bound drops the least recently used first
  };

  void set_max(size_t n) {
    max_ = n;
    trim();  // review 3: a smaller bound applies to what the index holds now
  }
  size_t size() const { return ent_.size(); }
  uint64_t bytes() const { return bytes_; }

  // A record the RAM tier gave up. Replaces a record of the same KV key (the same slot spilled again).
  void add(Entry e) {
    for (auto &x : ent_)
      if (x.kv_key == e.kv_key && x.kv_key != 0) {
        bytes_ -= x.bytes;
        if (x.snap_key != 0 && x.snap_key != e.snap_key) trimmed_.emplace_back(0, x.snap_key);  // review 3: the replaced snapshot record
        x = std::move(e);
        x.tick = ++tick_;
        bytes_ += x.bytes;
        trim();
        return;
      }
    e.tick = ++tick_;
    bytes_ += e.bytes;
    ent_.push_back(std::move(e));
    trim();
  }

  // The record to continue T from: one whose state stands at a position the prompt agrees with (its first e.pos tokens
  // are T's, e.pos >= min_tokens and e.pos < |T|: one token is left, whose row gives the first output). The longest
  // such record wins; a tie goes to the most recently used. -1 = none.
  // A record whose position the prompt diverges from is not usable at a shorter position: the state on disk is the one
  // at e.pos, not one at an earlier row of it.
  int match(const std::vector<int32_t> &T, int tier, int64_t min_tokens) const {
    int best = -1;
    int64_t best_r = 0;
    uint64_t best_tick = 0;
    for (size_t i = 0; i < ent_.size(); ++i) {
      const Entry &e = ent_[i];
      if (tier >= 0 && e.tier != tier) continue;
      if (e.pos < min_tokens || e.pos >= static_cast<int64_t>(T.size()) || e.pos > static_cast<int64_t>(e.hist.size())) continue;
      size_t k = 0;
      for (; k < static_cast<size_t>(e.pos); ++k)
        if (T[k] != e.hist[k]) break;
      if (k < static_cast<size_t>(e.pos)) continue;  // the prompt diverges before the state's position
      if (best < 0 || e.pos > best_r || (e.pos == best_r && e.tick > best_tick)) best = static_cast<int>(i), best_r = e.pos, best_tick = e.tick;
    }
    return best;
  }

  // Already on disk: the same sequence at or past `pos` in the same YaRN tier (prevents pc_free_one from re-spilling
  // shorter prefixes of an already-spilled sequence while allowing distinct tiers to hold their own records).
  // `tier` is required (pass < 0 explicitly only when matching any tier).
  bool holds(const std::vector<int32_t> &hist, int64_t pos, int tier) const {
    for (const Entry &e : ent_)
      if (e.pos >= pos && (tier < 0 || e.tier == tier) && e.hist == hist) return true;
    return false;
  }

  const Entry *get(int i) const { return i >= 0 && i < static_cast<int>(ent_.size()) ? &ent_[static_cast<size_t>(i)] : nullptr; }
  Entry *get(int i) { return i >= 0 && i < static_cast<int>(ent_.size()) ? &ent_[static_cast<size_t>(i)] : nullptr; }
  // A record is used up (its bytes are on a live slot now) or known bad: it goes.
  void erase(int i) {
    if (i < 0 || i >= static_cast<int>(ent_.size())) return;
    bytes_ -= ent_[static_cast<size_t>(i)].bytes;
    ent_.erase(ent_.begin() + static_cast<std::ptrdiff_t>(i));
  }
  void clear() {
    ent_.clear();
    trimmed_.clear();  // review 3: nothing stale handed back after a reset
    bytes_ = 0;
  }
  // c138x: the (kv_key, snap_key) of every entry the index's own bound dropped since the last call. Their records are
  // still in the store: the engine drops them (before, they stayed on disk until the byte cap evicted them, and with
  // --kv-spill-records 128 every save past the 128th left one such pair behind).
  std::vector<std::pair<uint64_t, uint64_t>> take_trimmed() { return std::exchange(trimmed_, {}); }

 private:
  void trim() {
    while (max_ > 0 && ent_.size() > max_) {
      size_t victim = 0;
      for (size_t i = 1; i < ent_.size(); ++i)
        if (ent_[i].tick < ent_[victim].tick) victim = i;
      bytes_ -= ent_[victim].bytes;
      trimmed_.emplace_back(ent_[victim].kv_key, ent_[victim].snap_key);
      ent_.erase(ent_.begin() + static_cast<std::ptrdiff_t>(victim));
    }
  }
  std::vector<std::pair<uint64_t, uint64_t>> trimmed_;
  std::vector<Entry> ent_;
  size_t max_ = 0;  // 0 = no bound of its own (the store's byte cap is the limit)
  uint64_t tick_ = 0;
  uint64_t bytes_ = 0;
};

}  // namespace xenithium::model
