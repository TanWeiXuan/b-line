// Xenithium · ds41: the bounded Engram hot-row cache and its miss reader (c761). See engram_cache.hpp. Host only.
// The miss reader follows Qwen's model::RowReader (src/model/row_reader.cpp): a pread per row on a thread pool the caller joins, 4 retries with
// 4 / 8 / 16 / 32 ms pauses, a refusal when MemAvailable cannot hold the memory (make_resident's rule).
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "engram_cache.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "xenithium/model/row_reader.hpp"

namespace xenithium::ds41::engram {

namespace {
constexpr uint64_t kPage = 4096;

double env_num(const char *k, double dflt, double lo, double hi) {
  const char *e = std::getenv(k);
  if (!e || !*e) return dflt;
  char *end = nullptr;
  const double v = std::strtod(e, &end);
  if (!end || *end || !(v >= lo && v <= hi))
    throw std::invalid_argument(std::string(k) + "=" + e + " is not a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return v;
}

uint8_t *aligned_buf(size_t bytes) {
  void *p = std::aligned_alloc(kPage, (bytes + kPage - 1) / kPage * kPage);
  if (!p) throw std::bad_alloc();
  return static_cast<uint8_t *>(p);
}

// the calling thread's own bounce buffer (callers that are not pool workers: stages, prefetch threads)
uint8_t *caller_bounce() {
  struct B {
    uint8_t *p = nullptr;
    ~B() { std::free(p); }
  };
  thread_local B b;
  if (!b.p) b.p = aligned_buf(3 * kPage);
  return b.p;
}

uint64_t now_us() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

void atomic_max(std::atomic<uint64_t> &a, uint64_t v) {
  uint64_t c = a.load(std::memory_order_relaxed);
  while (v > c && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {
  }
}
}  // namespace

// ---- SetTable -----------------------------------------------------------------------------------------------------------------------------------
SetTable::SetTable(uint64_t rows, int ways, int age_every) : ways_(ways) {
  if (ways < 1 || ways > 64) throw std::invalid_argument("engram cache: ways must be 1..64");
  if (rows < static_cast<uint64_t>(ways)) throw std::invalid_argument("engram cache: fewer rows than ways (budget too small)");
  sets_ = rows / static_cast<uint64_t>(ways);
  age_every_ = age_every > 0 ? age_every : 2 * ways;
  if (age_every_ > 65535) throw std::invalid_argument("engram cache: age_every above 65535");
  keys_.assign(slots(), 0);
  cnt_.assign(slots(), 0);
  hand_.assign(sets_, 0);
  age_.assign(sets_, 0);
}

void SetTable::tick(uint64_t set) {
  if (++age_[set] < age_every_) return;
  age_[set] = 0;
  const uint64_t base = set * static_cast<uint64_t>(ways_);
  for (int i = 0; i < ways_; ++i) cnt_[base + static_cast<uint64_t>(i)] >>= 1;
}

int64_t SetTable::find(uint64_t set, uint64_t key) const {
  const uint64_t base = set * static_cast<uint64_t>(ways_);
  for (int i = 0; i < ways_; ++i)
    if (keys_[base + static_cast<uint64_t>(i)] == key) return static_cast<int64_t>(base + static_cast<uint64_t>(i));
  return -1;
}

// ---- CacheConfig --------------------------------------------------------------------------------------------------------------------------------
CacheConfig CacheConfig::from_env() {
  CacheConfig c;
  c.budget_bytes = static_cast<uint64_t>(env_num("XEN_DS41_ENGRAM_CACHE_GIB", 0, 0, 4096) * 1073741824.0);
  c.ways = static_cast<int>(env_num("XEN_DS41_ENGRAM_CACHE_WAYS", 16, 1, 64));
  c.age_every = static_cast<int>(env_num("XEN_DS41_ENGRAM_CACHE_AGE", 0, 0, 65535));
  c.miss_threads = static_cast<int>(env_num("XEN_DS41_ENGRAM_MISS_THREADS", 32, 1, 256));
  c.reserve_bytes = static_cast<uint64_t>(env_num("XEN_DS41_ENGRAM_CACHE_RESERVE_GIB", 8, 0, 4096) * 1073741824.0);
  if (const char *m = std::getenv("XEN_DS41_ENGRAM_MISS"); m && *m) {
    if (std::strcmp(m, "direct") == 0) c.direct = true;
    else if (std::strcmp(m, "buffered") == 0) c.direct = false;
    else throw std::invalid_argument(std::string("XEN_DS41_ENGRAM_MISS=") + m + " (want direct or buffered)");
  }
  if (const char *p = std::getenv("XEN_DS41_ENGRAM_CACHE_PREFAULT"); p && *p) c.prefault = std::strcmp(p, "0") != 0;
  if (const char *l = std::getenv("XEN_DS41_ENGRAM_LOG"); l && *l) c.log_path = l;
  return c;
}

std::string CacheConfig::describe() const {
  char b[256];
  std::snprintf(b, sizeof b, "budget %.2f GiB, %d ways, age %d, %d miss threads, miss reads %s, prefault %s, reserve %.1f GiB",
                static_cast<double>(budget_bytes) / 1073741824.0, ways, age_every > 0 ? age_every : 2 * ways, miss_threads, direct ? "direct (O_DIRECT)" : "buffered",
                prefault ? "on" : "off", static_cast<double>(reserve_bytes) / 1073741824.0);
  return b;
}

// ---- DiskRows -----------------------------------------------------------------------------------------------------------------------------------
DiskRows::DiskRows(const Plan &p, const Geometry &g, int threads, bool direct) : g_(g), direct_(direct) {
  g.check();
  if (g.row_w() + g.row_s() > static_cast<int>(2 * kPage)) throw std::invalid_argument("engram disk rows: a row above 8 KiB");
  for (size_t i = 0; i < p.layers.size(); ++i) {
    const Plan::File &f = p.files[i];
    if (f.path.empty()) throw std::runtime_error("engram: the table of layer " + std::to_string(p.layers[i]) + " is not on this disk");
    if (f.rows <= 0 || f.rows > (int64_t{1} << 30)) throw std::runtime_error("engram disk rows: layer " + std::to_string(p.layers[i]) + " row count outside 1 .. 2^30");
    File fl;
    fl.layer = p.layers[i];
    fl.w_off = f.w_off;
    fl.s_off = f.s_off;
    fl.rows = f.rows;
    for (const File &o : files_)
      if (o.layer == fl.layer) throw std::runtime_error("engram disk rows: layer " + std::to_string(fl.layer) + " twice");
    fl.fd = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
    if (fl.fd < 0) {
      const int e = errno;
      for (File &o : files_) ::close(o.fd);
      throw std::runtime_error("engram disk rows: open " + f.path + (direct ? " (O_DIRECT)" : "") + ": " + std::strerror(e));
    }
    if (!direct) (void)::posix_fadvise(fl.fd, 0, 0, POSIX_FADV_RANDOM);
    files_.push_back(fl);
  }
  bounce_bytes_ = 3 * kPage;  // a weight row may straddle two pages; the scale row is read after it into the same buffer
  const int nw = std::max(0, threads - 1);
  for (int t = 0; t < nw; ++t) bounce_.push_back(aligned_buf(bounce_bytes_));
  for (int t = 0; t < nw; ++t) workers_.emplace_back([this, t] { work(t); });
}

DiskRows::~DiskRows() {
  {
    std::lock_guard<std::mutex> g(qmu_);
    stop_ = true;
  }
  qcv_.notify_all();
  for (auto &t : workers_) t.join();
  for (uint8_t *b : bounce_) std::free(b);
  for (File &f : files_) ::close(f.fd);
}

int DiskRows::slot_of(int layer) const {
  for (size_t i = 0; i < files_.size(); ++i)
    if (files_[i].layer == layer) return static_cast<int>(i);
  return -1;
}

void DiskRows::read_span(int fd, uint64_t off, size_t len, uint8_t *dst, uint8_t *bounce) {
  uint64_t a = off;
  size_t want = len;
  uint8_t *to = dst;
  if (direct_) {
    a = off & ~(kPage - 1);
    want = static_cast<size_t>(((off + len + kPage - 1) & ~(kPage - 1)) - a);
    to = bounce;
  }
  const size_t need = static_cast<size_t>(off - a) + len;  // a short read at the end of the file is fine once it covers the row
  size_t got = 0;
  int tries = 0;
  while (got < need) {
    const ssize_t r = ::pread(fd, to + got, want - got, static_cast<off_t>(a + got));
    if (r > 0) {
      got += static_cast<size_t>(r);
      if (direct_ && got < need && (got & (kPage - 1))) {  // c783 fix: O_DIRECT needs an aligned offset and length: a short read keeps only its whole pages and re-reads the rest
        got &= ~static_cast<size_t>(kPage - 1);
        if (++tries > kRetries) throw std::runtime_error("engram disk rows: repeated unaligned short reads at offset " + std::to_string(off));
      }
      continue;
    }
    const int e = r < 0 ? errno : 0;
    if (r < 0 && e == EINTR) continue;
    if (++tries <= kRetries) {
      retries_.fetch_add(1, std::memory_order_relaxed);
      std::this_thread::sleep_for(std::chrono::milliseconds(2 << tries));
      continue;
    }
    throw std::runtime_error("engram disk rows: " + std::string(r < 0 ? std::strerror(e) : "short read") + " at offset " + std::to_string(off) + " after " +
                             std::to_string(kRetries) + " retries");
  }
  if (direct_) std::memcpy(dst, bounce + (off - a), len);
}

void DiskRows::read_part(int slot, int64_t id, int part, uint8_t *dst, uint8_t *bounce) {
  const File &f = files_.at(static_cast<size_t>(slot));
  if (id < 0 || id >= f.rows) throw std::out_of_range("engram disk rows: id " + std::to_string(id) + " out of range");
  if (part == 0) {
    read_span(f.fd, f.w_off + static_cast<uint64_t>(id) * static_cast<uint64_t>(g_.row_w()), static_cast<size_t>(g_.row_w()), dst, bounce);
    reads_.fetch_add(1, std::memory_order_relaxed);
  } else {
    read_span(f.fd, f.s_off + static_cast<uint64_t>(id) * static_cast<uint64_t>(g_.row_s()), static_cast<size_t>(g_.row_s()), dst, bounce);
  }
}

void DiskRows::read_one(int slot, int64_t id, uint8_t *w, uint8_t *s, uint8_t *bounce) {
  read_part(slot, id, 0, w, bounce);
  read_part(slot, id, 1, s, bounce);
}

// a job of n rows is 2n reads (task t: row t / 2, its weight bytes when t is even, its scale bytes when odd): the two reads of a row run at once
bool DiskRows::run_rows(Job &j, uint8_t *bounce) {
  size_t mine = 0;
  const size_t tasks = 2 * j.n;
  for (size_t t; (t = j.next.fetch_add(1)) < tasks;) {
    if (!j.failed.load(std::memory_order_relaxed)) {
      const size_t i = t >> 1;
      try {
        read_part(j.slot, j.ids[i], static_cast<int>(t & 1), (t & 1) ? j.sp[i] : j.wp[i], bounce);
      } catch (const std::exception &ex) {
        std::lock_guard<std::mutex> g(j.mu);
        if (!j.failed.exchange(true)) j.err = ex.what();
      }
    }
    ++mine;
  }
  if (mine && j.done.fetch_add(mine) + mine == tasks) {
    std::lock_guard<std::mutex> g(j.mu);
    j.cv.notify_all();
    return true;
  }
  return false;
}

void DiskRows::work(int t) {
  uint8_t *b = bounce_[static_cast<size_t>(t)];
  for (;;) {
    std::shared_ptr<Job> j;
    {
      std::unique_lock<std::mutex> lk(qmu_);
      qcv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (stop_) return;
      j = queue_.front();
      if (j->next.load() >= 2 * j->n) {  // every read of the front job is claimed: drop it from the queue
        queue_.erase(queue_.begin());
        continue;
      }
    }
    run_rows(*j, b);
  }
}

void DiskRows::read(int slot, const int64_t *ids, size_t n, uint8_t *const *wp, uint8_t *const *sp) {
  if (n == 0) return;
  if (slot < 0 || slot >= slots()) throw std::out_of_range("engram disk rows: bad slot");
  uint8_t *cb = caller_bounce();
  if (workers_.empty()) {
    for (size_t i = 0; i < n; ++i) read_one(slot, ids[i], wp[i], sp[i], cb);
    return;
  }
  auto j = std::make_shared<Job>();
  j->slot = slot;
  j->ids = ids;
  j->wp = wp;
  j->sp = sp;
  j->n = n;
  {
    std::lock_guard<std::mutex> g(qmu_);
    queue_.push_back(j);
  }
  if (n == 1) qcv_.notify_one();  // one row = two reads: one worker + this thread
  else qcv_.notify_all();
  run_rows(*j, cb);
  {
    std::lock_guard<std::mutex> g(qmu_);
    auto it = std::find(queue_.begin(), queue_.end(), j);
    if (it != queue_.end()) queue_.erase(it);
  }
  {
    std::unique_lock<std::mutex> lk(j->mu);
    j->cv.wait(lk, [&] { return j->done.load() >= 2 * j->n; });
  }
  if (j->failed) throw std::runtime_error(j->err);
}

// ---- RowCache -----------------------------------------------------------------------------------------------------------------------------------
RowCache::RowCache(const Plan &p, const Geometry &g, const CacheConfig &cfg) : cfg_(cfg), g_(g) {
  if (!cfg.on()) throw std::invalid_argument("engram cache: budget is 0 (the cache is off)");
  if (g.row_w() + g.row_s() != static_cast<int>(kRow)) throw std::invalid_argument("engram cache: the geometry's row is not 264 B");
  const uint64_t rows = cfg.budget_bytes / (kRow + SetTable::kMetaBytes);
  const uint64_t need = rows * (kRow + SetTable::kMetaBytes);
  const uint64_t avail = model::RowReader::mem_available();
  if (avail < need + cfg.reserve_bytes)
    throw std::runtime_error("engram cache: " + std::to_string(need >> 20) + " MiB + " + std::to_string(cfg.reserve_bytes >> 20) +
                             " MiB reserve of host memory needed, MemAvailable is " + std::to_string(avail >> 20) + " MiB");
  disk_ = std::make_unique<DiskRows>(p, g, cfg.miss_threads, cfg.direct);
  tab_ = SetTable(rows, cfg.ways, cfg.age_every);
  state_.assign(tab_.slots(), 0);
  store_bytes_ = tab_.slots() * kRow;
  void *m = ::mmap(nullptr, store_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED) throw std::runtime_error(std::string("engram cache: mmap of the row store: ") + std::strerror(errno));
  (void)::madvise(m, store_bytes_, MADV_HUGEPAGE);
  store_ = static_cast<uint8_t *>(m);
  if (cfg.prefault) {  // touch every page now (parallel), so serving never pays a page fault
    const size_t piece = size_t{64} << 20;
    std::atomic<size_t> next{0};
    auto run = [&] {
      for (size_t o; (o = next.fetch_add(piece)) < store_bytes_;)
        for (size_t q = o; q < std::min(store_bytes_, o + piece); q += kPage) store_[q] = 0;
    };
    std::vector<std::thread> th;
    const unsigned nt = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    for (unsigned t = 1; t < nt; ++t) th.emplace_back(run);
    run();
    for (auto &t : th) t.join();
  }
  locks_ = std::make_unique<Lock[]>(kLocks);
}

RowCache::~RowCache() {
  if (store_) ::munmap(store_, store_bytes_);
}

int64_t RowCache::rows(int layer) const {
  const int s = disk_->slot_of(layer);
  return s < 0 ? 0 : disk_->rows(s);
}

void RowCache::gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) {
  if (n == 0) return;
  const int slot = disk_->slot_of(layer);
  if (slot < 0) throw std::out_of_range("engram: no table for layer " + std::to_string(layer));
  const int64_t nrows = disk_->rows(slot);
  for (size_t i = 0; i < n; ++i)
    if (ids[i] < 0 || ids[i] >= nrows) throw std::out_of_range("engram cache: id " + std::to_string(ids[i]) + " out of range");
  const uint64_t t0 = now_us();
  const size_t RW = static_cast<size_t>(g_.row_w()), RS = static_cast<size_t>(g_.row_s());
  thread_local std::vector<size_t> waits, miss_i;
  thread_local std::vector<int64_t> miss_slot, miss_id;
  thread_local std::vector<uint8_t *> wp, sp;
  waits.clear();
  miss_i.clear();
  miss_slot.clear();
  miss_id.clear();
  // c783 fix: size every vector for n BEFORE any row is marked loading: a bad_alloc later would leave a row 'loading' forever and hang every gather of that key
  waits.reserve(n);
  miss_i.reserve(n);
  miss_slot.reserve(n);
  miss_id.reserve(n);
  wp.reserve(n);
  sp.reserve(n);
  uint64_t hits = 0, evict = 0, bypass = 0;
  // 1. hits are copied; a row another gather is loading waits (step 3); a miss takes a way (state loading) or, when every way of the set is loading,
  //    bypasses the cache
  for (size_t i = 0; i < n; ++i) {
    const uint64_t key = row_key(slot, ids[i]);
    const uint64_t set = tab_.set_of(key);
    Lock &L = lock_of(set);
    std::lock_guard<std::mutex> g(L.mu);
    tab_.tick(set);
    const int64_t at = tab_.find(set, key);
    if (at >= 0) {
      if (state_[static_cast<size_t>(at)]) {
        waits.push_back(i);
        continue;
      }
      tab_.hit(static_cast<uint64_t>(at));
      const uint8_t *r = row_ptr(static_cast<uint64_t>(at));
      std::memcpy(w + i * RW, r, RW);
      std::memcpy(s + i * RS, r + RW, RS);
      ++hits;
      continue;
    }
    const int64_t v = tab_.victim(set, [&](uint64_t sl) { return state_[sl] == 0; });
    if (v >= 0) {
      if (tab_.key(static_cast<uint64_t>(v)) != 0) ++evict;
      tab_.fill(static_cast<uint64_t>(v), key);
      state_[static_cast<size_t>(v)] = 1;
    } else {
      ++bypass;
    }
    miss_i.push_back(i);
    miss_slot.push_back(v);
    miss_id.push_back(ids[i]);
  }
  // 2. the misses from disk, in parallel: straight into the way (loading: no other gather reads or evicts it) or, bypassed, into the output
  if (!miss_i.empty()) {
    const uint64_t tm = now_us();
    const size_t m = miss_i.size();
    wp.resize(m);
    sp.resize(m);
    for (size_t k = 0; k < m; ++k) {
      if (miss_slot[k] >= 0) {
        wp[k] = row_ptr(static_cast<uint64_t>(miss_slot[k]));
        sp[k] = wp[k] + RW;
      } else {
        wp[k] = w + miss_i[k] * RW;
        sp[k] = s + miss_i[k] * RS;
      }
    }
    try {
      disk_->read(slot, miss_id.data(), m, wp.data(), sp.data());
    } catch (...) {
      for (size_t k = 0; k < m; ++k) {
        if (miss_slot[k] < 0) continue;
        const uint64_t sl = static_cast<uint64_t>(miss_slot[k]);
        Lock &L = lock_of(sl / static_cast<uint64_t>(tab_.ways()));
        std::lock_guard<std::mutex> g(L.mu);
        tab_.clear(sl);
        state_[sl] = 0;
        L.cv.notify_all();
      }
      throw;
    }
    for (size_t k = 0; k < m; ++k) {
      if (miss_slot[k] < 0) continue;
      const uint64_t sl = static_cast<uint64_t>(miss_slot[k]);
      std::memcpy(w + miss_i[k] * RW, wp[k], RW);
      std::memcpy(s + miss_i[k] * RS, sp[k], RS);
      Lock &L = lock_of(sl / static_cast<uint64_t>(tab_.ways()));
      std::lock_guard<std::mutex> g(L.mu);
      state_[sl] = 0;
      L.cv.notify_all();
    }
    misses_.fetch_add(m, std::memory_order_relaxed);
    fills_.fetch_add(m - bypass, std::memory_order_relaxed);
    miss_us_.fetch_add(now_us() - tm, std::memory_order_relaxed);
  }
  // 3. rows that were loading: wait until ready (every loader is past step 1, so it never waits on us), copy; a row evicted or failed meanwhile is read here
  uint64_t waited = 0;
  for (size_t i : waits) {
    const uint64_t key = row_key(slot, ids[i]);
    const uint64_t set = tab_.set_of(key);
    Lock &L = lock_of(set);
    std::unique_lock<std::mutex> lk(L.mu);
    int64_t at = -1;
    L.cv.wait(lk, [&] {
      at = tab_.find(set, key);
      return at < 0 || state_[static_cast<size_t>(at)] == 0;
    });
    if (at >= 0) {
      tab_.hit(static_cast<uint64_t>(at));
      const uint8_t *r = row_ptr(static_cast<uint64_t>(at));
      std::memcpy(w + i * RW, r, RW);
      std::memcpy(s + i * RS, r + RW, RS);
      ++waited;
      continue;
    }
    lk.unlock();
    disk_->read_one(slot, ids[i], w + i * RW, s + i * RS, caller_bounce());
    ++bypass;
    misses_.fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t us = now_us() - t0;
  gathers_.fetch_add(1, std::memory_order_relaxed);
  lookups_.fetch_add(n, std::memory_order_relaxed);
  hits_.fetch_add(hits, std::memory_order_relaxed);
  waits_.fetch_add(waited, std::memory_order_relaxed);
  bypass_.fetch_add(bypass, std::memory_order_relaxed);
  evictions_.fetch_add(evict, std::memory_order_relaxed);
  gather_us_.fetch_add(us, std::memory_order_relaxed);
  atomic_max(max_gather_us_, us);
}

RowCache::Stats RowCache::stats() const {
  Stats st;
  st.gathers = gathers_.load();
  st.lookups = lookups_.load();
  st.hits = hits_.load();
  st.waits = waits_.load();
  st.misses = misses_.load();
  st.bypass = bypass_.load();
  st.fills = fills_.load();
  st.evictions = evictions_.load();
  st.disk_reads = disk_->reads();
  st.retries = disk_->retries();
  st.gather_ms = st.gathers ? static_cast<double>(gather_us_.load()) / 1e3 / static_cast<double>(st.gathers) : 0;
  st.max_gather_ms = static_cast<double>(max_gather_us_.load()) / 1e3;
  st.miss_ms = static_cast<double>(miss_us_.load()) / 1e3;
  return st;
}

std::string RowCache::stats_line() const {
  const Stats st = stats();
  char b[512];
  const double served = static_cast<double>(st.hits + st.waits);
  std::snprintf(b, sizeof b,
                "%.2f GiB (%llu rows), lookups %llu, hits %llu + waits %llu (%.2f%%), misses %llu (bypass %llu), fills %llu, evictions %llu, disk rows %llu "
                "(retries %llu), gathers %llu mean %.3f ms max %.2f ms, miss time %.1f ms",
                static_cast<double>(bytes()) / 1073741824.0, static_cast<unsigned long long>(tab_.slots()), static_cast<unsigned long long>(st.lookups),
                static_cast<unsigned long long>(st.hits), static_cast<unsigned long long>(st.waits), st.lookups ? 100.0 * served / static_cast<double>(st.lookups) : 0.0,
                static_cast<unsigned long long>(st.misses), static_cast<unsigned long long>(st.bypass), static_cast<unsigned long long>(st.fills),
                static_cast<unsigned long long>(st.evictions), static_cast<unsigned long long>(st.disk_reads), static_cast<unsigned long long>(st.retries),
                static_cast<unsigned long long>(st.gathers), st.gather_ms, st.max_gather_ms, st.miss_ms);
  return b;
}

void RowCache::log_rows(int layer, const int64_t *ids, size_t n) {
  if (!log_) return;
  write_log(log_, disk_->slot_of(layer), ids, n);
}

void write_log(FILE *f, int slot, const int64_t *ids, size_t n) {
  static std::mutex mu;
  if (!f || slot < 0 || n == 0) return;
  thread_local std::vector<uint32_t> buf;
  buf.resize(n);
  for (size_t i = 0; i < n; ++i) buf[i] = log_word(slot, ids[i]);
  std::lock_guard<std::mutex> g(mu);
  (void)std::fwrite(buf.data(), sizeof(uint32_t), n, f);
  (void)std::fflush(f);
}

void LoggedRows::gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) {
  int slot = -1;
  for (size_t i = 0; i < layers_.size(); ++i)
    if (layers_[i] == layer) slot = static_cast<int>(i);
  write_log(f_, slot, ids, n);
  in_.gather(layer, ids, n, w, s);
}

}  // namespace xenithium::ds41::engram
