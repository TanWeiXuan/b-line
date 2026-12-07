// Host-only gate for c137x's Tier-2 spill changes (include/xenithium/model/kv_spill.hpp), the fix for the c135 UF soak's
// 30-35 s all-user pauses (a 258K-token KV image written on the engine thread, one page and one queue wait at a time):
//   crc     : the slice-by-8 CRC equals the bytewise CRC it replaces (any start value, length, alignment, split), and
//             the IEEE check value;
//   plan    : kv_spill_runs + kv_spill_walk stream a KV image in exactly the c135x page-by-page byte order (random page
//             tables, holes in the buffer list, any bounce size), and the reload walk puts every byte back where it was;
//             a contiguous 258K-token image on the measured buffer layout takes ~23 waits per card instead of ~262K;
//   writer  : KvSpillWriter commits byte-identical records in the background (read back through KvSpill::In), with as
//             few as two chunks (backpressure, no deadlock); pending -> wait -> committed; abort and a stop inside a
//             record leave no file and no .tmp; the cap is applied from the writer's thread; the engine thread's
//             catalog calls run beside it (no race the gate can see; run it under TSan for more).
// c138x (the c138 review of c137x):
//   config  : XEN_SPILL_BATCH=0 refuses XEN_SPILL_ASYNC=1; the staging sizes; a short pinned allocation keeps 3/4;
//   keys    : a restart over a populated directory hands out keys above it; a key reused under the other kind leaves
//             no orphan file and no phantom bytes; a sweep over two files of one key keeps the newer; a failed write
//             under a key that had a record leaves nothing readable under it (RLIMIT_FSIZE stands in for a full disk);
//   failures: a .tmp that cannot be created and a write that fails mid-record: failed() tells the engine within a few
//             chunks, no .tmp, nothing pending, every chunk back;
//   cancel  : a drop cancels a whole record queued for its commit (held there, no timing), it evicts nothing; a drop
//             of a committed record unlinks on the commit thread; key 0 is refused; one key begun twice; 200 drops at
//             random moments leave nothing behind;
//   reads   : whole-record reads beside commits, cap evictions and drops: byte-identical or a clean miss;
//   layout  : save from one fragmented table through writer chunks, reload onto another through another bounce size,
//             four cards with their own buffer lists;
//   pack    : a snapshot's pieces share chunks, and put_bytes / put keep the payload's order;
//   pairs   : the cap keeps or evicts a KV image with its snapshot, and an image whose snapshot is gone never commits;
//   reopen  : a store reopened on another directory, a writer started twice, an unfinished Out leaves no .tmp.
//   index   : the record bound's victims are handed back so the engine drops their files.
// No GPU: the "device" buffers are host vectors, the queue is a memcpy. A directory under TMPDIR, removed at the end.
#include <dirent.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/model/kv_spill.hpp"

namespace {
namespace sp = xenithium::model;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::vector<uint8_t> make_payload(uint64_t seed, size_t bytes) {
  std::mt19937_64 rng(seed);
  std::vector<uint8_t> v(bytes);
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    const uint64_t w = rng();
    std::memcpy(v.data() + i, &w, 8);
  }
  for (const uint64_t w = rng(); i < bytes; ++i) v[i] = static_cast<uint8_t>(w >> (8 * (i % 8)));
  return v;
}

std::string gate_dir(const char *tag) {
  const char *base = std::getenv("TMPDIR");
  std::string d = (base && *base ? std::string(base) : std::string("/tmp"));
  return d + "/kv-spill-async-gate-" + tag + "-" + std::to_string(static_cast<long>(::getpid()));
}
std::vector<std::string> list_dir(const std::string &d) {
  std::vector<std::string> out;
  DIR *dp = ::opendir(d.c_str());
  if (!dp) return out;
  while (struct dirent *de = ::readdir(dp)) {
    const std::string n = de->d_name;
    if (n != "." && n != "..") out.push_back(n);
  }
  ::closedir(dp);
  std::sort(out.begin(), out.end());
  return out;
}
void remove_tree(const std::string &d) {
  for (const auto &n : list_dir(d)) {
    const std::string p = d + "/" + n;
    struct stat sb;
    if (::stat(p.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode)) remove_tree(p);
    else ::unlink(p.c_str());
  }
  ::rmdir(d.c_str());
}
size_t count_tmp(const std::string &d) {
  size_t n = 0;
  for (const auto &f : list_dir(d)) n += f.find(".tmp.") != std::string::npos;
  return n;
}

sp::KvSpill::Meta meta_of(uint64_t key, uint16_t kind, int64_t pos, uint64_t companion = 0) {
  sp::KvSpill::Meta m;
  m.key = key;
  m.kind = kind;
  m.slot = 3;
  m.pos = pos;
  m.aux[2] = 4;
  m.companion = companion;
  return m;
}

// A record's payload read back whole through the store's reader (CRC checked by finish()).
bool read_back(sp::KvSpill &s, uint64_t key, std::vector<uint8_t> *out) {
  sp::KvSpill::In in;
  sp::KvSpill::Meta m;
  std::string e;
  if (!in.open(s, key, &m, &e)) return false;
  out->assign(m.bytes, 0);
  std::vector<uint8_t> buf(777);  // an odd chunk: the CRC folds across uneven reads
  size_t at = 0;
  while (at < m.bytes) {
    const size_t got = in.read(buf.data(), buf.size());
    if (got == 0) break;
    if (got > m.bytes - at) return false;
    std::memcpy(out->data() + at, buf.data(), got);
    at += got;
  }
  return in.finish(&e) && at == m.bytes;
}

// ---- crc ----------------------------------------------------------------------------------------------------------

void test_crc() {
  const char *check = "123456789";
  const uint32_t v = ~sp::KvSpill::crc32(0xFFFFFFFFu, check, 9);
  expect(v == 0xCBF43926u, "crc: the IEEE check value of \"123456789\" (0xCBF43926)");
  std::mt19937_64 rng(137);
  const auto data = make_payload(7, 1 << 16);
  bool same = true;
  for (int t = 0; t < 4000 && same; ++t) {
    const size_t off = rng() % 64, len = rng() % (data.size() - 64);
    const uint32_t start = static_cast<uint32_t>(rng());
    same = sp::KvSpill::crc32(start, data.data() + off, len) == sp::KvSpill::crc32_bytewise(start, data.data() + off, len);
  }
  expect(same, "crc: slice-by-8 == bytewise for 4,000 random (start value, offset, length)");
  // a raw accumulation folds across any split, exactly as Out::write / In::read use it
  bool split = true;
  for (int t = 0; t < 500 && split; ++t) {
    const size_t a = rng() % data.size();
    const uint32_t whole = sp::KvSpill::crc32(0, data.data(), data.size());
    split = sp::KvSpill::crc32(sp::KvSpill::crc32(0, data.data(), a), data.data() + a, data.size() - a) == whole;
  }
  expect(split, "crc: crc(crc(0, a), b) == crc(0, a ++ b) at 500 random split points");
  // the speed the engine (sync) or the writer (async) folds at; informational
  std::vector<uint8_t> big(64u << 20, 0x5a);
  auto t0 = std::chrono::steady_clock::now();
  volatile uint32_t sink = sp::KvSpill::crc32(0, big.data(), big.size());
  const double fast = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t0 = std::chrono::steady_clock::now();
  sink = sp::KvSpill::crc32_bytewise(0, big.data(), big.size());
  const double slow = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  (void)sink;
  // c138x: informational only (a wall-clock comparison flakes under TSan, -O0 or a loaded host)
  std::printf("[INFO] crc over 64 MiB: slice-by-8 %.2f GB/s, bytewise %.2f GB/s\n", big.size() / fast / 1e9, big.size() / slow / 1e9);
}

// ---- plan ---------------------------------------------------------------------------------------------------------

// One card's "device": buffers of pool_pages pages each, per[b] bytes per page (0: no such buffer).
struct Card {
  std::vector<size_t> per;
  std::vector<std::vector<uint8_t>> mem;
};
Card make_card(const std::vector<size_t> &per, int pool_pages, uint64_t seed) {
  Card c;
  c.per = per;
  for (size_t b = 0; b < per.size(); ++b) c.mem.push_back(per[b] ? make_payload(seed * 31 + b, per[b] * pool_pages) : std::vector<uint8_t>());
  return c;
}

// c135x's order: for every buffer, page by page in logical order.
std::vector<uint8_t> paged_image(const Card &c, const std::vector<int> &table) {
  std::vector<uint8_t> out;
  for (size_t b = 0; b < c.per.size(); ++b) {
    if (!c.per[b]) continue;
    for (int p : table) out.insert(out.end(), c.mem[b].begin() + static_cast<std::ptrdiff_t>(p * c.per[b]),
                                   c.mem[b].begin() + static_cast<std::ptrdiff_t>((p + 1) * c.per[b]));
  }
  return out;
}

// c137x's order: runs, a bounce of `cap` bytes, flushes appended.
std::vector<uint8_t> walked_image(const Card &c, const std::vector<int> &table, size_t cap, size_t *flushes, size_t *pieces) {
  const auto runs = sp::kv_spill_runs(static_cast<int>(table.size()), [&](int i) { return table[static_cast<size_t>(i)]; });
  std::vector<uint8_t> chunk(cap), out;
  *flushes = 0;
  *pieces = 0;
  sp::kv_spill_walk(
      c.per, runs, cap,
      [&](size_t b, size_t src, size_t dst, size_t len) {
        ++*pieces;
        std::memcpy(chunk.data() + dst, c.mem[b].data() + src, len);
      },
      [&](size_t fill) {
        ++*flushes;
        out.insert(out.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(fill));
      });
  return out;
}

// c137x's reload: the image read a bounce at a time, then scattered onto `table` of a fresh card.
void walked_load(Card &c, const std::vector<int> &table, size_t cap, const std::vector<uint8_t> &image) {
  const auto runs = sp::kv_spill_runs(static_cast<int>(table.size()), [&](int i) { return table[static_cast<size_t>(i)]; });
  struct P {
    size_t b, src, dst, len;
  };
  std::vector<P> pend;
  std::vector<uint8_t> chunk(cap);
  size_t at = 0;
  sp::kv_spill_walk(
      c.per, runs, cap, [&](size_t b, size_t src, size_t dst, size_t len) { pend.push_back({b, src, dst, len}); },
      [&](size_t fill) {
        std::memcpy(chunk.data(), image.data() + at, fill);
        at += fill;
        for (const P &p : pend) std::memcpy(c.mem[p.b].data() + p.src, chunk.data() + p.dst, p.len);
        pend.clear();
      });
}

void test_plan() {
  std::mt19937_64 rng(1203);
  const int pool = 400;
  bool ok_save = true, ok_load = true, ok_untouched = true;
  int cases = 0;
  for (int t = 0; t < 300; ++t) {
    // buffers: 1-9 of them, some missing (per 0), page sizes from 1 byte to 6 KiB (the measured layout averages ~5.5 KiB)
    std::vector<size_t> per(1 + rng() % 9);
    for (auto &p : per) p = rng() % 5 == 0 ? 0 : 1 + rng() % 6144;
    // tables: contiguous, scrambled, or runs of random lengths (what a pool after churn hands out)
    const int n = 1 + static_cast<int>(rng() % 150);
    std::vector<int> all(pool);
    std::iota(all.begin(), all.end(), 0);
    std::vector<int> table;
    const int mode = t % 3;
    if (mode == 0) {
      const int s = static_cast<int>(rng() % (pool - n));
      for (int i = 0; i < n; ++i) table.push_back(s + i);
    } else if (mode == 1) {
      std::shuffle(all.begin(), all.end(), rng);
      table.assign(all.begin(), all.begin() + n);
    } else {
      std::shuffle(all.begin(), all.end(), rng);
      std::vector<bool> used(pool, false);
      for (int i = 0; static_cast<int>(table.size()) < n && i < pool; ++i) {
        int p = all[static_cast<size_t>(i)];
        const int run_len = 1 + static_cast<int>(rng() % 8);
        for (int k = 0; k < run_len && static_cast<int>(table.size()) < n && p < pool && !used[static_cast<size_t>(p)]; ++k, ++p) {
          used[static_cast<size_t>(p)] = true;
          table.push_back(p);
        }
      }
    }
    const size_t caps[] = {1, 7, 4096, 65536, static_cast<size_t>(1 + rng() % 200000), 64u << 20};
    const Card card = make_card(per, pool, static_cast<uint64_t>(t));
    const Card before = make_card(per, pool, 999999 + static_cast<uint64_t>(t));
    const auto ref = paged_image(card, table);
    for (size_t cap : caps) {
      if (cap < 64 && ref.size() > (256u << 10)) continue;  // a 1- or 7-byte bounce over a big image: millions of calls, no new path
      ++cases;
      size_t fl = 0, pc = 0;
      const auto img = walked_image(card, table, cap, &fl, &pc);
      if (img != ref) ok_save = false;
      Card fresh = before;
      walked_load(fresh, table, cap, img);
      std::vector<bool> in_table(pool, false);
      for (int p : table) in_table[static_cast<size_t>(p)] = true;
      for (size_t b = 0; b < per.size(); ++b) {
        if (!per[b]) continue;
        for (int p = 0; p < pool; ++p) {
          const auto *got = fresh.mem[b].data() + p * per[b];
          const auto *want = in_table[static_cast<size_t>(p)] ? card.mem[b].data() + p * per[b] : before.mem[b].data() + p * per[b];
          if (std::memcmp(got, want, per[b]) != 0) (in_table[static_cast<size_t>(p)] ? ok_load : ok_untouched) = false;
        }
      }
    }
  }
  expect(ok_save, "plan: the walked image == c135x's page-by-page image in " + std::to_string(cases) + " cases (random tables, buffer lists, bounce sizes)");
  expect(ok_load, "plan: the reload walk puts every page's bytes back onto the destination table");
  expect(ok_untouched, "plan: the reload writes no page outside the destination table");

  // runs: a contiguous table is one run; a scrambled one is one run per page; a split table two
  std::vector<int> cont(4029);
  std::iota(cont.begin(), cont.end(), 1000);
  const auto r1 = sp::kv_spill_runs(4029, [&](int i) { return cont[static_cast<size_t>(i)]; });
  expect(r1.size() == 1 && r1[0].phys == 1000 && r1[0].count == 4029, "plan: 4,029 consecutive pages are one run");
  std::vector<int> two = cont;
  two[2000] = 9;
  const auto r2 = sp::kv_spill_runs(4029, [&](int i) { return two[static_cast<size_t>(i)]; });
  expect(r2.size() == 3, "plan: one page elsewhere splits the run in three (before, it, after)");

  // the measured layout: 359,424 bytes per page and card (2-56.bin: 5,792,477,184 bytes / 4,029 pages / 4 cards), as 65
  // buffers; a contiguous 257,856-token image through a 64 MiB bounce. Only the counts are checked (no bytes move).
  std::vector<size_t> per(65, 359424 / 65);
  per[0] += 359424 - (359424 / 65) * 65;
  size_t flushes = 0, pieces = 0, bytes = 0;
  sp::kv_spill_walk(per, r1, 64u << 20, [&](size_t, size_t, size_t, size_t len) { ++pieces, bytes += len; }, [&](size_t) { ++flushes; });
  std::printf("[INFO] a 257,856-token image, one card: %zu bytes, %zu copies, %zu waits (c135x: %d copies and %d waits)\n", bytes, pieces, flushes,
              4029 * 65, 4029 * 65);
  expect(bytes == 359424ull * 4029, "plan: the measured card image is 1,448,119,296 bytes");
  expect(flushes <= 24 && pieces <= 65 + 24, "plan: it takes <= 24 queue waits and <= 89 copies per card (c135x: 261,885 of each)");
}

// ---- writer -------------------------------------------------------------------------------------------------------

struct Chunks {
  std::vector<std::vector<uint8_t>> mem;
  std::vector<void *> ptrs;
  Chunks(size_t n, size_t bytes) : mem(n, std::vector<uint8_t>(bytes)) {
    for (auto &m : mem) ptrs.push_back(m.data());
  }
};

// The engine's side of a KV-image save: bytes from a "device" through chunks taken from the writer.
void stage_bytes(sp::KvSpillWriter &w, const std::vector<uint8_t> &src, double *back_ms) {
  size_t at = 0;
  while (at < src.size()) {
    unsigned char *c = w.take(back_ms);
    const size_t n = std::min(w.chunk_bytes(), src.size() - at);
    std::memcpy(c, src.data() + at, n);
    w.put(c, n);
    at += n;
  }
}

void test_writer(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 0, &err)) {
    expect(false, "writer: the store opens: " + err);
    return;
  }
  // 1. records through 3 chunks of 64 KiB: every one committed and byte-identical
  {
    Chunks ch(3, 64u << 10);
    sp::KvSpillWriter w;
    expect(w.start(s, ch.ptrs, 64u << 10), "writer: starts with 3 x 64 KiB chunks");
    std::vector<std::vector<uint8_t>> pay;
    double back = 0;
    for (uint64_t k = 1; k <= 12; ++k) {
      pay.push_back(make_payload(k, static_cast<size_t>(1 + (k * 104729) % (900u << 10))));
      w.begin(meta_of(k, k % 2 ? sp::KvSpill::kSlotKv : sp::KvSpill::kSnapshot, static_cast<int64_t>(k * 64)));
      if (k % 2) stage_bytes(w, pay.back(), &back);
      else w.put_bytes(pay.back().data(), pay.back().size(), &back);
      w.end();
    }
    w.drain();
    bool all = true;
    for (uint64_t k = 1; k <= 12; ++k) {
      std::vector<uint8_t> got;
      all = all && !w.pending(k) && s.has(k) && read_back(s, k, &got) && got == pay[k - 1];
    }
    expect(all, "writer: 12 records (1 B .. 900 KiB) through 3 chunks: committed, byte-identical, CRC good");
    std::printf("[INFO] writer: %.1f ms waiting for a free chunk over 12 records\n", back);
    const auto st = w.stats();
    expect(st.records == 12 && st.failed == 0, "writer: its counters say 12 committed, 0 failed");
    w.stop();
    expect(count_tmp(dir) == 0, "writer: no .tmp left after stop()");
  }
  // 2. two chunks (the least start() takes) and a 20 MiB record: backpressure, no deadlock
  {
    Chunks ch(2, 256u << 10);
    sp::KvSpillWriter w;
    w.start(s, ch.ptrs, 256u << 10);
    const auto big = make_payload(77, 20u << 20);
    double back = 0;
    const auto t0 = std::chrono::steady_clock::now();
    w.begin(meta_of(100, sp::KvSpill::kSlotKv, 4096));
    stage_bytes(w, big, &back);
    w.end();
    const bool pend = w.pending(100) || s.has(100);  // either still being written or already in
    w.wait(100);
    std::vector<uint8_t> got;
    expect(pend && s.has(100) && read_back(s, 100, &got) && got == big, "writer: 20 MiB through 2 x 256 KiB chunks commits byte-identical");
    std::printf("[INFO] writer: 20 MiB through 2 chunks in %.0f ms (%.0f ms of it waiting for a chunk)\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), back);
    w.stop();
  }
  // 3. abort, and a stop inside a record: no record, no .tmp
  {
    Chunks ch(4, 64u << 10);
    sp::KvSpillWriter w;
    w.start(s, ch.ptrs, 64u << 10);
    const auto p = make_payload(200, 300u << 10);
    double back = 0;
    w.begin(meta_of(200, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p, &back);
    w.abort();
    w.wait(200);
    expect(!s.has(200) && count_tmp(dir) == 0, "writer: an aborted record leaves no record and no .tmp");
    w.begin(meta_of(201, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p, &back);  // no end(): the engine stops inside the record
    w.stop();
    expect(!s.has(201) && count_tmp(dir) == 0 && !w.pending(201), "writer: stop() inside a record drops it: no record, no .tmp, not pending");
    // a begin while a record is open drops the open one (never interleaved)
    w.start(s, ch.ptrs, 64u << 10);
    w.begin(meta_of(202, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p, &back);
    w.begin(meta_of(203, sp::KvSpill::kSnapshot, 64));
    w.put_bytes(p.data(), 1000, &back);
    w.end();
    w.drain();
    std::vector<uint8_t> got;
    expect(!s.has(202) && s.has(203) && read_back(s, 203, &got) && got.size() == 1000 && std::memcmp(got.data(), p.data(), 1000) == 0,
           "writer: a begin over an open record drops it; the new record commits whole");
    w.stop();
  }
  // 4. Model::spill_drop's order: a record still pending is waited for, then erased: nothing commits after the drop
  {
    Chunks ch(8, 1u << 20);
    sp::KvSpillWriter w;
    w.start(s, ch.ptrs, 1u << 20);
    const auto p = make_payload(300, 6u << 20);
    double back = 0;
    w.begin(meta_of(300, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p, &back);
    w.end();
    w.wait(300);  // spill_wait
    s.erase(300);
    w.drain();
    const auto files = list_dir(dir);
    expect(!s.has(300) && std::find(files.begin(), files.end(), "2-300.bin") == files.end(), "writer: wait + erase of a pending record leaves no file behind");
    w.stop();
  }
  remove_tree(dir);
}

// The cap from the writer's thread, and the engine thread's catalog calls beside it.
void test_writer_cap_and_race(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  const uint64_t cap = 3u << 20;
  if (!s.open(dir, cap, &err)) {
    expect(false, "race: the store opens: " + err);
    return;
  }
  Chunks ch(6, 128u << 10);
  sp::KvSpillWriter w;
  w.start(s, ch.ptrs, 128u << 10);
  std::atomic<bool> done{false};
  std::atomic<uint64_t> reads{0};
  std::thread reader([&] {  // what the engine thread does between saves: has / meta / stats / erase of old keys
    std::mt19937_64 rng(5);
    while (!done.load()) {
      const uint64_t k = 1 + rng() % 120;
      sp::KvSpill::Meta m;
      (void)s.has(k);
      (void)s.meta(k, &m);
      (void)s.stats();
      if (rng() % 4000 == 0 && !w.pending(k)) s.erase(k);  // a consumed record now and then (the cap must still bite)
      if (reads.fetch_add(1) % 64 == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  });
  bool cap_held = true;
  for (uint64_t k = 1; k <= 120; ++k) {
    const auto p = make_payload(k, static_cast<size_t>(64u << 10) + (k % 7) * 50000);
    double back = 0;
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p, &back);
    w.end();
    if (k % 20 == 0) {
      w.drain();
      cap_held = cap_held && s.stats().bytes <= cap;
    }
  }
  w.drain();
  done = true;
  reader.join();
  const auto st = s.stats();
  expect(cap_held && st.bytes <= cap, "race: the cap holds while the writer commits 120 records (" + std::to_string(st.bytes) + " <= " +
                                          std::to_string(cap) + " bytes)");
  expect(st.evictions > 0, "race: the cap evicted " + std::to_string(st.evictions) + " records from the writer's thread");
  // the catalog and the directory agree: every record the store lists is a whole file, and no .tmp is left
  bool agree = true;
  size_t listed = 0;
  for (const auto &f : list_dir(dir)) {
    unsigned short kind = 0;
    unsigned long long key = 0;
    if (std::sscanf(f.c_str(), "%hu-%llu.bin", &kind, &key) != 2) continue;
    ++listed;
    std::vector<uint8_t> got;
    agree = agree && s.has(key) && read_back(s, key, &got);
  }
  expect(agree && listed > 0 && count_tmp(dir) == 0,
         "race: " + std::to_string(listed) + " files on disk, each a record the store lists and reads back whole; no .tmp (" +
             std::to_string(reads.load()) + " catalog calls ran beside the writer)");
  w.stop();
  remove_tree(dir);
}

// ---- c138x (the c138 review of c137x) -----------------------------------------------------------------------------

bool file_in(const std::string &dir, const std::string &name) {
  const auto f = list_dir(dir);
  return std::find(f.begin(), f.end(), name) != f.end();
}
std::string rec_name(uint16_t kind, uint64_t key) { return std::to_string(kind) + "-" + std::to_string(key) + ".bin"; }
bool any_file_of(const std::string &dir, uint64_t key) {
  return file_in(dir, rec_name(sp::KvSpill::kSnapshot, key)) || file_in(dir, rec_name(sp::KvSpill::kSlotKv, key));
}

// A per-file size limit (RLIMIT_FSIZE) for one scope: a write past it fails with EFBIG, which stands in for a full disk
// inside the writer. SIGXFSZ is ignored while it holds.
struct FsizeLimit {
  using Handler = void (*)(int);
  rlimit old{};
  Handler old_sig = SIG_DFL;
  bool sig_saved = false;
  bool on = false;
  explicit FsizeLimit(rlim_t bytes) {
    if (::getrlimit(RLIMIT_FSIZE, &old) != 0) return;
    old_sig = std::signal(SIGXFSZ, SIG_IGN);
    sig_saved = true;
    rlimit lim = old;
    lim.rlim_cur = (old.rlim_max != RLIM_INFINITY && bytes > old.rlim_max) ? old.rlim_max : bytes;
    on = ::setrlimit(RLIMIT_FSIZE, &lim) == 0;
  }
  ~FsizeLimit() {
    if (on) ::setrlimit(RLIMIT_FSIZE, &old);
    if (sig_saved) std::signal(SIGXFSZ, old_sig);
  }
};

bool copy_file(const std::string &from, const std::string &to) {
  std::ifstream in(from, std::ios::binary);
  std::ofstream out(to, std::ios::binary);
  out << in.rdbuf();
  return static_cast<bool>(out);
}

// 1. The settings from the environment (Model::spill_init) and the short-allocation headroom (finding 7, finding 5).
void test_config() {
  const char *names[] = {"XEN_SPILL_BATCH", "XEN_SPILL_ASYNC", "XEN_SPILL_BOUNCE_MIB", "XEN_SPILL_STAGE_MIB"};
  const auto set = [&](const char *b, const char *a, const char *bo, const char *st) {
    const char *v[] = {b, a, bo, st};
    for (int i = 0; i < 4; ++i) {
      if (v[i]) ::setenv(names[i], v[i], 1);
      else ::unsetenv(names[i]);
    }
    return sp::kv_spill_config_from_env();
  };
  auto c = set(nullptr, nullptr, nullptr, nullptr);
  expect(c.batch && !c.async && !c.async_refused && c.bounce_bytes == (64u << 20), "config: default = batched copies through a 64 MiB bounce, no writer");
  c = set(nullptr, "1", nullptr, nullptr);
  expect(c.async && c.chunk_bytes == (64u << 20) && c.stage_chunks == 96, "config: XEN_SPILL_ASYNC=1 = 96 staging chunks of 64 MiB (6 GiB)");
  c = set(nullptr, "1", nullptr, "24576");
  expect(c.async && c.stage_chunks == 384, "config: XEN_SPILL_STAGE_MIB=24576 = 384 chunks");
  c = set(nullptr, "1", "16", nullptr);
  expect(c.async && c.chunk_bytes == (16u << 20) && c.stage_chunks == 384, "config: XEN_SPILL_BOUNCE_MIB=16 = chunks of 16 MiB, 384 of them");
  c = set("0", "1", nullptr, nullptr);
  expect(!c.batch && !c.async && c.async_refused && c.bounce_bytes == sp::kKvSpillPageBounce && c.stage_chunks == 0,
         "config: XEN_SPILL_BATCH=0 refuses XEN_SPILL_ASYNC=1 (the c135x page path and its 4 MiB bounce; c137x ran batched copies "
         "through 1,536 4 MiB chunks)");
  c = set("0", nullptr, nullptr, nullptr);
  expect(!c.batch && !c.async && !c.async_refused, "config: XEN_SPILL_BATCH=0 alone = the page path, no refusal to report");
  c = set(nullptr, "0", nullptr, nullptr);
  expect(c.batch && !c.async, "config: XEN_SPILL_ASYNC=0 = no writer");
  c = set(nullptr, "1", "junk", "-5");
  expect(c.async && c.chunk_bytes == (64u << 20) && c.stage_chunks == 96, "config: unreadable numbers fall back to the defaults");
  set(nullptr, nullptr, nullptr, nullptr);
  expect(sp::kv_spill_stage_keep(96, 96) == 96 && sp::kv_spill_stage_keep(72, 96) == 54 && sp::kv_spill_stage_keep(40, 96) == 30 &&
             sp::kv_spill_stage_keep(10, 96) == 2 && sp::kv_spill_stage_keep(9, 96) == 0 && sp::kv_spill_stage_keep(0, 96) == 0,
         "config: a short pinned allocation keeps three quarters (at least 8 chunks go back); under 2 left = no writer");
}

// 2. Keys after a restart, a key reused under the other kind, two files of one key, a failed write under a key that
//    has an older record (finding 1).
void test_keys_restart(const std::string &dir) {
  const auto snap = make_payload(401, 40000), img = make_payload(402, 3u << 20);
  uint64_t ks = 0, kk = 0;
  double back = 0;
  {  // run 1: a snapshot and its KV image through the writer, under the store's keys
    sp::KvSpill s;
    std::string err;
    if (!s.open(dir, 0, &err)) {
      expect(false, "keys: the store opens: " + err);
      return;
    }
    Chunks ch(4, 256u << 10);
    sp::KvSpillWriter w;
    w.start(s, ch.ptrs, 256u << 10);
    ks = s.next_key();
    kk = s.next_key();
    w.begin(meta_of(ks, sp::KvSpill::kSnapshot, 64));
    w.put_bytes(snap.data(), snap.size(), &back);
    w.end();
    w.begin(meta_of(kk, sp::KvSpill::kSlotKv, 64, ks));
    stage_bytes(w, img, &back);
    w.end();
    w.drain();
    w.stop();
    expect(ks == 1 && kk == 2 && s.has(ks) && s.has(kk), "keys: run 1 numbers its two records 1 and 2");
  }
  sp::KvSpill s;  // run 2 over the same directory
  std::string err;
  s.open(dir, 0, &err);
  const uint64_t k3 = s.next_key();
  expect(s.has(ks) && s.has(kk) && k3 == 3, "keys: after a restart the store finds records 1 and 2 and hands out 3 next (c137x: 1 again)");

  // a record of the other kind under key 2 (what c137x's restarted counter did): the old 2-2.bin goes, its bytes too
  const auto small = make_payload(403, 50000);
  expect(s.save(meta_of(kk, sp::KvSpill::kSnapshot, 64), small.data(), small.size(), &err), "keys: a snapshot record saved under key 2");
  expect(!file_in(dir, "2-2.bin") && file_in(dir, "1-2.bin") && s.stats().bytes == snap.size() + small.size(),
         "keys: the old 2-2.bin is unlinked and no longer counted (" + std::to_string(s.stats().bytes) + " bytes)");

  // two files of one key on disk (left by c137x): a sweep keeps the newer one, unlinks the older, counts one
  if (copy_file(dir + "/1-2.bin", dir + "/2-2.bin")) {
    const struct timespec old_times[2] = {{0, UTIME_OMIT}, {std::time(nullptr) - 3600, 0}};
    ::utimensat(AT_FDCWD, (dir + "/2-2.bin").c_str(), old_times, 0);
    sp::KvSpill s3;
    s3.open(dir, 0, &err);
    sp::KvSpill::Meta m;
    expect(!file_in(dir, "2-2.bin") && file_in(dir, "1-2.bin") && s3.meta(kk, &m) && m.kind == sp::KvSpill::kSnapshot &&
               s3.stats().bytes == snap.size() + small.size(),
           "keys: a sweep over 1-2.bin and an older 2-2.bin keeps the newer, unlinks the older, counts " +
               std::to_string(s3.stats().bytes) + " bytes (c137x counted both, forever)");
  } else {
    expect(false, "keys: the duplicate file could not be made");
  }

  // a failed write under a key that has a record (c137x: the old record stayed readable under the key, and a resume
  // restored another session's state): after the failure nothing is readable under it
  {
    Chunks ch(3, 256u << 10);
    sp::KvSpillWriter w;
    w.start(s, ch.ptrs, 256u << 10);
    bool limited = false;
    {
      FsizeLimit lim(1u << 20);
      limited = lim.on;
      w.begin(meta_of(kk, sp::KvSpill::kSlotKv, 64));
      stage_bytes(w, img, &back);
      w.end();
      w.wait(kk);
    }
    if (!limited) {
      std::printf("[SKIP] keys: RLIMIT_FSIZE could not be set: the failed-write case is not exercised\n");
    } else {
      expect(w.failed(kk) && !s.has(kk) && !any_file_of(dir, kk) && count_tmp(dir) == 0,
             "keys: a write that fails under key 2 leaves nothing readable under it (the old 1-2.bin is erased too), no .tmp");
      expect(w.stats().failed == 1, "keys: the writer counts the failure");
    }
    w.stop();
  }
  remove_tree(dir);
}

// 3. Failures inside the writer: a .tmp that cannot be created, a write that fails mid-record (the engine stops within
//    a few chunks), and every chunk back afterwards (finding 8, the test gap 4).
void test_failures(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 0, &err)) {
    expect(false, "failures: the store opens: " + err);
    return;
  }
  Chunks ch(3, 256u << 10);
  sp::KvSpillWriter w;
  w.start(s, ch.ptrs, 256u << 10);
  double back = 0;
  uint64_t want_failed = 0;
  if (::geteuid() != 0) {
    const uint64_t k = s.next_key();
    ::chmod(dir.c_str(), 0500);
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, make_payload(501, 2u << 20), &back);
    w.end();
    w.wait(k);
    ::chmod(dir.c_str(), 0700);
    ++want_failed;
    expect(w.failed(k) && !s.has(k) && count_tmp(dir) == 0, "failures: a record whose .tmp cannot be created: failed() says so, nothing listed, no .tmp");
  } else {
    std::printf("[SKIP] failures: running as root, a read-only directory does not refuse the .tmp\n");
  }
  {
    const uint64_t k = s.next_key();
    const auto big = make_payload(502, 32u << 20);
    size_t staged = 0;
    bool limited = false;
    {
      FsizeLimit lim(1u << 20);
      limited = lim.on;
      w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
      while (staged < big.size() && !w.failed(k)) {  // Model::spill_kv's loop: a chunk, a put, then the check
        unsigned char *c = w.take(&back);
        const size_t n = std::min(w.chunk_bytes(), big.size() - staged);
        std::memcpy(c, big.data() + staged, n);
        w.put(c, n);
        staged += n;
      }
      w.abort();  // what spill_kv does once failed()
      w.wait(k);
    }
    if (limited) {
      ++want_failed;
      expect(staged <= (2u << 20), "failures: the engine stopped staging after " + std::to_string(staged >> 10) +
                                       " KiB of a 32 MiB record (the write failed at 1 MiB; c137x staged all 32 MiB)");
      expect(!s.has(k) && count_tmp(dir) == 0 && !w.pending(k), "failures: the failed record is not listed, its .tmp is gone, nothing pending");
    } else {
      std::printf("[SKIP] failures: RLIMIT_FSIZE could not be set: the mid-record failure is not exercised\n");
    }
  }
  if (true) {  // review 2: an image whose own write fails after the engine returned its key takes its snapshot record along
    const uint64_t ks = s.next_key(), kk = s.next_key();
    const auto sn = make_payload(504, 40000), im = make_payload(505, 3u << 20);
    s.save(meta_of(ks, sp::KvSpill::kSnapshot, 64), sn.data(), sn.size(), &err);
    bool limited = false;
    {
      FsizeLimit lim(1u << 20);
      limited = lim.on;
      w.begin(meta_of(kk, sp::KvSpill::kSlotKv, 64, ks));
      stage_bytes(w, im, &back);
      w.end();
      w.wait(kk);
    }
    if (limited) {
      ++want_failed;
      expect(!s.has(kk) && !s.has(ks) && !any_file_of(dir, ks) && count_tmp(dir) == 0,
             "failures: an image that fails after it was handed off leaves neither itself nor its snapshot record behind");
    }
  }
  {  // review 3: a key written again after its failure is not taken for failed, and its abort is a cancel
    const uint64_t k = s.next_key();
    bool limited = false;
    {
      FsizeLimit lim(1u << 20);
      limited = lim.on;
      w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
      stage_bytes(w, make_payload(506, 2u << 20), &back);
      w.end();
      w.wait(k);
    }
    if (limited) ++want_failed;
    const bool first_failed = w.failed(k);
    const uint64_t c0 = w.stats().cancelled;
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    const bool second_failed = w.failed(k);
    w.put_bytes("abc", 3, &back);
    w.abort();
    w.wait(k);
    if (limited)
      expect(first_failed && !second_failed && w.stats().cancelled == c0 + 1,
             "failures: the same key begun again after a failure is not failed(), and aborting it is a cancel");
  }
  {  // a record larger than all the chunks together commits whole afterwards: no chunk was lost (take() would hang)
    const uint64_t k = s.next_key();
    const auto p = make_payload(503, 3u << 20);
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p, &back);
    w.end();
    w.wait(k);
    std::vector<uint8_t> got;
    expect(s.has(k) && read_back(s, k, &got) && got == p, "failures: afterwards a 3 MiB record through the 3 x 256 KiB chunks commits byte-identical");
  }
  expect(w.stats().failed == want_failed, "failures: the writer counts " + std::to_string(w.stats().failed) + " failed records");
  w.stop();
  remove_tree(dir);
}

// 4. Cancel instead of wait (finding 3), key 0 and a key begun twice (finding 9), and drops at random moments.
void test_cancel(const std::string &dir) {
  const auto a = make_payload(601, 3u << 20), b = make_payload(602, 3u << 20), c = make_payload(603, 3u << 20);
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 7u << 20, &err)) {  // room for two of the three
    expect(false, "cancel: the store opens: " + err);
    return;
  }
  Chunks ch(4, 256u << 10);
  sp::KvSpillWriter w;
  w.start(s, ch.ptrs, 256u << 10);
  double back = 0;
  const uint64_t ka = s.next_key(), kb = s.next_key(), kc = s.next_key();
  for (const auto &[k, p] : {std::pair<uint64_t, const std::vector<uint8_t> *>{ka, &a}, {kb, &b}}) {
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, *p, &back);
    w.end();
    w.wait(k);
  }
  // C is whole and queued for its commit when the engine drops it (the commit thread is held, so the race is not timing)
  w.hold_commits(true);
  w.begin(meta_of(kc, sp::KvSpill::kSlotKv, 64));
  stage_bytes(w, c, &back);
  w.end();
  const bool was_pending = w.pending(kc);
  w.drop(kc);  // c137x waited here for C's whole write + fsync; with the commit thread held a wait would never return
  w.hold_commits(false);
  w.drain();
  expect(was_pending && !s.has(kc) && !any_file_of(dir, kc) && count_tmp(dir) == 0 && w.stats().cancelled == 1,
         "cancel: a whole record dropped before its commit never commits (no file, no .tmp) and drop() did not wait for it");
  expect(s.has(ka) && s.has(kb) && s.stats().evictions == 0,
         "cancel: it evicted nothing under the cap (c137x committed it first, evicting record A, then deleted it)");
  // a committed record dropped: out of the catalog at once, its file unlinked on the commit thread
  w.drop(ka);
  const bool gone_now = !s.has(ka) && s.stats().bytes == b.size();
  const uint64_t kd = s.next_key();  // a record behind the unlink in the commit thread's queue: settled = the unlink is done
  w.begin(meta_of(kd, sp::KvSpill::kSnapshot, 64));
  w.put_bytes(c.data(), 100, &back);
  w.end();
  w.wait(kd);
  expect(gone_now && !any_file_of(dir, ka) && w.stats().unlinks == 1,
         "cancel: a committed record dropped leaves the catalog at once and its file is unlinked on the commit thread");

  // key 0 is refused (c137x: it stayed pending for ever and drain() hung)
  expect(!w.begin(meta_of(0, sp::KvSpill::kSnapshot, 64)) && !w.pending(0), "cancel: begin() refuses key 0");
  w.drain();
  // one key begun twice before either settled: wait() waits for both (c137x: a set, the first settle released it)
  {
    const uint64_t k = s.next_key();
    const auto p1 = make_payload(604, 300000), p2 = make_payload(605, 400000);
    const uint64_t before = w.stats().records;
    w.hold_commits(true);
    for (const auto *p : {&p1, &p2}) {
      w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
      stage_bytes(w, *p, &back);
      w.end();
    }
    w.hold_commits(false);
    w.wait(k);
    const uint64_t after = w.stats().records;
    std::vector<uint8_t> got;
    expect(after == before + 2 && read_back(s, k, &got) && got == p2,
           "cancel: a key begun twice is pending until both settled, and the later record is the one kept");
  }
  // review 2: a drop cancels the records of a key begun before it, not one begun after it
  {
    const uint64_t k = s.next_key();
    const auto p1 = make_payload(606, 300000), p2 = make_payload(607, 200000);
    const uint64_t cancelled_before = w.stats().cancelled;
    w.hold_commits(true);
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p1, &back);
    w.end();
    w.drop(k);
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, p2, &back);
    w.end();
    w.hold_commits(false);
    w.wait(k);
    std::vector<uint8_t> got;
    expect(w.stats().cancelled == cancelled_before + 1 && s.has(k) && read_back(s, k, &got) && got == p2,
           "cancel: drop, then the same key begun again: the first is cancelled, the second commits");
  }
  // review 2: abort() of a record that did not fail is a cancel (its queued chunks are not written), not a failure
  {
    const uint64_t k = s.next_key();
    const auto st0 = w.stats();
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, make_payload(608, 2u << 20), &back);
    w.abort();
    w.wait(k);
    const auto st1 = w.stats();
    expect(st1.cancelled == st0.cancelled + 1 && st1.failed == st0.failed && !s.has(k) && !any_file_of(dir, k) && count_tmp(dir) == 0,
           "cancel: an abort that answers no failure counts as a cancel and leaves nothing");
  }
  // 200 records, each dropped at a random moment: while staged, queued, committing, or committed
  std::mt19937_64 rng(66);
  std::vector<uint64_t> keys;
  for (int i = 0; i < 200; ++i) {
    const uint64_t k = s.next_key();
    keys.push_back(k);
    const auto p = make_payload(700 + static_cast<uint64_t>(i), (64u << 10) + static_cast<size_t>(rng() % (600u << 10)));
    w.begin(meta_of(k, i % 2 ? sp::KvSpill::kSlotKv : sp::KvSpill::kSnapshot, 64));
    const int when = static_cast<int>(rng() % 4);
    if (when == 0) {
      w.put_bytes(p.data(), p.size() / 2, &back);
      w.drop(k);  // still open: aborted
      w.put_bytes(p.data(), p.size() / 2, &back);  // no record open: ignored
      w.end();
      continue;
    }
    stage_bytes(w, p, &back);
    w.end();
    if (when == 2) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 400));
    if (when == 3) w.wait(k);
    w.drop(k);
  }
  w.drain();
  const uint64_t ke = s.next_key();  // flushes the unlinks queued before it
  w.begin(meta_of(ke, sp::KvSpill::kSnapshot, 64));
  w.put_bytes(c.data(), 10, &back);
  w.end();
  w.wait(ke);
  bool none = true;
  for (uint64_t k : keys) none = none && !s.has(k) && !any_file_of(dir, k);
  const auto ws = w.stats();
  expect(none && count_tmp(dir) == 0, "cancel: 200 records dropped at random moments: none listed, no file, no .tmp (" + std::to_string(ws.cancelled) +
                                          " cancelled, " + std::to_string(ws.unlinks) + " unlinked after their commit)");
  w.stop();
  remove_tree(dir);
}

// 5. Whole-record reads (KvSpill::In) beside the writer's commits, its cap evictions and the engine's drops (the test gap 3).
void test_reads_vs_evictions(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 2u << 20, &err)) {
    expect(false, "reads: the store opens: " + err);
    return;
  }
  Chunks ch(4, 64u << 10);
  sp::KvSpillWriter w;
  w.start(s, ch.ptrs, 64u << 10);
  const uint64_t n = 160;
  std::vector<std::vector<uint8_t>> pay(n + 1);
  std::atomic<uint64_t> published{0}, good{0}, miss{0}, bad{0};
  std::atomic<bool> done{false};
  std::thread reader([&] {
    std::mt19937_64 rng(9);
    while (!done.load()) {
      const uint64_t top = published.load();
      if (top == 0) {
        std::this_thread::yield();
        continue;
      }
      const uint64_t k = top - rng() % std::min<uint64_t>(top, 12);  // mostly the newest: the ones the cap still holds
      std::vector<uint8_t> got;
      if (read_back(s, k, &got)) (got == pay[k] ? good : bad).fetch_add(1);
      else miss.fetch_add(1);
    }
  });
  double back = 0;
  bool keys_ok = true;
  for (uint64_t i = 1; i <= n; ++i) {
    const uint64_t k = s.next_key();
    keys_ok = keys_ok && k == i;
    pay[k] = make_payload(800 + k, static_cast<size_t>(32u << 10) + (k * 7919) % (260u << 10));
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, 64));
    stage_bytes(w, pay[k], &back);
    w.end();
    published.store(k);
    if (k % 3 == 0) w.drop(k - 1);  // the engine consuming a record now and then
  }
  w.drain();
  done = true;
  reader.join();
  expect(keys_ok, "reads: the store numbers a fresh directory's records 1, 2, 3, ...");
  expect(bad.load() == 0 && s.stats().crc_failures == 0,
         "reads: " + std::to_string(good.load() + miss.load()) + " whole-record reads beside commits, cap evictions and drops: every one that "
         "opened was byte-identical (" + std::to_string(good.load()) + "), the rest a clean miss (" + std::to_string(miss.load()) + "), 0 CRC failures");
  expect(good.load() > 0, "reads: some reads found their record");
  expect(s.stats().evictions > 0 && s.stats().bytes <= (2u << 20), "reads: the cap evicted from the commit thread meanwhile and holds");
  w.stop();
  remove_tree(dir);
}

// 6. A KV image saved from one fragmented page table through the writer's chunks (Model::spill_kv) and reloaded onto
//    a differently permuted table through a bounce of another size (Model::spill_load_kv), on four cards with their own
//    buffer lists (the test gap 2).
void stage_image(sp::KvSpillWriter &w, const std::vector<Card> &cards, const std::vector<int> &table) {
  const auto runs = sp::kv_spill_runs(static_cast<int>(table.size()), [&](int i) { return table[static_cast<size_t>(i)]; });
  for (const Card &c : cards) {
    unsigned char *chunk = nullptr;
    sp::kv_spill_walk(
        c.per, runs, w.chunk_bytes(),
        [&](size_t b, size_t src, size_t dst, size_t len) {
          if (!chunk) chunk = w.take();
          std::memcpy(chunk + dst, c.mem[b].data() + src, len);
        },
        [&](size_t fill) {
          w.put(chunk, fill);
          chunk = nullptr;
        });
    if (chunk) w.give_back(chunk);
  }
}
bool load_image(sp::KvSpill &s, uint64_t key, std::vector<Card> &cards, const std::vector<int> &table, size_t cap) {
  sp::KvSpill::In in;
  sp::KvSpill::Meta m;
  std::string e;
  if (!in.open(s, key, &m, &e)) return false;
  const auto runs = sp::kv_spill_runs(static_cast<int>(table.size()), [&](int i) { return table[static_cast<size_t>(i)]; });
  std::vector<uint8_t> buf(cap);
  bool ok = true;
  for (Card &c : cards) {
    struct P {
      size_t b, src, dst, len;
    };
    std::vector<P> pend;
    sp::kv_spill_walk(
        c.per, runs, cap, [&](size_t b, size_t src, size_t dst, size_t len) { pend.push_back({b, src, dst, len}); },
        [&](size_t fill) {
          if (ok && in.read(buf.data(), fill) != fill) ok = false;
          if (ok)
            for (const P &p : pend) std::memcpy(c.mem[p.b].data() + p.src, buf.data() + p.dst, p.len);
          pend.clear();
        });
  }
  return ok && in.finish(&e);
}
std::vector<int> random_table(std::mt19937_64 &rng, int pool, int n) {  // runs of random lengths at random places
  std::vector<int> all(static_cast<size_t>(pool)), table;
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), rng);
  std::vector<bool> used(static_cast<size_t>(pool), false);
  for (int i = 0; static_cast<int>(table.size()) < n && i < pool; ++i) {
    const int run_len = 1 + static_cast<int>(rng() % 12);
    for (int p = all[static_cast<size_t>(i)], k = 0; k < run_len && static_cast<int>(table.size()) < n && p < pool && !used[static_cast<size_t>(p)]; ++k, ++p) {
      used[static_cast<size_t>(p)] = true;
      table.push_back(p);
    }
  }
  return table;
}
void test_reload_layout(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 0, &err)) {
    expect(false, "layout: the store opens: " + err);
    return;
  }
  std::mt19937_64 rng(4242);
  const int pool = 300;
  const size_t chunk_sizes[] = {4099, 65536, 1u << 20}, bounces[] = {1031, 98304, 2u << 20};
  bool all = true, untouched = true;
  int cases = 0;
  for (int t = 0; t < 12; ++t) {
    const size_t ca = chunk_sizes[t % 3], cb = bounces[(t / 3 + t) % 3];
    Chunks ch(3, ca);
    sp::KvSpillWriter w;
    w.start(s, ch.ptrs, ca);
    std::vector<Card> src, dst, before;
    for (int c = 0; c < 4; ++c) {  // four cards, each its own buffer list (a card's shape differs), holes included
      std::vector<size_t> per(1 + rng() % 5);
      for (auto &p : per) p = rng() % 6 == 0 ? 0 : 1 + rng() % 6144;
      src.push_back(make_card(per, pool, 1000 + static_cast<uint64_t>(t * 4 + c)));
      before.push_back(make_card(per, pool, 5000 + static_cast<uint64_t>(t * 4 + c)));
    }
    dst = before;
    const int n = 1 + static_cast<int>(rng() % 200);
    const auto ta = random_table(rng, pool, n), tb = random_table(rng, pool, n);
    if (static_cast<int>(ta.size()) != n || static_cast<int>(tb.size()) != n) continue;
    ++cases;
    const uint64_t k = s.next_key();
    w.begin(meta_of(k, sp::KvSpill::kSlotKv, n * 64));
    stage_image(w, src, ta);
    w.end();
    w.wait(k);
    w.stop();
    if (!load_image(s, k, dst, tb, cb)) {
      all = false;
      continue;
    }
    std::vector<bool> in_b(static_cast<size_t>(pool), false);
    for (int p : tb) in_b[static_cast<size_t>(p)] = true;
    for (int c = 0; c < 4; ++c)
      for (size_t b = 0; b < src[static_cast<size_t>(c)].per.size(); ++b) {
        const size_t pb = src[static_cast<size_t>(c)].per[b];
        if (!pb) continue;
        for (int i = 0; i < n; ++i)  // logical page i: source page ta[i] -> destination page tb[i]
          if (std::memcmp(dst[static_cast<size_t>(c)].mem[b].data() + static_cast<size_t>(tb[static_cast<size_t>(i)]) * pb,
                          src[static_cast<size_t>(c)].mem[b].data() + static_cast<size_t>(ta[static_cast<size_t>(i)]) * pb, pb) != 0)
            all = false;
        for (int p = 0; p < pool; ++p)
          if (!in_b[static_cast<size_t>(p)] && std::memcmp(dst[static_cast<size_t>(c)].mem[b].data() + static_cast<size_t>(p) * pb,
                                                           before[static_cast<size_t>(c)].mem[b].data() + static_cast<size_t>(p) * pb, pb) != 0)
            untouched = false;
      }
    s.erase(k);
  }
  expect(all && cases >= 10, "layout: " + std::to_string(cases) + " images saved from one fragmented table through writer chunks of 4 KiB..1 MiB, "
                             "reloaded onto another table through bounces of 1 KiB..2 MiB on 4 cards: every logical page lands on its new page");
  expect(untouched, "layout: the reload writes no page outside the destination table");
  remove_tree(dir);
}

// 7. put_bytes packs a snapshot's pieces into one rolling chunk, and a put() after it keeps the payload's order (finding 4).
void test_pack(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 0, &err)) {
    expect(false, "pack: the store opens: " + err);
    return;
  }
  Chunks ch(3, 256u << 10);
  sp::KvSpillWriter w;
  w.start(s, ch.ptrs, 256u << 10);
  double back = 0;
  std::vector<std::vector<uint8_t>> pieces = {make_payload(901, 1024)};
  for (int c = 0; c < 4; ++c) pieces.push_back(make_payload(902 + static_cast<uint64_t>(c), 100u << 10));
  std::vector<uint8_t> whole;
  const uint64_t k = s.next_key();
  w.begin(meta_of(k, sp::KvSpill::kSnapshot, 64));
  for (const auto &p : pieces) {
    w.put_bytes(p.data(), p.size(), &back);
    whole.insert(whole.end(), p.begin(), p.end());
  }
  w.end();
  w.wait(k);
  std::vector<uint8_t> got;
  expect(read_back(s, k, &got) && got == whole && w.stats().chunks == 2,
         "pack: a snapshot's five pieces (1 KiB + 4 x 100 KiB) go out in 2 chunks of 256 KiB, not 5 (" + std::to_string(w.stats().chunks) + ")");
  // put_bytes, then whole chunks (put), then put_bytes: the payload keeps that order
  const auto head = make_payload(910, 300), body = make_payload(911, 700u << 10), tail = make_payload(912, 77);
  const uint64_t k2 = s.next_key();
  w.begin(meta_of(k2, sp::KvSpill::kSlotKv, 64));
  w.put_bytes(head.data(), head.size(), &back);
  stage_bytes(w, body, &back);
  w.put_bytes(tail.data(), tail.size(), &back);
  w.end();
  w.wait(k2);
  std::vector<uint8_t> want = head;
  want.insert(want.end(), body.begin(), body.end());
  want.insert(want.end(), tail.begin(), tail.end());
  expect(read_back(s, k2, &got) && got == want, "pack: put_bytes, put, put_bytes keep the payload in order");
  w.stop();
  remove_tree(dir);
}

// 8. A KV image and its snapshot are one resume under the cap (finding 6).
void test_pairs(const std::string &dir) {
  const size_t sn = 50u << 10, im = 1u << 20;
  const auto snap = make_payload(1001, sn), img = make_payload(1002, im);
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir + "-a", 2 * (sn + im) + sn / 2, &err)) {  // two sessions and a bit
    expect(false, "pairs: the store opens: " + err);
    return;
  }
  const auto session = [&](sp::KvSpill &st, uint64_t *ks, uint64_t *kk) {
    *ks = st.next_key();
    *kk = st.next_key();
    return st.save(meta_of(*ks, sp::KvSpill::kSnapshot, 64), snap.data(), sn, &err) &&
           st.save(meta_of(*kk, sp::KvSpill::kSlotKv, 64, *ks), img.data(), im, &err);
  };
  uint64_t s1, k1, s2, k2;
  session(s, &s1, &k1);
  session(s, &s2, &k2);
  const uint64_t s3 = s.next_key();
  s.save(meta_of(s3, sp::KvSpill::kSnapshot, 64), snap.data(), sn, &err);
  expect(!s.has(s1) && !s.has(k1) && s.has(s2) && s.has(k2) && s.has(s3) && s.stats().evictions == 2,
         "pairs: a third session's snapshot over the cap evicts the oldest session whole (c137x took its snapshot only and kept its 1 MiB image)");
  const uint64_t k3 = s.next_key();
  s.save(meta_of(k3, sp::KvSpill::kSlotKv, 64, s3), img.data(), im, &err);
  expect(s.has(s3) && s.has(k3) && s.has(s2) && s.has(k2) && s.stats().bytes <= s.cap_bytes(), "pairs: its image commits beside its snapshot");
  const uint64_t s4 = s.next_key();
  s.save(meta_of(s4, sp::KvSpill::kSnapshot, 64), snap.data(), sn, &err);
  expect(!s.has(s2) && !s.has(k2) && s.has(s3) && s.has(k3) && s.has(s4) && s.stats().evictions == 4 && s.stats().bytes <= s.cap_bytes(),
         "pairs: the next snapshot over the cap takes the next-oldest session whole");
  sp::KvSpill t;  // a cap below one session
  t.open(dir + "-b", im, &err);
  uint64_t ts, tk;
  session(t, &ts, &tk);
  expect(t.has(ts) && t.has(tk), "pairs: a cap below one session keeps the session just written whole (c137x evicted its own snapshot)");
  t.erase(ts);
  const uint64_t tk2 = t.next_key();
  expect(!t.save(meta_of(tk2, sp::KvSpill::kSlotKv, 64, ts), img.data(), im, &err) && !t.has(tk2) && !any_file_of(dir + "-b", tk2) &&
             count_tmp(dir + "-b") == 0,
         "pairs: an image whose snapshot record is gone is not committed (" + err + ")");
  remove_tree(dir + "-a");
  remove_tree(dir + "-b");
}

// 10. The index's record bound (--kv-spill-records) hands its victims' keys back for the engine to drop.
void test_index_trim() {
  sp::KvSpillIndex idx;
  idx.set_max(2);
  for (uint64_t i = 1; i <= 4; ++i) {
    sp::KvSpillIndex::Entry e;
    e.hist = {static_cast<int32_t>(i)};
    e.pos = 1;
    e.snap_key = 2 * i - 1;
    e.kv_key = 2 * i;
    e.bytes = 10;
    idx.add(std::move(e));
  }
  const auto t = idx.take_trimmed();
  expect(idx.size() == 2 && t.size() == 2 && t[0] == std::make_pair<uint64_t, uint64_t>(2, 1) && t[1] == std::make_pair<uint64_t, uint64_t>(4, 3) &&
             idx.take_trimmed().empty(),
         "index: a bound of 2 over 4 records hands back the two oldest (kv, snapshot) key pairs, once (c137x: their files stayed until the cap)");
  // review 3: a replaced entry's snapshot, a smaller bound, and a clear()
  sp::KvSpillIndex::Entry r;
  r.hist = {9};
  r.pos = 1;
  r.kv_key = 8;  // entry 4's image key, with a new snapshot
  r.snap_key = 20;
  idx.add(std::move(r));
  const auto t2 = idx.take_trimmed();
  idx.set_max(1);
  const auto t3 = idx.take_trimmed();
  sp::KvSpillIndex::Entry x;
  x.hist = {10};
  x.pos = 1;
  x.kv_key = 30;
  x.snap_key = 29;
  idx.add(std::move(x));  // trims one into trimmed_ ...
  idx.clear();            // ... which a reset forgets
  expect(t2.size() == 1 && t2[0] == std::make_pair<uint64_t, uint64_t>(0, 7) && t3.size() == 1 && idx.take_trimmed().empty(),
         "index: a replaced entry hands back its old snapshot key, a smaller bound trims at once, clear() hands back nothing stale");
  // holds(): shorter prefix of an already-spilled sequence in the same tier is held (no duplicate shorter spill),
  // while a longer prefix or a different YaRN tier is not held.
  sp::KvSpillIndex::Entry h;
  h.hist = {1, 2, 3, 4, 5, 6};
  h.pos = 4;
  h.tier = 0;
  h.snap_key = 41;
  h.kv_key = 42;
  idx.set_max(8);
  idx.add(h);
  expect(idx.holds(h.hist, 4, 0) && idx.holds(h.hist, 2, 0) && !idx.holds(h.hist, 5, 0) && !idx.holds(h.hist, 4, 1) && idx.holds(h.hist, 2, -1),
         "index: holds() covers pos <= e.pos in the same tier and separates distinct tiers");
}

// 9. Reopening (Model::spill_init twice, finding 2): a store reopened on another directory, a writer started twice.
void test_reopen(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  s.open(dir + "-a", 0, &err);
  const auto p = make_payload(1101, 5000);
  const uint64_t k = s.next_key();
  s.save(meta_of(k, sp::KvSpill::kSnapshot, 64), p.data(), p.size(), &err);
  Chunks ch(2, 64u << 10);
  sp::KvSpillWriter w;
  const bool first = w.start(s, ch.ptrs, 64u << 10), second = w.start(s, ch.ptrs, 64u << 10);
  w.stop();
  const bool third = w.start(s, ch.ptrs, 64u << 10);
  expect(first && !second && third, "reopen: a running writer refuses a second start(); after stop() it starts again");
  w.stop();
  s.open(dir + "-b", 0, &err);
  const uint64_t k2 = s.next_key();
  expect(s.is_open() && !s.has(k) && s.stats().bytes == 0 && k2 > k && s.dir().find("-b") != std::string::npos,
         "reopen: the store reopened on another directory lists only that directory's records; its keys keep climbing");
  {
    sp::KvSpill::Out out;  // an Out that goes out of scope before finish(): no .tmp left (its destructor)
    out.open(s, meta_of(k2, sp::KvSpill::kSlotKv, 64), &err);
    out.write(p.data(), p.size());
  }
  expect(count_tmp(dir + "-b") == 0 && !s.has(k2), "reopen: an unfinished Out leaves no .tmp when it goes out of scope");
  s.close();
  expect(!s.is_open() && !s.has(k2), "reopen: close() closes the store");
  remove_tree(dir + "-a");
  remove_tree(dir + "-b");
}

}  // namespace

int main() {
  const std::string base = gate_dir("t");
  ::mkdir(base.c_str(), 0700);
  std::printf("== c137x Tier-2 spill gate (batched plan, fast CRC, background writer) in %s ==\n", base.c_str());
  try {
    test_crc();
    test_plan();
    test_writer(base + "/w");
    test_writer_cap_and_race(base + "/r");
    test_config();
    test_keys_restart(base + "/k");
    test_failures(base + "/f");
    test_cancel(base + "/c");
    test_reads_vs_evictions(base + "/rd");
    test_reload_layout(base + "/l");
    test_pack(base + "/p");
    test_pairs(base + "/pr");
    test_reopen(base + "/o");
    test_index_trim();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  remove_tree(base);
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
