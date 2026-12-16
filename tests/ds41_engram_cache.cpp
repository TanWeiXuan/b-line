// Xenithium · ds41 host gate (c761): the bounded Engram hot-row cache (src/arch/ds41/engram_cache.*). Host only: no SYCL, no device.
// What it proves, on two synthetic tables in the real file layout (weight rows at +664 B like src-1214's shard, so 1 in 16 rows straddles two pages):
//   1. SetTable: an empty way first, then the lowest count from the hand (oldest fill on ties), hits count, aging halves a set's counts;
//   2. CacheConfig::from_env: off by default, the switches parse, malformed values throw;
//   3. RowCache (buffered and, where the file system takes O_DIRECT, direct) returns FileRows' bytes for every id: random ids, repeats inside one gather,
//      both layers, the first and last rows, rows across a page boundary; a small budget evicts and still returns the right bytes; a second pass hits;
//   4. five threads gathering the same rows at once (the 4 TP4 stages + a prefetch) get FileRows' bytes and the table is read once per distinct row;
//   5. guards: an id outside the table and a layer without a table throw; a budget MemAvailable cannot hold is refused; a failed read throws, frees the
//      ways it took and the cache keeps working;
//   6. XEN_DS41_ENGRAM_LOG words: CachedRows / LoggedRows write (slot << 30) | id for every looked-up row.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "engram_cache.hpp"

namespace E = xenithium::ds41::engram;

namespace {
int fails = 0, passes = 0, skips = 0;
void check(bool ok, const std::string &what) {
  if (ok) {
    ++passes;
    std::printf("  ok   %s\n", what.c_str());
  } else {
    ++fails;
    std::printf("  FAIL %s\n", what.c_str());
  }
}
template <class F>
bool throws(F f) {
  try {
    f();
  } catch (...) {
    return true;
  }
  return false;
}

constexpr int64_t kRows = 5003;  // not a multiple of 16 or 512

struct Table {
  std::string path;
  std::vector<uint8_t> w, s;
};

// [8 B header length][header padded to 656 B][weight rows][scale rows]: weight rows start at byte 664 (src-1214's model-00047), scale rows after them
Table write_table(const std::string &dir, int layer, uint32_t seed, int64_t rows_in_file) {
  Table t;
  t.path = dir + "/engram-L" + std::to_string(layer) + ".safetensors";
  std::mt19937 rng(seed);
  t.w.resize(static_cast<size_t>(kRows) * 256);
  t.s.resize(static_cast<size_t>(kRows) * 8);
  for (auto &b : t.w) b = static_cast<uint8_t>(rng());
  for (auto &b : t.s) b = static_cast<uint8_t>(rng());
  std::ofstream f(t.path, std::ios::binary);
  const uint64_t hn = 656;
  std::string hdr(hn, ' ');
  hdr[0] = '{';
  hdr[hn - 1] = '}';
  f.write(reinterpret_cast<const char *>(&hn), 8);
  f.write(hdr.data(), static_cast<std::streamsize>(hn));
  f.write(reinterpret_cast<const char *>(t.w.data()), static_cast<std::streamsize>(rows_in_file * 256));
  if (rows_in_file == kRows) f.write(reinterpret_cast<const char *>(t.s.data()), static_cast<std::streamsize>(t.s.size()));
  return t;
}

E::Plan make_plan(const std::vector<std::pair<int, std::string>> &tabs) {
  E::Plan p;
  for (const auto &[layer, path] : tabs) {
    p.layers.push_back(layer);
    p.rows.push_back(kRows);
    E::Plan::File f;
    f.path = path;
    f.w_off = 664;
    f.s_off = 664 + static_cast<uint64_t>(kRows) * 256;
    f.rows = kRows;
    p.files.push_back(f);
  }
  return p;
}

bool same_as_table(const Table &t, const std::vector<int64_t> &ids, const std::vector<uint8_t> &w, const std::vector<uint8_t> &s) {
  for (size_t i = 0; i < ids.size(); ++i) {
    if (std::memcmp(w.data() + i * 256, t.w.data() + static_cast<size_t>(ids[i]) * 256, 256) != 0) return false;
    if (std::memcmp(s.data() + i * 8, t.s.data() + static_cast<size_t>(ids[i]) * 8, 8) != 0) return false;
  }
  return true;
}

void set_env(const char *k, const char *v) {
  if (v) setenv(k, v, 1);
  else unsetenv(k);
}

std::string make_dir() {
  for (const char *base : {"/var/tmp", "/tmp"}) {
    std::string d = std::string(base) + "/ds41_engram_cache_XXXXXX";
    if (mkdtemp(d.data())) return d;
  }
  return "";
}
}  // namespace

int main() {
  std::printf("[1] SetTable (LFU with set-local aging)\n");
  {
    E::SetTable t(4, 4, 8);  // one set of 4 ways, halve every 8 lookups
    check(t.sets() == 1 && t.slots() == 4, "rows / ways sets, every row a slot");
    for (int k = 1; k <= 4; ++k) {
      const int64_t v = t.victim(0);
      check(v >= 0 && t.key(static_cast<uint64_t>(v)) == 0, "an empty way is taken first (fill " + std::to_string(k) + ")");
      t.fill(static_cast<uint64_t>(v), static_cast<uint64_t>(100 + k));
    }
    check(t.find(0, 103) >= 0 && t.find(0, 999) < 0, "find returns the way of a key, -1 for an absent key");
    t.hit(static_cast<uint64_t>(t.find(0, 101)));
    t.hit(static_cast<uint64_t>(t.find(0, 102)));
    t.hit(static_cast<uint64_t>(t.find(0, 104)));
    check(t.key(static_cast<uint64_t>(t.victim(0))) == 103, "the victim is the lowest count (the never-hit row)");
    t.hit(static_cast<uint64_t>(t.find(0, 103)));
    check(t.key(static_cast<uint64_t>(t.victim(0))) == 101, "ties go to the way after the last fill (oldest fill first)");
    const int64_t s104 = t.find(0, 104);
    for (int i = 0; i < 3; ++i) t.hit(static_cast<uint64_t>(s104));
    const uint8_t before = t.count(static_cast<uint64_t>(s104));
    for (int i = 0; i < 8; ++i) t.tick(0);
    check(before == 5 && t.count(static_cast<uint64_t>(s104)) == 2, "8 lookups of the set halve its counts (5 -> 2)");
    check(t.key(static_cast<uint64_t>(t.victim(0, [&](uint64_t s) { return t.key(s) != 101; }))) != 101, "victim skips the ways the caller cannot evict");
    check(t.victim(0, [](uint64_t) { return false; }) == -1, "no evictable way -> -1 (the cache then bypasses)");
    check(throws([] { E::SetTable(3, 4); }), "fewer rows than ways throws");
    E::SetTable big(1000003, 16);
    std::vector<uint64_t> per(big.sets(), 0);
    for (uint64_t k = 1; k <= 400000; ++k) ++per[big.set_of(E::row_key(static_cast<int>(k & 1), static_cast<int64_t>(k)))];
    check(*std::max_element(per.begin(), per.end()) < 40, "set_of spreads consecutive row ids over the sets");
  }

  std::printf("[2] CacheConfig::from_env\n");
  {
    for (const char *k : {"XEN_DS41_ENGRAM_CACHE_GIB", "XEN_DS41_ENGRAM_CACHE_WAYS", "XEN_DS41_ENGRAM_CACHE_AGE", "XEN_DS41_ENGRAM_MISS_THREADS", "XEN_DS41_ENGRAM_MISS",
                          "XEN_DS41_ENGRAM_CACHE_PREFAULT", "XEN_DS41_ENGRAM_LOG", "XEN_DS41_ENGRAM_CACHE_RESERVE_GIB"})
      set_env(k, nullptr);
    const E::CacheConfig d = E::CacheConfig::from_env();
    check(!d.on() && d.ways == 16 && d.miss_threads == 32 && d.direct && d.prefault && d.log_path.empty(), "default: cache OFF (FileRows as before), 16 ways, 32 threads, direct");
    set_env("XEN_DS41_ENGRAM_CACHE_GIB", "2.5");
    set_env("XEN_DS41_ENGRAM_MISS", "buffered");
    set_env("XEN_DS41_ENGRAM_CACHE_WAYS", "8");
    const E::CacheConfig c = E::CacheConfig::from_env();
    check(c.on() && c.budget_bytes == static_cast<uint64_t>(2.5 * 1073741824.0) && !c.direct && c.ways == 8, "2.5 GiB, buffered, 8 ways parse");
    set_env("XEN_DS41_ENGRAM_MISS", "mmap");
    check(throws([] { E::CacheConfig::from_env(); }), "XEN_DS41_ENGRAM_MISS=mmap throws");
    set_env("XEN_DS41_ENGRAM_MISS", nullptr);
    set_env("XEN_DS41_ENGRAM_CACHE_GIB", "lots");
    check(throws([] { E::CacheConfig::from_env(); }), "a non-number budget throws");
    set_env("XEN_DS41_ENGRAM_CACHE_GIB", "-1");
    check(throws([] { E::CacheConfig::from_env(); }), "a negative budget throws");
    set_env("XEN_DS41_ENGRAM_CACHE_GIB", nullptr);
    set_env("XEN_DS41_ENGRAM_CACHE_WAYS", "65");
    check(throws([] { E::CacheConfig::from_env(); }), "65 ways throws");
    set_env("XEN_DS41_ENGRAM_CACHE_WAYS", nullptr);
  }

  const std::string dir = make_dir();
  if (dir.empty()) {
    check(false, "mkdtemp");
    return 1;
  }
  const Table t1 = write_table(dir, 1, 761, kRows), t14 = write_table(dir, 14, 1214, kRows);
  const E::Plan plan = make_plan({{1, t1.path}, {14, t14.path}});
  const E::Geometry g{};
  E::FileRows ref(plan, g, 2);

  std::mt19937_64 rng(42);
  std::vector<int64_t> ids;
  for (int i = 0; i < 3000; ++i) ids.push_back(static_cast<int64_t>(rng() % 700) * 7 % kRows);  // repeats, inside one gather too
  for (int64_t e : {int64_t{0}, kRows - 1, int64_t{13}, int64_t{29}, int64_t{45}}) ids.push_back(e);  // first / last row; 13, 29, 45 straddle pages
  {
    std::vector<uint8_t> w(ids.size() * 256), s(ids.size() * 8);
    ref.gather(1, ids.data(), ids.size(), w.data(), s.data());
    check(same_as_table(t1, ids, w, s), "the synthetic table reads back through FileRows (reference)");
    check((664 + 13 * 256) % 4096 > 4096 - 256, "row 13's weight bytes cross a 4 KiB page boundary (as 1 in 16 real rows do)");
  }

  for (int mode = 0; mode < 2; ++mode) {
    const bool direct = mode == 1;
    std::printf("[3%s] RowCache, %s misses\n", direct ? "b" : "a", direct ? "direct (O_DIRECT)" : "buffered");
    if (direct) {
      const int fd = ::open(t1.path.c_str(), O_RDONLY | O_DIRECT);
      if (fd < 0) {
        ++skips;
        std::printf("  SKIP direct mode: O_DIRECT open failed on %s (%s)\n", dir.c_str(), std::strerror(errno));
        continue;
      }
      ::close(fd);
    }
    E::CacheConfig cfg;
    cfg.direct = direct;
    cfg.reserve_bytes = 0;
    cfg.miss_threads = 8;
    cfg.ways = 16;
    cfg.budget_bytes = 160 * (264 + E::SetTable::kMetaBytes);  // 160 rows: the 700 distinct ids below evict
    {
      E::RowCache c(plan, g, cfg);
      check(c.capacity_rows() == 160, "a 160-row budget holds 160 rows (10 sets x 16 ways)");
      bool ok = true;
      for (int pass = 0; pass < 3; ++pass)
        for (int layer : {1, 14}) {
          for (size_t o = 0; o < ids.size(); o += 97) {
            const size_t n = std::min<size_t>(97, ids.size() - o);
            std::vector<int64_t> part(ids.begin() + static_cast<long>(o), ids.begin() + static_cast<long>(o + n));
            std::vector<uint8_t> w(n * 256), s(n * 8);
            c.gather(layer, part.data(), n, w.data(), s.data());
            ok = ok && same_as_table(layer == 1 ? t1 : t14, part, w, s);
          }
        }
      const auto st = c.stats();
      check(ok, "small budget: every row equals the table's bytes (3 passes, both layers, gathers of 97 with repeats)");
      check(st.lookups == 6 * ids.size() && st.hits + st.waits + st.misses == st.lookups, "hits + waits + misses = lookups");
      check(st.evictions > 0 && st.hits > 0 && st.misses > 0, "the small budget evicts (" + std::to_string(st.evictions) + ") and still hits (" + std::to_string(st.hits) + ")");
      check(st.disk_reads == st.misses, "every miss is one disk row");
      check(throws([&] {
              int64_t bad = kRows;
              uint8_t w[256], s[8];
              c.gather(1, &bad, 1, w, s);
            }),
            "an id outside the table throws");
      check(throws([&] {
              int64_t one = 1;
              uint8_t w[256], s[8];
              c.gather(7, &one, 1, w, s);
            }),
            "a layer without a table throws");
    }
    cfg.budget_bytes = 20000 * (264 + E::SetTable::kMetaBytes);  // holds every row
    {
      E::RowCache c(plan, g, cfg);
      std::vector<uint8_t> w(ids.size() * 256), s(ids.size() * 8);
      c.gather(14, ids.data(), ids.size(), w.data(), s.data());
      const auto a = c.stats();
      const std::set<int64_t> distinct(ids.begin(), ids.end());
      check(same_as_table(t14, ids, w, s), "big budget, one gather of " + std::to_string(ids.size()) + " rows with repeats: the table's bytes");
      check(a.misses == distinct.size() && a.waits == ids.size() - distinct.size(), "each distinct row read once; its repeats in the same gather wait for it");
      std::fill(w.begin(), w.end(), 0);
      c.gather(14, ids.data(), ids.size(), w.data(), s.data());
      const auto b = c.stats();
      check(same_as_table(t14, ids, w, s) && b.misses == a.misses && b.hits == a.hits + ids.size(), "second pass: every row a hit, same bytes");
      // five threads at once on the same rows of the other layer (4 TP4 stages + 1 prefetch)
      std::vector<std::thread> th;
      std::vector<int> good(5, 0);
      for (int k = 0; k < 5; ++k)
        th.emplace_back([&, k] {
          bool ok = true;
          for (size_t o = 0; o < ids.size(); o += 24) {
            const size_t n = std::min<size_t>(24, ids.size() - o);
            std::vector<uint8_t> tw(n * 256), ts(n * 8);
            std::vector<int64_t> part(ids.begin() + static_cast<long>(o), ids.begin() + static_cast<long>(o + n));
            c.gather(1, part.data(), n, tw.data(), ts.data());
            ok = ok && same_as_table(t1, part, tw, ts);
          }
          good[static_cast<size_t>(k)] = ok;
        });
      for (auto &x : th) x.join();
      const auto d = c.stats();
      check(std::all_of(good.begin(), good.end(), [](int v) { return v == 1; }), "5 threads gathering the same rows at once all get the table's bytes");
      check(d.misses - b.misses == distinct.size(), "5 concurrent gathers read each distinct row ONCE (" + std::to_string(d.misses - b.misses) + " disk rows for " + std::to_string(distinct.size()) + " distinct)");
      check(d.hits + d.waits + d.misses == d.lookups, "counters add up after the concurrent pass");
    }
  }

  std::printf("[5] guards\n");
  {
    E::CacheConfig cfg;
    cfg.direct = false;
    cfg.budget_bytes = 1000 * (264 + E::SetTable::kMetaBytes);
    cfg.reserve_bytes = uint64_t{1} << 60;
    check(throws([&] { E::RowCache c(plan, g, cfg); }), "a budget + reserve above MemAvailable is refused");
    cfg.reserve_bytes = 0;
    cfg.budget_bytes = 4;
    check(throws([&] { E::RowCache c(plan, g, cfg); }), "a budget below one set is refused");
    // a table file cut short: scale rows from 4000 on are past the end, so those rows fail to read (after the retries); the cache frees the ways it
    // took and keeps working
    const Table cut = write_table(dir, 3, 3, kRows);
    check(::truncate(cut.path.c_str(), static_cast<off_t>(664 + kRows * 256 + 4000 * 8)) == 0, "cut the third table's file after scale row 3999");
    E::Plan pc = make_plan({{3, cut.path}});
    cfg.budget_bytes = 2000 * (264 + E::SetTable::kMetaBytes);
    cfg.miss_threads = 4;
    E::RowCache c(pc, g, cfg);
    std::vector<int64_t> bad = {5, 4000, 6, 4001};
    std::vector<uint8_t> w(4 * 256), s(4 * 8);
    check(throws([&] { c.gather(3, bad.data(), bad.size(), w.data(), s.data()); }), "a row past the end of the file throws (after 4 retries)");
    std::vector<int64_t> good = {5, 6, 7, 5};
    std::vector<uint8_t> gw(4 * 256), gs(4 * 8);
    bool fine = false;
    try {
      c.gather(3, good.data(), good.size(), gw.data(), gs.data());
      fine = same_as_table(cut, good, gw, gs);
    } catch (...) {
      fine = false;
    }
    check(fine, "after the failure the same cache serves rows 5, 6 (taken by the failed gather) and 7 with the right bytes");
    check(throws([&] { c.gather(3, bad.data() + 1, 1, w.data(), s.data()); }), "the failed row fails again (its way was freed, not left loading)");
  }

  std::printf("[6] XEN_DS41_ENGRAM_LOG words\n");
  {
    const std::string lp = dir + "/rows.u32";
    FILE *f = std::fopen(lp.c_str(), "wb");
    E::CacheConfig cfg;
    cfg.direct = false;
    cfg.reserve_bytes = 0;
    cfg.budget_bytes = 1000 * (264 + E::SetTable::kMetaBytes);
    E::RowCache c(plan, g, cfg);
    c.set_log(f);
    E::CachedRows view(c, true), quiet(c, false);
    std::vector<int64_t> a = {3, 9, 5002}, b = {7};
    std::vector<uint8_t> w(3 * 256), s(3 * 8);
    view.gather(14, a.data(), a.size(), w.data(), s.data());
    quiet.gather(1, a.data(), a.size(), w.data(), s.data());
    E::LoggedRows lr(ref, f, plan.layers);
    lr.gather(1, b.data(), 1, w.data(), s.data());
    check(same_as_table(t1, b, std::vector<uint8_t>(w.begin(), w.begin() + 256), std::vector<uint8_t>(s.begin(), s.begin() + 8)), "LoggedRows returns the inner source's rows");
    std::fclose(f);
    std::vector<uint32_t> got(16);
    FILE *r = std::fopen(lp.c_str(), "rb");
    const size_t n = std::fread(got.data(), 4, got.size(), r);
    std::fclose(r);
    got.resize(n);
    const std::vector<uint32_t> want = {(1u << 30) | 3u, (1u << 30) | 9u, (1u << 30) | 5002u, 7u};
    check(got == want, "the log holds (slot << 30) | id of the logging views only, in order");
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);  // our own temp files
  std::printf("ds41-engram-cache: %d passed, %d failed, %d skipped\n", passes, fails, skips);
  return fails ? 1 : 0;
}
