// Host-only gate for the Tier-2 KV spillover store (include/xenithium/model/kv_spill.hpp):
//   save -> the RAM tier gives the record up -> the bytes come back byte-identical from disk;
//   the --kv-spill-gib cap: every save keeps the directory's total under it, evicting the oldest-written record, and
//     never the one just written;
//   the atomic write: a record is invisible until its rename, an interrupted write leaves only a .tmp that sweep()
//     deletes, and a truncated or bit-rotted .bin reads as a miss (never as half-trusted state);
//   a restart: a store opened on a directory that already holds records finds them, and their payloads match;
//   the tier is a filesystem tier: a directory under /dev/shm is refused, and every record is a regular file.
// No GPU, no checkpoint, no network: a directory under the build tree, created and removed by the gate itself.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/model/kv_spill.hpp"

namespace {
namespace sp = xenithium::model;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

uint64_t fnv(const void *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
  const auto *b = static_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

// The payload of one synthetic snapshot: deterministic bytes (the same generator reproduces it, so a reload is compared
// without holding the original in RAM).
std::vector<uint8_t> make_payload(uint64_t seed, size_t bytes) {
  std::mt19937_64 rng(seed);
  std::vector<uint8_t> v(bytes);
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    const uint64_t w = rng();
    std::memcpy(v.data() + i, &w, 8);
  }
  const uint64_t w = rng();
  for (size_t k = 0; k < bytes - i; ++k) v[i + k] = static_cast<uint8_t>(w >> (8 * k));
  return v;
}

// The RAM tier the spill store stands under: `slots` pinned buffers, each holding one snapshot's bytes. Spilling a
// record releases its RAM (the buffer is freed and its size leaves the tier's total), which is what makes room for the
// next snapshot; a reload takes a buffer back and fills it from disk.
class RamTier {
 public:
  explicit RamTier(size_t slots) : slots_(slots) {}
  bool fits() const { return held_.size() < slots_; }
  void put(uint64_t key, std::vector<uint8_t> bytes) {
    take(key);
    held_[key] = std::move(bytes);
  }
  // the store's eviction: the record's RAM goes back and only its spill key remains
  std::vector<uint8_t> evict(uint64_t key) {
    auto it = held_.find(key);
    if (it == held_.end()) return {};
    std::vector<uint8_t> v = std::move(it->second);
    held_.erase(it);
    return v;
  }
  const uint8_t *get(uint64_t key) const {
    auto it = held_.find(key);
    return it == held_.end() ? nullptr : it->second.data();
  }
  size_t count() const { return held_.size(); }
  size_t bytes() const {
    size_t n = 0;
    for (const auto &[k, v] : held_) n += v.size();
    return n;
  }

 private:
  void take(uint64_t key) {
    if (held_.size() >= slots_ && held_.count(key) == 0) held_.erase(held_.begin()->first);  // the tier's own LRU
  }
  size_t slots_;
  std::unordered_map<uint64_t, std::vector<uint8_t>> held_;
};

// A directory of the gate's own, removed on the way out. TMPDIR when set, else /tmp: never the working directory
// (ctest runs the gates from the repository root).
std::string gate_dir(const char *tag) {
  const char *base = std::getenv("TMPDIR");
  std::string d = (base && *base ? std::string(base) : std::string("/tmp"));
  return d + "/kv-spill-gate-" + tag + "-" + std::to_string(static_cast<long>(::getpid()));
}

bool file_exists(const std::string &p) {
  struct stat sb;
  return ::stat(p.c_str(), &sb) == 0;
}
bool regular(const std::string &p) {
  struct stat sb;
  return ::stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode);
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

sp::KvSpill::Meta meta_of(uint64_t key, uint16_t kind, int slot, int64_t pos, int64_t a0 = 0, int64_t a1 = 0) {
  sp::KvSpill::Meta m;
  m.key = key;
  m.kind = kind;
  m.slot = slot;
  m.pos = pos;
  m.aux[0] = a0;
  m.aux[1] = a1;
  return m;
}

// ---- 1. save -> the RAM tier gives it up -> byte-identical reload ----
void test_round_trip(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  expect(s.open(dir, 0, &err), "open(): the store opens on " + dir + (err.empty() ? "" : " (" + err + ")"));
  expect(s.is_open(), "open(): the store reports itself open");

  RamTier ram(2);
  const size_t n = 1u << 20;  // a snapshot's pieces gathered: 1 MiB
  std::vector<uint8_t> bytes = make_payload(7, n);
  const uint64_t key = 11;
  sp::KvSpill::Meta m = meta_of(key, sp::KvSpill::kSnapshot, 3, 16384, 2, 5);
  m.bytes = n;
  expect(s.save(m, bytes.data(), bytes.size(), &err), "save(): a 1 MiB snapshot reaches the spill tier (" + err + ")");
  expect(s.has(key), "save(): the record is in the store");

  ram.put(key, bytes);  // the RAM tier holds it too, as the prefix cache does before it is squeezed
  const std::vector<uint8_t> freed = ram.evict(key);
  expect(freed.size() == n && ram.count() == 0, "evict(): the RAM tier gave the record's " + std::to_string(freed.size()) + " bytes back");
  expect(ram.get(key) == nullptr, "evict(): nothing of it is left in RAM");

  sp::KvSpill::In in;
  sp::KvSpill::Meta back;
  expect(in.open(s, key, &back, &err), "reload(): the spilled record opens (" + err + ")");
  expect(back.kind == m.kind && back.slot == m.slot && back.pos == m.pos && back.aux[0] == 2 && back.aux[1] == 5,
         "reload(): the metadata (kind, slot, position, the caller's two words) comes back");
  expect(back.bytes == n, "reload(): the payload length is " + std::to_string(back.bytes) + " == " + std::to_string(n));
  std::vector<uint8_t> got(n, 0);
  size_t rd = 0;
  while (rd < n) {
    const size_t k = in.read(got.data() + rd, n - rd);
    if (k == 0) break;
    rd += k;
  }
  expect(rd == n, "reload(): read back " + std::to_string(rd) + " of " + std::to_string(n) + " bytes");
  expect(std::memcmp(got.data(), bytes.data(), n) == 0, "reload(): the payload is byte-identical to what was written");
  expect(in.finish(&err), "reload(): the checksum passes (" + err + ")");
  ram.put(key, std::move(got));
  expect(ram.count() == 1 && ram.bytes() == n, "reload(): the RAM tier took the record back (the sequence resumes from it)");

  const std::string path = dir + "/1-11.bin";
  expect(regular(path), "files: the record is a regular file, " + path);
  expect(fnv(bytes.data(), n) == fnv(ram.get(key), n), "reload(): its FNV-1a over the whole payload matches");
}

// ---- 2. a GiB-scale image through a small bounce buffer (chunked write, chunked read) ----
void test_chunked_image(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 0, &err)) {
    expect(false, "chunked: open failed: " + err);
    return;
  }
  const size_t total = 16u << 20, chunk = 1u << 16;  // 16 MiB of KV page image through a 64 KiB buffer
  const uint64_t key = 4242;
  sp::KvSpill::Out out;
  expect(out.open(s, meta_of(key, sp::KvSpill::kSlotKv, 5, 262144), &err), "chunked: the writer opens (" + err + ")");
  std::vector<uint8_t> buf(chunk);
  uint64_t want = 0;
  for (size_t off = 0; off < total; off += chunk) {
    const size_t n = std::min(chunk, total - off);
    for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint8_t>((off + i) * 31 + (off >> 12));
    want = fnv(buf.data(), n, want);
    if (!out.write(buf.data(), n)) {
      expect(false, "chunked: a write failed at " + std::to_string(off));
      return;
    }
  }
  expect(!s.has(key), "chunked: the record is not visible while its .tmp is being written");
  expect(out.finish(&err), "chunked: finish() renames it into place (" + err + ")");
  expect(s.has(key), "chunked: after finish() the record is visible");

  sp::KvSpill::In in;
  sp::KvSpill::Meta back;
  if (!in.open(s, key, &back, &err)) {
    expect(false, "chunked: the reader opens: " + err);
    return;
  }
  uint64_t got = 0;
  size_t rd = 0;
  while (rd < total) {
    const size_t k = in.read(buf.data(), std::min(chunk, total - rd));
    if (k == 0) break;
    for (size_t i = 0; i < k; ++i) {
      const uint8_t want_b = static_cast<uint8_t>((rd + i) * 31 + (rd >> 12));
      if (buf[i] != want_b) {
        expect(false, "chunked: byte " + std::to_string(rd + i) + " differs");
        return;
      }
    }
    got = fnv(buf.data(), k, got);
    rd += k;
  }
  expect(rd == total, "chunked: read " + std::to_string(rd) + " of " + std::to_string(total) + " bytes");
  expect(got == want, "chunked: the reassembled image's FNV-1a matches (" + std::to_string(got) + " vs " + std::to_string(want) + ")");
  expect(in.finish(&err), "chunked: the CRC of the streamed payload passes (" + err + ")");
  expect(s.stats().bytes == total, "chunked: the store accounts " + std::to_string(s.stats().bytes) + " == " + std::to_string(total) + " bytes");
}

// ---- 3. the cap ----
void test_cap(const std::string &dir) {
  const size_t rec = 1u << 20;
  const uint64_t cap = 4u << 20;  // --kv-spill-gib: 4 MiB here, five 1 MiB records would not fit
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, cap, &err)) {
    expect(false, "cap: open failed: " + err);
    return;
  }
  expect(s.cap_bytes() == cap, "cap: the store holds the cap it was given");
  std::vector<uint8_t> bytes = make_payload(3, rec);
  bool fits = true;
  for (uint64_t k = 1; k <= 6; ++k) {
    sp::KvSpill::Meta m = meta_of(k, sp::KvSpill::kSnapshot, static_cast<int>(k), static_cast<int64_t>(k) * 4096);
    if (!s.save(m, bytes.data(), rec, &err)) {
      expect(false, "cap: save of record " + std::to_string(k) + " failed: " + err);
      return;
    }
    fits = fits && s.stats().bytes <= cap && s.has(k);  // the cap holds after every save, and the record just written stays
  }
  expect(fits, "cap: after six 1 MiB saves the store holds " + std::to_string(s.stats().bytes) + " <= " + std::to_string(cap) +
                   " bytes and keeps the newest record");
  expect(!s.has(1) && !s.has(2), "cap: the two oldest records were evicted (1 and 2 gone)");
  expect(s.has(3) && s.has(4) && s.has(5) && s.has(6), "cap: the four newest records are kept");
  expect(s.stats().evictions == 2, "cap: it counted " + std::to_string(s.stats().evictions) + " evictions");
  int bins = 0;
  for (const auto &n : list_dir(dir))
    if (n.size() > 4 && n.compare(n.size() - 4, 4, ".bin") == 0) ++bins;
  expect(bins == 4, "cap: the directory holds " + std::to_string(bins) + " record files, the evicted ones are unlinked");

  // a record the cap took is a miss, not an error: the engine's cold path
  sp::KvSpill::In in;
  sp::KvSpill::Meta back;
  expect(!in.open(s, 1, &back, &err), "cap: loading an evicted record answers a miss (" + err + ")");

  // erase: the file and the catalog entry both go
  const std::string p = dir + "/1-6.bin";
  expect(regular(p), "erase: record 6's file is there before");
  expect(s.erase(6), "erase: the store drops record 6");
  expect(!s.has(6) && !file_exists(p), "erase: its file is unlinked");
  expect(s.stats().bytes == (3u << 20), "erase: the accounted bytes fall to " + std::to_string(s.stats().bytes));
}

// ---- 4. the atomic write and crash safety ----
void test_atomic(const std::string &dir) {
  sp::KvSpill s;
  std::string err;
  if (!s.open(dir, 0, &err)) {
    expect(false, "atomic: open failed: " + err);
    return;
  }
  const size_t n = 256u << 10;
  std::vector<uint8_t> bytes = make_payload(11, n);

  // (a) a write that never finished: only a .tmp.<pid> file, invisible to a lookup, swept afterwards
  const std::string tmp = dir + "/1-9999.bin.tmp.4242";
  {
    std::ofstream f(tmp, std::ios::binary);
    f.write(reinterpret_cast<const char *>(bytes.data()), 100);
  }
  expect(regular(tmp), "atomic: a half-written .tmp file exists on disk");
  expect(!s.has(9999), "atomic: no lookup can see a record whose rename never happened");
  s.sweep(&err);
  expect(!file_exists(tmp), "atomic: sweep() removed the interrupted .tmp (" + err + ")");
  expect(s.stats().tmp_swept >= 1, "atomic: it counted the swept .tmp files");

  // (b) a truncated .bin (a crash after the rename on a filesystem that kept a partial length): a miss, and dropped
  sp::KvSpill::Meta m = meta_of(77, sp::KvSpill::kSnapshot, 1, 8192);
  if (!s.save(m, bytes.data(), n, &err)) {
    expect(false, "atomic: save failed: " + err);
    return;
  }
  const std::string rec = dir + "/1-77.bin";
  expect(regular(rec), "atomic: the whole record is a regular file");
  if (::truncate(rec.c_str(), static_cast<long>(n / 2)) != 0) {
    expect(false, "atomic: the truncation failed: " + std::string(std::strerror(errno)));
    return;
  }
  sp::KvSpill::In in;
  sp::KvSpill::Meta back;
  const bool opened = in.open(s, 77, &back, &err);
  size_t rd = 0;
  std::vector<uint8_t> got(n, 0);
  if (opened) {
    while (rd < n) {
      const size_t k = in.read(got.data() + rd, n - rd);
      if (k == 0) break;
      rd += k;
    }
  }
  std::string ferr;
  const bool whole = opened && in.finish(&ferr);
  expect(!whole && rd != n, "atomic: a truncated record never reads as whole state (read " + std::to_string(rd) + " of " +
                                std::to_string(n) + ", finish: " + ferr + ")");
  expect(!s.has(77), "atomic: the unreadable record is dropped, the next turn of that sequence takes the cold path");

  // (c) a bit rot in the payload of an otherwise whole record: the CRC catches it
  if (!s.save(meta_of(88, sp::KvSpill::kSnapshot, 2, 8192), bytes.data(), n, &err)) {
    expect(false, "atomic: save of the rot test failed: " + err);
    return;
  }
  const std::string rot = dir + "/1-88.bin";
  {
    int fd = ::open(rot.c_str(), O_RDWR);
    if (fd < 0) {
      expect(false, "atomic: opening the record to rot a byte failed");
      return;
    }
    unsigned char one = 0xA5;
    ::pwrite(fd, &one, 1, static_cast<off_t>(sp::KvSpill::kHeaderBytes + 40));  // a payload byte, past the header
    ::close(fd);
  }
  sp::KvSpill::In bad;
  const bool opened_bad = bad.open(s, 88, &back, &err);
  std::vector<uint8_t> got2(n, 0);
  if (opened_bad) {
    size_t rd2 = 0;
    while (rd2 < n) {
      const size_t k = bad.read(got2.data() + rd2, n - rd2);
      if (k == 0) break;
      rd2 += k;
    }
  }
  std::string ferr2;
  expect(opened_bad && !bad.finish(&ferr2), "atomic: a rotted payload fails its checksum at finish() (" + ferr2 + ")");
  expect(!s.has(88), "atomic: the rotted record is dropped");

  // (d) a rewrite of the same key is atomic too: the reader sees either the old whole record or the new one
  const std::vector<uint8_t> v2 = make_payload(12, n);
  expect(s.save(meta_of(88, sp::KvSpill::kSnapshot, 2, 8192), v2.data(), n, &err), "atomic: the key is written again");
  sp::KvSpill::In again;
  if (again.open(s, 88, &back, &err)) {
    std::vector<uint8_t> g2(n, 0);
    size_t rd = 0;
    while (rd < n) {
      const size_t k = again.read(g2.data() + rd, n - rd);
      if (k == 0) break;
      rd += k;
    }
    expect(rd == n && std::memcmp(g2.data(), v2.data(), n) == 0 && again.finish(&err), "atomic: the rewritten record reads whole and identical");
  } else {
    expect(false, "atomic: the rewritten record does not open: " + err);
  }
}

// ---- 5. a store reopened on a directory it did not write (a server restart) ----
void test_restart(const std::string &dir) {
  const size_t n = 64u << 10;
  {
    sp::KvSpill s;
    std::string err;
    if (!s.open(dir, 3u << 20, &err)) {
      expect(false, "restart: open failed: " + err);
      return;
    }
    for (uint64_t k = 1; k <= 3; ++k) {
      const std::vector<uint8_t> b = make_payload(100 + k, n);
      if (!s.save(meta_of(k, sp::KvSpill::kSlotKv, static_cast<int>(k), static_cast<int64_t>(k) * 1024, 9, 8), b.data(), n, &err)) {
        expect(false, "restart: save of " + std::to_string(k) + " failed: " + err);
        return;
      }
    }
    // a stray .tmp of a write that was interrupted by the crash, and a file that is not a record at all
    std::ofstream(dir + "/1-555.bin.tmp.777", std::ios::binary) << "half a record";
    std::ofstream(dir + "/notes.txt", std::ios::binary) << "not ours";
  }
  sp::KvSpill s2;
  std::string err;
  expect(s2.open(dir, 3u << 20, &err), "restart: a store opened on the same directory reads it back (" + err + ")");
  expect(s2.stats().tmp_swept >= 1, "restart: the interrupted .tmp of the crash is removed");
  bool all = true;
  for (uint64_t k = 1; k <= 3; ++k) {
    if (!s2.has(k)) {
      all = false;
      break;
    }
    sp::KvSpill::Meta m;
    if (!s2.meta(k, &m) || m.pos != static_cast<int64_t>(k) * 1024 || m.slot != static_cast<int>(k)) all = false;
    sp::KvSpill::In in;
    sp::KvSpill::Meta back;
    if (!in.open(s2, k, &back, &err)) {
      all = false;
      break;
    }
    std::vector<uint8_t> got(n, 0), want = make_payload(100 + k, n);
    size_t rd = 0;
    while (rd < n) {
      const size_t kk = in.read(got.data() + rd, n - rd);
      if (kk == 0) break;
      rd += kk;
    }
    if (!(rd == n && std::memcmp(got.data(), want.data(), n) == 0 && in.finish(&err))) all = false;
  }
  expect(all, "restart: all three records are found and their payloads are byte-identical");
  expect(s2.stats().bytes == 3u * (64u << 10), "restart: the store's byte total is rebuilt from the directory");
  expect(!s2.has(555), "restart: the stray .tmp's key is not a record");
}

// ---- 6. the tier is a filesystem tier, not a shared-memory mapping ----
void test_no_shared_memory(const std::string &dir) {
  if (::access("/dev/shm", R_OK | W_OK | X_OK) != 0) {
    std::printf("[SKIP] /dev/shm is not accessible: the refusal of a shared-memory directory is not exercised\n");
    return;
  }
  sp::KvSpill shm;
  std::string err;
  const std::string path = "/dev/shm/kv-spill-gate-" + std::to_string(static_cast<long>(::getpid()));
  expect(!shm.open(path, 1u << 30, &err), "no /dev/shm: a spill directory under /dev/shm is refused (" + err + ")");
  expect(!shm.is_open(), "no /dev/shm: the store stays closed after the refusal");
  sp::KvSpill s;
  if (!s.open(dir, 0, &err)) {
    expect(false, "no /dev/shm: the store will not open on the gate's own directory: " + err);
    return;
  }
  const std::vector<uint8_t> b = make_payload(5, 4096);
  expect(s.save(meta_of(1, sp::KvSpill::kSnapshot, 0, 64), b.data(), b.size(), &err), "no /dev/shm: the store writes into the given directory");
  expect(regular(dir + "/1-1.bin"), "no /dev/shm: a record is a regular file in the given directory, not a mapping");
  // Nested non-existent /dev/shm subdir is also refused for being under /dev/shm (abspath walks ancestors before mkdirs).
  err.clear();
  expect(!shm.open(path + "/deep/nested", 1u << 30, &err) && err.find("/dev/shm") != std::string::npos,
         "no /dev/shm: nested non-existent path under /dev/shm is refused (" + err + ")");
  // Transient open failure (EACCES) must NOT erase or unlink a valid record.
  if (::geteuid() == 0) {
    std::printf("[SKIP] open EACCES test skipped when running as root\n");
  } else if (::chmod((dir + "/1-1.bin").c_str(), 0000) == 0) {
    sp::KvSpill::In in;
    err.clear();
    const bool opened = in.open(s, 1, nullptr, &err);
    expect(!opened, "open EACCES: open fails cleanly (" + err + ")");
    expect(s.has(1) && regular(dir + "/1-1.bin"), "open EACCES: record stays in catalog and on disk");
    ::chmod((dir + "/1-1.bin").c_str(), 0600);
    expect(in.open(s, 1, nullptr, &err), "open EACCES: record still opens once permissions recover");
    in.close();
  }
  // Stray backup file with trailing suffix (1-1.bin.bak) must NOT be parsed as record 1 or unlink 1-1.bin on sweep().
  {
    const std::string bak = dir + "/1-1.bin.bak";
    const int fd = ::open(bak.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) {
      std::vector<uint8_t> src(4096 + sp::KvSpill::kHeaderBytes);
      const int rfd = ::open((dir + "/1-1.bin").c_str(), O_RDONLY);
      if (rfd >= 0) {
        const ssize_t n = ::read(rfd, src.data(), src.size());
        if (n > 0) (void)::write(fd, src.data(), static_cast<size_t>(n));
        ::close(rfd);
      }
      ::close(fd);
    }
    s.close();
    sp::KvSpill s2;
    expect(s2.open(dir, 0, &err) && s2.has(1) && regular(dir + "/1-1.bin"),
           "sweep parse_name: stray 1-1.bin.bak does not alias or unlink 1-1.bin");
  }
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

}  // namespace

int main() {
  const std::string base = gate_dir("t");
  ::mkdir(base.c_str(), 0700);
  std::printf("== Tier-2 KV spill gate in %s ==\n", base.c_str());
  try {
    test_round_trip(base + "/a");
    test_chunked_image(base + "/b");
    test_cap(base + "/c");
    test_atomic(base + "/d");
    test_restart(base + "/e");
    test_no_shared_memory(base + "/f");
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
