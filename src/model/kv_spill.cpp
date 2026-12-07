// Xenithium · Tier-2 KV spillover (see include/xenithium/model/kv_spill.hpp).
//
// Plain POSIX file I/O: open / write / pwrite / read / fsync / rename / unlink, one record per file. Nothing is
// registered with a driver and nothing lives in /dev/shm (open() refuses such a directory): the payload is streamed
// through the caller's own buffer, so the tier costs no pinned memory beyond it, survives the server's restart, and
// every file stays a plain file another process can read.
//
// The write path is `<final>.tmp.<pid>` + fsync + rename: the rename is the commit point, so a reader either sees the
// whole record or none of it, and an interrupted write leaves a .tmp file that no lookup can reach and sweep() deletes.
// The read path checks the header's own CRC and the payload's CRC before finish() says the bytes are good; a truncated
// or corrupted record is dropped and reads as a miss, which is the engine's cold path (prefill from token 0).
#include "xenithium/model/kv_spill.hpp"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace xenithium::model {

namespace {
// The header's field offsets. A spill directory belongs to the host that wrote it, so the fields are that host's words.
constexpr size_t kOffMagic = 0, kOffVersion = 4, kOffKind = 6, kOffSlot = 8, kOffPos = 16, kOffBytes = 24, kOffAux = 32,
                 kOffCrc = 64,     // the payload's CRC
                 kOffHdrCrc = 68;  // the CRC of the header's first 68 bytes (the payload CRC field included)
template <class T>
void put(unsigned char *p, size_t off, T v) {
  std::memcpy(p + off, &v, sizeof(T));
}
template <class T>
T get(const unsigned char *p, size_t off) {
  T v;
  std::memcpy(&v, p + off, sizeof(T));
  return v;
}

// "<kind>-<key>.bin" from the two parts of a file name; false when the name is not a record's.
bool parse_name(const std::string &name, unsigned short &kind, unsigned long long &key) {
  if (name.empty() || name[0] < '0' || name[0] > '9') return false;
  const size_t dash = name.find('-');
  if (dash == std::string::npos || dash + 1 >= name.size() || name[dash + 1] < '0' || name[dash + 1] > '9') return false;
  unsigned long k = 0;
  int n = 0;
  if (std::sscanf(name.c_str(), "%lu-%llu.bin%n", &k, &key, &n) != 2) return false;
  if (static_cast<size_t>(n) != name.size() || k > 65535ul) return false;
  kind = static_cast<unsigned short>(k);
  return true;
}

bool is_under(const std::string &path, const std::string &root) {
  return path.size() >= root.size() && path.compare(0, root.size(), root) == 0 &&
         (path.size() == root.size() || path[root.size()] == '/');
}

// The absolute path of `p` with no trailing slash. realpath needs the path to exist, so walk up ancestors (falling
// back to "." for relative paths) until an existing directory resolves, then re-append the non-existent tail.
std::string abspath(const std::string &p) {
  char buf[4096];
  if (::realpath(p.c_str(), buf)) return std::string(buf);
  std::string cur = p;
  std::vector<std::string> tail;
  while (!cur.empty()) {
    while (cur.size() > 1 && cur.back() == '/') cur.pop_back();
    if (::realpath(cur.c_str(), buf)) {
      std::string res(buf);
      for (auto it = tail.rbegin(); it != tail.rend(); ++it) {
        if (res.empty() || res.back() != '/') res += '/';
        res += *it;
      }
      return res;
    }
    const size_t slash = cur.find_last_of('/');
    if (slash == std::string::npos) {
      tail.push_back(cur);
      cur = ".";
    } else if (slash == 0) {
      tail.push_back(cur.substr(1));
      cur = "/";
    } else {
      tail.push_back(cur.substr(slash + 1));
      cur = cur.substr(0, slash);
    }
  }
  return p;
}

int mkdirs(const std::string &p, std::string *err) {
  std::string built;
  for (size_t i = 0; i < p.size(); ++i) {
    built += p[i];
    if (p[i] != '/' || i == 0) continue;
    if (::mkdir(built.c_str(), 0700) != 0 && errno != EEXIST) {
      if (err) *err = "mkdir " + built + ": " + std::strerror(errno);
      return -1;
    }
  }
  if (::mkdir(p.c_str(), 0700) != 0 && errno != EEXIST) {  // the last element: the loop above made the intermediate ones only
    if (err) *err = "mkdir " + p + ": " + std::strerror(errno);
    return -1;
  }
  struct stat sb;
  if (::stat(p.c_str(), &sb) != 0) {
    if (err) *err = "stat " + p + ": " + std::strerror(errno);
    return -1;
  }
  if (!S_ISDIR(sb.st_mode)) {
    if (err) *err = p + " is not a directory";
    return -1;
  }
  return 0;
}

bool read_all(int fd, unsigned char *p, size_t n) {  // loop over short reads
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(fd, p + got, n - got);
    if (r == 0) return false;
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    got += static_cast<size_t>(r);
  }
  return true;
}
bool write_all(int fd, const unsigned char *p, size_t n) {
  size_t done = 0;
  while (done < n) {
    const ssize_t w = ::write(fd, p + done, n - done);
    if (w == 0) return false;
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(w);
  }
  return true;
}
}  // namespace

namespace {
// The IEEE 802.3 polynomial, reflected: t[0] is the bytewise table, t[k][i] = the CRC of byte i followed by k zero bytes
// (slice-by-8). Built once, thread-safely (a function-local static: the engine thread and a KvSpillWriter thread both
// fold CRCs; c135x's `static bool init` table was a race between them).
struct CrcTables {
  uint32_t t[8][256];
  CrcTables() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[0][i] = c;
    }
    for (int k = 1; k < 8; ++k)
      for (uint32_t i = 0; i < 256; ++i) t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFF];
  }
};
const CrcTables &crc_tables() {
  static const CrcTables tabs;
  return tabs;
}
}  // namespace

uint32_t KvSpill::crc32_bytewise(uint32_t crc, const void *data, size_t bytes) {
  const uint32_t *tab = crc_tables().t[0];
  const unsigned char *p = static_cast<const unsigned char *>(data);
  uint32_t r = crc;
  for (size_t i = 0; i < bytes; ++i) r = tab[(r ^ p[i]) & 0xFF] ^ (r >> 8);
  return r;
}

uint32_t KvSpill::crc32(uint32_t crc, const void *data, size_t bytes) {
  // A raw accumulation (no pre/post inversion): crc32(crc32(0, a, n), b, m) == crc32(0, a ++ b, n + m), which is what
  // lets a GiB-scale payload be folded chunk by chunk through a small buffer.
  // c137x: eight bytes a step (the bytewise loop ran ~0.5 GB/s: ~10 s of a 5.8 GB image's 27.6 s on the engine thread).
  // The word loads below are little-endian; any other host takes the bytewise loop (the same value either way).
  if constexpr (std::endian::native != std::endian::little) return crc32_bytewise(crc, data, bytes);
  const CrcTables &T = crc_tables();
  const unsigned char *p = static_cast<const unsigned char *>(data);
  uint32_t r = crc;
  while (bytes >= 8) {
    uint32_t lo, hi;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 4);
    lo ^= r;
    r = T.t[7][lo & 0xFF] ^ T.t[6][(lo >> 8) & 0xFF] ^ T.t[5][(lo >> 16) & 0xFF] ^ T.t[4][lo >> 24] ^ T.t[3][hi & 0xFF] ^
        T.t[2][(hi >> 8) & 0xFF] ^ T.t[1][(hi >> 16) & 0xFF] ^ T.t[0][hi >> 24];
    p += 8;
    bytes -= 8;
  }
  for (size_t i = 0; i < bytes; ++i) r = T.t[0][(r ^ p[i]) & 0xFF] ^ (r >> 8);
  return r;
}

bool KvSpill::open(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  if (dir.empty()) {
    if (err) *err = "the spill directory is empty";
    return false;
  }
  const std::string abs = abspath(dir);
  if (is_under(abs, "/dev/shm")) {  // this tier is a filesystem tier, not a shared-memory mapping the driver pins
    if (err) *err = "the spill directory " + abs + " is under /dev/shm: Tier-2 spill is a plain file store";
    return false;
  }
  if (mkdirs(abs, err) != 0) return false;
  close();  // c138x: a reopen starts from the new directory's records (max_key_ stays: keys are never handed out twice)
  dir_ = abs;
  cap_ = cap_bytes;  // 0 = uncapped
  open_.store(true, std::memory_order_release);
  std::string swe;
  sweep(&swe);  // the directory is the truth: an interrupted .tmp goes, an unreadable record goes, the cap is applied
  return true;
}

void KvSpill::close() {
  open_.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lk(mu_);
  cat_.clear();
  st_.bytes = 0;
}

std::string KvSpill::path_of(const Meta &m) const {
  char name[128];
  std::snprintf(name, sizeof name, "/%u-%llu.bin", static_cast<unsigned>(m.kind), static_cast<unsigned long long>(m.key));
  return dir_ + name;
}

bool KvSpill::path_of_key(uint64_t key, std::string *p) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cat_.find(key);
  if (it == cat_.end()) return false;
  *p = path_of(it->second.m);
  return true;
}

// ---- writing one record ----

bool KvSpill::save(const Meta &m, const void *data, size_t bytes, std::string *err) {
  Out out;
  if (!out.open(*this, m, err)) return false;
  if (!out.write(data, bytes)) {
    if (err) *err = "writing the spilled payload of record " + std::to_string(m.key) + ": " + std::strerror(errno);
    out.close();
    return false;
  }
  return out.finish(err);
}

bool KvSpill::Out::open(class KvSpill &s, const Meta &m, std::string *err) {
  close();
  if (!s.is_open()) {
    if (err) *err = "the spill store is not open";
    return false;
  }
  sp_ = &s;
  m_ = m;
  m_.bytes = 0;
  off_ = 0;
  crc_ = 0;
  final_ = s.path_of(m);
  // c138x: a sequence after the pid. With the commit on its own thread, two writes of one key can be in flight at once
  // (the second being written while the first waits for its fsync), and a shared `.tmp.<pid>` was truncated under the
  // first by the second's open. sweep() removes any name with ".tmp." in it, so old and new names are swept alike.
  static std::atomic<uint64_t> tmp_seq{0};
  tmp_ = final_ + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(tmp_seq.fetch_add(1) + 1);
  fd_ = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd_ < 0) {
    if (err) *err = "open " + tmp_ + ": " + std::strerror(errno);
    sp_ = nullptr;
    return false;
  }
  const std::vector<unsigned char> head(KvSpill::kHeaderBytes, 0);  // its real content goes at finish()
  if (!write_all(fd_, head.data(), head.size())) {
    if (err) *err = "write " + tmp_ + ": " + std::strerror(errno);
    close();
    return false;
  }
  return true;
}

bool KvSpill::Out::write(const void *data, size_t bytes) {
  if (fd_ < 0 || (bytes != 0 && data == nullptr)) return false;
  if (!write_all(fd_, static_cast<const unsigned char *>(data), bytes)) return false;
  crc_ = KvSpill::crc32(crc_, data, bytes);
  off_ += bytes;
  return true;
}

bool KvSpill::Out::finish(std::string *err, const std::atomic<bool> *abandon) {
  if (fd_ < 0) {
    if (err) *err = "no spill write in progress";
    return false;
  }
  // c138x: a KV image whose snapshot record is already gone (the cap took it while this one was written, or its write
  // failed) resumes nothing: it is not committed (and its fsync is not paid for). Checked again at the catalog insert,
  // with the abandon flag (a record the engine dropped meanwhile).
  if ((m_.companion != 0 && !sp_->has(m_.companion)) || (abandon && abandon->load(std::memory_order_acquire))) {
    if (err) *err = "record " + std::to_string(m_.key) + (abandon && abandon->load() ? " was dropped" : "'s companion record " + std::to_string(m_.companion) + " is gone");
    close();
    return false;
  }
  unsigned char head[KvSpill::kHeaderBytes] = {};
  put(head, kOffMagic, KvSpill::kMagic);
  put(head, kOffVersion, KvSpill::kVersion);
  put(head, kOffKind, m_.kind);
  put(head, kOffSlot, m_.slot);
  put(head, kOffPos, m_.pos);
  put(head, kOffBytes, off_);
  for (int i = 0; i < 4; ++i) put(head, kOffAux + 8 * static_cast<size_t>(i), m_.aux[i]);
  put(head, kOffCrc, crc_);
  put(head, kOffHdrCrc, KvSpill::crc32(0, head, kOffHdrCrc));
  if (::pwrite(fd_, head, sizeof head, 0) != static_cast<ssize_t>(sizeof head)) {
    if (err) *err = "pwrite the header of " + tmp_ + ": " + std::strerror(errno);
    close();
    return false;
  }
  if (::fsync(fd_) != 0) {  // the bytes are on the media before the rename: the rename is the commit point
    if (err) *err = "fsync " + tmp_ + ": " + std::strerror(errno);
    close();
    return false;
  }
  struct stat my_sb{};
  const bool have_ino = ::fstat(fd_, &my_sb) == 0;
  if (::close(fd_) != 0) {
    fd_ = -1;
    if (err) *err = "close " + tmp_ + ": " + std::strerror(errno);
    ::unlink(tmp_.c_str());  // c138x: was left behind (close() only unlinks while it holds the fd)
    return false;
  }
  fd_ = -1;
  if (abandon && abandon->load(std::memory_order_acquire)) {  // dropped while flushing: unlink .tmp without touching final_
    ::unlink(tmp_.c_str());
    if (err) *err = "record " + std::to_string(m_.key) + " was dropped";
    sp_ = nullptr;
    return false;
  }
  if (::rename(tmp_.c_str(), final_.c_str()) != 0) {
    if (err) *err = "rename " + tmp_ + " -> " + final_ + ": " + std::strerror(errno);
    ::unlink(tmp_.c_str());
    return false;
  }
  // The rename made the record visible; syncing the directory makes that visibility survive a crash. Without it the
  // filesystem may come back with the bytes and no name (or the old .tmp name), which reads as a miss forever. Opened
  // here instead of held open for the store's life: one open per record is nothing beside the GiB-scale write it
  // follows, and a cached fd would need a destructor to close it (KvSpill has none, and open() is its only setup).
  const int dfd = ::open(sp_->dir().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  const bool synced = dfd >= 0 && ::fsync(dfd) == 0;
  if (dfd >= 0) ::close(dfd);
  m_.bytes = off_;
  std::vector<std::string> gone;  // the cap's victims: unlinked after the lock is let go (a GiB file's unlink takes a while)
  bool orphan = false, dropped = false;
  {
    std::lock_guard<std::mutex> lk(sp_->mu_);
    if (synced) ++sp_->st_.dir_syncs;
    else ++sp_->st_.dir_sync_failures;  // the record stands (the rename happened); only its durability is not guaranteed
    orphan = m_.companion != 0 && sp_->cat_.count(m_.companion) == 0;  // its partner left while it was synced
    dropped = abandon && abandon->load(std::memory_order_acquire);    // the engine dropped it while it was synced
    orphan = orphan || dropped;  // either way it does not enter the catalog, and the cap evicts nothing for it
    const auto prev = sp_->cat_.find(m_.key);
    if (orphan) {
      // Only erase/unlink final_ if final_ on disk is still the file this Out renamed into place (never clobber a
      // newer commit of either another kind or the same kind that already replaced final_).
      struct stat cur_sb{};
      const bool mine_on_disk =
          !have_ino || (::stat(final_.c_str(), &cur_sb) == 0 && cur_sb.st_dev == my_sb.st_dev && cur_sb.st_ino == my_sb.st_ino);
      if (mine_on_disk) {
        if (prev != sp_->cat_.end() && prev->second.m.kind == m_.kind) {
          sp_->note_bytes(-static_cast<int64_t>(prev->second.m.bytes));
          sp_->cat_.erase(prev);
        }
        gone.push_back(final_);
      }
    } else {
      if (prev != sp_->cat_.end()) {
        sp_->note_bytes(-static_cast<int64_t>(prev->second.m.bytes));
        // c138x: the rename replaced the old file only when it had the same name; one of another kind (`1-K.bin` under
        // `2-K.bin`) would stay on disk outside the catalog and come back as phantom bytes at the next sweep.
        if (prev->second.m.kind != m_.kind) gone.push_back(sp_->path_of(prev->second.m));
        sp_->cat_.erase(prev);
      }
      sp_->max_key_ = std::max(sp_->max_key_, m_.key);
      sp_->note_bytes(static_cast<int64_t>(off_));
      sp_->st_.saves++;
      sp_->cat_[m_.key] = Entry{m_, ++sp_->seq_};
      sp_->cap_victims_locked(m_.key, &gone);
    }
  }
  for (const std::string &p : gone) ::unlink(p.c_str());
  if (orphan && err)
    *err = "record " + std::to_string(m_.key) + (dropped ? " was dropped" : "'s companion record " + std::to_string(m_.companion) + " is gone");
  sp_ = nullptr;
  return !orphan;
}

void KvSpill::Out::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
    if (!tmp_.empty()) ::unlink(tmp_.c_str());  // an unfinished write leaves nothing a reader could mistake for a record
  }
  sp_ = nullptr;
}

// ---- reading one record ----

bool KvSpill::In::open(class KvSpill &s, uint64_t key, Meta *m, std::string *err) {
  close();
  if (!s.is_open()) {
    if (err) *err = "the spill store is not open";
    return false;
  }
  Meta known;
  if (!s.meta(key, &known)) {
    s.count(&Stats::misses);
    if (err) *err = "no spilled record " + std::to_string(key);
    return false;
  }
  const std::string path = s.path_of(known);
  fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) {
    const int en = errno;
    s.count(&Stats::misses);
    if (err) *err = "open " + path + ": " + std::strerror(en);
    if (en == ENOENT || en == ENOTDIR) s.forget(key, nullptr);  // already gone; never unlink valid files on transient EMFILE/EACCES/EIO
    return false;
  }
  unsigned char head[KvSpill::kHeaderBytes];
  if (!read_all(fd_, head, sizeof head)) {
    s.count(&Stats::crc_failures);
    if (err) *err = "a short header in " + path;
    close();
    s.erase(key);
    return false;
  }
  if (get<uint32_t>(head, kOffMagic) != KvSpill::kMagic || get<uint16_t>(head, kOffVersion) != KvSpill::kVersion ||
      get<uint32_t>(head, kOffHdrCrc) != KvSpill::crc32(0, head, kOffHdrCrc)) {
    s.count(&Stats::crc_failures);
    if (err) *err = "not a whole spill record: " + path;
    close();
    s.erase(key);
    return false;
  }
  m_ = known;
  m_.kind = get<uint16_t>(head, kOffKind);
  m_.slot = get<int32_t>(head, kOffSlot);
  m_.pos = get<int64_t>(head, kOffPos);
  m_.bytes = get<uint64_t>(head, kOffBytes);
  for (int i = 0; i < 4; ++i) m_.aux[i] = get<int64_t>(head, kOffAux + 8 * static_cast<size_t>(i));
  want_ = get<uint32_t>(head, kOffCrc);  // the payload's CRC: finish() compares it against what read() folds
  fold_ = 0;
  short_read_ = false;
  off_ = 0;
  sp_ = &s;
  path_ = path;
  if (m) *m = m_;
  return true;
}

size_t KvSpill::In::read(void *data, size_t bytes) {
  if (fd_ < 0 || short_read_) return 0;
  const uint64_t n = std::min<uint64_t>(bytes, m_.bytes - off_);
  if (n == 0) return 0;
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(fd_, static_cast<char *>(data) + got, n - got);
    if (r == 0) {
      short_read_ = true;  // the file ends before the payload its header claims
      break;
    }
    if (r < 0) {
      if (errno == EINTR) continue;
      short_read_ = true;
      break;
    }
    got += static_cast<size_t>(r);
  }
  fold_ = KvSpill::crc32(fold_, data, got);
  off_ += got;
  return got;
}

bool KvSpill::In::finish(std::string *err) {
  if (fd_ < 0) {
    if (err) *err = "no spill read in progress";
    return false;
  }
  const bool whole = off_ == m_.bytes && !short_read_;
  const bool same = fold_ == want_;
  auto *store = sp_;  // close() drops the reference, so keep it for the accounting below
  close();
  if (!whole) {
    store->count(&Stats::crc_failures);
    if (err) *err = "a short payload in " + path_ + ": " + std::to_string(off_) + " of " + std::to_string(m_.bytes);
    store->erase(m_.key);
    return false;
  }
  if (!same) {
    store->count(&Stats::crc_failures);
    if (err) *err = "the payload of " + path_ + " is not byte-identical to what was written";
    store->erase(m_.key);
    return false;
  }
  store->count(&Stats::loads);
  return true;
}

void KvSpill::In::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  sp_ = nullptr;
}

bool KvSpill::has(uint64_t key) const {
  std::lock_guard<std::mutex> lk(mu_);
  return cat_.count(key) != 0;
}

bool KvSpill::meta(uint64_t key, Meta *m) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cat_.find(key);
  if (it == cat_.end()) return false;
  if (m) *m = it->second.m;
  return true;
}

bool KvSpill::forget(uint64_t key, std::string *path) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cat_.find(key);
  if (it == cat_.end()) return false;
  if (path) *path = path_of(it->second.m);
  note_bytes(-static_cast<int64_t>(it->second.m.bytes));
  cat_.erase(it);
  return true;
}

bool KvSpill::erase(uint64_t key) {
  std::string p;
  if (!forget(key, &p)) return false;
  return ::unlink(p.c_str()) == 0;  // keys are never reused (next_key()), so no record can take this name between the two
}

void KvSpill::cap_victims_locked(uint64_t keep_key, std::vector<std::string> *gone) {
  if (cap_ == 0) return;
  // c138x: a KV image and its snapshot are one resume (c137x evicted a session's small, older snapshot record and kept
  // its multi-GiB image, which a resume then read whole before finding the snapshot gone). They stay or go together,
  // and the record just written keeps its partner.
  uint64_t keep_partner = 0;
  if (const auto it = cat_.find(keep_key); it != cat_.end()) keep_partner = it->second.m.companion;
  const auto kept = [&](uint64_t k, const Entry &e) {
    return k == keep_key || (keep_partner != 0 && k == keep_partner) || (keep_key != 0 && e.m.companion == keep_key);
  };
  const auto evict = [&](std::unordered_map<uint64_t, Entry>::iterator it) {
    gone->push_back(path_of(it->second.m));
    note_bytes(-static_cast<int64_t>(it->second.m.bytes));
    ++st_.evictions;
    return cat_.erase(it);
  };
  while (st_.bytes > cap_) {
    auto victim = cat_.end();
    for (auto it = cat_.begin(); it != cat_.end(); ++it) {
      if (kept(it->first, it->second)) continue;
      if (victim == cat_.end() || it->second.seq < victim->second.seq) victim = it;
    }
    if (victim == cat_.end()) break;  // nothing but the record just written (and its partner): the cap is below one resume
    const uint64_t vkey = victim->first, vpartner = victim->second.m.companion;
    evict(victim);
    if (vpartner != 0)
      if (const auto p = cat_.find(vpartner); p != cat_.end() && !kept(p->first, p->second)) evict(p);
    for (auto it = cat_.begin(); it != cat_.end();) {  // the records that belong to the victim
      if (it->second.m.companion == vkey && !kept(it->first, it->second)) it = evict(it);
      else ++it;
    }
  }
}

int KvSpill::enforce_cap(uint64_t keep_key) {
  std::vector<std::string> gone;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cap_victims_locked(keep_key, &gone);
  }
  int dropped = 0;
  for (const std::string &p : gone)
    if (::unlink(p.c_str()) == 0) ++dropped;
  return dropped;
}

void KvSpill::sweep(std::string *err) {
  if (!open_) {
    if (err) *err = "the spill store is not open";
    return;
  }
  DIR *d = ::opendir(dir_.c_str());
  if (!d) {
    if (err) *err = "opendir " + dir_ + ": " + std::strerror(errno);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    cat_.clear();
    st_.bytes = 0;
  }
  std::vector<std::pair<int64_t, Meta>> found;  // (mtime in ns, meta): the cap's order, oldest written first
  while (struct dirent *de = ::readdir(d)) {
    const std::string name = de->d_name;
    const std::string path = dir_ + "/" + name;
    struct stat sb;
    if (::stat(path.c_str(), &sb) != 0 || !S_ISREG(sb.st_mode)) continue;
    if (name.find(".tmp.") != std::string::npos) {  // an interrupted write: no reader can reach it, and it is garbage
      if (::unlink(path.c_str()) == 0) count(&Stats::tmp_swept);
      continue;
    }
    unsigned short kind = 0;
    unsigned long long key = 0;
    if (!parse_name(name, kind, key)) continue;  // not a record's file name
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) continue;
    unsigned char head[KvSpill::kHeaderBytes];
    const bool ok = read_all(fd, head, sizeof head) && get<uint32_t>(head, kOffMagic) == kMagic &&
                    get<uint16_t>(head, kOffVersion) == kVersion &&
                    get<uint16_t>(head, kOffKind) == kind &&
                    get<uint32_t>(head, kOffHdrCrc) == crc32(0, head, kOffHdrCrc) &&
                    get<uint64_t>(head, kOffBytes) + kHeaderBytes <= static_cast<uint64_t>(sb.st_size);
    ::close(fd);
    if (!ok) {  // not a whole record of this version: dropped; the engine's cold path covers the sequence
      count(&Stats::crc_failures);
      ::unlink(path.c_str());
      continue;
    }
    Meta m;
    m.key = key;
    m.kind = kind;
    m.slot = get<int32_t>(head, kOffSlot);
    m.pos = get<int64_t>(head, kOffPos);
    m.bytes = get<uint64_t>(head, kOffBytes);
    for (int i = 0; i < 4; ++i) m.aux[i] = get<int64_t>(head, kOffAux + 8 * static_cast<size_t>(i));
    // c138x: nanoseconds (records written in the same second sorted at random before), the key breaking a tie
    found.emplace_back(static_cast<int64_t>(sb.st_mtim.tv_sec) * 1000000000 + static_cast<int64_t>(sb.st_mtim.tv_nsec), m);
  }
  ::closedir(d);
  std::sort(found.begin(), found.end(), [](const auto &a, const auto &b) {
    if (a.first != b.first) return a.first < b.first;
    if (a.second.key != b.second.key) return a.second.key < b.second.key;
    return a.second.kind < b.second.kind;
  });
  std::vector<std::string> dup;  // c138x: an older file of a key a newer file also has (another kind): it goes
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto &f : found) {
      max_key_ = std::max(max_key_, f.second.key);  // next_key() starts above every key on disk
      if (const auto prev = cat_.find(f.second.key); prev != cat_.end()) {
        const std::string pp = path_of(prev->second.m);
        if (pp != path_of(f.second)) dup.push_back(pp);
        note_bytes(-static_cast<int64_t>(prev->second.m.bytes));
        cat_.erase(prev);
      }
      cat_[f.second.key] = Entry{f.second, ++seq_};  // ascending seq: the cap evicts the oldest of these first
      note_bytes(static_cast<int64_t>(f.second.bytes));
    }
  }
  for (const std::string &p : dup) ::unlink(p.c_str());
  enforce_cap(0);
}

// ---- c137x: KvSpillWriter (XEN_SPILL_ASYNC=1); c138x: a data thread and a commit thread ---------------------------

bool KvSpillWriter::start(KvSpill &store, std::vector<void *> chunks, size_t chunk_bytes) {
  if (running() || !store.is_open() || chunks.size() < 2 || chunk_bytes == 0) return false;
  for (void *c : chunks)
    if (!c) return false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    store_ = &store;
    chunk_bytes_ = chunk_bytes;
    nchunks_ = chunks.size();
    free_.clear();
    for (void *c : chunks) free_.push_back(static_cast<unsigned char *>(c));
    ops_.clear();
    commits_.clear();
    pending_.clear();
    cancel_upto_.clear();
    committing_key_ = committing_seq_ = 0;
    stop_data_ = stop_commit_ = hold_ = false;
  }
  failed_key_.store(0, std::memory_order_release);
  failed_seq_.store(0, std::memory_order_release);
  commit_abandon_.store(false, std::memory_order_release);
  open_key_ = open_seq_ = 0;
  part_ = nullptr;
  part_fill_ = 0;
  running_.store(true, std::memory_order_release);
  try {
    commit_th_ = std::thread([this] { run_commit(); });
    data_th_ = std::thread([this] { run_data(); });
  } catch (...) {  // c138x review 2: no thread (EAGAIN): not running, nothing half started (stop() joins what did start)
    stop();
    return false;
  }
  return true;
}

void KvSpillWriter::stop() {
  if (!running()) return;
  abort();  // a record the engine never ended goes (and put_bytes' half-filled chunk with it)
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_data_ = true;
  }
  cv_op_.notify_all();
  if (data_th_.joinable()) data_th_.join();  // every queued op handled: every record handed to the commit thread
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_commit_ = true;
  }
  cv_commit_.notify_all();
  if (commit_th_.joinable()) commit_th_.join();  // every handed record committed or dropped, every unlink done
  running_.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lk(mu_);
  pending_.clear();
  cancel_upto_.clear();
  cv_done_.notify_all();
}

void KvSpillWriter::push(Op op) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    ops_.push_back(std::move(op));
  }
  cv_op_.notify_one();
}

void KvSpillWriter::push_commit(Commit c) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    commits_.push_back(std::move(c));
  }
  cv_commit_.notify_one();
}

bool KvSpillWriter::begin(const KvSpill::Meta &m) {
  // c138x: key 0 is "no record" to end() / abort(), so a record begun under it could never settle and drain() would
  // wait for ever; and without the threads nothing would settle it either.
  if (!running() || m.key == 0) return false;
  abort();  // one record at a time: an unended one is dropped, never interleaved
  uint64_t seq = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++pending_[m.key];
    seq = ++begin_seq_;
  }
  uint64_t was = m.key;  // review 3: an earlier failure of this key is not this record's
  failed_key_.compare_exchange_strong(was, 0, std::memory_order_acq_rel);
  open_key_ = m.key;
  open_seq_ = seq;
  Op op;
  op.kind = Op::kBegin;
  op.m = m;
  op.seq = seq;
  push(op);
  return true;
}

unsigned char *KvSpillWriter::take(double *wait_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  if (free_.empty()) {
    const auto t0 = std::chrono::steady_clock::now();
    cv_free_.wait(lk, [&] { return !free_.empty(); });  // the data thread frees a chunk after each write
    if (wait_ms) *wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  unsigned char *c = free_.back();
  free_.pop_back();
  return c;
}

void KvSpillWriter::give_back(unsigned char *chunk) {
  if (!chunk) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    free_.push_back(chunk);
  }
  cv_free_.notify_one();
}

void KvSpillWriter::flush_part() {
  if (!part_) return;
  unsigned char *c = part_;
  const size_t n = part_fill_;
  part_ = nullptr;
  part_fill_ = 0;
  if (n == 0 || open_key_ == 0) {
    give_back(c);
    return;
  }
  Op op;
  op.kind = Op::kData;
  op.p = c;
  op.n = n;
  push(op);
}

void KvSpillWriter::put(unsigned char *chunk, size_t bytes) {
  if (open_key_ == 0) {  // no record open: nothing to write it to
    give_back(chunk);
    return;
  }
  flush_part();  // put_bytes' bytes come first: the payload stays in the order it was given
  Op op;
  op.kind = Op::kData;
  op.p = chunk;
  op.n = bytes;
  push(op);
}

void KvSpillWriter::put_bytes(const void *data, size_t bytes, double *wait_ms) {
  if (open_key_ == 0) return;
  const unsigned char *src = static_cast<const unsigned char *>(data);
  while (bytes > 0) {
    if (!part_) {
      part_ = take(wait_ms);
      part_fill_ = 0;
    }
    const size_t n = std::min(bytes, chunk_bytes_ - part_fill_);
    std::memcpy(part_ + part_fill_, src, n);
    part_fill_ += n;
    src += n;
    bytes -= n;
    if (part_fill_ == chunk_bytes_) flush_part();
  }
}

void KvSpillWriter::end() {
  if (open_key_ == 0) return;
  flush_part();
  Op op;
  op.kind = Op::kEnd;
  op.m.key = open_key_;
  op.seq = open_seq_;
  open_key_ = open_seq_ = 0;
  push(op);
}

void KvSpillWriter::abort() {
  if (part_) {
    give_back(part_);
    part_ = nullptr;
    part_fill_ = 0;
  }
  if (open_key_ == 0) return;
  Op op;
  op.kind = Op::kAbort;
  op.m.key = open_key_;
  op.seq = open_seq_;
  // c138x review 2: an abort that is not the answer to a write failure (the snapshot is gone, an exception, a stop, a
  // begin over an open record) cancels the record, so the data thread hands its queued chunks back unwritten instead of
  // writing up to the whole staging of a record that will be deleted. (A failed record is already not being written.)
  if (failed_seq_.load(std::memory_order_acquire) != open_seq_) {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t &upto = cancel_upto_[open_key_];
    upto = std::max(upto, open_seq_);
  }
  open_key_ = open_seq_ = 0;
  push(op);
}

void KvSpillWriter::drop(uint64_t key) {
  if (key == 0 || !running()) return;
  if (key == open_key_) abort();  // still being staged (the engine drops what it ended; this is the safe answer anyway)
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_.count(key) != 0) {  // the writer drops it: chunks handed back unwritten, never committed
      uint64_t &upto = cancel_upto_[key];  // every record of the key begun so far (not one begun after this drop)
      upto = std::max(upto, begin_seq_);
      // c138x review 2: in its commit right now: it does not enter the catalog, so the cap evicts nothing for it
      if (committing_key_ == key && committing_seq_ <= upto) commit_abandon_.store(true, std::memory_order_release);
      return;
    }
  }
  // Settled: a committed record leaves the catalog now (the cap's room is back at once) and its file is unlinked on the
  // commit thread. Its settle already put it in the catalog, so nothing can add it after this.
  Commit c;
  if (!store_->forget(key, &c.unlink)) return;
  push_commit(std::move(c));
}

bool KvSpillWriter::pending(uint64_t key) const {
  std::lock_guard<std::mutex> lk(mu_);
  return pending_.count(key) != 0;
}

void KvSpillWriter::wait(uint64_t key) const {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&] { return pending_.count(key) == 0; });
}

void KvSpillWriter::drain() const {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&] { return pending_.empty(); });
}

void KvSpillWriter::hold_commits(bool on) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    hold_ = on;
  }
  cv_commit_.notify_all();
}

void KvSpillWriter::settle(uint64_t key, uint64_t seq, bool committed, bool cancelled, double write_ms, double commit_ms, uint64_t bytes) {
  while (true) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      cancelled = cancelled || cancelled_locked(key, seq);
      if (!(committed && cancelled)) {  // the record leaves pending: committed, or dropped
        if (const auto it = pending_.find(key); it != pending_.end() && --it->second == 0) {
          pending_.erase(it);
          cancel_upto_.erase(key);
        }
        if (committed) {
          st_.records++;
          st_.bytes += bytes;
        } else if (cancelled) {
          st_.cancelled++;
        } else {
          st_.failed++;
        }
        st_.write_ms += write_ms;
        st_.commit_ms += commit_ms;
        st_.max_commit_ms = std::max(st_.max_commit_ms, commit_ms);
        cv_done_.notify_all();
        return;
      }
    }
    // The engine dropped it while its commit ran: it goes now, from this thread, before anyone can see it settled.
    store_->erase(key);
    committed = false;
  }
}

void KvSpillWriter::run_data() {
  using clk = std::chrono::steady_clock;
  std::unique_ptr<KvSpill::Out> out;
  uint64_t key = 0, seq = 0, companion = 0;  // the record the data thread has open (key, its begin(), its partner)
  bool ok = false;
  double wms = 0;
  uint64_t bytes = 0;
  const auto hand_off = [&](bool whole) {  // the record to the commit thread: to commit (whole and written) or to drop
    Commit c;
    c.out = std::move(out);
    c.key = key;
    c.seq = seq;
    c.companion = companion;
    c.ok = whole && ok;
    c.write_ms = wms;
    c.bytes = bytes;
    push_commit(std::move(c));
    key = seq = companion = 0;
    ok = false;
  };
  while (true) {
    Op op;
    bool cancelled = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_op_.wait(lk, [&] { return stop_data_ || !ops_.empty(); });
      if (ops_.empty()) break;  // stop and drained
      op = std::move(ops_.front());
      ops_.pop_front();
      const bool b = op.kind == Op::kBegin;
      const uint64_t k = b ? op.m.key : key, sq = b ? op.seq : seq;
      cancelled = k != 0 && cancelled_locked(k, sq);
    }
    switch (op.kind) {
      case Op::kBegin: {
        if (key != 0) hand_off(false);  // a record with no end (not expected: begin() aborts first): it goes
        key = op.m.key;
        seq = op.seq;
        companion = op.m.companion;
        wms = 0;
        bytes = 0;
        out = std::make_unique<KvSpill::Out>();
        if (cancelled) {  // dropped before it was opened: nothing to write
          ok = false;
          break;
        }
        std::string e;
        ok = out->open(*store_, op.m, &e);
        if (!ok) {
          std::fprintf(stderr, "spill writer: record %llu not opened: %s\n", static_cast<unsigned long long>(key), e.c_str());
          failed_seq_.store(seq, std::memory_order_release);  // the engine stops copying it (failed())
          failed_key_.store(key, std::memory_order_release);
        }
        break;
      }
      case Op::kData: {
        if (ok && !cancelled) {
          const auto t0 = clk::now();
          ok = out->write(op.p, op.n);
          const int en = errno;
          wms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
          bytes += op.n;
          if (!ok) {  // a full disk, an I/O error: the rest of the record is not written, and the engine is told
            std::fprintf(stderr, "spill writer: record %llu: a write failed: %s\n", static_cast<unsigned long long>(key), std::strerror(en));
            failed_seq_.store(seq, std::memory_order_release);
            failed_key_.store(key, std::memory_order_release);
          }
        }
        {
          std::lock_guard<std::mutex> lk(mu_);
          free_.push_back(op.p);
          if (ok && !cancelled) st_.chunks++;
        }
        cv_free_.notify_one();
        break;
      }
      case Op::kEnd:
        if (key != 0 && op.seq == seq) hand_off(!cancelled);  // (not the open record: an abort already handed it off)
        break;
      case Op::kAbort:
        if (key != 0 && op.seq == seq) hand_off(false);
        break;
    }
  }
  if (key != 0) hand_off(false);  // stopped inside a record: it goes
}

void KvSpillWriter::run_commit() {
  using clk = std::chrono::steady_clock;
  while (true) {
    Commit c;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_commit_.wait(lk, [&] { return stop_commit_ || (!hold_ && !commits_.empty()); });  // (stop overrides a hold)
      if (commits_.empty()) break;  // stop and drained
      c = std::move(commits_.front());
      commits_.pop_front();
    }
    if (!c.unlink.empty()) {  // a committed record the engine dropped (KvSpillWriter::drop)
      ::unlink(c.unlink.c_str());
      std::lock_guard<std::mutex> lk(mu_);
      st_.unlinks++;
      continue;
    }
    bool cancelled = false;
    const bool try_commit = c.ok && c.out;
    {
      std::lock_guard<std::mutex> lk(mu_);
      cancelled = cancelled_locked(c.key, c.seq);
      if (try_commit && !cancelled) {  // drop() may flag it while finish() runs (commit_abandon_)
        committing_key_ = c.key;
        committing_seq_ = c.seq;
        commit_abandon_.store(false, std::memory_order_release);
      }
    }
    const auto t0 = clk::now();
    bool committed = false;
    if (try_commit && !cancelled) {
      std::string e;
      committed = c.out->finish(&e, &commit_abandon_);
      if (!committed && !commit_abandon_.load(std::memory_order_acquire))
        std::fprintf(stderr, "spill writer: record %llu did not commit: %s\n", static_cast<unsigned long long>(c.key), e.c_str());
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      committing_key_ = committing_seq_ = 0;
      cancelled = cancelled || cancelled_locked(c.key, c.seq);
    }
    if (c.out) c.out->close();  // the .tmp of a record that did not commit goes here, off the data thread
    if (!committed) {
      // c138x: nothing stays readable under a key whose write did not commit (c137x left an older record of a reused
      // key in the catalog after the new write failed, and a resume read the other session's state).
      store_->erase(c.key);
      // c138x review 2: a KV image that failed on its own (a full disk after spill_kv returned) takes its snapshot
      // record with it: the snapshot resumes nothing alone. (A cancelled one: the engine drops both itself.)
      if (!cancelled && c.companion != 0) store_->erase(c.companion);
    }
    settle(c.key, c.seq, committed, cancelled, c.write_ms, std::chrono::duration<double, std::milli>(clk::now() - t0).count(), c.bytes);
  }
}

}  // namespace xenithium::model
