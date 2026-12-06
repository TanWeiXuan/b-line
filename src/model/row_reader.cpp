#include "xenithium/model/row_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace xenithium::model {

namespace {
// RowReader::claim_ packs the job number above the row index (a gather's rows fit 32 bits)
constexpr int kJobShift = 32;
constexpr uint64_t kRowMask = (uint64_t{1} << kJobShift) - 1;
}  // namespace

RowReader::RowReader(std::vector<Segment> segs, size_t row_bytes, int threads) : row_bytes_(row_bytes) {
  if (row_bytes == 0) throw std::runtime_error("row reader: row_bytes is 0");
  std::map<std::string, int> fds;  // one descriptor per file
  for (auto &s : segs) {
    auto it = fds.find(s.path);
    if (it == fds.end()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) throw std::runtime_error("row reader: open " + s.path + ": " + std::strerror(errno));
      it = fds.emplace(s.path, fd).first;
      paths_.push_back(s.path);
    }
    segs_.push_back(Seg{it->second, s.offset, rows_, s.rows});
    rows_ += s.rows;
  }
  for (int t = 1; t < std::max(1, threads); ++t) workers_.emplace_back([this] { work(); });
}

RowReader::~RowReader() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_job_.notify_all();
  for (auto &t : workers_) t.join();
  if (res_) {
    if (locked_) (void)::munlock(res_, res_bytes_);
    ::munmap(res_, res_bytes_);
  }
  std::vector<int> closed;
  for (const auto &s : segs_)
    if (std::find(closed.begin(), closed.end(), s.fd) == closed.end()) {
      ::close(s.fd);
      closed.push_back(s.fd);
    }
}

void RowReader::read_one(size_t i) {
  const int64_t id = ids_[i];
  if (id < 0 || id >= rows_) {
    if (!failed_.exchange(true)) error_ = "row reader: id " + std::to_string(id) + " out of range";
    return;
  }
  // Segments are few (one per table shard); binary search by first row.
  size_t lo = 0, hi = segs_.size();
  while (hi - lo > 1) {
    const size_t mid = (lo + hi) / 2;
    if (segs_[mid].first <= id) lo = mid;
    else hi = mid;
  }
  const Seg &s = segs_[lo];
  const uint64_t off = s.offset + static_cast<uint64_t>(id - s.first) * row_bytes_;
  uint8_t *dst = out_ + i * row_bytes_;
  size_t got = 0;
  while (got < row_bytes_) {
    const ssize_t r = ::pread(s.fd, dst + got, row_bytes_ - got, static_cast<off_t>(off + got));
    if (r <= 0) {
      if (r < 0 && errno == EINTR) continue;
      if (!failed_.exchange(true)) error_ = "row reader: short read of row " + std::to_string(id);
      return;
    }
    got += static_cast<size_t>(r);
  }
}

void RowReader::work() {
  uint64_t seen = 0;
  for (;;) {
    size_t n = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_job_.wait(lk, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      n = n_;
    }
    size_t mine = 0;
    for (size_t i = 0; claim(seen, n, &i);) {
      read_one(i);
      ++mine;
    }
    if (mine && done_.fetch_add(mine) + mine == n) {
      std::lock_guard<std::mutex> g(mu_);
      cv_done_.notify_all();
    }
  }
}

bool RowReader::claim(uint64_t job, size_t n, size_t *row) {
  const uint64_t tag = job << kJobShift;
  uint64_t c = claim_.load();
  while ((c & ~kRowMask) == tag && (c & kRowMask) < n)
    if (claim_.compare_exchange_weak(c, c + 1)) {
      *row = static_cast<size_t>(c & kRowMask);
      return true;
    }
  return false;
}

void RowReader::gather(const int64_t *ids, size_t n, uint8_t *out) {
  if (n == 0) return;
  if (res_) {  // resident: a copy per row (no syscalls, no page-cache misses)
    for (size_t i = 0; i < n; ++i) {
      const int64_t id = ids[i];
      if (id < 0 || id >= rows_) throw std::runtime_error("row reader: id " + std::to_string(id) + " out of range");
      std::memcpy(out + i * row_bytes_, res_ + static_cast<size_t>(id) * row_bytes_, row_bytes_);
    }
    return;
  }
  if (n > kRowMask) throw std::runtime_error("row reader: " + std::to_string(n) + " rows in one gather (at most 2^32 - 1)");
  uint64_t job = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    ids_ = ids;
    out_ = out;
    n_ = n;
    done_ = 0;
    failed_ = false;
    job = ++gen_;
    claim_ = job << kJobShift;
  }
  cv_job_.notify_all();
  size_t mine = 0;
  for (size_t i = 0; claim(job, n, &i);) {
    read_one(i);
    ++mine;
  }
  done_.fetch_add(mine);
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return done_.load() >= n; });
  }
  if (failed_) throw std::runtime_error(error_);
}

uint64_t RowReader::mem_available() {
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream ss(line.substr(13));
      uint64_t kb = 0;
      ss >> kb;
      return kb * 1024;
    }
  return 0;
}

size_t RowReader::make_resident(uint64_t reserve_bytes, int threads) {
  if (res_) return res_bytes_;
  const size_t total = static_cast<size_t>(rows_) * row_bytes_;
  if (total == 0) return 0;
  const uint64_t avail = mem_available();
  if (total > avail || avail - total < reserve_bytes)
    throw std::runtime_error("row reader: a resident table needs " + std::to_string(total >> 20) + " MiB + " + std::to_string(reserve_bytes >> 20) +
                             " MiB reserve of host memory, MemAvailable is " + std::to_string(avail >> 20) + " MiB");
  void *p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) throw std::runtime_error(std::string("row reader: mmap of the resident table: ") + std::strerror(errno));
  (void)::madvise(p, total, MADV_HUGEPAGE);
  uint8_t *base = static_cast<uint8_t *>(p);
  // 64 MiB pieces of the segments (each segment's rows are contiguous in its file), claimed by the threads in order
  struct Piece {
    int fd;
    uint64_t off;
    size_t dst, bytes;
  };
  std::vector<Piece> pieces;
  constexpr size_t kPiece = size_t{64} << 20;
  for (const Seg &s : segs_) {
    const size_t bytes = static_cast<size_t>(s.rows) * row_bytes_, dst = static_cast<size_t>(s.first) * row_bytes_;
    for (size_t o = 0; o < bytes; o += kPiece) pieces.push_back({s.fd, s.offset + o, dst + o, std::min(kPiece, bytes - o)});
  }
  std::atomic<size_t> next{0};
  std::atomic<bool> bad{false};
  auto run = [&] {
    for (size_t i; !bad && (i = next.fetch_add(1)) < pieces.size();) {
      const Piece &pc = pieces[i];
      size_t got = 0;
      while (got < pc.bytes) {
        const ssize_t r = ::pread(pc.fd, base + pc.dst + got, pc.bytes - got, static_cast<off_t>(pc.off + got));
        if (r <= 0) {
          if (r < 0 && errno == EINTR) continue;
          bad = true;
          break;
        }
        got += static_cast<size_t>(r);
      }
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < std::max(1, threads); ++t) pool.emplace_back(run);
  run();
  for (auto &t : pool) t.join();
  if (bad) {
    ::munmap(p, total);
    throw std::runtime_error("row reader: short read while loading the resident table");
  }
  res_ = base;
  res_bytes_ = total;
  return total;
}

bool RowReader::lock_resident(std::string *err) {
  if (!res_ || res_bytes_ == 0) {
    if (err) *err = "table is not resident";
    return false;
  }
  if (locked_) return true;
  if (::mlock(res_, res_bytes_) != 0) {
    if (err) *err = std::strerror(errno);
    return false;
  }
  locked_ = true;
  return true;
}

void RowReader::drop_cache() const {
  for (const auto &s : segs_) {
    (void)::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
  }
}

}  // namespace xenithium:model
