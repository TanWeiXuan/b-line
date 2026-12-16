// Xenithium · ds41 e2e test helpers: a memory-mapped safetensors reader (the golden files), comparison metrics, the report table, a tiny
// thread helper. Host only; never opens a device. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference and weights MIT.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "xenithium/model/checkpoint.hpp"

namespace e2e {

// ---- threads: fixed-order work only (every output element is computed by one thread in one fixed order) ---------------------------------
inline int n_threads() {
  static const int n = [] {
    const char *e = std::getenv("XEN_E2E_THREADS");
    int v = e ? std::atoi(e) : 16;
    if (v < 1) v = 1;
    if (v > 16) v = 16;  // owner rule: at most 16 jobs / threads on octo
    return v;
  }();
  return n;
}
inline void parfor(int64_t n, const std::function<void(int64_t)> &fn, int64_t grain = 1) {
  const int nt = static_cast<int>(std::min<int64_t>(n_threads(), (n + grain - 1) / grain));
  if (nt <= 1) {
    for (int64_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::atomic<int64_t> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t)
    th.emplace_back([&] {
      for (;;) {
        const int64_t i0 = next.fetch_add(grain);
        if (i0 >= n) break;
        const int64_t i1 = std::min(n, i0 + grain);
        for (int64_t i = i0; i < i1; ++i) fn(i);
      }
    });
  for (auto &t : th) t.join();
}

// ---- memory-mapped safetensors -----------------------------------------------------------------------------------------------------------
class St {
 public:
  St() = default;
  St(const St &) = delete;
  St &operator=(const St &) = delete;
  St(St &&o) noexcept { *this = std::move(o); }
  St &operator=(St &&o) noexcept {
    if (this != &o) {
      close_();
      path_ = std::move(o.path_);
      base_ = o.base_;
      size_ = o.size_;
      t_ = std::move(o.t_);
      o.base_ = nullptr;
      o.size_ = 0;
    }
    return *this;
  }
  ~St() { close_(); }
  static St open(const std::string &path) {
    St s;
    s.path_ = path;
    xenithium::model::ShardInfo sh;
    std::vector<xenithium::model::TensorInfo> ts = xenithium::model::read_safetensors_header(path, &sh);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat sb;
    ::fstat(fd, &sb);
    s.size_ = static_cast<size_t>(sb.st_size);
    void *m = ::mmap(nullptr, s.size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed " + path);
    s.base_ = static_cast<const uint8_t *>(m);
    for (auto &t : ts) s.t_.emplace(t.name, std::move(t));
    return s;
  }
  bool has(const std::string &n) const { return t_.count(n) != 0; }
  const xenithium::model::TensorInfo &info(const std::string &n) const {
    auto it = t_.find(n);
    if (it == t_.end()) throw std::runtime_error("tensor not in " + path_ + ": " + n);
    return it->second;
  }
  const uint8_t *ptr(const std::string &n) const { return base_ + info(n).offset; }
  int64_t numel(const std::string &n) const { return info(n).numel(); }
  std::vector<float> f32(const std::string &n) const {
    using xenithium::model::DType;
    const auto &ti = info(n);
    const int64_t k = ti.numel();
    std::vector<float> o(static_cast<size_t>(k));
    const uint8_t *p = base_ + ti.offset;
    switch (ti.dtype) {
      case DType::f32: std::memcpy(o.data(), p, o.size() * 4); break;
      case DType::bf16:
        for (int64_t i = 0; i < k; ++i) {
          uint16_t b;
          std::memcpy(&b, p + 2 * i, 2);
          const uint32_t u = static_cast<uint32_t>(b) << 16;
          std::memcpy(&o[static_cast<size_t>(i)], &u, 4);
        }
        break;
      case DType::i32:
        for (int64_t i = 0; i < k; ++i) {
          int32_t v;
          std::memcpy(&v, p + 4 * i, 4);
          o[static_cast<size_t>(i)] = static_cast<float>(v);
        }
        break;
      default: throw std::runtime_error("f32(): unsupported dtype for " + n);
    }
    return o;
  }
  std::vector<int64_t> i64(const std::string &n) const {
    using xenithium::model::DType;
    const auto &ti = info(n);
    const int64_t k = ti.numel();
    std::vector<int64_t> o(static_cast<size_t>(k));
    const uint8_t *p = base_ + ti.offset;
    for (int64_t i = 0; i < k; ++i) {
      if (ti.dtype == DType::i64) std::memcpy(&o[static_cast<size_t>(i)], p + 8 * i, 8);
      else if (ti.dtype == DType::i32) {
        int32_t v;
        std::memcpy(&v, p + 4 * i, 4);
        o[static_cast<size_t>(i)] = v;
      } else throw std::runtime_error("i64(): unsupported dtype for " + n);
    }
    return o;
  }
  const std::unordered_map<std::string, xenithium::model::TensorInfo> &tensors() const { return t_; }

 private:
  void close_() {
    if (base_) ::munmap(const_cast<uint8_t *>(base_), size_);
    base_ = nullptr;
  }
  std::string path_;
  const uint8_t *base_ = nullptr;
  size_t size_ = 0;
  std::unordered_map<std::string, xenithium::model::TensorInfo> t_;
};

// ---- metrics -----------------------------------------------------------------------------------------------------------------------
struct Stat {
  double max_abs = 0, mean_abs = 0, rel_l2 = 0, cosine = 1;
  int64_t n = 0, n_diff = 0, n_nonfinite_mismatch = 0;
};
// positions where both are the same infinity are equal and skipped; one non-finite and the other not counts as a mismatch
inline Stat compare(const float *a, const float *b, int64_t n) {
  Stat s;
  double sd = 0, sb = 0, sa = 0, dot = 0, sabs = 0;
  int64_t used = 0;
  for (int64_t i = 0; i < n; ++i) {
    const float x = a[i], y = b[i];
    if (!std::isfinite(x) || !std::isfinite(y)) {
      if (!(std::isinf(x) && std::isinf(y) && (x > 0) == (y > 0)) && !(std::isnan(x) && std::isnan(y))) ++s.n_nonfinite_mismatch;
      continue;
    }
    const double d = static_cast<double>(x) - static_cast<double>(y);
    ++used;
    if (x != y) ++s.n_diff;
    s.max_abs = std::max(s.max_abs, std::fabs(d));
    sabs += std::fabs(d);
    sd += d * d;
    sb += static_cast<double>(y) * y;
    sa += static_cast<double>(x) * x;
    dot += static_cast<double>(x) * y;
  }
  s.n = n;
  s.mean_abs = used ? sabs / static_cast<double>(used) : 0;
  s.rel_l2 = sb > 0 ? std::sqrt(sd / sb) : (sd > 0 ? INFINITY : 0.0);
  s.cosine = (sa > 0 && sb > 0) ? dot / std::sqrt(sa * sb) : (sa == 0 && sb == 0 ? 1.0 : 0.0);
  return s;
}

// ---- report ------------------------------------------------------------------------------------------------------------------------
struct Row {
  std::string tag;   // "p0/prefill/T/glue1"
  std::string name;  // golden tensor name
  Stat s;
  double limit = -1;  // rel_l2 gate, < 0: information only
  bool pass = true;
};
struct Report {
  std::vector<Row> rows;
  int pass = 0, fail = 0;
  std::vector<std::string> notes;
  void add(const std::string &tag, const std::string &name, const Stat &s, double limit) {
    Row r;
    r.tag = tag;
    r.name = name;
    r.s = s;
    r.limit = limit;
    r.pass = limit < 0 || (s.rel_l2 <= limit && s.n_nonfinite_mismatch == 0);
    if (limit >= 0) (r.pass ? pass : fail)++;
    rows.push_back(std::move(r));
  }
  void check(bool ok, const std::string &what) {
    (ok ? pass : fail)++;
    if (!ok) notes.push_back("FAIL " + what);
  }
  void write_tsv(const std::string &path) const {
    FILE *f = std::fopen(path.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "tag\ttensor\tn\tmax_abs\tmean_abs\trel_l2\tcosine\tn_diff\tnonfinite_mismatch\tgate\tpass\n");
    for (const auto &r : rows)
      std::fprintf(f, "%s\t%s\t%lld\t%.6g\t%.6g\t%.6g\t%.8f\t%lld\t%lld\t%g\t%d\n", r.tag.c_str(), r.name.c_str(), static_cast<long long>(r.s.n), r.s.max_abs, r.s.mean_abs,
                   r.s.rel_l2, r.s.cosine, static_cast<long long>(r.s.n_diff), static_cast<long long>(r.s.n_nonfinite_mismatch), r.limit, r.pass ? 1 : 0);
    std::fclose(f);
  }
};

inline bool ends_with(const std::string &s, const std::string &e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }
inline bool contains(const std::string &s, const char *e) { return s.find(e) != std::string::npos; }

}  // namespace e2e
