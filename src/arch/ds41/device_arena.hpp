// Xenithium · ds41 runtime: small allocation helpers over the loader's DeviceAllocator (host-safe: no SYCL, no Level Zero).
//   Arena           one allocation sliced into 256-byte aligned named pieces (the work space of a forward call)
//   BudgetAllocator wraps any DeviceAllocator, counts live / peak bytes and refuses past a budget (tests, dry runs, per-card limits)
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/ds41/loader.hpp"

namespace xenithium::arch::ds41 {

class BudgetAllocator final : public DeviceAllocator {
 public:
  BudgetAllocator(DeviceAllocator &inner, uint64_t budget_bytes) : in_(inner), budget_(budget_bytes) {}
  void *alloc(size_t bytes, size_t align) override {
    std::lock_guard<std::mutex> g(m_);
    if (live_ + bytes > budget_) throw std::runtime_error("ds41 budget: " + std::to_string(live_ + bytes) + " bytes would pass the " + std::to_string(budget_) + " byte budget");
    void *p = in_.alloc(bytes, align);
    sizes_[p] = bytes;
    live_ += bytes;
    if (live_ > peak_) peak_ = live_;
    ++allocs_;
    return p;
  }
  void release(void *p) noexcept override {
    if (!p) return;
    {
      std::lock_guard<std::mutex> g(m_);
      auto it = sizes_.find(p);
      if (it != sizes_.end()) {
        live_ -= it->second;
        sizes_.erase(it);
      }
    }
    in_.release(p);
  }
  void copy_in(void *dst, const void *src, size_t bytes) override { in_.copy_in(dst, src, bytes); }
  bool host_visible() const override { return in_.host_visible(); }
  const char *name() const override { return "budget"; }
  uint64_t live() const { return live_; }
  uint64_t peak() const { return peak_; }
  uint64_t allocs() const { return allocs_; }
  uint64_t budget() const { return budget_; }

 private:
  DeviceAllocator &in_;
  uint64_t budget_;
  std::mutex m_;
  std::map<void *, size_t> sizes_;
  uint64_t live_ = 0, peak_ = 0, allocs_ = 0;
};

class Arena {
 public:
  struct Piece {
    std::string name;
    int64_t bytes = 0;
  };
  Arena() = default;
  Arena(DeviceAllocator &a, const std::vector<Piece> &pieces) {
    int64_t off = 0;
    for (const Piece &p : pieces) {
      off_[p.name] = off;
      size_[p.name] = p.bytes;
      off += (p.bytes + 255) / 256 * 256;
    }
    total_ = off;
    buf_ = Buffer(&a, a.alloc(static_cast<size_t>(off ? off : 256), 256), static_cast<size_t>(off ? off : 256));
  }
  void *get(const std::string &name) const {
    auto it = off_.find(name);
    if (it == off_.end()) throw std::out_of_range("ds41 arena: no piece '" + name + "'");
    return static_cast<uint8_t *>(buf_.data()) + it->second;
  }
  template <class T>
  T *as(const std::string &name) const { return static_cast<T *>(get(name)); }
  // c750: checked accessor, fails loudly when `count` elements of T do not fit the piece (the unchecked as<> let shrunk / owner-only pieces be overrun silently)
  template <class T>
  T *as(const std::string &name, int64_t count) const {
    const int64_t need = count * static_cast<int64_t>(sizeof(T));
    auto it = size_.find(name);
    if (it == size_.end()) throw std::out_of_range("ds41 arena: no piece '" + name + "'");
    if (need > it->second) throw std::length_error("ds41 arena: piece '" + name + "' holds " + std::to_string(it->second) + " bytes, this use needs " + std::to_string(need));
    return static_cast<T *>(get(name));
  }
  int64_t size_of(const std::string &name) const { return size_.at(name); }
  int64_t total() const { return total_; }
  void *base() const { return buf_.data(); }

 private:
  Buffer buf_;
  std::map<std::string, int64_t> off_, size_;
  int64_t total_ = 0;
};

}  // namespace xenithium::arch::ds41
