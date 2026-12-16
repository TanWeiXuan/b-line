// Xenithium · ds41 runtime: SyclAllocator. See device_alloc.hpp. Compiled with the other device code; nothing here runs unless a Device exists.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "device_alloc.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace xenithium::arch::ds41 {

void *SyclAllocator::alloc(size_t bytes, size_t align) {
  if (align > 4096) throw std::invalid_argument("ds41 SyclAllocator: alignment above 4096");
  const size_t n = bytes ? bytes : 1;
  void *p = dev_.alloc<uint8_t>(n, kind_);  // Level Zero allocations are at least 4 KiB aligned
  if (!p) throw std::bad_alloc();
  std::lock_guard<std::mutex> g(m_);
  live_ += n;
  return p;
}

void SyclAllocator::release(void *p) noexcept {
  if (!p) return;
  try {
    dev_.release(p);
  } catch (...) {
  }
}

void SyclAllocator::copy_in(void *dst, const void *host_src, size_t bytes) {
  if (host_visible()) {
    std::memcpy(dst, host_src, bytes);
    return;
  }
  for (size_t off = 0; off < bytes; off += piece_) {
    const size_t n = std::min(piece_, bytes - off);
    dev_.compute().memcpy(static_cast<uint8_t *>(dst) + off, static_cast<const uint8_t *>(host_src) + off, n);
    dev_.compute().wait();  // c542: a queue wait (valid with discard_events too)
  }
}

}  // namespace xenithium::arch::ds41
