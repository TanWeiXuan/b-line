// Xenithium · ds41 runtime: the loader's DeviceAllocator on a card (Level Zero USM through the engine's Device, like qwen38's
// stores) and on pinned host memory. DEVICE code: constructing a Device opens the card, so only the M2 window runner does that.
// Nothing in the host tests includes this header. Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>

#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/rt/device.hpp"

namespace xenithium::arch::ds41 {

// kind Device: VRAM of `dev`; copy_in goes through the compute queue (in 64 MiB pieces, waits). kind Host: pinned host memory the
// kernels read over PCIe (cold experts, the embedding table); host_visible, so the loader reads files straight into it.
class SyclAllocator final : public DeviceAllocator {
 public:
  explicit SyclAllocator(Device &dev, l0::MemKind kind = l0::MemKind::Device, size_t piece = 64u << 20) : dev_(dev), kind_(kind), piece_(piece) {}
  void *alloc(size_t bytes, size_t align) override;
  void release(void *p) noexcept override;
  void copy_in(void *dst, const void *host_src, size_t bytes) override;
  bool host_visible() const override { return kind_ != l0::MemKind::Device && kind_ != l0::MemKind::DevicePeer; }
  const char *name() const override { return kind_ == l0::MemKind::Device ? "sycl-device" : "sycl-host"; }
  uint64_t live() const { return live_; }
  Device &device() { return dev_; }

 private:
  Device &dev_;
  l0::MemKind kind_;
  size_t piece_;
  std::mutex m_;
  uint64_t live_ = 0;
};

}  // namespace xenithium::arch::ds41
