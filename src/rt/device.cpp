#include "xenithium/rt/device.hpp"

#include <cstdlib>
#include <cstring>

#include <stdexcept>

#include "xenithium/rt/card.hpp"
#include "xenithium/rt/graph_policy.hpp"  // c786

namespace xenithium {

sycl::device find_sycl_device(ze_device_handle_t target) {
  for (auto &platform : sycl::platform::get_platforms()) {
    for (auto &dev : platform.get_devices()) {
      if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
      if (sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev) == target) return dev;
    }
  }
  throw std::runtime_error("xenithium: no SYCL device matches the Level Zero device");
}

Device::Device(const l0::Loader &loader, size_t index, const sycl::context *shared) : index_(index) {
  info_ = loader.info(index);
  ze_device_ = loader.device(index);

  sycl_device_ = find_sycl_device(ze_device_);
  // One context for everything: SYCL builds it, Level Zero borrows the native
  // handle. USM allocated through Level Zero is then visible to ESIMD kernels,
  // and the engine still owns its memory and its queue objects.
  sycl_context_ = shared ? *shared : sycl::context(std::vector<sycl::device>{sycl_device_});  // c706: shared = Fabric::card_context
  ctx_ = l0::Context::borrow(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sycl_context_));

  // In-order keeps a recorded step deterministic; profiling lets the probes time
  // kernels without a host-side stopwatch.
  sycl::property_list props{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()};
  // c542 (ds41 A/B): XEN_DS41_QUEUE_NOPROF=1 drops enable_profiling (every command then carries no timestamp event); default unchanged
  const char *noprof = std::getenv("XEN_DS41_QUEUE_NOPROF");
  // c694: the step-graph path records the compute queue into a SYCL graph; it does not use queue events, so a graph-on run drops
  // the profiling property too (default off = unchanged). XEN_DS41_QUEUE_NOPROF=1 does the same for eager A/B runs.
  const char *sg = std::getenv("XEN_DS41_STEP_GRAPH");
  // c785 / c786: mode_from_env() = XEN_DS41_GRAPH parsed like the DPAS switches and off with the nvfp4 / host KV rows
  // c785: the TP4 decode step graph records the compute queue the same way
  if ((noprof && noprof[0] == '1') || (sg && sg[0] && std::strcmp(sg, "0") != 0) || (xenithium::rt::graph_policy::mode_from_env() > 0)) props = sycl::property_list{sycl::property::queue::in_order()};
  // c542 (ds41 A/B): XEN_DS41_QUEUE_DISCARD=1: the COMPUTE queue returns no events (in-order + discard_events: cheaper launches);
  // every wait in the ds41 path is a queue wait. The copy queue keeps its events (background promotions poll them).
  const char *disc = std::getenv("XEN_DS41_QUEUE_DISCARD");
  if (disc && disc[0] == '1')
    compute_ = sycl::queue(sycl_context_, sycl_device_,
                           sycl::property_list{sycl::property::queue::in_order(), sycl::ext::oneapi::property::queue::discard_events()});
  else
    compute_ = sycl::queue(sycl_context_, sycl_device_, props);
  sycl_copy_ = sycl::queue(sycl_context_, sycl_device_, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});

  const l0::QueueFamily families = l0::query_queue_families(ze_device_);
  copy_queue_ = l0::Queue(ctx_.handle(), ze_device_, static_cast<uint32_t>(families.copy), "copy");
}

Device Device::open(const l0::Loader &loader, size_t index) { return Device(loader, index); }
Device Device::open_in(const l0::Loader &loader, size_t index, sycl::context card_context) { return Device(loader, index, &card_context); }

std::vector<Device> Device::open_all(const l0::Loader &loader) {
  std::vector<Device> devices;
  devices.reserve(loader.size());
  for (size_t i = 0; i < loader.size(); ++i) devices.push_back(Device(loader, i));
  return devices;
}

std::vector<Device> Device::open_all() {
  const l0::Loader loader = l0::Loader::open();
  return open_all(loader);
}

uint64_t Device::budget_vram() const {
  // Level Zero exposes the memory module size, not what the driver has left;
  // callers treat this as a budget ceiling, never as free space. XEN_EMU_CARD: the emulated card's; XEN_VRAM_CAP_GIB: at most that.
  const uint64_t cut = rt::vram_cut(info_, info_.vram_bytes);
  return info_.vram_bytes > cut ? info_.vram_bytes - cut : 0;
}

}  // namespace xenithium