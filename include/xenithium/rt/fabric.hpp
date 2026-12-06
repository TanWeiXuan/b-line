// Xenithium · one Level Zero context over several cards.
// The all-reduce needs this and nothing else does: Level Zero only permits a
// peer copy between devices that share a context, and the design's wire is a peer
// write into the other card's mailbox plus a reduce fused into the local kernel.
#pragma once

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "xenithium/rt/l0.hpp"
#include "xenithium/util/transport.hpp"

namespace xenithium {

class Fabric {
 public:
  // profiling: the compute queues record event timestamps (probes and tests read them). Servers pass false unless a
  // profile is requested: every submit to a profiling queue costs extra host time.
  // p2p_mode: std::nullopt reads XEN_P2P_MODE from the environment (default peer); tests may override explicitly.
  // topo_scope: std::nullopt reads XEN_P2P_TOPO_RC from the environment (default Switch).
  Fabric(const l0::Loader &loader, std::vector<size_t> ranks, bool profiling = true,
         std::optional<util::P2pMode> p2p_mode = std::nullopt,
         std::optional<util::TopoScope> topo_scope = std::nullopt);
  ~Fabric() noexcept;
  Fabric(const Fabric &) = delete;
  Fabric &operator=(const Fabric &) = delete;
  Fabric(Fabric &&) = delete;
  Fabric &operator=(Fabric &&) = delete;
  bool profiling() const { return profiling_; }
  util::P2pMode p2p_mode() const { return p2p_mode_; }
  util::TopoScope topo_scope() const { return topo_scope_; }
  const util::HostTransportTuning &host_tuning() const { return host_tuning_; }
  const util::PciTopology &topology() const { return topo_; }
  // Whether rank `from` and rank `to` may use direct GPU-to-GPU P2P under the active XEN_P2P_MODE / XEN_P2P_TOPO_RC.
  bool direct_peer(size_t from, size_t to) const { return topo_.direct_peer(p2p_mode_, from, to, topo_scope_); }
  // True iff every active pair in the fabric uses direct P2P (always true for 1 card and in peer mode).
  bool all_direct_peer() const { return topo_.all_direct_peer(p2p_mode_, topo_scope_); }
  // True iff any active pair requires host-pinned staging (always false for 1 card and in peer mode).
  bool host_staged() const { return !all_direct_peer(); }
  // True on a 4-card host-staged/hybrid fabric when both intra-RC pairs (0<->1 and 2<->3) allow direct P2P
  // while cross-RC pairs remain host-staged (e.g. XEN_P2P_MODE=topo + XEN_P2P_TOPO_RC=1 on dual-RC EPYC).
  bool pair_direct_peer() const { return devs_.size() == 4 && host_staged() && topo_.pairs_direct_peer(p2p_mode_, topo_scope_); }
  // Effective GPU spin-wait backoff bound in GT cycles (XEN_SPIN_BACKOFF; 0 default in peer, 1024 default when host-staged).
  uint32_t spin_backoff() const { return spin_backoff_; }
  // the property list of a compute queue (in order, plus profiling when on); side queues of a model take the same
  static sycl::property_list queue_props(bool profiling);

  size_t size() const { return ranks_.size(); }
  size_t rank_index(size_t r) const { return ranks_.at(r); }
  ze_device_handle_t ze_device(size_t r) const { return devs_.at(r); }
  ze_context_handle_t ze_context() const { return ctx_.handle(); }
  // The SYCL context over every card: Level Zero borrows its native handle (allocations, peer residency). Queues do not
  // use it: they take card_context(r).
  sycl::context &sycl_context() { return *sctx_; }
  // The SYCL context of card r's queues: made from the same native Level Zero context (so USM and peer-resident mailboxes
  // are shared), holding only card r. With one SYCL context over both cards the oneAPI 2026.1 / 2026.2 runtime's fast
  // kernel cache misses on every launch of a kernel that runs on both cards, and every miss appends an entry it never
  // frees (KernelProgramCache:saveKernel), so the host RAM grows without bound. Every queue of card r (compute, side,
  // snapshot, graphs) must use this context: a queue on sycl_context brings the leak back and its events would cross
  // contexts.
  sycl::context &card_context(size_t r) { return cctx_.at(r); }
  sycl::device &device(size_t r) { return sdevs_.at(r); }
  sycl::queue &compute(size_t r) { return compute_.at(r); }
  l0::Queue &copy(size_t r) { return copy_.at(r); }

  void *alloc(size_t r, size_t bytes) { return ctx_.alloc(bytes, l0::MemKind::Device, devs_.at(r)); }
  void *alloc_host(size_t bytes, l0::MemKind kind = l0::MemKind::Host) { return ctx_.alloc(bytes, kind, nullptr); }
  // Device memory on rank r that kernels on the other ranks may also store to / load
  // from: allocated uncompressed (l0::MemKind::DevicePeer), made resident on every rank, then exported (an IPC handle,
  // kept until release). Without the residency a peer kernel access faults and the device is lost. Without the export
  // some of a peer's stores landed wrong (whole 64-byte pieces read back as zeros or stale words, no timeout: a two-card
  // exchange of 20,000 rounds x 64 slots got 68-4,000 wrong slots per run, 0 once exported). The cause, as found on
  // Linux 7.3.7 with compute runtime 26.44: the driver's compression of device memory (l0::MemKind). The residency never
  // decompresses; the export has the runtime decompress the buffer. Allocated uncompressed, a mailbox needs no
  // decompress. Mailboxes only: peer residency may mirror the buffer into host RAM (compute-runtime #968), so keep
  // these small.
  void *alloc_mailbox(size_t r, size_t bytes);
  // Mailbox shared strictly by ranks `r` and `partner` (e.g. QSA token-split partner card ^ 1): direct peer-resident
  // DevicePeer (resident only on `partner`) when direct_peer(r, partner), else host-pinned memory (no peer residency).
  void *alloc_pair_mailbox(size_t r, size_t partner, size_t bytes);
  // Staging / receive buffer for inter-card copy paths: Device on rank r in peer mode, Host pinned when host_staged().
  void *alloc_stage(size_t r, size_t bytes);
  // Readies device memory of rank r (from alloc, at least kPeerCopyReadyBytes) for copies that the other ranks' queues
  // make into it (the four-card copy path, kernels/comm/wire.hpp). The first copy a card makes into another card's
  // plain allocation has the runtime export it, import and bind it on the copying card, and the host blocks until the
  // owner card's queue is idle; in a step the owner is then spinning on that copy's own flag, so the exchange waits out
  // its spin limit and reports a timeout (measured: a 1,000 ms submit, the owner's wait limit, on the first copy of
  // each buffer). Here every other card copies kPeerCopyReadyBytes out of p and back while the queues are idle, so the
  // step's copies find p mapped (one 64-byte copy each way took 0.2-1.2 ms). p keeps its contents; it must have no
  // write pending on another queue than rank r's compute queue (that one is waited). p may be compressed: the import
  // for a copy has the runtime decompress it (l0::MemKind), here, while the queues are idle.
  void ready_for_peer_copies(size_t r, void *p) { ready_for_peer_copies(r, std::span<void *const>(&p, 1)); }
  // The same for several buffers of rank r: one wait for its queue, one line and one wait per other rank.
  void ready_for_peer_copies(size_t r, std::span<void *const> ps);
  static constexpr size_t kPeerCopyReadyBytes = 64;  // one cache line
  void release(void *ptr);
  // Drains every rank's compute and copy queues without throwing (also called by ~Fabric before context teardown).
  void drain() noexcept;

  // Driver's answer, not a promise: a peer copy across VMM blocks can still hang
  // (compute-runtime #995), which is exactly what the probe is for.
  bool can_access(size_t from, size_t to) const;
  uint32_t p2p_flags(size_t from, size_t to) const;

 private:
  std::vector<size_t> ranks_;
  bool profiling_ = true;
  util::P2pMode p2p_mode_ = util::P2pMode::Peer;
  util::TopoScope topo_scope_ = util::TopoScope::Switch;
  util::HostTransportTuning host_tuning_{};
  util::PciTopology topo_;
  uint32_t spin_backoff_ = 0;
  std::vector<ze_device_handle_t> devs_;
  std::vector<sycl::device> sdevs_;
  std::unique_ptr<sycl::context> sctx_;
  std::vector<sycl::context> cctx_;  // [rank]: card_context
  l0::Context ctx_;
  std::vector<sycl::queue> compute_;
  std::vector<l0::Queue> copy_;
  std::unordered_map<void *, ze_ipc_mem_handle_t> exported_;  // alloc_mailbox's exports, put back on release
};

}  // namespace xenithium
