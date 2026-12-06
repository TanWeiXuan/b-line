// Xenithium · inter-card transport policy (XEN_P2P_MODE), spin-wait backoff (XEN_SPIN_BACKOFF),
// and Linux sysfs PCIe topology detection (host-only, no SYCL / Level Zero dependency).
//
// Copyright 2026 nxtlvltech. Added for host-staged transport on systems with fragile cross-root-complex
// or switchless PCIe P2P (Apache-2.0; see LICENSE, NOTICE, CHANGES.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::util {

// XEN_P2P_MODE:
//   Peer (default, unset / empty / "peer"): direct GPU-to-GPU P2P (peer-resident BAR mailboxes and peer copies).
//   Host ("host"): all inter-card data and signals staged through host-pinned RAM; no device reads or writes
//                  another device's memory, and no uncached peer BAR mailbox/flag writes occur.
//   Topo ("topo"): direct P2P only for pairs that satisfy the active TopoScope (default: SharedSwitch below the CPU
//                  root port; with XEN_P2P_TOPO_RC=1: SameRootComplex and tighter, keeping CrossRootComplex and
//                  Unknown links strictly host-staged).
enum class P2pMode : uint8_t { Peer, Host, Topo };

// XEN_P2P_TOPO_RC:
//   Switch (default, unset / empty / "0"): topo allows direct P2P only for pairs sharing a PCIe switch (exact prior behaviour).
//   RootComplex ("1"): topo allows direct P2P for pairs on the same PCIe root complex (SameRootComplex, SameRootPort,
//                      SharedSwitch, SameDevice), while keeping CrossRootComplex and Unknown pairs strictly host-staged.
enum class TopoScope : uint8_t { Switch, RootComplex };

// Parse XEN_P2P_MODE value (nullptr or empty -> Peer; "peer" | "host" | "topo"; any other value throws invalid_argument).
P2pMode parse_p2p_mode(const char *value);
P2pMode p2p_mode_from_env();
const char *p2p_mode_name(P2pMode mode);

// Parse XEN_P2P_TOPO_RC value (nullptr / empty / "0" -> Switch; "1" -> RootComplex; any other value throws invalid_argument).
TopoScope parse_topo_scope(const char *value);
TopoScope topo_scope_from_env();
const char *topo_scope_name(TopoScope scope);

// Env-gated host-staged performance tuning knobs (all default false / unchanged behaviour).
struct HostTransportTuning {
  bool small_mail = false;   // XEN_HOST_SMALL_MAIL: keep 12/24/32-row copy thresholds in host-staged mode
  bool ple_overlap = false;  // XEN_HOST_PLE_OVERLAP: overlap PLE read after step submit in host-staged mode
  bool flag_wait = false;    // XEN_HOST_FLAG_WAIT: fuse 1-thread host flag wait into OwnerCopyFlagHostK
  bool batch_copy = false;   // XEN_HOST_BATCH_COPY: coalesce small split D2H copies & stage MoE directly to host
  bool any() const { return small_mail || ple_overlap || flag_wait || batch_copy; }
};

// Strict boolean flag parser for transport knobs (nullptr / empty / "0" -> false; "1" -> true; else throws invalid_argument).
bool parse_transport_flag(const char *name, const char *value);
HostTransportTuning host_tuning_from_env();
std::string describe_host_tuning(const HostTransportTuning &tuning);

// Pure-CPU transport path decision helpers (shared by kernels/models and host unit tests).
inline constexpr int kHostSmallMailShareMinRows = 12;   // matches kernels::kOwnerShareCopyMinRows
inline constexpr int kHostSmallMailSumMinRows = 24;     // matches kernels::kOwnerCopyMinRows
inline constexpr int kHostSmallMailDFlashMinRows = 32;  // matches DFlash kOwnerSumRows
inline constexpr size_t kHostCoalesceMaxGapBytes = 65536;  // 64 KiB max own-row gap for 1-DMA D2H coalescing

int owner_share_copy_min_rows(bool host_staged, bool small_mail);
int owner_sum_copy_min_rows(bool host_staged, bool small_mail);
int dflash_owner_sum_min_rows(bool host_staged, bool wire_bf16, bool small_mail);
bool should_coalesce_host_d2h(int own_lo, int own_hi, int rows, size_t row_bytes);

struct CrossRcRowRange {
  int lo = 0;
  int hi = 0;
  int rows() const { return hi - lo; }
};
// Contiguous range of rows owned by the opposite root complex in a 4-card ({0,1} vs {2,3}) layout.
CrossRcRowRange quad_cross_rc_rows(int card, int rows);

// XEN_SPIN_BACKOFF: upper bound in GT clock cycles for bounded exponential backoff inside GPU spin-wait loops.
//   Peer mode default (unset / empty): 0 (exact prior behaviour, no backoff pause).
//   Host-staged mode default (unset / empty): kDefaultHostSpinBackoff (1024 cycles, ~0.36 us at 2.8 GHz) so polling
//   host-pinned memory does not emit unbounded zero-backoff PCIe Memory Reads.
//   An explicit value (including "0") always wins. Values outside [0, kMaxSpinBackoff] or non-integers throw invalid_argument.
inline constexpr uint32_t kDefaultHostSpinBackoff = 1024;
inline constexpr uint32_t kMaxSpinBackoff = 1000000;

uint32_t parse_spin_backoff(const char *value, bool host_staged_default = false);
uint32_t spin_backoff_from_env(bool host_staged_default = false);

// PCIe relationship between two distinct devices as determined from Linux sysfs (/sys/bus/pci/devices/<bdf>).
enum class PciLink : uint8_t {
  Unknown,           // missing PCI address or unreadable sysfs path (conservatively treated as non-P2P in topo mode)
  SameDevice,        // identical BDF or same bus:device multifunction pair
  SharedSwitch,      // share a PCIe switch bridge below the CPU root port (common ancestor depth >= 2 below pciDDDD:BB)
  SameRootPort,      // directly under the same CPU root port without a shared switch bridge below it
  SameRootComplex,   // same PCIe root complex (pciDDDD:BB), different CPU root ports (e.g. AMD EPYC PHB)
  CrossRootComplex,  // different PCIe root complexes / host bridges (e.g. AMD EPYC 00 <-> 40 across Data Fabric)
};

const char *pci_link_name(PciLink link);

// Parsed sysfs PCIe path of one endpoint, e.g.:
//   /sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:03:00.0
// -> root_complex = "pci0000:00", bridges = {"0000:00:01.1", "0000:01:00.0", "0000:02:01.0"}, endpoint = "0000:03:00.0"
// bridges[0] is the CPU root port; bridges[1..] are PCIe switch / bridge ports below it.
struct PciPath {
  bool valid = false;
  std::string root_complex;          // "pciDDDD:BB"
  std::vector<std::string> bridges;  // root port first, then downstream switch bridges, excluding the endpoint itself
  std::string endpoint;              // canonical lower-case "dddd:bb:dd.f"
};

// Parse an already-resolved sysfs device path (pure string parser; useful in host tests).
PciPath parse_sysfs_pci_path(std::string_view canonical_path);

// Resolve <sysfs_root>/bus/pci/devices/<bdf> and parse its PCIe bridge chain.
// Accepts BDF with or without domain ("0000:03:00.0" or "03:00.0", case-insensitive).
// Returns PciPath{valid=false} on missing/unreadable sysfs entries (never throws on filesystem errors).
PciPath probe_sysfs_pci_path(std::string_view bdf, std::string_view sysfs_root = "/sys");

// Classify the PCIe link between two endpoints.
PciLink classify_pci_link(const PciPath &a, const PciPath &b);

// Pairwise PCIe topology over the ranks of a Fabric.
struct PciTopology {
  std::vector<PciPath> paths;  // [rank]
  size_t n = 0;
  std::vector<PciLink> links;  // [a * n + b]

  static PciTopology probe(const std::vector<std::string> &bdfs, std::string_view sysfs_root = "/sys");
  static PciTopology from_paths(std::vector<PciPath> paths);

  PciLink link(size_t a, size_t b) const;
  // True iff rank a and rank b are the same device or share a PCIe switch below their CPU root port.
  bool shares_switch(size_t a, size_t b) const;
  // True iff rank a and rank b are on the same PCIe root complex (SameDevice, SharedSwitch, SameRootPort, or SameRootComplex).
  // Strictly false for CrossRootComplex and Unknown.
  bool same_root_complex(size_t a, size_t b) const;
  // True iff every distinct pair (a, b) shares a PCIe switch (always true for n <= 1).
  bool all_share_switch() const;
  // Effective peer-direct decision for pair (a, b) under `mode` and `scope`.
  bool direct_peer(P2pMode mode, size_t a, size_t b, TopoScope scope = TopoScope::Switch) const;
  // True iff every distinct pair in the topology uses direct P2P under `mode` and `scope`.
  bool all_direct_peer(P2pMode mode, TopoScope scope = TopoScope::Switch) const;
  // True iff n >= 2 is even and every adjacent pair (2k, 2k+1) (i.e. c <-> c^1) uses direct P2P under `mode` and `scope`.
  bool pairs_direct_peer(P2pMode mode, TopoScope scope = TopoScope::Switch) const;
  // Short human-readable summary for the Fabric load log.
  std::string describe(P2pMode mode, TopoScope scope = TopoScope::Switch) const;
};

}  // namespace xenithium::util
