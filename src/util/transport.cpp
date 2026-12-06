// Copyright 2026 nxtlvltech. Added for host-staged transport on systems with fragile cross-root-complex
// or switchless PCIe P2P (Apache-2.0; see LICENSE, NOTICE, CHANGES.md).
#include "xenithium/util/transport.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace xenithium::util {
namespace {

bool is_hex(char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }

std::string to_lower(std::string_view s) {
  std::string out(s);
  for (char &c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

// Matches canonical PCI BDF: "dddd:bb:dd.f" (4+ hex domain, 2 hex bus, 2 hex dev, 1 hex func).
bool is_pci_bdf(std::string_view s) {
  const size_t c1 = s.find(':');
  if (c1 == std::string_view::npos || c1 < 4 || c1 > 8) return false;
  for (size_t i = 0; i < c1; ++i)
    if (!is_hex(s[i])) return false;
  const size_t c2 = s.find(':', c1 + 1);
  if (c2 == std::string_view::npos || c2 - c1 - 1 != 2) return false;
  if (!is_hex(s[c1 + 1]) || !is_hex(s[c1 + 2])) return false;
  const size_t dot = s.find('.', c2 + 1);
  if (dot == std::string_view::npos || dot - c2 - 1 != 2) return false;
  if (!is_hex(s[c2 + 1]) || !is_hex(s[c2 + 2])) return false;
  if (s.size() - dot - 1 != 1 || !is_hex(s[dot + 1])) return false;
  return true;
}

// Matches Linux sysfs PCI host bridge directory: "pciDDDD:BB" (4+ hex domain, 2 hex bus).
bool is_root_complex(std::string_view s) {
  if (s.size() < 10 || s.substr(0, 3) != "pci") return false;
  const std::string_view rest = s.substr(3);
  const size_t colon = rest.find(':');
  if (colon == std::string_view::npos || colon < 4 || colon > 8) return false;
  for (size_t i = 0; i < colon; ++i)
    if (!is_hex(rest[i])) return false;
  if (rest.size() - colon - 1 != 2) return false;
  return is_hex(rest[colon + 1]) && is_hex(rest[colon + 2]);
}

// Normalize "03:00.0" -> "0000:03:00.0", lower-cased; returns empty string if malformed.
std::string normalize_bdf(std::string_view raw) {
  std::string s = to_lower(raw);
  if (is_pci_bdf(s)) return s;
  // Short form "bb:dd.f" -> prepend "0000:"
  if (s.size() == 7 && is_hex(s[0]) && is_hex(s[1]) && s[2] == ':' && is_hex(s[3]) && is_hex(s[4]) && s[5] == '.' && is_hex(s[6]))
    return "0000:" + s;
  return {};
}

// Strip the ".f" function suffix to compare "dddd:bb:dd" (same PCI bus:device multifunction check).
std::string_view bdf_bus_dev(std::string_view bdf) {
  const size_t dot = bdf.rfind('.');
  return dot == std::string_view::npos ? bdf : bdf.substr(0, dot);
}

}  // namespace

P2pMode parse_p2p_mode(const char *value) {
  if (!value || value[0] == '\0') return P2pMode::Peer;
  const std::string s(value);
  if (s == "peer") return P2pMode::Peer;
  if (s == "host") return P2pMode::Host;
  if (s == "topo") return P2pMode::Topo;
  throw std::invalid_argument("XEN_P2P_MODE=" + s + ": use peer (the default), host or topo");
}

P2pMode p2p_mode_from_env() { return parse_p2p_mode(std::getenv("XEN_P2P_MODE")); }

const char *p2p_mode_name(P2pMode mode) {
  switch (mode) {
    case P2pMode::Peer: return "peer";
    case P2pMode::Host: return "host";
    case P2pMode::Topo: return "topo";
  }
  return "peer";
}

bool parse_transport_flag(const char *name, const char *value) {
  if (!value || value[0] == '\0' || std::string_view(value) == "0") return false;
  if (std::string_view(value) == "1") return true;
  throw std::invalid_argument(std::string(name) + "=" + value + ": use 0 (the default, also when empty) or 1");
}

TopoScope parse_topo_scope(const char *value) {
  return parse_transport_flag("XEN_P2P_TOPO_RC", value) ? TopoScope::RootComplex : TopoScope::Switch;
}

TopoScope topo_scope_from_env() { return parse_topo_scope(std::getenv("XEN_P2P_TOPO_RC")); }

const char *topo_scope_name(TopoScope scope) {
  switch (scope) {
    case TopoScope::Switch: return "switch";
    case TopoScope::RootComplex: return "rc";
  }
  return "switch";
}

HostTransportTuning host_tuning_from_env() {
  HostTransportTuning t;
  t.small_mail = parse_transport_flag("XEN_HOST_SMALL_MAIL", std::getenv("XEN_HOST_SMALL_MAIL"));
  t.ple_overlap = parse_transport_flag("XEN_HOST_PLE_OVERLAP", std::getenv("XEN_HOST_PLE_OVERLAP"));
  t.flag_wait = parse_transport_flag("XEN_HOST_FLAG_WAIT", std::getenv("XEN_HOST_FLAG_WAIT"));
  t.batch_copy = parse_transport_flag("XEN_HOST_BATCH_COPY", std::getenv("XEN_HOST_BATCH_COPY"));
  return t;
}

std::string describe_host_tuning(const HostTransportTuning &t) {
  std::ostringstream os;
  bool first = true;
  auto emit = [&](const char *k, bool on) {
    if (!on) return;
    if (!first) os << ",";
    first = false;
    os << k << "=1";
  };
  emit("small_mail", t.small_mail);
  emit("ple_overlap", t.ple_overlap);
  emit("flag_wait", t.flag_wait);
  emit("batch_copy", t.batch_copy);
  return first ? std::string("default") : os.str();
}

int owner_share_copy_min_rows(bool host_staged, bool small_mail) {
  return (host_staged && !small_mail) ? 4 : kHostSmallMailShareMinRows;
}

int owner_sum_copy_min_rows(bool host_staged, bool small_mail) {
  return (host_staged && !small_mail) ? 4 : kHostSmallMailSumMinRows;
}

int dflash_owner_sum_min_rows(bool host_staged, bool wire_bf16, bool small_mail) {
  return (host_staged && !wire_bf16 && !small_mail) ? 4 : kHostSmallMailDFlashMinRows;
}

bool should_coalesce_host_d2h(int own_lo, int own_hi, int rows, size_t row_bytes) {
  if (own_lo <= 0 || own_hi >= rows || own_hi <= own_lo) return false;
  return static_cast<size_t>(own_hi - own_lo) * row_bytes <= kHostCoalesceMaxGapBytes;
}

CrossRcRowRange quad_cross_rc_rows(int card, int rows) {
  const int mid = rows * 2 / 4;
  return (card < 2) ? CrossRcRowRange{mid, rows} : CrossRcRowRange{0, mid};
}

uint32_t parse_spin_backoff(const char *value, bool host_staged_default) {
  if (!value || value[0] == '\0') return host_staged_default ? kDefaultHostSpinBackoff : 0u;
  if (!std::isdigit(static_cast<unsigned char>(value[0])))
    throw std::invalid_argument(std::string("XEN_SPIN_BACKOFF=") + value + ": integer GT cycles in 0.." + std::to_string(kMaxSpinBackoff));
  char *end = nullptr;
  const long long n = std::strtoll(value, &end, 10);
  if (end == value || *end != '\0' || n < 0 || n > static_cast<long long>(kMaxSpinBackoff))
    throw std::invalid_argument(std::string("XEN_SPIN_BACKOFF=") + value + ": integer GT cycles in 0.." + std::to_string(kMaxSpinBackoff));
  return static_cast<uint32_t>(n);
}

uint32_t spin_backoff_from_env(bool host_staged_default) { return parse_spin_backoff(std::getenv("XEN_SPIN_BACKOFF"), host_staged_default); }

const char *pci_link_name(PciLink link) {
  switch (link) {
    case PciLink::Unknown: return "unknown";
    case PciLink::SameDevice: return "same-device";
    case PciLink::SharedSwitch: return "shared-switch";
    case PciLink::SameRootPort: return "same-root-port";
    case PciLink::SameRootComplex: return "same-root-complex";
    case PciLink::CrossRootComplex: return "cross-root-complex";
  }
  return "unknown";
}

PciPath parse_sysfs_pci_path(std::string_view canonical_path) {
  PciPath out;
  std::vector<std::string> parts;
  size_t i = 0;
  while (i < canonical_path.size()) {
    while (i < canonical_path.size() && canonical_path[i] == '/') ++i;
    const size_t start = i;
    while (i < canonical_path.size() && canonical_path[i] != '/') ++i;
    if (i > start) parts.push_back(to_lower(canonical_path.substr(start, i - start)));
  }
  // Find the last "pciDDDD:BB" host bridge component, then collect every PCI BDF component below it.
  size_t rc_idx = parts.size();
  for (size_t k = 0; k < parts.size(); ++k)
    if (is_root_complex(parts[k])) rc_idx = k;
  if (rc_idx >= parts.size()) return out;

  std::vector<std::string> bdfs;
  for (size_t k = rc_idx + 1; k < parts.size(); ++k)
    if (is_pci_bdf(parts[k])) bdfs.push_back(parts[k]);
  if (bdfs.empty()) return out;

  out.valid = true;
  out.root_complex = parts[rc_idx];
  out.endpoint = bdfs.back();
  bdfs.pop_back();
  out.bridges = std::move(bdfs);
  return out;
}

PciPath probe_sysfs_pci_path(std::string_view bdf, std::string_view sysfs_root) {
  const std::string norm = normalize_bdf(bdf);
  if (norm.empty() || sysfs_root.empty()) return PciPath{};
  std::error_code ec;
  const std::filesystem::path dev_link = std::filesystem::path(sysfs_root) / "bus" / "pci" / "devices" / norm;
  const std::filesystem::path resolved = std::filesystem::canonical(dev_link, ec);
  if (ec) return PciPath{};
  return parse_sysfs_pci_path(resolved.string());
}

PciLink classify_pci_link(const PciPath &a, const PciPath &b) {
  if (!a.valid || !b.valid) return PciLink::Unknown;
  if (a.endpoint == b.endpoint) return PciLink::SameDevice;
  if (a.root_complex != b.root_complex) return PciLink::CrossRootComplex;
  const size_t n = std::min(a.bridges.size(), b.bridges.size());
  size_t common = 0;
  while (common < n && a.bridges[common] == b.bridges[common]) ++common;
  // Identical full bridge chain + same bus:device (different function of one physical card).
  if (common == a.bridges.size() && common == b.bridges.size() && bdf_bus_dev(a.endpoint) == bdf_bus_dev(b.endpoint))
    return PciLink::SameDevice;
  // common == 0: same pciDDDD:BB host bridge, different CPU root ports (PHB; e.g. octo 00:01.1 vs 00:01.3).
  if (common == 0) return PciLink::SameRootComplex;
  // common == 1: share only bridges[0] (the CPU root port), no PCIe switch bridge below it.
  if (common == 1) return PciLink::SameRootPort;
  // common >= 2: share the CPU root port AND at least one PCIe switch bridge below it (PIX / PXB).
  return PciLink::SharedSwitch;
}

PciTopology PciTopology::from_paths(std::vector<PciPath> paths) {
  PciTopology t;
  t.n = paths.size();
  t.paths = std::move(paths);
  t.links.assign(t.n * t.n, PciLink::Unknown);
  for (size_t a = 0; a < t.n; ++a)
    for (size_t b = 0; b < t.n; ++b) t.links[a * t.n + b] = (a == b) ? PciLink::SameDevice : classify_pci_link(t.paths[a], t.paths[b]);
  return t;
}

PciTopology PciTopology::probe(const std::vector<std::string> &bdfs, std::string_view sysfs_root) {
  std::vector<PciPath> paths;
  paths.reserve(bdfs.size());
  for (const std::string &bdf : bdfs) paths.push_back(probe_sysfs_pci_path(bdf, sysfs_root));
  return from_paths(std::move(paths));
}

PciLink PciTopology::link(size_t a, size_t b) const {
  if (a >= n || b >= n) return PciLink::Unknown;
  return links[a * n + b];
}

bool PciTopology::shares_switch(size_t a, size_t b) const {
  if (a == b) return true;
  const PciLink lk = link(a, b);
  return lk == PciLink::SharedSwitch || lk == PciLink::SameDevice;
}

bool PciTopology::same_root_complex(size_t a, size_t b) const {
  if (a == b) return true;
  const PciLink lk = link(a, b);
  return lk == PciLink::SameDevice || lk == PciLink::SharedSwitch || lk == PciLink::SameRootPort || lk == PciLink::SameRootComplex;
}

bool PciTopology::all_share_switch() const {
  for (size_t a = 0; a < n; ++a)
    for (size_t b = a + 1; b < n; ++b)
      if (!shares_switch(a, b)) return false;
  return true;
}

bool PciTopology::direct_peer(P2pMode mode, size_t a, size_t b, TopoScope scope) const {
  if (a == b) return true;
  switch (mode) {
    case P2pMode::Peer: return true;
    case P2pMode::Host: return false;
    case P2pMode::Topo: return scope == TopoScope::RootComplex ? same_root_complex(a, b) : shares_switch(a, b);
  }
  return true;
}

bool PciTopology::all_direct_peer(P2pMode mode, TopoScope scope) const {
  if (n <= 1) return true;
  if (mode == P2pMode::Peer) return true;
  if (mode == P2pMode::Host) return false;
  for (size_t a = 0; a < n; ++a)
    for (size_t b = a + 1; b < n; ++b)
      if (!direct_peer(mode, a, b, scope)) return false;
  return true;
}

bool PciTopology::pairs_direct_peer(P2pMode mode, TopoScope scope) const {
  if (n < 2 || (n & 1u) != 0u) return false;
  for (size_t a = 0; a < n; a += 2)
    if (!direct_peer(mode, a, a + 1, scope)) return false;
  return true;
}

std::string PciTopology::describe(P2pMode mode, TopoScope scope) const {
  std::ostringstream os;
  const bool all_dir = all_direct_peer(mode, scope);
  const bool hybrid = !all_dir && mode == P2pMode::Topo && pairs_direct_peer(mode, scope);
  os << "mode=" << p2p_mode_name(mode);
  if (mode == P2pMode::Topo && scope == TopoScope::RootComplex) os << "(rc)";
  os << ", effective=" << (all_dir ? "peer" : hybrid ? "hybrid-intra-rc" : "host-staged");
  if (n > 1) {
    size_t sw = 0, dir = 0, total = 0;
    for (size_t a = 0; a < n; ++a)
      for (size_t b = a + 1; b < n; ++b) {
        ++total;
        if (shares_switch(a, b)) ++sw;
        if (direct_peer(mode, a, b, scope)) ++dir;
      }
    if (mode == P2pMode::Topo && scope == TopoScope::RootComplex)
      os << " (" << dir << "/" << total << " pairs direct intra-RC, " << (total - dir) << "/" << total << " host-staged";
    else
      os << " (" << sw << "/" << total << " pairs share a PCIe switch";
    for (size_t a = 0; a < n; ++a)
      for (size_t b = a + 1; b < n; ++b)
        os << "; " << a << "-" << b << ":" << pci_link_name(link(a, b));
    os << ")";
  }
  return os.str();
}

}  // namespace xenithium::util
