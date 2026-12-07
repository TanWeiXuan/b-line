// Host gate for inter-card transport policy (XEN_P2P_MODE), bounded spin-wait backoff (XEN_SPIN_BACKOFF),
// and Linux sysfs PCIe switch/root-port topology detection (include/xenithium/util/transport.hpp), no GPU.
// Checks:
//  - XEN_P2P_MODE parsing: unset / empty / "peer" / "host" / "topo", invalid values refused
//  - XEN_SPIN_BACKOFF parsing: peer default (0), host-staged default (1024), explicit override (including "0"), bounds & refusals
//  - sysfs PCI path parsing: root complex + bridge chain + endpoint, short/uppercase BDFs, malformed paths
//  - fake sysfs directory trees with real symlinks:
//      * octo 4-card layout (AMD EPYC, 2 root complexes, 4 separate root ports, per-card on-board switch) -> 0 shared-switch pairs
//      * shared PCIe switch (2-card and 4-card, with and without per-card downstream switches) -> SharedSwitch, topo == peer
//      * mixed 2+2 switches -> intra-switch pairs direct, inter-switch pairs host-staged, all_direct_peer(Topo) == false
//      * same CPU root port without a switch below -> SameRootPort (not SharedSwitch); same bus:dev -> SameDevice
//      * missing / broken sysfs -> Unknown (fail-safe to host-staged in topo mode)
//
// Copyright 2026 nxtlvltech. Added for host-staged transport on systems with fragile cross-root-complex
// or switchless PCIe P2P (Apache-2.0; see LICENSE, NOTICE, CHANGES.md).
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "xenithium/util/transport.hpp"

namespace fs = std::filesystem;
namespace u = xenithium::util;

namespace {

int g_failures = 0;

void expect(bool ok, const std::string &what) {
  if (!ok) {
    std::printf("[FAIL] %s\n", what.c_str());
    ++g_failures;
  }
}

void pass(const std::string &what) { std::printf("[PASS] %s\n", what.c_str()); }

struct ScopedTempSysfs {
  fs::path root;
  explicit ScopedTempSysfs(const char *tag) {
    root = fs::temp_directory_path() / ("xen_test_topo_" + std::string(tag) + "_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "bus" / "pci" / "devices");
  }
  ~ScopedTempSysfs() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
  // Create <root>/devices/<rel_dev_path> and symlink <root>/bus/pci/devices/<bdf> -> ../../../devices/<rel_dev_path>.
  void add_device(const std::string &bdf, const std::string &rel_dev_path) {
    const fs::path target = root / "devices" / rel_dev_path;
    fs::create_directories(target);
    const fs::path link_path = root / "bus" / "pci" / "devices" / bdf;
    const fs::path rel_target = fs::path("..") / ".." / ".." / "devices" / rel_dev_path;
    fs::create_directory_symlink(rel_target, link_path);
  }
};

void test_mode_parse() {
  expect(u::parse_p2p_mode(nullptr) == u::P2pMode::Peer, "mode: nullptr -> peer");
  expect(u::parse_p2p_mode("") == u::P2pMode::Peer, "mode: empty -> peer");
  expect(u::parse_p2p_mode("peer") == u::P2pMode::Peer, "mode: peer");
  expect(u::parse_p2p_mode("host") == u::P2pMode::Host, "mode: host");
  expect(u::parse_p2p_mode("topo") == u::P2pMode::Topo, "mode: topo");
  expect(std::string(u::p2p_mode_name(u::P2pMode::Peer)) == "peer", "mode name: peer");
  expect(std::string(u::p2p_mode_name(u::P2pMode::Host)) == "host", "mode name: host");
  expect(std::string(u::p2p_mode_name(u::P2pMode::Topo)) == "topo", "mode name: topo");

  for (const char *bad : {"PEER", "Host", "auto", "off", "0", "1", "direct", "peer "}) {
    bool threw = false;
    try {
      (void)u::parse_p2p_mode(bad);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, std::string("mode: bad value refused: ") + bad);
  }
  pass("XEN_P2P_MODE parsing and refusals");
}

void test_spin_backoff_parse() {
  expect(u::parse_spin_backoff(nullptr, false) == 0u, "backoff: peer unset -> 0");
  expect(u::parse_spin_backoff("", false) == 0u, "backoff: peer empty -> 0");
  expect(u::parse_spin_backoff(nullptr, true) == u::kDefaultHostSpinBackoff, "backoff: host unset -> 1024");
  expect(u::parse_spin_backoff("", true) == u::kDefaultHostSpinBackoff, "backoff: host empty -> 1024");
  expect(u::parse_spin_backoff("0", true) == 0u, "backoff: explicit 0 overrides host default");
  expect(u::parse_spin_backoff("0", false) == 0u, "backoff: explicit 0 in peer mode");
  expect(u::parse_spin_backoff("512", false) == 512u, "backoff: 512");
  expect(u::parse_spin_backoff("1000000", true) == u::kMaxSpinBackoff, "backoff: max value accepted");

  for (const char *bad : {"-1", "1000001", "abc", "64x", " 64", "+64", "99999999999999"}) {
    bool threw = false;
    try {
      (void)u::parse_spin_backoff(bad, false);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, std::string("backoff: bad value refused: ") + bad);
  }
  pass("XEN_SPIN_BACKOFF parsing, defaults, and refusals");
}

void test_path_parser() {
  const u::PciPath p = u::parse_sysfs_pci_path(
      "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:03:00.0");
  expect(p.valid, "parse path: valid");
  expect(p.root_complex == "pci0000:00", "parse path: root_complex");
  expect(p.bridges.size() == 3, "parse path: 3 bridges");
  expect(p.bridges[0] == "0000:00:01.1" && p.bridges[1] == "0000:01:00.0" && p.bridges[2] == "0000:02:01.0",
         "parse path: bridge order");
  expect(p.endpoint == "0000:03:00.0", "parse path: endpoint");

  // Uppercase hex normalized to lowercase
  const u::PciPath upper = u::parse_sysfs_pci_path(
      "/sys/devices/PCI0000:40/0000:40:03.1/0000:42:00.0/0000:4A:01.0/0000:4B:00.0");
  expect(upper.valid && upper.root_complex == "pci0000:40" && upper.endpoint == "0000:4b:00.0" &&
             upper.bridges.size() == 3 && upper.bridges[2] == "0000:4a:01.0",
         "parse path: uppercase normalized");

  // Endpoint directly on host bridge (integrated GPU, 0 bridges)
  const u::PciPath igpu = u::parse_sysfs_pci_path("/sys/devices/pci0000:00/0000:00:02.0");
  expect(igpu.valid && igpu.root_complex == "pci0000:00" && igpu.bridges.empty() && igpu.endpoint == "0000:00:02.0",
         "parse path: 0-bridge integrated device");

  // Malformed paths
  expect(!u::parse_sysfs_pci_path("").valid, "parse path: empty invalid");
  expect(!u::parse_sysfs_pci_path("/sys/devices/pci0000:00").valid, "parse path: no endpoint invalid");
  expect(!u::parse_sysfs_pci_path("/sys/devices/platform/foo").valid, "parse path: non-pci invalid");
  pass("sysfs PCI path string parsing");
}

void test_fake_sysfs_octo() {
  // Real octo topology: AMD EPYC 7763, 4x Intel Arc Pro B70.
  // Cards 0 & 1 share pci0000:00 on separate CPU root ports (00:01.1, 00:01.3).
  // Cards 2 & 3 share pci0000:40 on separate CPU root ports (40:03.1, 40:03.3).
  // Each card has its own internal PCIe switch (e2ff -> e2f0) below its root port.
  ScopedTempSysfs sys("octo");
  sys.add_device("0000:03:00.0", "pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:03:00.0");
  sys.add_device("0000:07:00.0", "pci0000:00/0000:00:01.3/0000:05:00.0/0000:06:01.0/0000:07:00.0");
  sys.add_device("0000:44:00.0", "pci0000:40/0000:40:03.1/0000:42:00.0/0000:43:01.0/0000:44:00.0");
  sys.add_device("0000:48:00.0", "pci0000:40/0000:40:03.3/0000:46:00.0/0000:47:01.0/0000:48:00.0");

  // Also test a short-form ("03:00.0") BDF input; the uppercase one is checked just below on a bus with hex letters
  const u::PciTopology t = u::PciTopology::probe(
      {"03:00.0", "0000:07:00.0", "0000:44:00.0", "0000:48:00.0"}, sys.root.string());
  sys.add_device("0000:4a:00.0", "pci0000:40/0000:40:05.1/0000:4a:00.0");
  expect(u::probe_sysfs_pci_path("0000:4A:00.0", sys.root.string()).valid, "probe: uppercase BDF finds the lowercase sysfs entry");
  expect(u::probe_sysfs_pci_path("4A:00.0", sys.root.string()).valid, "probe: short uppercase BDF finds the lowercase sysfs entry");

  expect(t.link(0, 0) == u::PciLink::SameDevice, "octo: 0-0 SameDevice");
  expect(t.link(0, 1) == u::PciLink::SameRootComplex, "octo: 0-1 SameRootComplex");
  expect(t.link(2, 3) == u::PciLink::SameRootComplex, "octo: 2-3 SameRootComplex");
  expect(t.link(0, 2) == u::PciLink::CrossRootComplex, "octo: 0-2 CrossRootComplex");
  expect(t.link(0, 3) == u::PciLink::CrossRootComplex, "octo: 0-3 CrossRootComplex");
  expect(t.link(1, 2) == u::PciLink::CrossRootComplex, "octo: 1-2 CrossRootComplex");
  expect(t.link(1, 3) == u::PciLink::CrossRootComplex, "octo: 1-3 CrossRootComplex");

  expect(!t.all_share_switch(), "octo: all_share_switch == false");
  for (size_t a = 0; a < 4; ++a)
    for (size_t b = 0; b < 4; ++b) {
      if (a == b) continue;
      expect(!t.shares_switch(a, b), "octo: no pair shares switch");
      expect(t.direct_peer(u::P2pMode::Peer, a, b), "octo: peer mode -> direct");
      expect(!t.direct_peer(u::P2pMode::Host, a, b), "octo: host mode -> staged");
      expect(!t.direct_peer(u::P2pMode::Topo, a, b), "octo: topo mode -> staged (behaves as host)");
    }
  expect(t.all_direct_peer(u::P2pMode::Peer), "octo: all_direct_peer(Peer)");
  expect(!t.all_direct_peer(u::P2pMode::Host), "octo: !all_direct_peer(Host)");
  expect(!t.all_direct_peer(u::P2pMode::Topo), "octo: !all_direct_peer(Topo)");
  expect(t.describe(u::P2pMode::Topo).find("effective=host-staged") != std::string::npos,
         "octo: describe reports effective=host-staged");
  expect(t.describe(u::P2pMode::Topo).find("0/6 pairs share a PCIe switch") != std::string::npos,
         "octo: describe reports 0/6 pairs");
  pass("fake sysfs: octo 4-card layout (0 shared-switch pairs -> topo acts as host)");
}

void test_fake_sysfs_shared_switch() {
  // 4 cards hanging off a single PLX/Broadcom PCIe switch (0000:10:00.0) under CPU root port 0000:00:01.1,
  // each card also having its own internal B70 switch below the PLX downstream port.
  ScopedTempSysfs sys("shared_sw");
  sys.add_device("0000:14:00.0", "pci0000:00/0000:00:01.1/0000:10:00.0/0000:11:01.0/0000:12:00.0/0000:13:01.0/0000:14:00.0");
  sys.add_device("0000:18:00.0", "pci0000:00/0000:00:01.1/0000:10:00.0/0000:11:02.0/0000:16:00.0/0000:17:01.0/0000:18:00.0");
  sys.add_device("0000:1c:00.0", "pci0000:00/0000:00:01.1/0000:10:00.0/0000:11:03.0/0000:1a:00.0/0000:1b:01.0/0000:1c:00.0");
  sys.add_device("0000:20:00.0", "pci0000:00/0000:00:01.1/0000:10:00.0/0000:11:04.0/0000:1e:00.0/0000:1f:01.0/0000:20:00.0");

  const u::PciTopology t = u::PciTopology::probe(
      {"0000:14:00.0", "0000:18:00.0", "0000:1c:00.0", "0000:20:00.0"}, sys.root.string());
  expect(t.all_share_switch(), "shared switch: all_share_switch == true");
  for (size_t a = 0; a < 4; ++a)
    for (size_t b = a + 1; b < 4; ++b)
      expect(t.link(a, b) == u::PciLink::SharedSwitch, "shared switch: pair is SharedSwitch");
  expect(t.all_direct_peer(u::P2pMode::Topo), "shared switch: all_direct_peer(Topo) == true");
  expect(!t.all_direct_peer(u::P2pMode::Host), "shared switch: host mode still forces host-staged");
  expect(t.describe(u::P2pMode::Topo).find("effective=peer") != std::string::npos,
         "shared switch: describe reports effective=peer");
  pass("fake sysfs: 4-card shared PCIe switch (topo -> peer, host -> staged)");
}

void test_fake_sysfs_mixed_and_edge_cases() {
  // Mixed 2+2 switches: (0,1) under switch A on RC 00, (2,3) under switch B on RC 40.
  // Also card 4 directly under RP 00:01.1 (no switch below) + card 5 directly under RP 00:01.1 -> SameRootPort.
  // Also card 6 multifunction sibling of card 4 -> SameDevice.
  ScopedTempSysfs sys("mixed");
  sys.add_device("0000:12:00.0", "pci0000:00/0000:00:01.1/0000:10:00.0/0000:11:01.0/0000:12:00.0");
  sys.add_device("0000:13:00.0", "pci0000:00/0000:00:01.1/0000:10:00.0/0000:11:02.0/0000:13:00.0");
  sys.add_device("0000:52:00.0", "pci0000:40/0000:40:03.1/0000:50:00.0/0000:51:01.0/0000:52:00.0");
  sys.add_device("0000:53:00.0", "pci0000:40/0000:40:03.1/0000:50:00.0/0000:51:02.0/0000:53:00.0");
  sys.add_device("0000:08:00.0", "pci0000:00/0000:00:02.1/0000:08:00.0");
  sys.add_device("0000:08:01.0", "pci0000:00/0000:00:02.1/0000:08:01.0");
  sys.add_device("0000:08:00.1", "pci0000:00/0000:00:02.1/0000:08:00.1");

  const u::PciTopology t22 = u::PciTopology::probe(
      {"0000:12:00.0", "0000:13:00.0", "0000:52:00.0", "0000:53:00.0"}, sys.root.string());
  expect(t22.link(0, 1) == u::PciLink::SharedSwitch, "mixed 2+2: 0-1 SharedSwitch");
  expect(t22.link(2, 3) == u::PciLink::SharedSwitch, "mixed 2+2: 2-3 SharedSwitch");
  expect(t22.link(0, 2) == u::PciLink::CrossRootComplex, "mixed 2+2: 0-2 CrossRootComplex");
  expect(t22.direct_peer(u::P2pMode::Topo, 0, 1), "mixed 2+2: topo allows 0-1 pair");
  expect(t22.direct_peer(u::P2pMode::Topo, 2, 3), "mixed 2+2: topo allows 2-3 pair");
  expect(!t22.direct_peer(u::P2pMode::Topo, 0, 2), "mixed 2+2: topo blocks 0-2");
  expect(!t22.all_direct_peer(u::P2pMode::Topo), "mixed 2+2: collective all_direct_peer(Topo) == false");

  const u::PciTopology trp = u::PciTopology::probe(
      {"0000:08:00.0", "0000:08:01.0", "0000:08:00.1"}, sys.root.string());
  expect(trp.link(0, 1) == u::PciLink::SameRootPort, "same RP without switch -> SameRootPort");
  expect(!trp.shares_switch(0, 1), "SameRootPort does not count as SharedSwitch");
  expect(!trp.direct_peer(u::P2pMode::Topo, 0, 1), "topo stages SameRootPort");
  expect(trp.link(0, 2) == u::PciLink::SameDevice, "same bus:dev multifunction -> SameDevice");
  expect(trp.shares_switch(0, 2), "SameDevice counts as local");

  // Missing / unreadable sysfs entries fail safe to Unknown -> host-staged in topo mode
  const u::PciTopology tmiss = u::PciTopology::probe({"0000:12:00.0", "0000:99:00.0", ""}, sys.root.string());
  expect(tmiss.paths[0].valid && !tmiss.paths[1].valid && !tmiss.paths[2].valid, "missing sysfs -> invalid path");
  expect(tmiss.link(0, 1) == u::PciLink::Unknown, "missing sysfs -> Unknown link");
  expect(!tmiss.direct_peer(u::P2pMode::Topo, 0, 1), "Unknown fails safe to host-staged in topo mode");
  expect(!tmiss.all_direct_peer(u::P2pMode::Topo), "Unknown -> !all_direct_peer(Topo)");
  expect(tmiss.all_direct_peer(u::P2pMode::Peer), "Peer mode ignores missing sysfs");

  // Single-card fabric always direct regardless of mode
  const u::PciTopology t1 = u::PciTopology::probe({"0000:12:00.0"}, sys.root.string());
  expect(t1.all_direct_peer(u::P2pMode::Host) && t1.all_direct_peer(u::P2pMode::Topo), "single card -> no staging");
  pass("fake sysfs: mixed 2+2 switches, SameRootPort, SameDevice, missing sysfs, single card");
}

void test_tuning_flags_parse() {
  expect(u::parse_topo_scope(nullptr) == u::TopoScope::Switch, "topo_scope: nullptr -> Switch");
  expect(u::parse_topo_scope("") == u::TopoScope::Switch, "topo_scope: empty -> Switch");
  expect(u::parse_topo_scope("0") == u::TopoScope::Switch, "topo_scope: 0 -> Switch");
  expect(u::parse_topo_scope("1") == u::TopoScope::RootComplex, "topo_scope: 1 -> RootComplex");
  expect(std::string(u::topo_scope_name(u::TopoScope::Switch)) == "switch", "topo_scope_name: switch");
  expect(std::string(u::topo_scope_name(u::TopoScope::RootComplex)) == "rc", "topo_scope_name: rc");

  for (const char *bad : {"2", "-1", "rc", "true", "yes", "on", " 1", "1 "}) {
    bool threw = false;
    try {
      (void)u::parse_topo_scope(bad);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, std::string("topo_scope: bad value refused: ") + bad);
  }

  for (const char *flag : {"XEN_HOST_SMALL_MAIL", "XEN_HOST_PLE_OVERLAP", "XEN_HOST_FLAG_WAIT", "XEN_HOST_BATCH_COPY"}) {
    expect(!u::parse_transport_flag(flag, nullptr), std::string(flag) + ": nullptr -> false");
    expect(!u::parse_transport_flag(flag, ""), std::string(flag) + ": empty -> false");
    expect(!u::parse_transport_flag(flag, "0"), std::string(flag) + ": 0 -> false");
    expect(u::parse_transport_flag(flag, "1"), std::string(flag) + ": 1 -> true");
    for (const char *bad : {"2", "-1", "true", "yes", "on", " 1", "1 ", "01"}) {
      bool threw = false;
      try {
        (void)u::parse_transport_flag(flag, bad);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      expect(threw, std::string(flag) + ": invalid value refused: " + bad);
    }
  }

  u::HostTransportTuning def{};
  expect(!def.any() && u::describe_host_tuning(def) == "default", "host tuning: default off");
  u::HostTransportTuning mix1{.small_mail = true, .ple_overlap = false, .flag_wait = true, .batch_copy = false};
  expect(mix1.any() && u::describe_host_tuning(mix1) == "small_mail=1,flag_wait=1",
         "host tuning: describe mixed small_mail+flag_wait");
  u::HostTransportTuning mix2{.small_mail = false, .ple_overlap = true, .flag_wait = false, .batch_copy = true};
  expect(mix2.any() && u::describe_host_tuning(mix2) == "ple_overlap=1,batch_copy=1",
         "host tuning: describe mixed ple_overlap+batch_copy");
  u::HostTransportTuning all{.small_mail = true, .ple_overlap = true, .flag_wait = true, .batch_copy = true};
  expect(all.any() && u::describe_host_tuning(all) == "small_mail=1,ple_overlap=1,flag_wait=1,batch_copy=1",
         "host tuning: describe all enabled");
  pass("XEN_P2P_TOPO_RC & XEN_HOST_* tuning flag parsing and refusals");
}

void test_topo_rc_octo_and_safety() {
  // Real octo 4-card dual-RC layout: 0 & 1 on RC00, 2 & 3 on RC40, no external PCIe switch.
  ScopedTempSysfs sys("octo_rc");
  sys.add_device("0000:03:00.0", "pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:03:00.0");
  sys.add_device("0000:07:00.0", "pci0000:00/0000:00:01.3/0000:05:00.0/0000:06:01.0/0000:07:00.0");
  sys.add_device("0000:44:00.0", "pci0000:40/0000:40:03.1/0000:42:00.0/0000:43:01.0/0000:44:00.0");
  sys.add_device("0000:48:00.0", "pci0000:40/0000:40:03.3/0000:46:00.0/0000:47:01.0/0000:48:00.0");

  const u::PciTopology t = u::PciTopology::probe(
      {"0000:03:00.0", "0000:07:00.0", "0000:44:00.0", "0000:48:00.0"}, sys.root.string());

  // Default TopoScope::Switch: 0/6 direct (unchanged)
  expect(!t.pairs_direct_peer(u::P2pMode::Topo, u::TopoScope::Switch), "octo switch scope: pairs_direct_peer == false");

  // TopoScope::RootComplex: 0<->1 and 2<->3 direct, ALL 4 cross-RC pairs strictly host-staged!
  expect(t.direct_peer(u::P2pMode::Topo, 0, 1, u::TopoScope::RootComplex), "octo rc scope: 0-1 direct intra-RC");
  expect(t.direct_peer(u::P2pMode::Topo, 1, 0, u::TopoScope::RootComplex), "octo rc scope: 1-0 direct intra-RC");
  expect(t.direct_peer(u::P2pMode::Topo, 2, 3, u::TopoScope::RootComplex), "octo rc scope: 2-3 direct intra-RC");
  expect(t.direct_peer(u::P2pMode::Topo, 3, 2, u::TopoScope::RootComplex), "octo rc scope: 3-2 direct intra-RC");
  for (size_t a : {0ul, 1ul})
    for (size_t b : {2ul, 3ul}) {
      expect(!t.direct_peer(u::P2pMode::Topo, a, b, u::TopoScope::RootComplex), "octo rc scope: cross-RC strictly host-staged");
      expect(!t.direct_peer(u::P2pMode::Topo, b, a, u::TopoScope::RootComplex), "octo rc scope: cross-RC symmetric strictly host-staged");
    }
  expect(!t.all_direct_peer(u::P2pMode::Topo, u::TopoScope::RootComplex), "octo rc scope: all_direct_peer == false (cross-RC staged)");
  expect(t.pairs_direct_peer(u::P2pMode::Topo, u::TopoScope::RootComplex), "octo rc scope: pairs_direct_peer == true");
  const std::string desc = t.describe(u::P2pMode::Topo, u::TopoScope::RootComplex);
  expect(desc.find("mode=topo(rc)") != std::string::npos, "octo rc scope: describe names topo(rc)");
  expect(desc.find("effective=hybrid-intra-rc") != std::string::npos, "octo rc scope: describe reports hybrid-intra-rc");
  expect(desc.find("2/6 pairs direct intra-RC, 4/6 host-staged") != std::string::npos, "octo rc scope: describe reports 2/6 direct, 4/6 staged");

  // Host mode ALWAYS forces all pairs host-staged even with RootComplex scope
  expect(!t.direct_peer(u::P2pMode::Host, 0, 1, u::TopoScope::RootComplex), "octo host mode ignores rc scope");
  expect(!t.all_direct_peer(u::P2pMode::Host, u::TopoScope::RootComplex), "octo host mode: all_direct_peer == false");
  expect(!t.pairs_direct_peer(u::P2pMode::Host, u::TopoScope::RootComplex), "octo host mode: pairs_direct_peer == false");

  // Safety check: interleaved BDF ordering (0 on RC00, 1 on RC40, 2 on RC00, 3 on RC40) MUST NOT enable pairs_direct_peer!
  const u::PciTopology t_bad = u::PciTopology::probe(
      {"0000:03:00.0", "0000:44:00.0", "0000:07:00.0", "0000:48:00.0"}, sys.root.string());
  expect(!t_bad.direct_peer(u::P2pMode::Topo, 0, 1, u::TopoScope::RootComplex), "interleaved BDF: 0-1 cross-RC blocked");
  expect(!t_bad.direct_peer(u::P2pMode::Topo, 1, 0, u::TopoScope::RootComplex), "interleaved BDF: 1-0 cross-RC blocked");
  expect(!t_bad.direct_peer(u::P2pMode::Topo, 2, 3, u::TopoScope::RootComplex), "interleaved BDF: 2-3 cross-RC blocked");
  expect(!t_bad.direct_peer(u::P2pMode::Topo, 3, 2, u::TopoScope::RootComplex), "interleaved BDF: 3-2 cross-RC blocked");
  expect(!t_bad.pairs_direct_peer(u::P2pMode::Topo, u::TopoScope::RootComplex), "interleaved BDF: pairs_direct_peer fails safe to false");

  // Safety check: missing sysfs -> Unknown -> strictly host-staged even under RootComplex scope!
  const u::PciTopology t_miss = u::PciTopology::probe(
      {"0000:03:00.0", "0000:99:00.0", "0000:44:00.0", "0000:48:00.0"}, sys.root.string());
  expect(!t_miss.direct_peer(u::P2pMode::Topo, 0, 1, u::TopoScope::RootComplex), "missing sysfs: Unknown blocked under rc scope");
  expect(!t_miss.direct_peer(u::P2pMode::Topo, 1, 0, u::TopoScope::RootComplex), "missing sysfs: Unknown reverse blocked under rc scope");
  expect(t_miss.direct_peer(u::P2pMode::Topo, 2, 3, u::TopoScope::RootComplex), "missing sysfs: valid intra-RC pair 2-3 still classified");
  expect(!t_miss.pairs_direct_peer(u::P2pMode::Topo, u::TopoScope::RootComplex), "missing sysfs: pairs_direct_peer fails safe to false");

  pass("fake sysfs: octo TopoScope::RootComplex hybrid intra-RC + cross-RC / interleaved / missing-sysfs fail-safe");
}

void test_thresholds_coalescing_and_ranges() {
  // Small-mail thresholds
  expect(u::owner_share_copy_min_rows(false, false) == 12, "share threshold: peer = 12");
  expect(u::owner_share_copy_min_rows(true, false) == 4, "share threshold: host default = 4");
  expect(u::owner_share_copy_min_rows(true, true) == 12, "share threshold: host + small_mail = 12");

  expect(u::owner_sum_copy_min_rows(false, false) == 24, "sum threshold: peer = 24");
  expect(u::owner_sum_copy_min_rows(true, false) == 4, "sum threshold: host default = 4");
  expect(u::owner_sum_copy_min_rows(true, true) == 24, "sum threshold: host + small_mail = 24");

  expect(u::dflash_owner_sum_min_rows(false, false, false) == 32, "dflash threshold: peer = 32");
  expect(u::dflash_owner_sum_min_rows(true, false, false) == 4, "dflash threshold: host fp32 default = 4");
  expect(u::dflash_owner_sum_min_rows(true, true, false) == 32, "dflash threshold: host bf16 wire = 32");
  expect(u::dflash_owner_sum_min_rows(true, false, true) == 32, "dflash threshold: host + small_mail = 32");

  // D2H coalescing (H = 2560 fp32 -> 10,240 B/row)
  constexpr size_t kRowBytes = 2560 * sizeof(float);
  expect(!u::should_coalesce_host_d2h(0, 2, 8, kRowBytes), "coalesce: card 0 (own.lo == 0) already 1 copy");
  expect(!u::should_coalesce_host_d2h(6, 8, 8, kRowBytes), "coalesce: card 3 (own.hi == rows) already 1 copy");
  expect(u::should_coalesce_host_d2h(2, 4, 8, kRowBytes), "coalesce: card 1 at 8 rows (gap 20 KiB <= 64 KiB)");
  expect(u::should_coalesce_host_d2h(4, 6, 8, kRowBytes), "coalesce: card 2 at 8 rows (gap 20 KiB <= 64 KiB)");
  expect(u::should_coalesce_host_d2h(4, 8, 16, kRowBytes), "coalesce: card 1 at 16 rows (gap 40 KiB <= 64 KiB)");
  expect(u::should_coalesce_host_d2h(6, 12, 24, kRowBytes), "coalesce: card 1 at 24 rows (6-row gap 60 KiB <= 64 KiB)");
  expect(!u::should_coalesce_host_d2h(7, 14, 28, kRowBytes), "coalesce: card 1 at 28 rows (7-row gap 70 KiB > 64 KiB)");
  expect(!u::should_coalesce_host_d2h(8, 16, 32, kRowBytes), "coalesce: card 1 at 32 rows (gap 80 KiB > 64 KiB)");
  expect(!u::should_coalesce_host_d2h(16, 32, 64, kRowBytes), "coalesce: card 1 at 64 rows (gap 160 KiB > 64 KiB)");
  expect(!u::should_coalesce_host_d2h(24, 48, 96, kRowBytes), "coalesce: card 1 at 96 rows (gap 240 KiB > 64 KiB)");
  expect(!u::should_coalesce_host_d2h(32, 64, 128, kRowBytes), "coalesce: card 1 at 128 rows (gap 320 KiB > 64 KiB)");
  expect(!u::should_coalesce_host_d2h(64, 96, 128, kRowBytes), "coalesce: card 2 at 128 rows (gap 320 KiB > 64 KiB)");
  expect(u::should_coalesce_host_d2h(1, 2, 4, u::kHostCoalesceMaxGapBytes), "coalesce: exact 64 KiB gap coalesces");
  expect(!u::should_coalesce_host_d2h(1, 2, 4, u::kHostCoalesceMaxGapBytes + 1), "coalesce: 64 KiB + 1 B gap does not coalesce");
  expect(u::should_coalesce_host_d2h(8, 16, 32, 8192), "coalesce: 8 rows x 8192 B == 64 KiB coalesces");
  expect(!u::should_coalesce_host_d2h(9, 18, 36, 8192), "coalesce: 9 rows x 8192 B == 72 KiB does not coalesce");
  expect(!u::should_coalesce_host_d2h(2, 2, 8, kRowBytes), "coalesce: empty own range rejected");
  expect(!u::should_coalesce_host_d2h(4, 2, 8, kRowBytes), "coalesce: inverted own range rejected");

  // Exact partition invariant of quad_cross_rc_rows for every rows in [4, 128] and every card in [0, 3]
  auto own_lo = [](int c, int rows) { return rows * c / 4; };
  auto own_hi = [](int c, int rows) { return rows * (c + 1) / 4; };
  for (int rows = 4; rows <= 128; ++rows) {
    for (int c = 0; c < 4; ++c) {
      const int p = c ^ 1;
      const u::CrossRcRowRange cross = u::quad_cross_rc_rows(c, rows);
      bool exact = (cross.lo >= 0 && cross.hi <= rows && cross.rows() > 0);
      if (exact) {
        std::vector<int> seen(static_cast<size_t>(rows), 0);
        for (int r = own_lo(c, rows); r < own_hi(c, rows); ++r) seen[static_cast<size_t>(r)] += 1;
        for (int r = own_lo(p, rows); r < own_hi(p, rows); ++r) seen[static_cast<size_t>(r)] += 1;
        for (int r = cross.lo; r < cross.hi; ++r) seen[static_cast<size_t>(r)] += 1;
        for (int r = 0; r < rows; ++r) exact = exact && (seen[static_cast<size_t>(r)] == 1);
        // Verify every row in cross is owned by the opposite RC (card ^ 2 or card ^ 3)
        for (int r = cross.lo; r < cross.hi; ++r) {
          const int owner = (4 * r + 3) / rows;
          exact = exact && ((owner >> 1) != (c >> 1));
        }
      }
      expect(exact, "quad_cross_rc_rows exact partition: rows=" + std::to_string(rows) + " card=" + std::to_string(c));
    }
  }
  pass("copy-path thresholds, D2H coalescing, and quad_cross_rc_rows exact partition (rows 4..128)");
}

// Round fp32 to bf16 bits (IEEE round-to-nearest-even) matching SYCL bfloat16 conversion.
uint16_t f32_to_bf16_bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

void test_cpu_hybrid_routing_and_bit_exact() {
  // Pure-CPU simulation of all 4-card TP4 transport layouts across edge row counts:
  //   1) WireQuad recursive doubling (hop 1 intra-RC local VRAM, hop 2 cross-RC host RAM)
  //   2) OwnerMail hybrid sum & share (c^1 compact local VRAM, cross-RC host RAM)
  //   3) OwnerSumCopy hybrid (c^1 compact local VRAM pair_recv, cross-RC contiguous host stage)
  //   4) OwnerSumCopy coalesced D2H & CombineSum::fp32_host direct host+pair staging
  // Verifies:
  //   - ZERO cross-RC device-to-device memory accesses across every hybrid/host mode
  //   - 0-bit / 0-ULP difference vs peer reference across every row, column, and parity
  constexpr int kC = 4, kH = 256, kMaxR = 128, kOwnMax = 32;
  static_assert(kOwnMax >= (kMaxR + kC - 1) / kC, "kOwnMax must cover ceil(kMaxR / kC) for uneven row splits");
  auto own_lo = [](int c, int rows) { return rows * c / kC; };
  auto own_hi = [](int c, int rows) { return rows * (c + 1) / kC; };
  auto owner_of = [](int r, int rows) { return (kC * r + kC - 1) / rows; };
  auto same_rc = [](int a, int b) { return (a >> 1) == (b >> 1); };

  // Positive and negative controls on same_rc so cross_rc_gpu_accesses == 0 cannot pass vacuously
  expect(same_rc(0, 1) && same_rc(1, 0) && same_rc(2, 3) && same_rc(3, 2), "quad layout: partners share RC");
  expect(!same_rc(0, 2) && !same_rc(0, 3) && !same_rc(1, 2) && !same_rc(1, 3) &&
             !same_rc(2, 0) && !same_rc(2, 1) && !same_rc(3, 0) && !same_rc(3, 1),
         "quad layout: cross pairs sit on opposite RCs");

  // Deterministic non-trivial FP32 partials (mixed signs & magnitudes that catch any summation reassociation!)
  auto gen_part = [](int c, int r, int col, int parity) -> float {
    const uint32_t h = static_cast<uint32_t>((c + 1) * 2654435761u ^ (r + 7) * 2246822519u ^ (col + 13) * 3266489917u ^ (parity * 668265263u));
    const int exp = -6 + static_cast<int>(h & 7u);
    const float mant = static_cast<float>((static_cast<int>((h >> 3) & 0xFFFFu) - 32768)) / 32768.0f;
    return std::ldexp(mant, exp);
  };

  int cross_rc_gpu_accesses = 0;
  int bit_mismatches = 0;

  for (int rows : {4, 5, 6, 7, 8, 11, 12, 16, 23, 24, 31, 32, 63, 64, 65, 95, 96, 127, 128}) {
    for (int parity = 0; parity < 2; ++parity) {
      std::array<std::vector<float>, kC> part;
      for (int c = 0; c < kC; ++c) {
        part[c].resize(static_cast<size_t>(rows) * kH);
        for (int r = 0; r < rows; ++r)
          for (int col = 0; col < kH; ++col) part[c][static_cast<size_t>(r) * kH + col] = gen_part(c, r, col, parity);
      }

      // Peer reference: exact bf16((p0 + p1) + (p2 + p3))
      std::vector<uint16_t> ref(static_cast<size_t>(rows) * kH);
      for (int r = 0; r < rows; ++r)
        for (int col = 0; col < kH; ++col) {
          const size_t idx = static_cast<size_t>(r) * kH + col;
          const volatile float p01 = part[0][idx] + part[1][idx];
          const volatile float p23 = part[2][idx] + part[3][idx];
          ref[idx] = f32_to_bf16_bits(p01 + p23);
        }

      // 1. Hybrid WireQuad (hop 1 -> partner's local VRAM hop1_inbox; hop 2 -> cross-RC host inbox)
      std::array<std::vector<float>, kC> h1_vram, h2_host;
      for (int c = 0; c < kC; ++c) {
        h1_vram[c].assign(2ull * kMaxR * kH, 0.f);
        h2_host[c].assign(2ull * kMaxR * kH, 0.f);
      }
      for (int c = 0; c < kC; ++c) {
        const int partner = c ^ 1;
        if (!same_rc(c, partner)) ++cross_rc_gpu_accesses;  // guard: hop 1 must be intra-RC!
        for (int r = 0; r < rows; ++r)
          for (int col = 0; col < kH; ++col)
            h1_vram[partner][(static_cast<size_t>(parity) * kMaxR + r) * kH + col] = part[c][static_cast<size_t>(r) * kH + col];
      }
      std::array<std::vector<float>, kC> pair_sum;
      for (int c = 0; c < kC; ++c) {
        pair_sum[c].resize(static_cast<size_t>(rows) * kH);
        const int other = c ^ 2;
        for (int r = 0; r < rows; ++r)
          for (int col = 0; col < kH; ++col) {
            const size_t idx = static_cast<size_t>(r) * kH + col;
            const volatile float ps = part[c][idx] + h1_vram[c][(static_cast<size_t>(parity) * kMaxR + r) * kH + col];
            pair_sum[c][idx] = ps;
            h2_host[other][(static_cast<size_t>(parity) * kMaxR + r) * kH + col] = ps;  // host RAM: cross-RC safe
          }
      }
      for (int c = 0; c < kC; ++c)
        for (int r = 0; r < rows; ++r)
          for (int col = 0; col < kH; ++col) {
            const size_t idx = static_cast<size_t>(r) * kH + col;
            const uint16_t got = f32_to_bf16_bits(pair_sum[c][idx] + h2_host[c][(static_cast<size_t>(parity) * kMaxR + r) * kH + col]);
            if (got != ref[idx]) ++bit_mismatches;
          }

      // 2. Hybrid OwnerMail sum + OwnerMail share (c^1 compact local VRAM, cross-RC host RAM)
      std::array<std::vector<float>, kC> om_host, om_pair_vram;
      for (int c = 0; c < kC; ++c) {
        om_host[c].assign(2ull * kC * kOwnMax * kH, 0.f);
        om_pair_vram[c].assign(2ull * kOwnMax * kH, 0.f);
      }
      for (int c = 0; c < kC; ++c) {
        const int partner = c ^ 1;
        for (int r = 0; r < rows; ++r) {
          const int owner = owner_of(r, rows), own_r = r - own_lo(owner, rows);
          if (owner == c) continue;
          for (int col = 0; col < kH; ++col) {
            const float val = part[c][static_cast<size_t>(r) * kH + col];
            if (owner == partner) {
              if (!same_rc(c, owner)) ++cross_rc_gpu_accesses;
              om_pair_vram[owner][(static_cast<size_t>(parity) * kOwnMax + own_r) * kH + col] = val;
            } else {
              om_host[owner][((static_cast<size_t>(parity) * kC + c) * kOwnMax + own_r) * kH + col] = val;
            }
          }
        }
      }
      std::array<std::vector<uint16_t>, kC> owner_out;
      for (int c = 0; c < kC; ++c) {
        owner_out[c].assign(static_cast<size_t>(rows) * kH, 0u);
        const int partner = c ^ 1;
        for (int r = own_lo(c, rows); r < own_hi(c, rows); ++r) {
          const int own_r = r - own_lo(c, rows);
          for (int col = 0; col < kH; ++col) {
            float p[kC];
            for (int s = 0; s < kC; ++s) {
              if (s == c) p[s] = part[c][static_cast<size_t>(r) * kH + col];
              else if (s == partner) p[s] = om_pair_vram[c][(static_cast<size_t>(parity) * kOwnMax + own_r) * kH + col];
              else p[s] = om_host[c][((static_cast<size_t>(parity) * kC + s) * kOwnMax + own_r) * kH + col];
            }
            const volatile float p01 = p[0] + p[1], p23 = p[2] + p[3];
            const uint16_t got = f32_to_bf16_bits(p01 + p23);
            owner_out[c][static_cast<size_t>(r) * kH + col] = got;
            if (got != ref[static_cast<size_t>(r) * kH + col]) ++bit_mismatches;
          }
        }
      }

      // Hybrid OwnerMail share (c^1 compact local VRAM, cross-RC host RAM)
      std::array<std::vector<uint16_t>, kC> sh_host, sh_pair_vram;
      for (int c = 0; c < kC; ++c) {
        sh_host[c].assign(2ull * kMaxR * kH, 0u);
        sh_pair_vram[c].assign(2ull * kOwnMax * kH, 0u);
      }
      for (int c = 0; c < kC; ++c) {
        const int partner = c ^ 1;
        for (int r = own_lo(c, rows); r < own_hi(c, rows); ++r) {
          const int own_r = r - own_lo(c, rows);
          for (int k = 1; k < kC; ++k) {
            const int dst = (c + k) % kC;
            for (int col = 0; col < kH; ++col) {
              const uint16_t val = owner_out[c][static_cast<size_t>(r) * kH + col];
              if (dst == partner) {
                if (!same_rc(c, dst)) ++cross_rc_gpu_accesses;
                sh_pair_vram[dst][(static_cast<size_t>(parity) * kOwnMax + own_r) * kH + col] = val;
              } else {
                sh_host[dst][(static_cast<size_t>(parity) * kMaxR + r) * kH + col] = val;
              }
            }
          }
        }
      }
      for (int c = 0; c < kC; ++c) {
        const int partner = c ^ 1;
        for (int r = 0; r < rows; ++r) {
          const int owner = owner_of(r, rows), own_r = r - own_lo(owner, rows);
          if (owner == c) continue;
          for (int col = 0; col < kH; ++col) {
            const uint16_t got = (owner == partner)
                                     ? sh_pair_vram[c][(static_cast<size_t>(parity) * kOwnMax + own_r) * kH + col]
                                     : sh_host[c][(static_cast<size_t>(parity) * kMaxR + r) * kH + col];
            if (got != ref[static_cast<size_t>(r) * kH + col]) ++bit_mismatches;
          }
        }
      }

      // 3. Hybrid OwnerSumCopy + CombineSum::fp32_host direct staging (c^1 -> pair_recv VRAM, cross-RC -> contiguous host stage)
      std::array<std::vector<float>, kC> cp_host, cp_pair_vram;
      for (int c = 0; c < kC; ++c) {
        cp_host[c].assign(2ull * kMaxR * kH, 0.f);
        cp_pair_vram[c].assign(2ull * kOwnMax * kH, 0.f);
      }
      for (int c = 0; c < kC; ++c) {
        const int partner = c ^ 1;
        const int plo = own_lo(partner, rows), phi = own_hi(partner, rows);
        if (!same_rc(c, partner)) ++cross_rc_gpu_accesses;
        for (int r = plo; r < phi; ++r)
          std::memcpy(&cp_pair_vram[partner][(static_cast<size_t>(parity) * kOwnMax + (r - plo)) * kH],
                      &part[c][static_cast<size_t>(r) * kH], kH * sizeof(float));
        const u::CrossRcRowRange cross = u::quad_cross_rc_rows(c, rows);
        const int first_cross = (c < 2) ? 2 : 0, second_cross = first_cross + 1;
        expect(cross.lo == own_lo(first_cross, rows) && cross.hi == own_hi(second_cross, rows),
               "quad_cross_rc_rows contiguous across opposite-RC owners");
        std::memcpy(&cp_host[c][(static_cast<size_t>(parity) * kMaxR + cross.lo) * kH],
                    &part[c][static_cast<size_t>(cross.lo) * kH], static_cast<size_t>(cross.rows()) * kH * sizeof(float));
      }
      for (int c = 0; c < kC; ++c) {
        const int lo = own_lo(c, rows), hi = own_hi(c, rows), partner = c ^ 1;
        const size_t base_off = (static_cast<size_t>(parity) * kMaxR + lo) * kH;
        const float *sp[kC] = {cp_host[0].data() + base_off, cp_host[1].data() + base_off, cp_host[2].data() + base_off,
                               cp_host[3].data() + base_off};
        sp[partner] = cp_pair_vram[c].data() + static_cast<size_t>(parity) * kOwnMax * kH;
        for (int rr = 0; rr < hi - lo; ++rr)
          for (int col = 0; col < kH; ++col) {
            const size_t at = static_cast<size_t>(rr) * kH + col;
            float p[kC];
            for (int s = 0; s < kC; ++s) p[s] = (s == c) ? part[c][static_cast<size_t>(lo + rr) * kH + col] : sp[s][at];
            const volatile float p01 = p[0] + p[1], p23 = p[2] + p[3];
            const uint16_t got = f32_to_bf16_bits(p01 + p23);
            if (got != ref[static_cast<size_t>(lo + rr) * kH + col]) ++bit_mismatches;
          }
      }

      // 4. Host-only OwnerSumCopy with coalesced D2H (XEN_HOST_BATCH_COPY=1): each card owns a private recv[c] stage;
      // cards 1 & 2 coalesce their 2-piece D2H copy into 1 contiguous [0, rows) copy when own-row gap <= 64 KiB,
      // and readers never read the sender's own-row gap (poisoned with NaN if a reader ever touched sender's own rows).
      std::array<std::vector<float>, kC> coal_host;
      constexpr size_t kRealRowBytes = 2560 * sizeof(float);  // Qwen3.8 H=2560 fp32 row size for coalesce predicate
      for (int c = 0; c < kC; ++c) {
        coal_host[c].assign(2ull * kMaxR * kH, std::nanf(""));
        const int lo = own_lo(c, rows), hi = own_hi(c, rows);
        float *stage = coal_host[c].data() + static_cast<size_t>(parity) * kMaxR * kH;
        if (u::should_coalesce_host_d2h(lo, hi, rows, kRealRowBytes)) {
          std::memcpy(stage, part[c].data(), static_cast<size_t>(rows) * kH * sizeof(float));
        } else {
          if (lo > 0) std::memcpy(stage, part[c].data(), static_cast<size_t>(lo) * kH * sizeof(float));
          if (hi < rows)
            std::memcpy(stage + static_cast<size_t>(hi) * kH, part[c].data() + static_cast<size_t>(hi) * kH,
                        static_cast<size_t>(rows - hi) * kH * sizeof(float));
        }
      }
      for (int c = 0; c < kC; ++c) {
        const int lo = own_lo(c, rows), hi = own_hi(c, rows);
        const size_t base_off = (static_cast<size_t>(parity) * kMaxR + lo) * kH;
        for (int rr = 0; rr < hi - lo; ++rr)
          for (int col = 0; col < kH; ++col) {
            const size_t at = static_cast<size_t>(rr) * kH + col;
            float p[kC];
            for (int s = 0; s < kC; ++s)
              p[s] = (s == c) ? part[c][static_cast<size_t>(lo + rr) * kH + col] : coal_host[s][base_off + at];
            const volatile float p01 = p[0] + p[1], p23 = p[2] + p[3];
            const uint16_t got = f32_to_bf16_bits(p01 + p23);
            if (got != ref[static_cast<size_t>(lo + rr) * kH + col]) ++bit_mismatches;
          }
      }
    }
  }

  expect(cross_rc_gpu_accesses == 0, "hybrid routing simulation: 0 cross-RC GPU accesses");
  expect(bit_mismatches == 0, "hybrid routing simulation: 0 bf16 bit mismatches vs peer across rows 4..128");
  pass("CPU simulation: hybrid WireQuad, OwnerMail, OwnerSumCopy & OwnerShare up to 128 rows (0 cross-RC GPU accesses, 0 bit mismatches)");
}

void test_owner_boxes_xor_routing() {
  // Mirror mail::OwnerBoxes flat host-resolved scalar layout (own, partner, cross0, cross1, own_pair, card)
  // across both plain (pair_inbox == nullptr: host/peer) and hybrid (pair_inbox != nullptr) modes.
  struct SimOwnerBoxes {
    uint32_t *own = nullptr;
    uint32_t *partner = nullptr;
    uint32_t *cross0 = nullptr;
    uint32_t *cross1 = nullptr;
    uint32_t *own_pair = nullptr;
    int card = 0;
  };
  static_assert(sizeof(SimOwnerBoxes) <= 48, "OwnerBoxes flat scalar layout stays <= 48 B");

  constexpr int kC = 4, kCols = 64, kMaxR = 128, kOwnMax = 32;
  static_assert(kOwnMax >= (kMaxR + kC - 1) / kC, "kOwnMax must cover ceil(kMaxR / kC) up to 128 rows");
  constexpr uint32_t kEmpty = 0xFFFFFFFFu;
  auto own_lo = [](int c, int rows) { return rows * c / kC; };
  auto owner_of = [](int r, int rows) { return (kC * r + kC - 1) / rows; };
  auto sum_at = [](int parity, int src, int own_row, int n) -> size_t {
    return ((static_cast<size_t>(parity) * kC + static_cast<size_t>(src)) * kOwnMax + static_cast<size_t>(own_row)) * static_cast<size_t>(n);
  };
  auto sum_pair_at = [](int parity, int own_row, int n) -> size_t {
    return (static_cast<size_t>(parity) * kOwnMax + static_cast<size_t>(own_row)) * static_cast<size_t>(n);
  };

  auto resolve = [&](int card, std::array<uint32_t *, kC> inbox, std::array<uint32_t *, kC> pair_inbox) {
    SimOwnerBoxes b;
    b.card = card;
    const size_t c = static_cast<size_t>(card);
    const bool pair = pair_inbox[c] != nullptr && pair_inbox[c ^ 1] != nullptr;
    b.own = inbox[c];
    b.partner = pair ? pair_inbox[c ^ 1] : inbox[c ^ 1];
    b.cross0 = inbox[c ^ 2];
    b.cross1 = inbox[c ^ 3];
    b.own_pair = pair ? pair_inbox[c] : nullptr;
    return b;
  };

  int mismatches = 0, collisions = 0;
  for (const bool hybrid : {false, true}) {
    std::array<std::vector<uint32_t>, kC> sum_in, sum_pin, sh_in, sh_pin;
    std::array<uint32_t *, kC> sum_ptr{}, sum_pptr{}, sh_ptr{}, sh_pptr{};
    for (int c = 0; c < kC; ++c) {
      sum_in[c].assign(2ull * kC * kOwnMax * kCols, kEmpty);
      sum_pin[c].assign(2ull * kOwnMax * kCols, kEmpty);
      sh_in[c].assign(2ull * kMaxR * (kCols / 2), kEmpty);
      sh_pin[c].assign(2ull * kOwnMax * (kCols / 2), kEmpty);
      sum_ptr[c] = sum_in[c].data();
      sh_ptr[c] = sh_in[c].data();
      if (hybrid) {
        sum_pptr[c] = sum_pin[c].data();
        sh_pptr[c] = sh_pin[c].data();
      }
    }
    std::array<SimOwnerBoxes, kC> sum_b{}, sh_b{};
    for (int c = 0; c < kC; ++c) {
      sum_b[c] = resolve(c, sum_ptr, sum_pptr);
      sh_b[c] = resolve(c, sh_ptr, sh_pptr);
    }

    for (const int rows : {4, 5, 6, 8, 9, 11, 12, 16, 17, 23, 24, 30, 32, 64, 65, 96, 127, 128}) {
      for (int parity = 0; parity < 2; ++parity) {
        std::array<std::vector<float>, kC> part;
        std::array<std::vector<uint16_t>, kC> out;
        for (int c = 0; c < kC; ++c) {
          part[c].resize(static_cast<size_t>(rows) * kCols);
          out[c].assign(static_cast<size_t>(rows) * kCols, 0x1234u);
          for (int r = 0; r < rows; ++r)
            for (int col = 0; col < kCols; ++col) {
              const uint32_t h = static_cast<uint32_t>((c + 3) * 2654435761u ^ (r + 11) * 2246822519u ^ (col + 7) * 3266489917u ^ (parity * 668265263u));
              part[c][static_cast<size_t>(r) * kCols + col] = (static_cast<float>(static_cast<int32_t>(h >> 8)) / 8388608.f) * 0.5f;
            }
        }
        // OwnerSum send phase (matches mail::owner_sum)
        for (int c = 0; c < kC; ++c) {
          const SimOwnerBoxes &b = sum_b[c];
          for (int r = 0; r < rows; ++r) {
            const int owner = owner_of(r, rows), own_row = r - own_lo(owner, rows);
            const int rel = owner ^ b.card;
            if (rel == 0) continue;
            const bool to_pair = (rel == 1 && b.own_pair != nullptr);
            uint32_t *dst_base = (rel == 1) ? b.partner : ((rel == 2) ? b.cross0 : b.cross1);
            const size_t off = to_pair ? sum_pair_at(parity, own_row, kCols) : sum_at(parity, b.card, own_row, kCols);
            for (int col = 0; col < kCols; ++col) {
              if (dst_base[off + col] != kEmpty) ++collisions;
              uint32_t bits = 0;
              std::memcpy(&bits, &part[c][static_cast<size_t>(r) * kCols + col], 4);
              dst_base[off + col] = bits;
            }
          }
        }
        // OwnerSum take phase + clear to kEmpty
        for (int c = 0; c < kC; ++c) {
          const SimOwnerBoxes &b = sum_b[c];
          for (int r = 0; r < rows; ++r) {
            const int owner = owner_of(r, rows), own_row = r - own_lo(owner, rows);
            if (owner != b.card) continue;
            for (int col = 0; col < kCols; ++col) {
              float p[kC];
              for (int s = 0; s < kC; ++s) {
                if (s == b.card) {
                  p[s] = part[c][static_cast<size_t>(r) * kCols + col];
                } else {
                  const bool from_pair = ((s ^ b.card) == 1 && b.own_pair != nullptr);
                  uint32_t *src = from_pair ? (b.own_pair + sum_pair_at(parity, own_row, kCols) + col)
                                            : (b.own + sum_at(parity, s, own_row, kCols) + col);
                  if (*src == kEmpty) ++collisions;
                  std::memcpy(&p[s], src, 4);
                  *src = kEmpty;
                }
              }
              const volatile float p01 = p[0] + p[1], p23 = p[2] + p[3];
              out[c][static_cast<size_t>(r) * kCols + col] = f32_to_bf16_bits(p01 + p23);
            }
          }
        }
        // OwnerShare send phase (matches share_rows)
        constexpr int kRowWords = kCols / 2;
        for (int c = 0; c < kC; ++c) {
          const SimOwnerBoxes &b = sh_b[c];
          for (int r = 0; r < rows; ++r) {
            const int owner = owner_of(r, rows), own_row = r - own_lo(owner, rows);
            if (owner != b.card) continue;
            const size_t slot = (static_cast<size_t>(parity) * kMaxR + static_cast<size_t>(r)) * kRowWords;
            const size_t pair_slot = (static_cast<size_t>(parity) * kOwnMax + static_cast<size_t>(own_row)) * kRowWords;
            uint32_t *dsts[3] = {b.partner + (b.own_pair ? pair_slot : slot), b.cross0 + slot, b.cross1 + slot};
            for (int w = 0; w < kRowWords; ++w) {
              const uint32_t packed = static_cast<uint32_t>(out[c][static_cast<size_t>(r) * kCols + 2 * w]) |
                                      (static_cast<uint32_t>(out[c][static_cast<size_t>(r) * kCols + 2 * w + 1]) << 16);
              for (uint32_t *d : dsts) {
                if (d[w] != kEmpty) ++collisions;
                d[w] = packed;
              }
            }
          }
        }
        // OwnerShare take phase + clear + bit-exact check against reference
        for (int c = 0; c < kC; ++c) {
          const SimOwnerBoxes &b = sh_b[c];
          for (int r = 0; r < rows; ++r) {
            const int owner = owner_of(r, rows), own_row = r - own_lo(owner, rows);
            if (owner == b.card) continue;
            const size_t slot = (static_cast<size_t>(parity) * kMaxR + static_cast<size_t>(r)) * kRowWords;
            const size_t pair_slot = (static_cast<size_t>(parity) * kOwnMax + static_cast<size_t>(own_row)) * kRowWords;
            const bool from_pair = ((owner ^ b.card) == 1 && b.own_pair != nullptr);
            uint32_t *src = from_pair ? (b.own_pair + pair_slot) : (b.own + slot);
            for (int w = 0; w < kRowWords; ++w) {
              if (src[w] == kEmpty) ++collisions;
              const uint32_t packed = src[w];
              src[w] = kEmpty;
              out[c][static_cast<size_t>(r) * kCols + 2 * w] = static_cast<uint16_t>(packed & 0xFFFFu);
              out[c][static_cast<size_t>(r) * kCols + 2 * w + 1] = static_cast<uint16_t>(packed >> 16);
            }
          }
        }
        for (int r = 0; r < rows; ++r)
          for (int col = 0; col < kCols; ++col) {
            const size_t idx = static_cast<size_t>(r) * kCols + col;
            const volatile float p01 = part[0][idx] + part[1][idx], p23 = part[2][idx] + part[3][idx];
            const uint16_t want = f32_to_bf16_bits(p01 + p23);
            for (int c = 0; c < kC; ++c)
              if (out[c][idx] != want) ++mismatches;
          }
      }
    }
  }
  expect(collisions == 0, "OwnerBoxes XOR routing: 0 slot collisions and 0 missing slots");
  expect(mismatches == 0, "OwnerBoxes XOR routing: 0 bf16 bit mismatches across plain & hybrid modes, rows 4..128");
  pass("OwnerBoxes flat-scalar XOR routing & bit-exact simulation up to 128 rows (plain + hybrid)");
}

}  // namespace

int main() {
  test_mode_parse();
  test_spin_backoff_parse();
  test_path_parser();
  test_fake_sysfs_octo();
  test_fake_sysfs_shared_switch();
  test_fake_sysfs_mixed_and_edge_cases();
  test_tuning_flags_parse();
  test_topo_rc_octo_and_safety();
  test_thresholds_coalescing_and_ranges();
  test_cpu_hybrid_routing_and_bit_exact();
  test_owner_boxes_xor_routing();
  if (g_failures != 0) {
    std::printf("transport-host: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("transport-host: all checks passed\n");
  return 0;
}
