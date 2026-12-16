// c693 TP4 dense trunk host gate (no SYCL, no device): the host half of src/arch/ds41/tp4_dense.hpp against one-card
// references, plus the row-slice rules of the kernels the dense TP4 path calls.
//  (1) geometry: exact slices of the 1214 shapes over 4 cards and refusal of shapes that cannot be tile/block sliced;
//  (2) transport: host-staged default; peer only when every card shares one PCIe root complex (octo L0 4-7 / 8-11 vs 0-3);
//  (3) fp8 row-slice offsets: scales re-based to the slice's first 32-row block, concatenated slices reconstruct the whole
//      matrix, unaligned slices refused;
//  (4) bit identity of row-sliced GEMV: bf16, fp8 native, grouped wo_a, router scores/select, shared-expert gate/up/down,
//      embedding row gather, and the hc mixer row slice + gathered mixes + finish;
//  (5) a perturbed rank's slice changes only its own output columns (the gather is not silently ignoring a card).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "tp4_dense.hpp"
#include "gemv_twin.hpp"
#include "ds41/hc_body.hpp"
#include "ds41/moe_body.hpp"
#include "ds41/router_body.hpp"
#include "xenithium/util/transport.hpp"

namespace tp4 = xenithium::tp4;
namespace twin = xenithium::ds41::gemv_twin;
namespace kd = xenithium::kernels::ds41;
using xenithium::util::PciPath;
using xenithium::util::PciTopology;

static int g_pass = 0, g_fail = 0;
static bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }
static void check(bool ok, const char *what, const std::string &detail = "") {
  std::printf("%s  %s%s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : "  ", detail.empty() ? "" : detail.c_str());
  ok ? ++g_pass : ++g_fail;
}
static PciPath pci(const char *rc, const char *port, const char *ep) {
  PciPath p;
  p.valid = true;
  p.root_complex = rc;
  p.bridges = {port};
  p.endpoint = ep;
  return p;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  // ---- (1) geometry -----------------------------------------------------------------------------------------------------------------
  tp4::Geom g;
  bool threw = false;
  try { g.check(); } catch (const std::exception &e) { threw = true; std::printf("     %s\n", e.what()); }
  check(!threw, "Geom: the 1214 shape slices exactly over 4 cards");
  check(g.q_lora_slice() == 320 && g.q_dim_slice() == 8192 && g.heads_slice() == 16 && g.wkv_slice() == 128 && g.wo_a_slice() == 2048 &&
            g.wo_b_slice() == 1280 && g.idx_wq_b_slice() == 1024 && g.router_slice() == 96 && g.sh_inter_slice() == 576 && g.sh_hidden_slice() == 1280 &&
            g.hc_mix_slice() == 6 && g.vocab_slice() == 32320,
        "Geom: slice widths per card (q_lora 320, q_dim 8192, kv 128, wo_a 2048, wo_b 1280, router 96, shared 576/1280, hc 6, head 32320)");
  for (int r = 0; r < 4; ++r) {
    threw = false;
    try { (void)tp4::fp8_row_slice(32768, 1280, 32, r, 4); } catch (...) { threw = true; }
    check(!threw, "fp8_row_slice: wq_b rank slice aligned");
  }
  {
    tp4::Geom b = g;
    b.ranks = 5;
    threw = false;
    try { b.check(); } catch (const std::exception &) { threw = true; }
    check(threw, "Geom: 5 cards refused (not divisible)");
    b = g;
    b.ranks = 8;  // heads 64 -> 8 per card, not a multiple of kHG=16
    threw = false;
    try { b.check(); } catch (const std::exception &) { threw = true; }
    check(threw, "Geom: ranks=8 refused (heads/ranks < 16 attention group)");
    b = g;
    b.hidden = 5000;
    threw = false;
    try { b.check(); } catch (const std::exception &) { threw = true; }
    check(threw, "Geom: hidden not divisible by ranks refused");
  }

  // ---- (2) transport rule ----------------------------------------------------------------------------------------------------------
  check(tp4::transport_from_env(nullptr) == tp4::Transport::Host && tp4::transport_from_env("") == tp4::Transport::Host &&
            tp4::transport_from_env("host") == tp4::Transport::Host && tp4::transport_from_env("topo") == tp4::Transport::Host,
        "XEN_P2P_MODE: unset / host / topo -> host-staged (the default)");
  check(tp4::transport_from_env("peer") == tp4::Transport::Peer, "XEN_P2P_MODE: peer -> peer hook");
  threw = false;
  try { (void)tp4::transport_from_env("bogus"); } catch (const std::exception &) { threw = true; }
  check(threw, "XEN_P2P_MODE=bogus refused rather than silently downgraded");
  {
    // octo L0 4-7 / 8-11 are on one root complex (pci0000:80 / pci0000:c0); L0 0-3 spans two complexes (host only)
    const std::vector<PciPath> one80 = {pci("pci0000:80", "0000:80:01.1", "0000:83:00.0"), pci("pci0000:80", "0000:80:01.1", "0000:84:00.0"),
                                        pci("pci0000:80", "0000:80:01.3", "0000:47:00.0"), pci("pci0000:80", "0000:80:01.3", "0000:48:00.0")};
    const std::vector<PciPath> onec0 = {pci("pci0000:c0", "0000:c0:01.1", "0000:c1:00.0"), pci("pci0000:c0", "0000:c0:01.1", "0000:c2:00.0"),
                                        pci("pci0000:c0", "0000:c0:01.3", "0000:c3:00.0"), pci("pci0000:c0", "0000:c0:01.3", "0000:c4:00.0")};
    const std::vector<PciPath> two = {pci("pci0000:00", "0000:00:01.1", "0000:03:00.0"), pci("pci0000:00", "0000:00:01.1", "0000:07:00.0"),
                                      pci("pci0000:80", "0000:80:01.3", "0000:44:00.0"), pci("pci0000:80", "0000:80:01.3", "0000:48:00.0")};
    const std::vector<PciPath> unknown = {pci("pci0000:80", "0000:80:01.1", "0000:83:00.0"), PciPath{}, pci("pci0000:80", "0000:80:01.3", "0000:47:00.0"),
                                          pci("pci0000:80", "0000:80:01.3", "0000:48:00.0")};
    const auto t80 = PciTopology::from_paths(one80), tc0 = PciTopology::from_paths(onec0), t2 = PciTopology::from_paths(two), tu = PciTopology::from_paths(unknown);
    check(tp4::all_same_root_complex(t80, 4) && tp4::all_same_root_complex(tc0, 4), "PciTopology: octo L0 4-7 (pci0000:80) and L0 8-11 (pci0000:c0) are one root complex each");
    check(!tp4::all_same_root_complex(t2, 4), "PciTopology: L0 0-3 spans pci0000:00 and pci0000:80 -> not one root complex (host only)");
    check(!tp4::all_same_root_complex(tu, 4), "PciTopology: an unreadable card counts as NOT sharing a root complex");
    threw = false;
    try { tp4::check_peer_allowed(tp4::Transport::Host, false); } catch (...) { threw = true; }
    check(!threw, "host transport allowed on any topology");
    threw = false;
    try { tp4::check_peer_allowed(tp4::Transport::Peer, false, "tp4test"); } catch (const std::exception &e) {
      threw = std::strstr(e.what(), "ONE PCIe root complex") != nullptr;
    }
    check(threw, "peer transport on L0 0-3 / unknown topology is refused");
    threw = false;
    try { tp4::check_peer_allowed(tp4::Transport::Peer, true, "tp4test"); } catch (const std::exception &e) {
      threw = std::strstr(e.what(), "not implemented") != nullptr;
    }
#if defined(TP4_HAVE_PEER_EXCHANGE)
    check(!threw, "peer on one root complex allowed when the build has a peer exchange");
#else
    check(threw, "peer on one root complex refused until a peer exchange exists in this build (hook never taken silently)");
#endif
  }

  // ---- (3) fp8 row-slice offsets ---------------------------------------------------------------------------------------------------
  {
    struct Shape { const char *name; int64_t n, k, block; };
    const Shape shapes[] = {{"wq_a", 1280, 5120, 32},   {"wq_b", 32768, 1280, 32},      {"wkv", 512, 5120, 32},
                            {"wo_a", 8192, 4096, 32},   {"wo_b", 5120, 8192, 32},       {"idx_wq_b", 4096, 1280, 32},
                            {"sh_w1", 2304, 5120, 32},  {"sh_w2", 5120, 2304, 32},      {"gate", 384, 5120, 32}};
    std::mt19937 rng(693);
    bool all_ok = true;
    for (const Shape &s : shapes) {
      const int64_t sr = (s.n + s.block - 1) / s.block, sc = (s.k + s.block - 1) / s.block;
      std::vector<uint8_t> w(static_cast<size_t>(s.n * s.k)), sca(static_cast<size_t>(sr * sc));
      for (auto &v : w) v = static_cast<uint8_t>(rng());
      for (auto &v : sca) v = static_cast<uint8_t>((rng() & 0x7f) | 0x40);
      std::vector<uint8_t> wcat, scat;
      for (int r = 0; r < 4; ++r) {
        const auto sl = tp4::fp8_row_slice(s.n, s.k, s.block, r, 4);
        // offsets point at exactly the slice's rows of the full matrix
        if (sl.row0 != s.n / 4 * r || sl.rows != s.n / 4 || sl.scale_row0 != sl.row0 / s.block) all_ok = false;
        if (std::memcmp(w.data() + sl.w_off, w.data() + sl.row0 * s.k, static_cast<size_t>(sl.rows * s.k)) != 0) all_ok = false;
        if (std::memcmp(sca.data() + sl.s_off, sca.data() + sl.scale_row0 * sc, static_cast<size_t>(sl.scale_rows * sc)) != 0) all_ok = false;
        wcat.insert(wcat.end(), w.begin() + static_cast<long>(sl.w_off), w.begin() + static_cast<long>(sl.w_off + sl.rows * s.k));
        scat.insert(scat.end(), sca.begin() + static_cast<long>(sl.s_off), sca.begin() + static_cast<long>(sl.s_off + sl.scale_rows * sc));
      }
      if (wcat != w || scat != sca) all_ok = false;
      if (s.n == 32768) {
        const auto sl = tp4::fp8_row_slice(s.n, s.k, s.block, 3, 4);
        all_ok = all_ok && sl.row0 == 24576 && sl.rows == 8192 && sl.scale_row0 == 768 && sl.scale_rows == 256 && sl.scale_cols == 40 &&
                 sl.w_off == 24576ull * 1280 && sl.s_off == 768ull * 40;
      }
    }
    check(all_ok, "fp8_row_slice: offsets + scale block rows reconstruct every dense Linear slice for bit identity");
    threw = false;
    try { (void)tp4::fp8_row_slice(32, 32, 32, 1, 4); } catch (const std::exception &) { threw = true; }
    check(threw, "fp8_row_slice: an unaligned 8-row slice (not a 32-row scale block) is refused");
  }

  // ---- (4a) row-sliced bf16 and fp8 GEMV bit identity -----------------------------------------------------------------------------
  {
    const int rows = 2, n = 512, k = 512;  // 4 cards -> 128 rows/card, 4 blocks of 32
    std::mt19937 rng(6931);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * k), w(static_cast<size_t>(n) * k);
    for (auto &v : x) v = twin::f2bf(std::uniform_real_distribution<float>(-1.5f, 1.5f)(rng));
    for (auto &v : w) v = twin::f2bf(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
    std::vector<float> full(static_cast<size_t>(rows) * n), got(static_cast<size_t>(rows) * n);
    twin::gemv_bf16<uint16_t, float>(x.data(), w.data(), rows, n, k, full.data(), false);
    std::vector<std::vector<float>> parts(4, std::vector<float>(static_cast<size_t>(rows) * (n / 4)));
    for (int r = 0; r < 4; ++r) {
      const int64_t off = tp4::row_offset(n, r, 4), cnt = tp4::row_count(n, 4);
      twin::gemv_bf16<uint16_t, float>(x.data(), w.data() + off * k, rows, static_cast<int>(cnt), k, parts[r].data(), false);
    }
    std::vector<const uint8_t *> sp(4);
    for (int r = 0; r < 4; ++r) sp[r] = reinterpret_cast<const uint8_t *>(parts[r].data());
    tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(got.data()), 4, rows, n / 4, n, 4);
    bool eq = true;
    for (size_t i = 0; i < full.size(); ++i) eq = eq && same(full[i], got[i]);
    check(eq, "row-sliced bf16 GEMV + host gather is bit identical to the whole matrix");
    // fp8 native row slice: codes and scales re-based to the slice; same x
    std::vector<uint8_t> w8(static_cast<size_t>(n) * k), s8(static_cast<size_t>((n + 31) / 32 * ((k + 31) / 32)));
    for (auto &v : w8) v = static_cast<uint8_t>(rng() & 0x7e);  // finite e4m3 codes (exponent not all ones)
    for (auto &v : s8) v = static_cast<uint8_t>(120 + (rng() % 8));
    std::vector<float> full8(static_cast<size_t>(rows) * n), got8(static_cast<size_t>(rows) * n);
    twin::gemv_fp8<uint16_t, float>(x.data(), w8.data(), s8.data(), rows, n, k, full8.data(), false);
    std::vector<std::vector<float>> p8(4, std::vector<float>(static_cast<size_t>(rows) * (n / 4)));
    for (int r = 0; r < 4; ++r) {
      const auto sl = tp4::fp8_row_slice(n, k, 32, r, 4);
      twin::gemv_fp8<uint16_t, float>(x.data(), w8.data() + sl.w_off, s8.data() + sl.s_off, rows, static_cast<int>(sl.rows), k, p8[r].data(), false);
    }
    for (int r = 0; r < 4; ++r) sp[r] = reinterpret_cast<const uint8_t *>(p8[r].data());
    tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(got8.data()), 4, rows, n / 4, n, 4);
    eq = true;
    for (size_t i = 0; i < full8.size(); ++i) eq = eq && same(full8[i], got8[i]);
    check(eq, "row-sliced fp8 GEMV (re-based scales) + host gather is bit identical to the whole matrix");
    // mutation: flip one code in rank 2's slice -> exactly rows/columns of rank 2 change in the gathered output
    std::vector<std::vector<float>> p8m = p8;
    {
      const auto sl = tp4::fp8_row_slice(n, k, 32, 2, 4);
      std::vector<uint8_t> wsl(w8.begin() + static_cast<long>(sl.w_off), w8.begin() + static_cast<long>(sl.w_off + sl.rows * k));
      wsl[0] ^= 0x08;
      twin::gemv_fp8<uint16_t, float>(x.data(), wsl.data(), s8.data() + sl.s_off, rows, static_cast<int>(sl.rows), k, p8m[2].data(), false);
    }
    std::vector<float> gotm(static_cast<size_t>(rows) * n);
    for (int r = 0; r < 4; ++r) sp[r] = reinterpret_cast<const uint8_t *>(p8m[r].data());
    tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(gotm.data()), 4, rows, n / 4, n, 4);
    int changed_in_rank2 = 0, changed_else = 0;
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < n; ++j) {
        const bool diff = !same(got8[static_cast<size_t>(i) * n + j], gotm[static_cast<size_t>(i) * n + j]);
        if (diff) ((j >= n / 2 && j < 3 * n / 4) ? changed_in_rank2 : changed_else)++;
      }
    check(changed_in_rank2 > 0 && changed_else == 0, "mutation in one rank's slice changes only that rank's output columns");
  }

  // ---- (4b) grouped wo_a row slice (whole groups per card) -------------------------------------------------------------------------
  {
    const int rows = 2, groups = 8, kg = 128, ng = 64, G4 = 2;
    std::mt19937 rng(6932);
    const int64_t cols = static_cast<int64_t>(groups) * ng;
    std::vector<uint16_t> x(static_cast<size_t>(rows) * groups * kg), w(static_cast<size_t>(cols) * kg);
    for (auto &v : x) v = twin::f2bf(std::uniform_real_distribution<float>(-1.f, 1.f)(rng));
    for (auto &v : w) v = twin::f2bf(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
    std::vector<uint16_t> full(static_cast<size_t>(rows) * cols), got(static_cast<size_t>(rows) * cols);
    twin::gemv_bf16_grouped(x.data(), w.data(), rows, groups, kg, ng, full.data());
    std::vector<std::vector<uint16_t>> parts(4, std::vector<uint16_t>(static_cast<size_t>(rows) * G4 * ng));
    for (int r = 0; r < 4; ++r) {
      const int64_t g0 = static_cast<int64_t>(r) * G4;
      // the card holds the local 16-head attention output packed [rows][2 groups][kg]
      std::vector<uint16_t> xloc(static_cast<size_t>(rows) * G4 * kg);
      for (int row = 0; row < rows; ++row)
        std::memcpy(xloc.data() + static_cast<size_t>(row) * G4 * kg,
                    x.data() + (static_cast<size_t>(row) * groups + static_cast<size_t>(g0)) * kg, static_cast<size_t>(G4 * kg) * 2);
      twin::gemv_bf16_grouped(xloc.data(), w.data() + g0 * ng * kg, rows, G4, kg, ng, parts[r].data());
    }
    std::vector<const uint8_t *> sp(4);
    for (int r = 0; r < 4; ++r) sp[r] = reinterpret_cast<const uint8_t *>(parts[r].data());
    tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(got.data()), 4, rows, G4 * ng, cols, 2);
    check(got == full, "wo_a: 2 groups/card with the local 16-head slice + host gather == whole grouped GEMM");
  }

  // ---- (4c) router scores slices + gather + full select ----------------------------------------------------------------------------
  {
    const int rows = 2, n = 384, hidden = 5120, topk = 8;
    std::mt19937 rng(6933);
    std::vector<uint16_t> gate(static_cast<size_t>(n) * hidden), x(static_cast<size_t>(rows) * hidden);
    std::vector<float> bias(static_cast<size_t>(n));
    for (auto &v : gate) v = twin::f2bf(std::uniform_real_distribution<float>(-0.3f, 0.3f)(rng));
    for (auto &v : x) v = twin::f2bf(std::uniform_real_distribution<float>(-1.f, 1.f)(rng));
    for (auto &v : bias) v = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng);
    kd::RouterParams p;
    p.n_experts = n;
    p.topk = topk;
    p.route_scale = 2.5f;
    p.gate_temp = 1.f;
    p.norm_topk = true;
    // device emulation of router_scores: EPG=4 groups of 128 items, reduce in ascending lid order (same for whole and slices)
    auto scores = [&](const uint16_t *gw, int ne, std::vector<float> &out) {
      out.assign(static_cast<size_t>(rows) * ne, 0.f);
      const int epg = 4;
      for (int r = 0; r < rows; ++r)
        for (int e = 0; e < ne; ++e) {
          float lg = 0.f;
          for (int lid = 0; lid < 128; ++lid) lg += kd::router_dot(gw + static_cast<size_t>(e) * hidden, x.data() + static_cast<size_t>(r) * hidden, hidden, lid, 128);
          out[static_cast<size_t>(r) * ne + e] = kd::router_score(lg, p.gate_temp);
          (void)epg;
        }
    };
    std::vector<float> full_s, got_s(static_cast<size_t>(rows) * n);
    scores(gate.data(), n, full_s);
    std::vector<std::vector<float>> parts(4, std::vector<float>(static_cast<size_t>(rows) * (n / 4)));
    for (int r = 0; r < 4; ++r) {
      const int64_t off = tp4::row_offset(n, r, 4), cnt = tp4::row_count(n, 4);
      // each card's gate_w is its [96][5120] slice stored packed -> equivalent to gw + off*hidden
      scores(gate.data() + off * hidden, static_cast<int>(cnt), parts[r]);
    }
    std::vector<const uint8_t *> sp(4);
    for (int r = 0; r < 4; ++r) sp[r] = reinterpret_cast<const uint8_t *>(parts[r].data());
    tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(got_s.data()), 4, rows, n / 4, n, 4);
    bool eq = full_s.size() == got_s.size();
    for (size_t i = 0; i < full_s.size() && eq; ++i) eq = same(full_s[i], got_s[i]);
    check(eq, "router: 96 score rows/card + host gather == whole 384 scores (bit identical)");
    std::vector<int> idx_full(static_cast<size_t>(rows) * topk), idx_slice(static_cast<size_t>(rows) * topk);
    std::vector<float> w_full(static_cast<size_t>(rows) * topk), w_slice(static_cast<size_t>(rows) * topk);
    for (int r = 0; r < rows; ++r) kd::router_select_row(full_s.data() + r * n, bias.data(), p, idx_full.data() + r * topk, w_full.data() + r * topk);
    for (int r = 0; r < rows; ++r) kd::router_select_row(got_s.data() + r * n, bias.data(), p, idx_slice.data() + r * topk, w_slice.data() + r * topk);
    eq = idx_full == idx_slice && w_full.size() == w_slice.size();
    for (size_t i = 0; i < w_full.size() && eq; ++i) eq = same(w_full[i], w_slice[i]);
    check(eq, "router: select on the gathered full scores picks the same ids and weights on every card");
  }

  // ---- (4d) shared expert column/row slices ----------------------------------------------------------------------------------------
  {
    const int rows = 2, inter = 256, hidden = 256;  // small direct shape; slice boundaries are inter/4 and hidden/4
    std::mt19937 rng(6934);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * hidden), w1(static_cast<size_t>(inter) * hidden), w3(static_cast<size_t>(inter) * hidden),
        w2(static_cast<size_t>(hidden) * inter);
    for (auto &v : x) v = twin::f2bf(std::uniform_real_distribution<float>(-1.f, 1.f)(rng));
    for (auto &v : w1) v = twin::f2bf(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
    for (auto &v : w3) v = twin::f2bf(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
    for (auto &v : w2) v = twin::f2bf(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
    const float limit = 7.f;
    std::vector<float> sact_full(static_cast<size_t>(rows) * inter), sact_got(static_cast<size_t>(rows) * inter);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < inter; ++c) {
        // one output element of shared_gate_up: gemv_twin dot over hidden, bf16 round g/u, clamped swiglu with weight 1, bf16 round
        twin::gemv_bf16<uint16_t, float>(x.data() + static_cast<size_t>(r) * hidden, w1.data() + static_cast<size_t>(c) * hidden, 1, 1, hidden,
                                         reinterpret_cast<float *>(&sact_full[static_cast<size_t>(r) * inter + c]), false);
      }
    // recompute properly with both gate and up (above only exercised the dot; do the full twin below)
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < inter; ++c) {
        float gv = 0.f, uv = 0.f;
        twin::gemv_bf16<uint16_t, float>(x.data() + static_cast<size_t>(r) * hidden, w1.data() + static_cast<size_t>(c) * hidden, 1, 1, hidden, &gv, false);
        twin::gemv_bf16<uint16_t, float>(x.data() + static_cast<size_t>(r) * hidden, w3.data() + static_cast<size_t>(c) * hidden, 1, 1, hidden, &uv, false);
        sact_full[static_cast<size_t>(r) * inter + c] = kd::swiglu_clamped_ref(gv, uv, limit, 1.f);
      }
    std::vector<std::vector<float>> spart(4, std::vector<float>(static_cast<size_t>(rows) * (inter / 4)));
    for (int rk = 0; rk < 4; ++rk) {
      const int c0 = rk * (inter / 4), nc = inter / 4;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < nc; ++c) {
          float gv = 0.f, uv = 0.f;
          twin::gemv_bf16<uint16_t, float>(x.data() + static_cast<size_t>(r) * hidden, w1.data() + static_cast<size_t>(c0 + c) * hidden, 1, 1, hidden, &gv, false);
          twin::gemv_bf16<uint16_t, float>(x.data() + static_cast<size_t>(r) * hidden, w3.data() + static_cast<size_t>(c0 + c) * hidden, 1, 1, hidden, &uv, false);
          spart[rk][static_cast<size_t>(r) * nc + c] = kd::swiglu_clamped_ref(gv, uv, limit, 1.f);
        }
    }
    std::vector<const uint8_t *> sp(4);
    for (int rk = 0; rk < 4; ++rk) sp[rk] = reinterpret_cast<const uint8_t *>(spart[rk].data());
    tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(sact_got.data()), 4, rows, inter / 4, inter, 4);
    bool eq = true;
    for (size_t i = 0; i < sact_full.size(); ++i) eq = eq && same(sact_full[i], sact_got[i]);
    check(eq, "shared expert: gate/up column slices [576*rank, 576*(rank+1)) + gather == full swiglu (bit identical)");
    // down: output rows 1280/card over the whole inter
    std::vector<float> yfull(static_cast<size_t>(rows) * hidden), ygot(static_cast<size_t>(rows) * hidden);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < hidden; ++j) {
        std::vector<float> out1(1);
        twin::gemv_bf16<float, float>(sact_full.data() + static_cast<size_t>(r) * inter, w2.data() + static_cast<size_t>(j) * inter, 1, 1, inter, &out1[0], true);
        yfull[static_cast<size_t>(r) * hidden + j] = out1[0];
      }
    std::vector<std::vector<float>> ypart(4, std::vector<float>(static_cast<size_t>(rows) * (hidden / 4)));
    for (int rk = 0; rk < 4; ++rk) {
      const int j0 = rk * (hidden / 4), nh = hidden / 4;
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < nh; ++j) {
          std::vector<float> out1(1);
          twin::gemv_bf16<float, float>(sact_full.data() + static_cast<size_t>(r) * inter, w2.data() + static_cast<size_t>(j0 + j) * inter, 1, 1, inter, &out1[0], true);
          ypart[rk][static_cast<size_t>(r) * nh + j] = out1[0];
        }
    }
    for (int rk = 0; rk < 4; ++rk) sp[rk] = reinterpret_cast<const uint8_t *>(ypart[rk].data());
    tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(ygot.data()), 4, rows, hidden / 4, hidden, 4);
    eq = true;
    for (size_t i = 0; i < yfull.size(); ++i) eq = eq && same(yfull[i], ygot[i]);
    check(eq, "shared expert: w2 output-row slice (1280/card) over full inter + gather == full shared_down (bit identical)");
  }

  // ---- (4e) embedding row gather ---------------------------------------------------------------------------------------------------
  {
    tp4::Geom e;
    const int rows = 6;
    const int32_t ids[rows] = {0, 1, 32319, 32320, 129279, 64640};
    std::mt19937 rng(6935);
    std::vector<std::vector<uint16_t>> table(4, std::vector<uint16_t>(static_cast<size_t>(rows) * e.hidden, 0));
    std::vector<uint16_t> expect(static_cast<size_t>(rows) * e.hidden);
    for (int t = 0; t < rows; ++t) {
      const int owner = tp4::vocab_owner(ids[t], e);
      const uint16_t val = static_cast<uint16_t>(0x3c00 + t);
      for (int i = 0; i < e.hidden; ++i) {
        table[owner][static_cast<size_t>(t) * e.hidden + i] = static_cast<uint16_t>(val + i);
        expect[static_cast<size_t>(t) * e.hidden + i] = static_cast<uint16_t>(val + i);
      }
    }
    std::vector<const uint8_t *> tp(4);
    for (int r = 0; r < 4; ++r) tp[r] = reinterpret_cast<const uint8_t *>(table[r].data());
    std::vector<uint16_t> got(expect.size());
    tp4::host_gather_embed_rows(tp.data(), reinterpret_cast<uint8_t *>(got.data()), ids, rows, e);
    check(got == expect, "embed: row owner by vocab slice + gather gives the exact embedding rows (boundary ids included)");
  }

  // ---- (4f) hc mixer row slice + gathered mixes + finish == full hc_mix bits -----------------------------------------------------
  {
    const int D = 512, K = 4 * D, rows = 2, nsplit = 20, mcount = 6;
    std::mt19937 rng(6936);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(static_cast<size_t>(rows) * K), fn(static_cast<size_t>(24) * K), base(24);
    for (auto &v : x) v = nd(rng);
    for (auto &v : fn) v = nd(rng) * 0.02f;
    for (auto &v : base) v = nd(rng) * 0.4f;
    kd::HcParams p;
    p.scale[0] = 0.7f;
    p.scale[1] = 0.9f;
    p.scale[2] = 1.1f;
    p.iters = 20;
    p.eps = 1e-6f;
    p.norm_eps = 1e-20f;
    auto emulate_full = [&](const float *xr, float *coef) {
      const int64_t chunk = kd::hc_chunk(K, nsplit);
      std::vector<float> partial(static_cast<size_t>(nsplit) * kd::kHcPartial);
      for (int sp = 0; sp < nsplit; ++sp) {
        const int64_t k0 = static_cast<int64_t>(sp) * chunk, k1 = std::min<int64_t>(k0 + chunk, K);
        float tot[kd::kHcMix] = {}, tss = 0.f;
        for (int lid = 0; lid < 256; ++lid) {
          float acc[kd::kHcMix] = {}, ss = 0.f;
          kd::hc_mix_accum(xr, fn.data(), K, k0, k1, lid, 256, acc, ss);
          for (int m = 0; m < kd::kHcMix; ++m) tot[m] += acc[m];
          tss += ss;
        }
        for (int m = 0; m < kd::kHcMix; ++m) partial[static_cast<size_t>(sp) * kd::kHcPartial + m] = tot[m];
        partial[static_cast<size_t>(sp) * kd::kHcPartial + kd::kHcMix] = tss;
      }
      kd::hc_finish_row(partial.data(), nsplit, K, base.data(), p, coef);
    };
    auto emulate_slice = [&](const float *xr, int rank) {
      const int64_t chunk = kd::hc_chunk(K, nsplit);
      std::vector<float> local_partial(static_cast<size_t>(nsplit) * (mcount + 1));
      const float *fn_slice = fn.data() + static_cast<size_t>(rank * mcount) * K;
      for (int sp = 0; sp < nsplit; ++sp) {
        const int64_t k0 = static_cast<int64_t>(sp) * chunk, k1 = std::min<int64_t>(k0 + chunk, K);
        float tot[kd::kHcMix] = {}, tss = 0.f;
        for (int lid = 0; lid < 256; ++lid) {
          float acc[kd::kHcMix], ss;
          kd::hc_mix_accum_rows(xr, fn_slice, mcount, K, k0, k1, lid, 256, acc, ss);
          for (int m = 0; m < mcount; ++m) tot[m] += acc[m];
          tss += ss;
        }
        for (int m = 0; m < mcount; ++m) local_partial[static_cast<size_t>(sp) * (mcount + 1) + m] = tot[m];
        local_partial[static_cast<size_t>(sp) * (mcount + 1) + mcount] = tss;
      }
      std::vector<float> mixes(mcount);
      float ss;
      kd::hc_mix_finish_rows(local_partial.data(), nsplit, mcount, mixes.data(), ss);
      return std::make_pair(mixes, ss);
    };
    bool eq = true;
    for (int r = 0; r < rows; ++r) {
      std::vector<float> coef_full(kd::kHcCoef), coef_got(kd::kHcCoef);
      emulate_full(x.data() + static_cast<size_t>(r) * K, coef_full.data());
      std::vector<std::vector<float>> parts(4, std::vector<float>(mcount));
      std::vector<float> ss(4);
      for (int rk = 0; rk < 4; ++rk) {
        auto pr = emulate_slice(x.data() + static_cast<size_t>(r) * K, rk);
        parts[rk] = pr.first;
        ss[rk] = pr.second;
        if (!same(ss[rk], ss[0])) eq = false;
      }
      std::vector<float> mixes(24, 0.f);
      std::vector<const uint8_t *> sp(4);
      for (int rk = 0; rk < 4; ++rk) sp[rk] = reinterpret_cast<const uint8_t *>(parts[rk].data());
      tp4::host_gather_rows(sp.data(), reinterpret_cast<uint8_t *>(mixes.data()), 4, 1, mcount, 24, 4);
      kd::hc_finish_mixes(mixes.data(), ss[0], K, base.data(), p, coef_got.data());
      for (int i = 0; i < kd::kHcCoef; ++i) eq = eq && same(coef_full[i], coef_got[i]);
    }
    check(eq, "hc mixer: 6 fn rows/card + split-order local finish + gathered mixes + hc_finish_mixes == full hc_mix bits");
  }

  std::printf("\n%s: %d passed, %d failed\n", g_fail ? "FAIL" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
