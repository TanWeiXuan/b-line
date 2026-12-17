// c686 EP4 host gate (no SYCL, no device): the host half of tools/ds41_m3/ep4_runner.hpp against a ONE-CARD reference.
//  (1) geometry and the env switch: Geom refuses shapes that cannot be sliced exactly (k would have to be split); XEN_P2P_MODE=peer is
//      the only value that selects the peer transport and is refused unless every card is on one root complex (and, without a peer
//      exchange in the build, refused even then: the hook is never taken by accident);
//  (2) bit identity of the IQ slices: random IQ1_XS / IQ2_XXS experts, a 1-card MoE written with the engine's portable row dot
//      (iqk_body.hpp: the same decode the card kernels run), and the EP4 path = per-rank iq_slice tables + the row dot on the slice +
//      the host Exchange gathers. act and y must be bit for bit the one-card values; a mutation in one rank's slice must be caught;
//  (3) the xf4 xtp slices through the SAME Exchange gathers (reusing ds41_xtp_test's host dot): gathered == full.
// The activation's fp8 round trip is a device kernel; here bf16_round stands in for it on every rank (as tests/ds41_xtp_test.cpp does):
// the point under test is that every rank rounds the SAME bytes, which the gather guarantees.
#include <cstdio>
#include <bit>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ds41/iqk_body.hpp"
#include "ds41/moe_body.hpp"
#include "ep4_runner.hpp"

namespace ep4 = xenithium::ep4;
namespace kd = xenithium::kernels::ds41;

static int g_pass = 0, g_fail = 0;
// Bit identity (strict: every bit, scales are kept finite above so NaN cannot hide a mismatch).
static bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }
static void check(bool ok, const char *what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  ok ? ++g_pass : ++g_fail;
}

int main() {
  // ---- (1) geometry + switches --------------------------------------------------------------------------------------------------------
  {
    bool threw = false;
    try { ep4::Geom g(5120, 2304, 8, 5); (void)g; } catch (const std::exception &) { threw = true; }
    check(threw, "Geom: 5 cards refused (2304 / 5 is not an integer: k would be split)");
    threw = false;
    try { ep4::Geom g(5120, 2304, 8, 4); (void)g; check(g.nc() == 576 && g.hc() == 1280, "Geom: 4 cards -> nc 576, hc 1280"); } catch (const std::exception &e) {
      threw = true;
      std::printf("     %s\n", e.what());
    }
    check(!threw, "Geom: the 1214 shape slices exactly over 4 cards");
    check(ep4::transport_from_env(nullptr) == ep4::Transport::Host && ep4::transport_from_env("host") == ep4::Transport::Host &&
              ep4::transport_from_env("topo") == ep4::Transport::Host && ep4::transport_from_env("bogus") == ep4::Transport::Host,
          "XEN_P2P_MODE: unset / host / topo / bogus -> host-staged (the default)");
    check(ep4::transport_from_env("peer") == ep4::Transport::Peer, "XEN_P2P_MODE: peer -> peer");
    threw = false;
    try { ep4::check_peer_allowed(ep4::Transport::Host, false); } catch (const std::exception &) { threw = true; }
    check(!threw, "host transport is allowed whatever the topology");
    threw = false;
    try { ep4::check_peer_allowed(ep4::Transport::Peer, false, "test"); } catch (const std::exception &e) {
      threw = std::strstr(e.what(), "ONE PCIe root complex") != nullptr;
    }
    check(threw, "peer transport across root complexes (or unknown topology) is refused");
    threw = false;
    try { ep4::check_peer_allowed(ep4::Transport::Peer, true, "test"); } catch (const std::exception &e) {
      threw = std::strstr(e.what(), "not implemented") != nullptr || std::strstr(e.what(), "ONE PCIe root complex") != nullptr;
    }
#if defined(EP4_HAVE_PEER_EXCHANGE)
    check(!threw, "peer transport on one root complex is allowed when the build has the peer exchange");
#else
    check(threw, "peer transport on one root complex is refused until the build has the peer exchange (the hook is never taken silently)");
#endif
  }

  // ---- (2) IQ slices: bit identity -------------------------------------------------------------------------------------------------------
  // a small model in the IQ shapes: hidden 256 * 2 blocks, inter 256, topk 3, 4 cards (nc = 64, hc = 128: multiples of 16)
  std::mt19937 rng(686);
  const int H = 512, I = 256, K = 3, T = 4, NR = 6;
  const ep4::Geom g(H, I, K, T);
  const int nc = g.nc(), hc = g.hc();
  const int g_bpr = H / 256 * 46;               // gate / up rows: IQ1_XS over the hidden blocks
  const int dn_bpr_iq2 = I / 256 * 66, dn_bpr_iq1 = I / 256 * 46;  // down rows: IQ2_XXS or IQ1_XS over the inter blocks
  struct Expert { std::vector<uint8_t> gate, up, down; int dfmt; };
  std::vector<Expert> ex(static_cast<size_t>(NR));
  std::vector<const uint8_t *> pg(static_cast<size_t>(NR)), pu(static_cast<size_t>(NR)), pd(static_cast<size_t>(NR));
  std::vector<int> d_bpr(static_cast<size_t>(NR));
  for (int e = 0; e < NR; ++e) {
    Expert &E = ex[static_cast<size_t>(e)];
    E.gate.resize(static_cast<size_t>(I) * g_bpr);
    E.up.resize(static_cast<size_t>(I) * g_bpr);
    E.dfmt = e % 2;  // both down formats appear
    d_bpr[static_cast<size_t>(e)] = E.dfmt ? dn_bpr_iq2 : dn_bpr_iq1;
    E.down.resize(static_cast<size_t>(H) * d_bpr[static_cast<size_t>(e)]);
    for (auto &v : E.gate) v = static_cast<uint8_t>(rng());
    for (auto &v : E.up) v = static_cast<uint8_t>(rng());
    for (auto &v : E.down) v = static_cast<uint8_t>(rng());
    // The block scale is an fp16 in the first 2 bytes of every 256-weight block (IQ1_XS 46 bytes, IQ2_XXS 66). Random fp16 bits give
    // scales up to 2^15, whose dots overflow to inf - inf = NaN, and a NaN would hide a mismatch behind NaN == NaN. Real weights have
    // small scales: keep every scale in [2^-8, 2^-3) (byte 1 = sign | exponent 7..11 << 2 | 2 random mantissa bits).
    const auto small_scales = [](std::vector<uint8_t> &m, int block) {
      for (size_t off = 0; off + 1 < m.size(); off += static_cast<size_t>(block)) m[off + 1] = static_cast<uint8_t>((m[off + 1] & 0x83) | 0x20);
    };
    small_scales(E.gate, 46);
    small_scales(E.up, 46);
    small_scales(E.down, d_bpr[static_cast<size_t>(e)] / (I / 256));
    pg[static_cast<size_t>(e)] = E.gate.data();
    pu[static_cast<size_t>(e)] = E.up.data();
    pd[static_cast<size_t>(e)] = E.down.data();
  }
  const int rows = 2;
  std::vector<std::vector<float>> x(static_cast<size_t>(rows), std::vector<float>(static_cast<size_t>(H)));
  for (auto &r : x)
    for (float &v : r) v = kd::bf16_round(std::uniform_real_distribution<float>(-2.f, 2.f)(rng));
  const int idx[rows][K] = {{5, 0, 3}, {2, 2, 4}};  // includes a duplicate pick and every format
  float w[rows][K];
  for (auto &r : w)
    for (float &v : r) v = std::uniform_real_distribution<float>(0.05f, 0.6f)(rng);
  const float limit = 0.f;

  // the per-rank slice tables (what the device tables of rank r hold)
  std::vector<std::vector<const uint8_t *>> sg(static_cast<size_t>(T)), su(static_cast<size_t>(T)), sd(static_cast<size_t>(T));
  for (int r = 0; r < T; ++r) {
    sg[static_cast<size_t>(r)] = ep4::iq_slice(pg, std::vector<int>(static_cast<size_t>(NR), g_bpr), r * nc);
    su[static_cast<size_t>(r)] = ep4::iq_slice(pu, std::vector<int>(static_cast<size_t>(NR), g_bpr), r * nc);
    sd[static_cast<size_t>(r)] = ep4::iq_slice(pd, d_bpr, r * hc);
  }

  // 1-card reference: the whole-inter dot per row (iq_row_dot_ref = the kernel's lane order summed over all 16 lanes)
  const ep4::ExchangeLayout lay(rows, rows * K, nc, I, hc, H);
  std::vector<float> act_ref(static_cast<size_t>(rows * K) * I), act_ep4(static_cast<size_t>(rows * K) * I, 0.f);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < K; ++j) {
      const int e = idx[i][j];
      const int64_t rj = static_cast<int64_t>(i) * K + j;
      for (int col = 0; col < I; ++col) {
        const float gv = kd::iq_row_dot_ref(kd::kIqXs, pg[static_cast<size_t>(e)] + static_cast<int64_t>(col) * g_bpr, H / 256, x[static_cast<size_t>(i)].data());
        const float uv = kd::iq_row_dot_ref(kd::kIqXs, pu[static_cast<size_t>(e)] + static_cast<int64_t>(col) * g_bpr, H / 256, x[static_cast<size_t>(i)].data());
        act_ref[static_cast<size_t>(rj) * I + col] = kd::swiglu_clamped_ref(gv, uv, limit, w[i][j]);
      }
    }
  // EP4 act: rank r computes columns [r * nc, (r + 1) * nc) of every pick through ITS slice table, lands them in its pinned block,
  // the host gathers. The down input gets the same round trip on every rank (bf16 stand-in for the fp8 kernel).
  std::vector<std::vector<uint8_t>> blocks(static_cast<size_t>(T), std::vector<uint8_t>(static_cast<size_t>(lay.bytes), 0));
  ep4::Exchange exch(lay);
  for (int r = 0; r < T; ++r) exch.block.push_back(blocks[static_cast<size_t>(r)].data());
  for (int r = 0; r < T; ++r) {
    float *act_r = reinterpret_cast<float *>(blocks[static_cast<size_t>(r)].data() + lay.act);
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < K; ++j) {
        const int e = idx[i][j];
        const int64_t rj = static_cast<int64_t>(i) * K + j;
        for (int c = 0; c < nc; ++c) {
          const float gv = kd::iq_row_dot_ref(kd::kIqXs, sg[static_cast<size_t>(r)][static_cast<size_t>(e)] + static_cast<int64_t>(c) * g_bpr, H / 256, x[static_cast<size_t>(i)].data());
          const float uv = kd::iq_row_dot_ref(kd::kIqXs, su[static_cast<size_t>(r)][static_cast<size_t>(e)] + static_cast<int64_t>(c) * g_bpr, H / 256, x[static_cast<size_t>(i)].data());
          act_r[rj * nc + c] = kd::swiglu_clamped_ref(gv, uv, limit, w[i][j]);
        }
      }
  }
  exch.gather_act();
  for (int r = 0; r < T; ++r)  // every rank's down reads the gathered act from ITS OWN block (as the h2d of the full act gives it)
    std::memcpy(act_ep4.data(), blocks[static_cast<size_t>(r)].data() + lay.actfull, act_ep4.size() * 4);
  int64_t nonfinite = 0;
  for (float v : act_ref) nonfinite += !(std::fabs(v) <= 1e30f);  // finite data: a NaN would make a bit comparison vacuous
  check(nonfinite == 0, "IQ act: the test data is finite (no NaN to hide a mismatch)");
  int64_t bad = 0;
  for (size_t i = 0; i < act_ref.size(); ++i) bad += !same(act_ref[i], act_ep4[i]);
  check(bad == 0, "IQ act: gathered EP4 act == 1-card act, bit for bit (every rank's block holds the same full act)");
  // the round trip (same on every rank) and the down
  std::vector<float> actq_ref = act_ref, actq_ep4 = act_ep4;
  for (auto &v : actq_ref) v = kd::bf16_round(v);
  for (auto &v : actq_ep4) v = kd::bf16_round(v);
  int ord[8];
  std::vector<float> y_ref(static_cast<size_t>(rows) * H, 0.f), y_ep4(static_cast<size_t>(rows) * H, 0.f);
  for (int i = 0; i < rows; ++i) {
    const int n = kd::moe_pick_order(idx[i], K, ord);
    for (int col = 0; col < H; ++col) {
      float a = 0.f;
      for (int k = 0; k < n; ++k) {
        const int j = ord[k], e = idx[i][j];
        a += kd::bf16_round(kd::iq_row_dot_ref(ex[static_cast<size_t>(e)].dfmt, pd[static_cast<size_t>(e)] + static_cast<int64_t>(col) * d_bpr[static_cast<size_t>(e)], I / 256,
                                      actq_ref.data() + (static_cast<int64_t>(i) * K + j) * I));  // per expert: bf16 round, then the sum
      }
      y_ref[static_cast<size_t>(i) * H + col] = a;
    }
  }
  for (int r = 0; r < T; ++r) {
    float *y_r = reinterpret_cast<float *>(blocks[static_cast<size_t>(r)].data() + lay.y);
    for (int i = 0; i < rows; ++i) {
      const int n = kd::moe_pick_order(idx[i], K, ord);
      for (int c = 0; c < hc; ++c) {
        float a = 0.f;
        for (int k = 0; k < n; ++k) {
          const int j = ord[k], e = idx[i][j];
          a += kd::bf16_round(kd::iq_row_dot_ref(ex[static_cast<size_t>(e)].dfmt, sd[static_cast<size_t>(r)][static_cast<size_t>(e)] + static_cast<int64_t>(c) * d_bpr[static_cast<size_t>(e)], I / 256,
                                        actq_ep4.data() + (static_cast<int64_t>(i) * K + j) * I));
        }
        y_r[static_cast<int64_t>(i) * hc + c] = a;
      }
    }
  }
  exch.gather_y(0);  // the home rank
  std::memcpy(y_ep4.data(), blocks[0].data() + lay.yfull, y_ep4.size() * 4);
  bad = 0;
  for (size_t i = 0; i < y_ref.size(); ++i) bad += !same(y_ref[i], y_ep4[i]);
  check(bad == 0, "IQ y: gathered EP4 routed sum == 1-card routed sum, bit for bit");
  // mutation: flip the first block of rank 2's first down row of expert 3 (rows [2 * hc, 3 * hc) are rank 2's slice). The pristine
  // copy is the "before" side (the slice tables are pointers into the expert, so both tables would see the flip otherwise).
  {
    const size_t off = static_cast<size_t>(2 * hc) * d_bpr[3];
    std::vector<uint8_t> pristine(ex[3].down.begin() + off, ex[3].down.begin() + off + d_bpr[3]);
    for (int b = 0; b < d_bpr[3]; ++b) ex[3].down[off + b] ^= 0x5a;
    int64_t m = 0;
    for (int c = 0; c < hc; ++c) {
      const float a = kd::iq_row_dot_ref(ex[3].dfmt, sd[2][3] + static_cast<int64_t>(c) * d_bpr[3], I / 256, actq_ep4.data() + 2 * I);
      const float b = kd::iq_row_dot_ref(ex[3].dfmt, c ? sd[2][3] + static_cast<int64_t>(c) * d_bpr[3] : pristine.data(), I / 256, actq_ep4.data() + 2 * I);
      m += !same(a, b);
    }
    check(m == 1, "IQ mutation: the flipped block changes exactly rank 2's first output column (the test can fail)");
    std::copy(pristine.begin(), pristine.end(), ex[3].down.begin() + off);
  }

  // ---- (3) the Exchange with the xf4 xtp slot sizes (the layout the m3 runner uses) --------------------------------------------------
  {
    const int Hh = 5120, Ii = 2304, Kk = 8;
    const ep4::Geom g4(Hh, Ii, Kk, 4);
    const ep4::ExchangeLayout l4(3, 3 * Kk, g4.nc(), Ii, g4.hc(), Hh);
    check(l4.act < l4.actfull && l4.actfull < l4.y && l4.y < l4.yfull && l4.yfull < l4.bytes && l4.bytes % 256 == 0, "ExchangeLayout: ordered, 256-aligned block");
    std::vector<std::vector<float>> full(static_cast<size_t>(3 * Kk), std::vector<float>(static_cast<size_t>(Ii)));
    std::vector<std::vector<uint8_t>> b(static_cast<size_t>(4), std::vector<uint8_t>(static_cast<size_t>(l4.bytes)));
    for (int r = 0; r < 4; ++r)
      for (size_t j = 0; j < full.size(); ++j)
        for (int c = 0; c < g4.nc(); ++c) {
          const float v = static_cast<float>(r * 1000 + static_cast<int>(j) * 10 + c);
          full[j][static_cast<size_t>(r) * g4.nc() + c] = v;
          std::memcpy(b[static_cast<size_t>(r)].data() + l4.act + (static_cast<int64_t>(j) * g4.nc() + c) * 4, &v, 4);
        }
    ep4::Exchange e4(l4);
    for (auto &v : b) e4.block.push_back(v.data());
    e4.gather_act();
    int64_t bad4 = 0;
    for (int r = 0; r < 4; ++r)  // every rank's actfull must equal the full act
      for (size_t j = 0; j < full.size(); ++j) bad4 += std::memcmp(b[static_cast<size_t>(r)].data() + l4.actfull + static_cast<int64_t>(j) * Ii * 4, full[j].data(), static_cast<size_t>(Ii) * 4) != 0;
    check(bad4 == 0, "Exchange: the act of 4 ranks gathers to the full act on EVERY rank");
  }
  {  // a decode call inside a block laid out for more rows: only the live rows / picks are gathered, the padding stays untouched
    const int Kk = 8;
    const ep4::Geom g4(5120, 2304, Kk, 4);
    const int max_rows = 5, rows = 1, np = rows * Kk;
    const ep4::ExchangeLayout l4(max_rows, max_rows * Kk, g4.nc(), g4.inter, g4.hc(), g4.hidden);
    std::vector<std::vector<uint8_t>> b(4, std::vector<uint8_t>(static_cast<size_t>(l4.bytes), 0xee));
    for (int r = 0; r < 4; ++r) {
      float *a = reinterpret_cast<float *>(b[static_cast<size_t>(r)].data() + l4.act);
      for (int j = 0; j < np; ++j)
        for (int c = 0; c < g4.nc(); ++c) a[static_cast<int64_t>(j) * g4.nc() + c] = static_cast<float>(r + 1);
      float *y = reinterpret_cast<float *>(b[static_cast<size_t>(r)].data() + l4.y);
      for (int c = 0; c < g4.hc(); ++c) y[c] = static_cast<float>(10 + r);
    }
    ep4::Exchange e4(l4, rows);
    for (auto &v : b) e4.block.push_back(v.data());
    e4.gather_act();
    e4.gather_y(2);
    const float *af = reinterpret_cast<const float *>(b[0].data() + l4.actfull);
    int64_t bad4 = 0;
    for (int j = 0; j < np; ++j)
      for (int c = 0; c < g4.inter; ++c) bad4 += af[static_cast<int64_t>(j) * g4.inter + c] != static_cast<float>(c / g4.nc() + 1);
    for (int j = np; j < max_rows * Kk; ++j) bad4 += af[static_cast<int64_t>(j) * g4.inter] != std::bit_cast<float>(0xeeeeeeeeu);  // padding untouched
    const float *yf = reinterpret_cast<const float *>(b[2].data() + l4.yfull);
    for (int c = 0; c < g4.hidden; ++c) bad4 += yf[c] != static_cast<float>(10 + c / g4.hc());
    for (int i = rows; i < max_rows; ++i) bad4 += yf[static_cast<int64_t>(i) * g4.hidden] != std::bit_cast<float>(0xeeeeeeeeu);
    check(bad4 == 0, "Exchange: a 1-row call in a 5-row block gathers only the live rows (act and y), padding untouched");
  }
  std::printf("ds41-ep4: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
