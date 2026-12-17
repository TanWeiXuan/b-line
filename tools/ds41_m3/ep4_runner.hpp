// Xenithium · ds41 EP4 runner: the all-cards MoE of c554 (XEN_DS41_EP4) as a reusable header. A HOST half (geometry, IQ slice tables, the
// host-staged exchange, the peer-exchange rule: no SYCL, tested by tests/ds41_ep4_test.cpp) and a SYCL half (EpRunner: one event chain per
// layer over the cards' queues, attached to a Forward through set_remote_moe).
//
// What it does. With T cards every routed expert of EVERY layer is held as T exact slices, one per card ("xtp", expert_pool.hpp):
//   gate / up: card r holds output columns [r * nc, (r + 1) * nc) over the whole k (hidden)   (nc = inter / T)
//   down:       card r holds OUTPUT columns [r * hc, (r + 1) * hc) over the whole k (inter)     (hc = hidden / T)
// Every act element and every expert-output element is computed on exactly one card with the unsliced dot order, so the gathered result
// is the one-card MoE bit for bit: k is never split and the picks are summed by one kernel in ascending expert id, as before.
// Per layer and call:  x | idx | w -> all cards  ->  gate/up slice on every card  ->  act all-gather  ->  down slice on every card (the SAME
// fp8 round trip of the SAME full act on every card)  ->  output all-gather  ->  y on the home card.
//
// Numerics rules (do not break them):
//   * never split k; never add partial sums across cards; the routed sum stays in one kernel (the existing moe_down / iq_down combine);
//   * the act all-gather must carry the SAME bytes to every card (the down slice's fp8 input must round identically everywhere);
//   * on the IQ path the gate/up and down slices are plain row ranges of the expert blob (no repacking), so the kernels read the same
//     bytes through rank-specific pointer tables: iqd::row_dot_part(fmt, row_ptr, nblk, lane, 16, x) sees the same row and the same x.
//
// Transport (XEN_P2P_MODE, the same switch as B-Line's transport): "host" (the default; also every other value but "peer") keeps every
// byte of the exchange in pinned host RAM: d2h -> gather on the host -> h2d, no card ever touches another card's memory. "peer" is the
// hook for a card-to-card exchange. It is valid ONLY when all cards share ONE PCIe root complex and is refused otherwise; it is also
// refused until a peer exchange is implemented, unless the caller defines EP4_HAVE_PEER_EXCHANGE and provides ep4::exchange_peer() (hook).
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "device_arena.hpp"
#include "expert_pool.hpp"

namespace xenithium::ep4 {

// ---- geometry --------------------------------------------------------------------------------------------------------------------------------
struct Geom {
  int hidden = 0, inter = 0, topk = 8, ranks = 1;
  Geom(int h, int i, int k, int t) : hidden(h), inter(i), topk(k), ranks(t) {
    if (h <= 0 || i <= 0 || k <= 0 || t <= 0) throw std::invalid_argument("ep4::Geom: empty shape");
    if (i % t || h % t) throw std::invalid_argument("ep4::Geom: inter and hidden must be multiples of the card count (exact slices)");
    if ((i / t) % 16 || (h / t) % 16) throw std::invalid_argument("ep4::Geom: the per-card slice widths must be multiples of 16 (one tile)");
  }
  int nc() const { return inter / ranks; }   // gate / up columns per card
  int hc() const { return hidden / ranks; }  // down OUTPUT columns per card
  int np(int rows) const { return rows * topk; }
};

// Where the exchange bytes go between cards.
enum class Transport : uint8_t { Host, Peer };
// XEN_P2P_MODE: "peer" -> Peer, anything else (unset, "host", "topo", ...) -> Host. Never throws.
inline Transport transport_from_env(const char *mode) { return mode && std::strcmp(mode, "peer") == 0 ? Transport::Peer : Transport::Host; }
inline const char *transport_name(Transport t) { return t == Transport::Peer ? "peer" : "host"; }

// The peer exchange is valid only when ALL cards share one PCIe root complex (PciTopology::same_root_complex over the card list; unknown
// topology counts as NOT sharing). This is the whole safety rule of the hook: peer across root complexes is refused, never downgraded silently.
inline void check_peer_allowed(Transport t, bool same_rc, const char *who = "ep4") {
  if (t != Transport::Peer) return;
  if (!same_rc) throw std::runtime_error(std::string(who) + ": XEN_P2P_MODE=peer needs all cards on ONE PCIe root complex; use XEN_P2P_MODE=host");
#if !defined(EP4_HAVE_PEER_EXCHANGE)
  throw std::runtime_error(std::string(who) + ": XEN_P2P_MODE=peer: the cards share a root complex, but the peer exchange is not implemented in this build (use XEN_P2P_MODE=host)");
#endif
}

// ---- IQ slice tables (host) -------------------------------------------------------------------------------------------------------------------
// Rank r's gate/up table points every expert at row r * nc of its [inter][g_bpr] matrix; the down table at row r * hc of its [hidden][d_bpr]
// rows (d_bpr may differ per expert: IQ2_XXS 66 or IQ1_XS 46 bytes per 256 block). Rows are contiguous inside one matrix, so a slice is an
// offset, not a copy. The kernel is called with inter = nc and hidden = hc, so `col` stays relative: the same bytes, the same dot order.
inline std::vector<const uint8_t *> iq_slice(const std::vector<const uint8_t *> &first_row, const std::vector<int> &row_bytes, int rows_off) {
  std::vector<const uint8_t *> out(first_row.size());
  for (size_t e = 0; e < first_row.size(); ++e) out[e] = first_row[e] + static_cast<int64_t>(rows_off) * row_bytes[e];
  return out;
}

// ---- the host-staged exchange (host) ----------------------------------------------------------------------------------------------------------
// One pinned block per card holding: act [np][nc] f32 (this card's gate/up slice), actfull [np][inter] f32 (the gathered act), y [rows][hc] f32
// (this card's down slice), yfull [rows][hidden] f32 (the gathered output). The gathers are plain memcpy between the blocks: numerics-neutral.
struct ExchangeLayout {
  int rows = 0, np = 0, nc = 0, inter = 0, hc = 0, hidden = 0;
  int64_t act = 0, actfull = 0, y = 0, yfull = 0, bytes = 0;  // byte offsets inside one card's block
  ExchangeLayout() = default;
  ExchangeLayout(int rows_, int np_, int nc_, int inter_, int hc_, int hidden_) : rows(rows_), np(np_), nc(nc_), inter(inter_), hc(hc_), hidden(hidden_) {
    act = 0;
    actfull = act + align256(static_cast<int64_t>(np) * nc * 4);
    y = actfull + align256(static_cast<int64_t>(np) * inter * 4);
    yfull = y + align256(static_cast<int64_t>(rows) * hc * 4);
    bytes = yfull + align256(static_cast<int64_t>(rows) * hidden * 4);
  }
  static int64_t align256(int64_t v) { return (v + 255) / 256 * 256; }
};

// `block[r]` is card r's host block of ExchangeLayout::bytes bytes. All ranks hold the same layout.
struct Exchange {
  ExchangeLayout lay;
  std::vector<uint8_t *> block;  // [ranks]
  int rows_now = 0, np_now = 0;  // this call's row / pick count (<= the layout's; a decode call is 1 row of a max_rows block)
  explicit Exchange(ExchangeLayout l, int rows = 0)
      : lay(l), rows_now(rows > 0 ? rows : l.rows), np_now(rows > 0 ? rows * (l.np / l.rows) : l.np) {}
  // actfull on rank 0 = the concatenation of every rank's act slice (pick row j: columns [r * nc, (r + 1) * nc) from rank r); then rank 0's
  // actfull is copied to every other rank (each card's down slice reads the FULL act).
  void gather_act() {
    for (int r = 0; r < static_cast<int>(block.size()); ++r)
      for (int j = 0; j < np_now; ++j)
        std::memcpy(block[0] + lay.actfull + (static_cast<int64_t>(j) * lay.inter + static_cast<int64_t>(r) * lay.nc) * 4,
                    block[static_cast<size_t>(r)] + lay.act + static_cast<int64_t>(j) * lay.nc * 4, static_cast<size_t>(lay.nc) * 4);
    for (size_t r = 1; r < block.size(); ++r)
      std::memcpy(block[r] + lay.actfull, block[0] + lay.actfull, static_cast<size_t>(np_now) * lay.inter * 4);
  }
  // yfull on the home rank = the concatenation of every rank's y slice (row i: output columns [r * hc, (r + 1) * hc) from rank r).
  void gather_y(int home) {
    uint8_t *h = block[static_cast<size_t>(home)];
    for (int r = 0; r < static_cast<int>(block.size()); ++r)
      for (int i = 0; i < rows_now; ++i)
        std::memcpy(h + lay.yfull + (static_cast<int64_t>(i) * lay.hidden + static_cast<int64_t>(r) * lay.hc) * 4,
                    block[static_cast<size_t>(r)] + lay.y + static_cast<int64_t>(i) * lay.hc * 4, static_cast<size_t>(lay.hc) * 4);
  }
};

// The input every card needs: x [rows][hidden] bf16 | idx [np] i32 | w [np] f32, packed for one copy.
struct InputLayout {
  int rows = 0, np = 0, hidden = 0;
  int64_t x = 0, idx = 0, w = 0, bytes = 0;
  InputLayout() = default;
  InputLayout(int rows_, int np_, int hidden_) : rows(rows_), np(np_), hidden(hidden_) {
    idx = ExchangeLayout::align256(static_cast<int64_t>(rows) * hidden * 2);
    w = idx + ExchangeLayout::align256(static_cast<int64_t>(np) * 4);
    bytes = w + ExchangeLayout::align256(static_cast<int64_t>(np) * 4);
  }
};

}  // namespace xenithium::ep4

// The SYCL half (Card, dev_bytes, HostExchange): only a device translation unit that defines EP4_WITH_SYCL includes it.
#if defined(EP4_WITH_SYCL)
#include "ep4_sycl.hpp"
#endif

