
// ==== SYCL half: a device translation unit defines EP4_WITH_SYCL before including this header (the host tests never do) ==================
// Xenithium · ds41 EP4 runner, the SYCL half of tools/ds41_m3/ep4_runner.hpp (included from there, never directly: a device translation
// unit defines EP4_WITH_SYCL before it includes ep4_runner.hpp). Host tests do not define it, so they never see a sycl header.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once
#include <sycl/sycl.hpp>
#include "ep4_runner.hpp"

#if defined(EP4_WITH_SYCL)
#include <sycl/sycl.hpp>

namespace xenithium::ep4 {

// One card's share. Its queue is IN ORDER (the rule of every runner queue here), so everything enqueued on it forms one chain and the
// exchange needs no explicit event list: a copy enqueued after a kernel starts after it. The pinned block lives in THIS card's context
// (the runner's rule: a card's host memory is allocated in its own context), so the host-staged transport needs no peer mapping.
struct Card {
  sycl::queue *q = nullptr;
  int rank = 0;
  uint8_t *dev = nullptr;   // the device block (set_dev_block carves the views below out of it)
  uint16_t *x = nullptr;    // [max_rows][hidden] bf16 bits: the experts' input of the call
  int32_t *idx = nullptr;   // [np] picks
  float *w = nullptr;       // [np] route weights
  float *actq = nullptr;    // [np][nc]     this card's gate/up slice
  float *act = nullptr;     // [np][inter]  the gathered act: the down slice's input on every card
  float *yq = nullptr;      // [rows][hc]   this card's down slice
  uint8_t *host = nullptr;  // pinned: ExchangeLayout::bytes (act | actfull | y | yfull)
  // optional views of the grouped kernels (m3 server): group offsets [group_ints] and the bf16 partials [max_rows][topk][hc]
  int32_t *grp = nullptr;
  uint16_t *part = nullptr;
};

// Bytes of one card's device block for `g` at `max_rows`: x | idx | w | actq | act | yq.
// `extra_bytes` (default 0) is appended 256-aligned: the m3 server puts the group offsets and the partials there (see set_dev_block).
inline int64_t dev_bytes(const Geom &g, int max_rows, int64_t extra_bytes = 0) {
  const auto AL = [](int64_t n) { return ExchangeLayout::align256(n); };
  const int64_t np = g.np(max_rows);  // every view is 256-aligned (ExchangeLayout::align256)
  return AL(static_cast<int64_t>(max_rows) * g.hidden * 2) + AL(np * 4) + AL(np * 4) + AL(np * g.nc() * 4) + AL(np * g.inter * 4) +
         AL(static_cast<int64_t>(max_rows) * g.hc() * 4) + AL(extra_bytes);
}
// Carve the views of one card's device block (the block must hold dev_bytes() bytes).
// The block must hold dev_bytes(g, max_rows, extra_bytes) bytes; the extra tail is returned (256-aligned) for the caller's own views.
inline uint8_t *set_dev_block(Card &c, uint8_t *dev, const Geom &g, int max_rows, int64_t extra_bytes = 0) {
  const int64_t np = g.np(max_rows);  // every view is 256-aligned (ExchangeLayout::align256)
  uint8_t *p = dev;
  const auto AL = [](int64_t n) { return ExchangeLayout::align256(n); };
  c.dev = dev;
  c.x = reinterpret_cast<uint16_t *>(p);
  p += AL(static_cast<int64_t>(max_rows) * g.hidden * 2);
  c.idx = reinterpret_cast<int32_t *>(p);
  p += AL(np * 4);
  c.w = reinterpret_cast<float *>(p);
  p += AL(np * 4);
  c.actq = reinterpret_cast<float *>(p);
  p += AL(np * g.nc() * 4);
  c.act = reinterpret_cast<float *>(p);
  p += AL(np * g.inter * 4);
  c.yq = reinterpret_cast<float *>(p);
  p += AL(static_cast<int64_t>(max_rows) * g.hc() * 4);
  return p;  // start of the extra tail
}
// Bytes of one card's pinned block: the exchange block plus the input staging of one call (x | idx | w: InputLayout).
inline int64_t host_bytes(const Geom &g, int max_rows) {
  return ExchangeLayout(max_rows, g.np(max_rows), g.nc(), g.inter, g.hc(), g.hidden).bytes +
         InputLayout(max_rows, g.np(max_rows), g.hidden).bytes;
}

// The host-staged exchange over the cards, one layer at a time. It carries bytes and enqueues copies; the kernels stay with the caller
// (plain std::function launches, so this header needs no expert-format tables). Waits per layer: the input copy (one: the d2h of
// x | idx | w off the home card) and one per gather (every card's d2h must have landed before the host copies).
struct HostExchange {
  Geom g;
  int max_rows = 0;
  std::vector<Card> cards;  // [ranks]; cards[home].q is that stage's Forward queue
  ExchangeLayout lay;       // inside every card's pinned block
  InputLayout in;           // the input staging: directly after the exchange block of EVERY card (only rank 0's is written)
  std::vector<uint8_t *> host_block;  // [ranks]: the pinned blocks (exchange block + staging)
  int rows_ = 0;

  // `rows` is this call's row count (<= max_rows, the size the blocks were allocated for); the layout below it is the max_rows one.
  HostExchange(Geom gm, int max_rows_, std::vector<Card> cs, std::vector<uint8_t *> blocks, int rows)
      : g(gm), max_rows(max_rows_), cards(std::move(cs)),
        lay(max_rows_, gm.np(max_rows_), gm.nc(), gm.inter, gm.hc(), gm.hidden), in(max_rows_, gm.np(max_rows_), gm.hidden), host_block(std::move(blocks)), rows_(rows) {
    if (static_cast<int>(cards.size()) != g.ranks || host_block.size() != cards.size())
      throw std::invalid_argument("ep4::HostExchange: one card and one pinned block per rank");
    if (rows < 1 || rows > max_rows_) throw std::invalid_argument("ep4::HostExchange: rows outside [1, max_rows]");
    for (size_t r = 0; r < cards.size(); ++r) cards[r].host = host_block[r];
  }
  uint8_t *stage() { return host_block[0] + lay.bytes; }  // rank 0's staging (d2h lands here, h2d reads from here)

  // (plan) The home card already holds x / idx / w on its device (the Forward's xn_q / ridx / rw). With more than one card they go to the
  // other cards through rank 0's staging (d2h on the home queue, then ONE wait, then h2d on every remote queue). `gu(card, rows)` then
  // launches the gate/up slice on every card and the slice is copied to the card's pinned block. Returns with the copies in flight.
  // The home card's kernel reads the Forward's own device pointers; nothing on a remote card points into the home card's memory.
  template <class Gu>
  void start(int home, int rows, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev, const Gu &gu) {
    const int np = g.np(rows);
    Card &H = cards[static_cast<size_t>(home)];
    if (rows != rows_) throw std::invalid_argument("ep4::HostExchange::start: rows != the layout's rows");
    // every card, the home one included, gets idx / w in its own block: the down slices all read their own copy (uniform in down_all)
    H.q->memcpy(H.idx, idx_dev, static_cast<size_t>(np) * 4);
    H.q->memcpy(H.w, w_dev, static_cast<size_t>(np) * 4);
    if (g.ranks > 1) {
      uint8_t *st = stage();
      H.q->memcpy(st, x_dev, static_cast<size_t>(rows) * g.hidden * 2);
      H.q->memcpy(st + in.idx, idx_dev, static_cast<size_t>(np) * 4);
      H.q->memcpy(st + in.w, w_dev, static_cast<size_t>(np) * 4);
      H.q->wait();  // input wait: the staging is complete before any remote card reads it
      for (int r = 0; r < g.ranks; ++r) {
        if (r == home) continue;
        Card &C = cards[static_cast<size_t>(r)];
        C.q->memcpy(C.x, st, static_cast<size_t>(rows) * g.hidden * 2);
        C.q->memcpy(C.idx, st + in.idx, static_cast<size_t>(np) * 4);
        C.q->memcpy(C.w, st + in.w, static_cast<size_t>(np) * 4);
      }
      // (the home card's own idx / w copies were made above; its gate/up reads the Forward's pointers directly)
    }
    for (int r = 0; r < g.ranks; ++r) {
      Card &C = cards[static_cast<size_t>(r)];
      gu(C, rows, r == home ? x_dev : C.x, r == home ? idx_dev : C.idx, r == home ? w_dev : C.w);
      C.q->memcpy(C.host + lay.act, C.actq, static_cast<size_t>(np) * g.nc() * 4);  // this card's act slice -> its pinned block
    }
  }

  // The same, from the host copies of x | idx | w (the m3 server: its expert pool needs the picks on the host anyway). No wait at all:
  // the staging is host memory, so the remote h2d copies are enqueued directly. The home card still gets its own idx / w copy.
  template <class Gu>
  void start_from_host(int home, int rows, const uint16_t *x_dev, const uint16_t *x_host, const int32_t *idx_host, const float *w_host, const Gu &gu) {
    const int np = g.np(rows);
    Card &H = cards[static_cast<size_t>(home)];
    if (rows != rows_) throw std::invalid_argument("ep4::HostExchange::start_from_host: rows != the layout's rows");
    H.q->memcpy(H.idx, idx_host, static_cast<size_t>(np) * 4);
    H.q->memcpy(H.w, w_host, static_cast<size_t>(np) * 4);
    for (int r = 0; r < g.ranks; ++r) {
      if (r == home) continue;
      Card &C = cards[static_cast<size_t>(r)];
      C.q->memcpy(C.x, x_host, static_cast<size_t>(rows) * g.hidden * 2);
      C.q->memcpy(C.idx, idx_host, static_cast<size_t>(np) * 4);
      C.q->memcpy(C.w, w_host, static_cast<size_t>(np) * 4);
    }
    for (int r = 0; r < g.ranks; ++r) {
      Card &C = cards[static_cast<size_t>(r)];
      gu(C, rows, r == home ? x_dev : C.x, C.idx, C.w);  // every card reads its own device copy of idx / w (the home copy was made above)
      C.q->memcpy(C.host + lay.act, C.actq, static_cast<size_t>(np) * g.nc() * 4);
    }
  }

  // (finish, part 1) Wait for every act copy, gather the full act on the host, send it to every card, run the activation round trip
  // (`act_kernel(card, rows)`: the SAME kernel over the SAME bytes on every card -> the same bits) and the down slice (`dn(card, rows)`),
  // then copy each card's output slice to its pinned block. Returns with the down slices in flight.
  template <class ActK, class Dn>
  void down_all(int rows, const ActK &act_kernel, const Dn &dn) {
    const int np = g.np(rows);
    Exchange ex(lay, rows);
    for (const Card &C : cards) ex.block.push_back(C.host);
    for (const Card &C : cards) C.q->wait();  // gather wait 1: every act slice has landed
    ex.gather_act();
    for (int r = 0; r < g.ranks; ++r) {
      Card &C = cards[static_cast<size_t>(r)];
      C.q->memcpy(C.act, C.host + lay.actfull, static_cast<size_t>(np) * g.inter * 4);  // the full act: the same bytes on every card
      act_kernel(C, rows);
      dn(C, rows);
      C.q->memcpy(C.host + lay.y, C.yq, static_cast<size_t>(rows) * g.hc() * 4);
    }
  }

  // (finish, part 2) Wait for every output copy, gather the routed sum on the host, copy it into y_dev on the home queue (in order:
  // before the shared expert adds into it).
  void land(int home, int rows, float *y_dev) {
    Exchange ex(lay, rows);
    for (const Card &C : cards) ex.block.push_back(C.host);
    for (const Card &C : cards) C.q->wait();  // gather wait 2: every output slice has landed
    ex.gather_y(home);
    cards[static_cast<size_t>(home)].q->memcpy(y_dev, cards[static_cast<size_t>(home)].host + lay.yfull, static_cast<size_t>(rows) * g.hidden * 4);
  }
};

}  // namespace xenithium::ep4
#endif  // EP4_WITH_SYCL
