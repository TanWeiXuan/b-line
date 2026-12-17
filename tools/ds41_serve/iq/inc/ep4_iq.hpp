// c686 EP4 for the IQ server (XEN_DS41_EP4=1; default off): every routed expert of every layer is sliced over the cards (tools/ds41_m3/
// ep4_runner.hpp). Each card computes its gate/up column slice and its down output-column slice with the SAME kernels on the SAME bytes
// (c676::iq_gate_up with inter = nc, c676::iq_down with hidden = hc, over pointer tables pre-shifted at load by iq_load_layer(..., rank,
// ranks)), and the host-staged exchange gathers act and y. The attention / trunk pipeline of the stages is unchanged: the stage that owns
// a layer is its home, the other cards are donors for that layer.
//
// Bit identity with the one-card MoE: a gate/up output element is one row dot over the whole hidden (k is never split) and a down output
// element is the pick sum (ascending expert id, in one kernel) of row dots over the whole inter; the activation every card rounds is the
// same gathered bytes (the fp8 round trip by the same kernel). Nothing is summed across cards.
//
// Transport: XEN_P2P_MODE=host (the default) stages every byte through pinned host memory. "peer" is the hook for a card-to-card exchange;
// it is refused unless every card is on ONE PCIe root complex (util::PciTopology) and, as no peer exchange is implemented here, refused
// even then: the hook is never taken silently.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "xenithium/util/transport.hpp"
#include "xenithium/rt/fabric.hpp"
// c706: this build has a peer exchange (the device-side one below, over the Fabric mailboxes); check_peer_allowed still refuses it unless every
// card is on ONE PCIe root complex.
#define EP4_HAVE_PEER_EXCHANGE 1
#include "ep4_runner.hpp"
#define EP4_WITH_SYCL 1
#include "ep4_sycl.hpp"
#include "ep4_devx.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "moe_iq.hpp"
#include "forward_ops.hpp"

namespace c686 {

// ---- c706 device-side exchange kernels (XEN_DS41_EP4_DEVX) ------------------------------------------------------------------------------------
// The flags live in memory the other side writes (pinned host RAM written by the switch thread, or the card's own peer-resident mailbox written by another
// card): they are read and written with UNCACHED 64-byte LSC accesses (the same cache hints as the Qwen mailbox, src/kernels/comm/mailbox_esimd.hpp) and a
// system fence, because a plain or SYCL-atomic access to such memory can sit in the GPU cache and the other side never sees it.
// seq: the card's counter for the home (device word); a call's kernels all use want = *seq + 1, the last one of the call stores it.
namespace dx = sycl::ext::intel::esimd;
inline constexpr auto kDxUc = dx::properties{dx::cache_hint_L1<dx::cache_hint::uncached>, dx::cache_hint_L2<dx::cache_hint::uncached>, dx::alignment<128>};
template <class T>
struct Ptr4 {
  T *p[4] = {nullptr, nullptr, nullptr, nullptr};
};
struct DevxCalibK;
struct DevxWaitK;
struct DevxPubK;
// a flag is one 128-byte slot; word 0 carries the value
inline void devx_calibrate_kernel(sycl::queue &q, uint32_t *flag, uint32_t n) {
  q.parallel_for<DevxCalibK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    uint32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
      dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
      dx::simd<uint32_t, 16> g = dx::block_load<uint32_t, 16>(flag, kDxUc);
      acc += g[0];
    }
    if (acc == 0xFFFFFFFFu) flag[1] = acc;  // never: keeps the loop
  });
}
// wait until every given flag reached *seq + 1 (a bounded spin: after `limit` reads the err bit goes into status[] and the kernel leaves)
inline void devx_wait4(sycl::queue &q, Ptr4<uint32_t> src, uint32_t *seq, uint32_t *status, uint32_t err, bool bump, uint32_t limit, bool status_uncached) {
  q.parallel_for<DevxWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    const uint32_t want = *seq + 1;
    bool timed_out = false;
    for (int k = 0; k < 4; ++k) {
      if (!src.p[k]) continue;
      dx::simd<uint32_t, 16> got = dx::block_load<uint32_t, 16>(src.p[k], kDxUc);
      uint32_t n = 0;
      while (static_cast<int32_t>(static_cast<uint32_t>(got[0]) - want) < 0) {
        if (++n > limit) {
          timed_out = true;
          break;
        }
        dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
        got = dx::block_load<uint32_t, 16>(src.p[k], kDxUc);
      }
      if (timed_out) break;
    }
    if (timed_out) {
      if (status_uncached) {  // the status word is host memory (one 128-byte slot): read-modify-write it uncached
        dx::simd<uint32_t, 16> st = dx::block_load<uint32_t, 16>(status, kDxUc);
        st[0] = static_cast<uint32_t>(st[0]) | err;
        dx::block_store<uint32_t, 16>(status, st, kDxUc);
      } else {
        status[0] = status[0] | err;
      }
    }
    dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
    if (bump) *seq = want;
  });
}
// raise the given flags to *seq + 1 (rows_slot != nullptr: first write the call's row count there, for the switch thread)
inline void devx_pub4(sycl::queue &q, Ptr4<uint32_t> dst, uint32_t *seq, uint32_t *rows_slot, uint32_t rows, bool bump) {
  q.parallel_for<DevxPubK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    const uint32_t want = *seq + 1;
    if (rows_slot) {
      dx::simd<uint32_t, 16> r(rows);
      dx::block_store<uint32_t, 16>(rows_slot, r, kDxUc);
    }
    dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
    dx::simd<uint32_t, 16> w(want);
    for (int k = 0; k < 4; ++k)
      if (dst.p[k]) dx::block_store<uint32_t, 16>(dst.p[k], w, kDxUc);
    dx::fence<dx::memory_kind::global, dx::fence_flush_op::none, dx::fence_scope::system>();
    if (bump) *seq = want;
  });
}
inline void devx_wait(sycl::queue &q, uint32_t *flag, uint32_t *seq, uint32_t *status, uint32_t err, bool bump, uint32_t limit) {
  Ptr4<uint32_t> s;
  s.p[0] = flag;
  devx_wait4(q, s, seq, status, err, bump, limit, true);
}
inline void devx_pub(sycl::queue &q, uint32_t *flag, uint32_t *seq, uint32_t *rows_slot, uint32_t rows, bool bump) {
  Ptr4<uint32_t> d;
  d.p[0] = flag;
  devx_pub4(q, d, seq, rows_slot, rows, bump);
}
inline void peer_wait(sycl::queue &q, Ptr4<uint32_t> src, uint32_t *seq, uint32_t *status, uint32_t err, bool bump, uint32_t limit) { devx_wait4(q, src, seq, status, err, bump, limit, false); }
inline void peer_flags(sycl::queue &q, Ptr4<uint32_t> dst, uint32_t *seq, bool bump) { devx_pub4(q, dst, seq, nullptr, 0, bump); }

// ---- peer exchange helpers: the data moves by copies (q.memcpy into the peer's mailbox, enqueued before the flag kernel on the same in-order queue) and
// the receiver assembles the gathered layouts locally ----------------------------------------------------------------------------------------------
struct PeerActAsmK;
struct PeerYAsmK;
// ranks [R][np][nc] (rank r's slice) -> act [np][inter], inter = R * nc
inline void peer_act_assemble(sycl::queue &q, const float *ranks, float *act, int np, int nc, int nranks) {
  const int inter = nc * nranks;
  q.parallel_for<PeerActAsmK>(sycl::range<1>(static_cast<size_t>(np) * inter), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]), j = i / inter, col = i % inter, r = col / nc, c = col % nc;
    act[i] = ranks[(static_cast<int64_t>(r) * np + j) * nc + c];
  });
}
// parts [R][rows][hc] -> y [rows][hidden], hidden = R * hc
inline void peer_y_assemble(sycl::queue &q, const float *parts, float *y, int rows, int hc, int nranks) {
  const int hidden = hc * nranks;
  q.parallel_for<PeerYAsmK>(sycl::range<1>(static_cast<size_t>(rows) * hidden), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]), row = i / hidden, col = i % hidden, r = col / hc, c = col % hc;
    y[i] = parts[(static_cast<int64_t>(r) * rows + row) * hc + c];
  });
}

// The cards of one server: per stage a queue (that stage's Forward queue), a device block and a pinned host block. One Ep4 serves every
// stage; each stage's Forward gets a plan / finish pair through attach_stage().
struct Ep4 {
  xenithium::ep4::Geom g;
  std::vector<xenithium::ep4::Card> cards;         // [stage]
  std::vector<uint8_t *> blocks;                   // [stage] pinned blocks (the exchange + the input staging)
  std::vector<uint16_t *> part;                    // [stage] bf16 partial scratch of the down kernel: [max_rows][topk][hc]
  int max_rows = 0;
  float limit = 0.f;
  // card r's (pre-shifted) expert table of layer L: set by the server (it owns the IqStage of every card)
  std::function<const c676::IqTable &(int r, int layer)> tab;
  // c706 (XEN_DS41_EP4_DEVX=1, default off): decode-sized calls (rows <= devx_rows) use the device-side exchange: no host wait inside a token.
  bool devx = false;
  uint32_t spin_limit = 4000000;
  int warm_left = 48;  // the first calls wait for the donors at the end of plan (their kernels are submitted one by one; module loads on the first launches must not eat the spin limit)
  bool peer = false;                                      // c706: the device-side exchange over Fabric mailboxes (XEN_P2P_MODE=peer, one root complex)
  xenithium::Fabric *fab = nullptr;
  std::vector<uint8_t *> mb;                              // [card] peer mailbox: per home a flag block, x | idx | w, the gathered act, the gathered output
  int64_t mb_stride = 0, mb_x = 0, mb_idx = 0, mb_w = 0, mb_act = 0, mb_y = 0;
  int devx_rows = 16;
  std::vector<uint32_t *> dseq;                           // [card] device words: one call counter per home
  std::unique_ptr<xenithium::ep4::DevxDaemon> daemon;

  // `queue(r)`, `dev_alloc(r, bytes)`, `host_alloc(r, bytes)` are the stage's. Throws on XEN_P2P_MODE=peer (never a silent downgrade,
  // never a peer exchange across root complexes) and on shapes that cannot be sliced exactly.
  template <class Q, class DA, class HA>
  Ep4(int hidden, int inter, int topk, int max_rows_, float swiglu_limit, const char *env_p2p, const std::vector<std::string> &bdfs, Q queue, DA dev_alloc, HA host_alloc, xenithium::Fabric *fab_ = nullptr)
      : g(hidden, inter, topk, static_cast<int>(bdfs.size())), max_rows(max_rows_), limit(swiglu_limit), fab(fab_) {
    if (bdfs.size() < 2) throw std::runtime_error("XEN_DS41_EP4=1 needs 2 or more cards");
    // peer exchange only when EVERY pair of cards is on one PCIe root complex (PciTopology reads sysfs; Unknown counts as no)
    const auto topo = xenithium::util::PciTopology::probe(bdfs);
    bool same_rc = topo.n == bdfs.size();
    for (size_t a = 0; a < bdfs.size() && same_rc; ++a)
      for (size_t b = a + 1; b < bdfs.size(); ++b) same_rc = same_rc && topo.same_root_complex(a, b);
    xenithium::ep4::check_peer_allowed(xenithium::ep4::transport_from_env(env_p2p), same_rc, "XEN_DS41_EP4");
    // device blocks and partial scratch are per card; the PINNED blocks are per (home stage, card): the stages run on one thread each,
    // concurrently, so two homes gathering at the same time must not share a byte.
    for (int r = 0; r < g.ranks; ++r) {
      xenithium::ep4::Card c;
      c.rank = r;
      c.q = &queue(r);
      xenithium::ep4::set_dev_block(c, static_cast<uint8_t *>(dev_alloc(r, static_cast<size_t>(xenithium::ep4::dev_bytes(g, max_rows)))), g, max_rows);
      part.push_back(static_cast<uint16_t *>(dev_alloc(r, static_cast<size_t>(max_rows) * topk * g.hc() * 2)));
      cards.push_back(c);
    }
    for (int h = 0; h < g.ranks; ++h)
      for (int r = 0; r < g.ranks; ++r) {
        uint8_t *b = static_cast<uint8_t *>(host_alloc(r, static_cast<size_t>(xenithium::ep4::devx_host_bytes(g, max_rows))));
        std::memset(b + xenithium::ep4::devx_flags_off(g, max_rows), 0, static_cast<size_t>(xenithium::ep4::DevxFlag::kBytes));
        blocks.push_back(b);
      }
    per.resize(static_cast<size_t>(g.ranks));
    if (const char *e = std::getenv("XEN_DS41_EP4_DEVX"); e && std::strcmp(e, "1") == 0) {
      devx = true;
      if (const char *rr = std::getenv("XEN_DS41_EP4_DEVX_ROWS")) devx_rows = std::max(1, std::min(max_rows, std::atoi(rr)));
      devx_rows = std::min(devx_rows, max_rows);
      for (int r = 0; r < g.ranks; ++r) {
        uint32_t *d = static_cast<uint32_t *>(dev_alloc(r, static_cast<size_t>(g.ranks + 1) * 4));
        queue(r).memset(d, 0, static_cast<size_t>(g.ranks + 1) * 4).wait();
        dseq.push_back(d);
      }
      if (xenithium::ep4::transport_from_env(env_p2p) == xenithium::ep4::Transport::Peer) {
        if (!fab) throw std::runtime_error("XEN_P2P_MODE=peer: no Fabric (the server builds it for peer mode)");
        if (g.ranks > 4) throw std::runtime_error("ep4 peer exchange: at most 4 cards");
        peer = true;
        devx_rows = std::min(devx_rows, 4);  // mailboxes stay small (peer residency may mirror them in host RAM)
        if (g.nc() % 4 || g.hc() % 4) throw std::runtime_error("ep4 peer exchange: slice widths must be multiples of 4");
        const auto AL = [](int64_t n) { return xenithium::ep4::ExchangeLayout::align256(n); };
        const int64_t np = static_cast<int64_t>(devx_rows) * topk;
        mb_x = 2048;  // 16 flag slots of 128 bytes first
        mb_idx = mb_x + AL(static_cast<int64_t>(devx_rows) * hidden * 2);
        mb_w = mb_idx + AL(np * 4);
        mb_act = mb_w + AL(np * 4);                                              // [rank][np][nc]: every card's act slice, assembled by the receiver
        mb_y = mb_act + AL(static_cast<int64_t>(g.ranks) * np * g.nc() * 4);   // [rank][rows][hc]: every card's down slice (used on the home)
        mb_stride = mb_y + AL(static_cast<int64_t>(g.ranks) * devx_rows * g.hc() * 4);
        for (int r = 0; r < g.ranks; ++r) {
          uint8_t *m = static_cast<uint8_t *>(fab->alloc_mailbox(static_cast<size_t>(r), static_cast<size_t>(mb_stride) * g.ranks));
          if (reinterpret_cast<uintptr_t>(m) % 128 != 0) throw std::runtime_error("ep4 peer: the mailbox is not 128-byte aligned (the flag accesses assume it)");
          queue(r).memset(m, 0, static_cast<size_t>(mb_stride) * g.ranks).wait();
          mb.push_back(m);
        }
        for (int r = 0; r < g.ranks; ++r) fab->ready_for_peer_copies(static_cast<size_t>(r), mb[static_cast<size_t>(r)]);  // map the mailboxes on the other cards while the queues are idle
      }
      {  // calibrate: how many reads of a (never set) pinned flag per second the spin kernel makes -> a limit of XEN_DS41_EP4_SPIN_S seconds
        double secs = 3.0;
        if (const char *e = std::getenv("XEN_DS41_EP4_SPIN_S")) secs = std::max(0.2, std::min(8.0, std::atof(e)));
        uint32_t *probe = peer ? reinterpret_cast<uint32_t *>(mb[0] + 15 * 128) : reinterpret_cast<uint32_t *>(blocks[0] + xenithium::ep4::devx_flags_off(g, max_rows) + xenithium::ep4::DevxFlag::kYFull);
        const uint32_t n = 200000;
        devx_calibrate_kernel(queue(0), probe, 1000);  // warm-up: module load and first launch outside the timing
        queue(0).wait();
        double rate = 0;
        for (int rep = 0; rep < 3; ++rep) {  // three timed runs, the fastest rate counts (a slow first launch must not shorten the limit)
          const auto t0 = std::chrono::steady_clock::now();
          devx_calibrate_kernel(queue(0), probe, n);
          queue(0).wait();
          const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (dt > 0) rate = std::max(rate, n / dt);
        }
        if (rate <= 0) rate = 1e5;
        spin_limit = static_cast<uint32_t>(std::min(4.0e9, std::max(1.0e5, rate * secs)));
        std::printf("ep4: spin limit %u reads (%.0f reads/s, %.1f s)\n", spin_limit, rate, secs);
      }
      std::vector<std::vector<uint8_t *>> hb(static_cast<size_t>(g.ranks));
      for (int h = 0; h < g.ranks; ++h) hb[static_cast<size_t>(h)] = home_blocks(h);
      if (!peer) {
        daemon = std::make_unique<xenithium::ep4::DevxDaemon>(g, max_rows, std::move(hb));
        daemon->start();
      }
      don.resize(static_cast<size_t>(g.ranks));
      for (auto &v : don) v.resize(static_cast<size_t>(g.ranks));
      std::printf("ep4: device-side exchange ON (no host wait inside a token; calls of <= %d rows; %s)\n", devx_rows, peer ? "PEER mailboxes over the Fabric" : "host switch thread");
    }
    std::printf("ep4: %d cards, experts sliced %d gate/up columns / %d down columns per card, %s exchange\n", g.ranks, g.nc(), g.hc(),
                xenithium::ep4::transport_name(xenithium::ep4::transport_from_env(env_p2p)));
  }

  ~Ep4() {  // c706: drain the cards (spin kernels are bounded), stop the switch thread, give the Fabric mailboxes back
    for (auto &c : cards)
      if (c.q) try { c.q->wait(); } catch (...) {}
    if (daemon) daemon->stop();
    if (fab)
      for (uint8_t *m : mb) fab->release(m);
  }
  Ep4(const Ep4 &) = delete;
  Ep4 &operator=(const Ep4 &) = delete;

  // plan (the Forward's remote plan, for the home stage `home`): x / idx / w to every card, the gate/up slice on every card, each card's
  // act slice to its pinned block. One host wait (the input copy). No host readback of the picks: the kernels read device copies.
  void plan(int home, int layer, int rows, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) {
    if (devx && rows <= devx_rows) return peer ? plan_peer(home, layer, rows, x_dev, idx_dev, w_dev) : plan_devx(home, layer, rows, x_dev, idx_dev, w_dev);
    const int topk = g.topk, hidden = g.hidden, nc = g.nc();
    // The stages run on one thread each, concurrently. Every card has ONE device block, live only inside a callback (plan: x -> actq ->
    // pinned; finish: pinned -> act -> yq -> pinned); what crosses from plan to finish is this home's pinned block. So one mutex per
    // callback serialises the MoE of the homes (they take turns using the cards' MoE scratch), and nothing is shared across the callbacks.
    std::lock_guard<std::mutex> lk(mu);
    Ex &E = per[static_cast<size_t>(home)];
    E.layer = layer;
    std::vector<xenithium::ep4::Card> cs = cards;  // this home's view: card r's pinned block is blocks[home][r]
    for (int r = 0; r < g.ranks; ++r) cs[static_cast<size_t>(r)].host = blocks[static_cast<size_t>(home) * g.ranks + r];
    E.ex = std::make_unique<xenithium::ep4::HostExchange>(g, max_rows, cs, home_blocks(home), rows);
    E.ex->start(home, rows, x_dev, idx_dev, w_dev, [&](xenithium::ep4::Card &C, int rws, const uint16_t *x, const int32_t *idx, const float *w) {
      c676::iq_gate_up(*C.q, rws, topk, hidden, nc, limit, x, idx, w, tab(C.rank, layer), C.actq);
    });
  }
  // finish (the Forward's remote finish, same stage as the plan): the act gather, the fp8 round trip and the down slice on every card,
  // the output gather; the routed sum lands in y_dev on the home queue (the Forward then queues the shared expert's down after it).
  void finish(int home, int rows, float *y_dev) {
    if (per[static_cast<size_t>(home)].devx_active) return peer ? finish_peer(home, rows, y_dev) : finish_devx(home, rows, y_dev);
    const int topk = g.topk, hc = g.hc();
    std::lock_guard<std::mutex> lk(mu);
    Ex &E = per[static_cast<size_t>(home)];
    E.ex->down_all(rows,
                   [&](xenithium::ep4::Card &C, int rws) { xenithium::arch::ds41::ops::fq_fp8_rows_f32(*C.q, C.act, static_cast<int64_t>(rws) * topk, g.inter); },
                   [&](xenithium::ep4::Card &C, int rws) {
                     c676::iq_down(*C.q, rws, topk, hc, g.inter, C.idx, tab(C.rank, E.layer), C.act, part[static_cast<size_t>(C.rank)], C.yq);
                   });
    E.ex->land(home, rows, y_dev);
  }


  // ---- c706 device-side exchange -------------------------------------------------------------------------------------------------------------
  // The whole layer is ENQUEUED on the four queues; nothing waits on the host. Order on every queue (in order): home: idx/w copies, the input
  // copy to its pinned staging, publish x; a remote card: wait for its input, copy it in; every card: gate/up slice, act slice to its pinned
  // block, publish act. (plan ends here for the home; the donors continue at once: they hold no work of this stage's trunk.) Then, per card:
  // wait for the full act, copy it in, the fp8 round trip, the down slice, the y slice to the pinned block, publish y; the home then waits for
  // the gathered output, copies it into y_dev and counts the call. The switch thread does the memcpy gathers between the publishes.
  // The mutex is held from plan to finish (a donor queue sees the homes in ONE order; two homes interleaved the other way round on two
  // donors would wait on each other) and, when a step graph is being recorded, from begin_capture to end_capture.
  uint32_t *flag32(int home, int r, int64_t k) { return reinterpret_cast<uint32_t *>(blocks[static_cast<size_t>(home) * g.ranks + r] + xenithium::ep4::devx_flags_off(g, max_rows) + k); }
  uint32_t *seq_of(int r, int home) { return dseq[static_cast<size_t>(r)] + home; }
  void donor_tail(int home, int r, int rows) {  // the act wait, the down slice and the y publish of card r (every card incl. the home, but the home does not bump)
    namespace X = xenithium::ep4;
    const int topk = g.topk, hc = g.hc(), np = g.np(rows);
    X::Card &C = cards[static_cast<size_t>(r)];
    uint8_t *hb = blocks[static_cast<size_t>(home) * g.ranks + r];
    const X::ExchangeLayout lay(max_rows, g.np(max_rows), g.nc(), g.inter, g.hc(), g.hidden);
    devx_wait(*C.q, flag32(home, r, X::DevxFlag::kActFull), seq_of(r, home), flag32(home, r, X::DevxFlag::kStatus), X::kErrActFull, false, spin_limit);
    C.q->memcpy(C.act, hb + lay.actfull, static_cast<size_t>(np) * g.inter * 4);
    xenithium::arch::ds41::ops::fq_fp8_rows_f32(*C.q, C.act, static_cast<int64_t>(rows) * topk, g.inter);
    c676::iq_down(*C.q, rows, topk, hc, g.inter, C.idx, tab(r, per[static_cast<size_t>(home)].layer), C.act, part[static_cast<size_t>(r)], C.yq);
    C.q->memcpy(hb + lay.y, C.yq, static_cast<size_t>(rows) * hc * 4);
    devx_pub(*C.q, flag32(home, r, X::DevxFlag::kY), seq_of(r, home), nullptr, 0, r != home);
    cnt(r, 6);
  }
  void plan_devx(int home, int layer, int rows, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) {
    namespace X = xenithium::ep4;
    const int topk = g.topk, hidden = g.hidden, nc = g.nc(), np = g.np(rows);
    const bool cap = capturing == home;
    if (!cap) {
      mu.lock();
      per[static_cast<size_t>(home)].held = true;
      if (const uint32_t st = daemon->take_status()) {
        per[static_cast<size_t>(home)].held = false;
        std::fprintf(stderr, "ep4 device exchange state at the timeout (seen at plan, home %d layer %d):\n%s", home, layer, daemon->describe().c_str());
        mu.unlock();
        throw std::runtime_error("ep4 device exchange: a spin kernel timed out (status bits " + std::to_string(st) + ")");
      }
    }
    Ex &E = per[static_cast<size_t>(home)];
    E.layer = layer;
    E.devx_active = true;
    const X::ExchangeLayout lay(max_rows, g.np(max_rows), g.nc(), g.inter, g.hc(), g.hidden);
    const X::InputLayout in(max_rows, g.np(max_rows), g.hidden);
    X::Card &H = cards[static_cast<size_t>(home)];
    uint8_t *stg = blocks[static_cast<size_t>(home) * g.ranks + home] + lay.bytes;  // the home's input staging (pinned, its own context)
    H.q->memcpy(H.idx, idx_dev, static_cast<size_t>(np) * 4);
    H.q->memcpy(H.w, w_dev, static_cast<size_t>(np) * 4);
    H.q->memcpy(stg + in.x, x_dev, static_cast<size_t>(rows) * hidden * 2);
    H.q->memcpy(stg + in.idx, idx_dev, static_cast<size_t>(np) * 4);
    H.q->memcpy(stg + in.w, w_dev, static_cast<size_t>(np) * 4);
    devx_pub(*H.q, flag32(home, home, X::DevxFlag::kX), seq_of(home, home), flag32(home, home, X::DevxFlag::kRows), static_cast<uint32_t>(rows), false);
    cnt(home, 6);
    for (int r = 0; r < g.ranks; ++r) {
      X::Card &C = cards[static_cast<size_t>(r)];
      uint8_t *hb = blocks[static_cast<size_t>(home) * g.ranks + r];
      if (r != home) {
        devx_wait(*C.q, flag32(home, r, X::DevxFlag::kIn), seq_of(r, home), flag32(home, r, X::DevxFlag::kStatus), X::kErrIn, false, spin_limit);
        C.q->memcpy(C.x, hb + lay.bytes + in.x, static_cast<size_t>(rows) * hidden * 2);
        C.q->memcpy(C.idx, hb + lay.bytes + in.idx, static_cast<size_t>(np) * 4);
        C.q->memcpy(C.w, hb + lay.bytes + in.w, static_cast<size_t>(np) * 4);
      }
      c676::iq_gate_up(*C.q, rows, topk, hidden, nc, limit, r == home ? x_dev : C.x, r == home ? idx_dev : C.idx, r == home ? w_dev : C.w, tab(r, layer), C.actq);
      C.q->memcpy(hb + lay.act, C.actq, static_cast<size_t>(np) * nc * 4);
      devx_pub(*C.q, flag32(home, r, X::DevxFlag::kAct), seq_of(r, home), nullptr, 0, false);
      cnt(r, (r != home ? 4 : 0) + 3);
      if (r != home) donor_tail(home, r, rows);  // the donors have no trunk work: their whole share is queued now
    }
    if (!cap && warm_left > 0) {
      --warm_left;
      for (int r = 0; r < g.ranks; ++r)
        if (r != home) cards[static_cast<size_t>(r)].q->wait();
    }
  }
  void finish_devx(int home, int rows, float *y_dev) {
    namespace X = xenithium::ep4;
    Ex &E = per[static_cast<size_t>(home)];
    const X::ExchangeLayout lay(max_rows, g.np(max_rows), g.nc(), g.inter, g.hc(), g.hidden);
    donor_tail(home, home, rows);  // the home's down slice (after its shared expert's gate/up in the queue)
    X::Card &H = cards[static_cast<size_t>(home)];
    devx_wait(*H.q, flag32(home, home, X::DevxFlag::kYFull), seq_of(home, home), flag32(home, home, X::DevxFlag::kStatus), X::kErrYFull, true, spin_limit);
    H.q->memcpy(y_dev, blocks[static_cast<size_t>(home) * g.ranks + home] + lay.yfull, static_cast<size_t>(rows) * g.hidden * 4);
    cnt(home, 2);
    E.devx_active = false;
    if (E.held) {
      E.held = false;
      mu.unlock();
    }
  }


  // ---- c706 peer exchange (same order of work as the devx one; the switch thread is gone: cards store into each other's mailboxes) ----------------
  uint8_t *mbp(int r, int home) { return mb[static_cast<size_t>(r)] + static_cast<int64_t>(home) * mb_stride; }
  uint32_t *mflag(int r, int home, int slot) { return reinterpret_cast<uint32_t *>(mbp(r, home) + static_cast<int64_t>(slot) * 128); }  // 0 in, 1..4 act from sender, 5..8 y from sender
  uint32_t *status_of(int r) { return dseq[static_cast<size_t>(r)] + g.ranks; }
  void peer_tail(int home, int r, int rows) {
    const int topk = g.topk, hc = g.hc(), np = g.np(rows);
    xenithium::ep4::Card &C = cards[static_cast<size_t>(r)];
    uint8_t *m = mbp(r, home);
    Ptr4<uint32_t> w4;
    for (int s = 0; s < g.ranks; ++s) w4.p[s] = mflag(r, home, 1 + s);
    peer_wait(*C.q, w4, seq_of(r, home), status_of(r), xenithium::ep4::kErrActFull, false, spin_limit);
    peer_act_assemble(*C.q, reinterpret_cast<const float *>(m + mb_act), C.act, np, g.nc(), g.ranks);
    xenithium::arch::ds41::ops::fq_fp8_rows_f32(*C.q, C.act, static_cast<int64_t>(rows) * topk, g.inter);
    c676::iq_down(*C.q, rows, topk, hc, g.inter, reinterpret_cast<const int32_t *>(m + mb_idx), tab(r, per[static_cast<size_t>(home)].layer), C.act, part[static_cast<size_t>(r)], C.yq);
    C.q->memcpy(mbp(home, home) + mb_y + static_cast<int64_t>(r) * rows * hc * 4, C.yq, static_cast<size_t>(rows) * hc * 4);  // this card's down slice into the home's mailbox
    Ptr4<uint32_t> fy;
    fy.p[0] = mflag(home, home, 5 + r);
    peer_flags(*C.q, fy, seq_of(r, home), r != home);
    cnt(r, 7);
  }
  void plan_peer(int home, int layer, int rows, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) {
    const int topk = g.topk, hidden = g.hidden, nc = g.nc(), np = g.np(rows);
    const bool cap = capturing == home;
    if (!cap) {
      mu.lock();
      per[static_cast<size_t>(home)].held = true;
    }
    Ex &E = per[static_cast<size_t>(home)];
    E.layer = layer;
    E.devx_active = true;
    xenithium::ep4::Card &H = cards[static_cast<size_t>(home)];
    Ptr4<uint32_t> fin;
    for (int k = 0; k < g.ranks; ++k) {  // the home copies x | idx | w into every card's mailbox (its own included), then raises their input flags
      uint8_t *m = mbp(k, home);
      H.q->memcpy(m + mb_x, x_dev, static_cast<size_t>(rows) * hidden * 2);
      H.q->memcpy(m + mb_idx, idx_dev, static_cast<size_t>(np) * 4);
      H.q->memcpy(m + mb_w, w_dev, static_cast<size_t>(np) * 4);
      fin.p[k] = mflag(k, home, 0);
    }
    peer_flags(*H.q, fin, seq_of(home, home), false);
    cnt(home, 3 * g.ranks + 1);
    for (int r = 0; r < g.ranks; ++r) {
      xenithium::ep4::Card &C = cards[static_cast<size_t>(r)];
      uint8_t *m = mbp(r, home);
      Ptr4<uint32_t> in1;
      in1.p[0] = mflag(r, home, 0);
      peer_wait(*C.q, in1, seq_of(r, home), status_of(r), xenithium::ep4::kErrIn, false, spin_limit);
      c676::iq_gate_up(*C.q, rows, topk, hidden, nc, limit, reinterpret_cast<const uint16_t *>(m + mb_x), reinterpret_cast<const int32_t *>(m + mb_idx),
                       reinterpret_cast<const float *>(m + mb_w), tab(r, layer), C.actq);
      Ptr4<uint32_t> fa;
      for (int k = 0; k < g.ranks; ++k) {  // this card's act slice into slot r of every card's mailbox, then its flag there
        C.q->memcpy(mbp(k, home) + mb_act + static_cast<int64_t>(r) * np * nc * 4, C.actq, static_cast<size_t>(np) * nc * 4);
        fa.p[k] = mflag(k, home, 1 + r);
      }
      peer_flags(*C.q, fa, seq_of(r, home), false);
      cnt(r, 2 + g.ranks + 1);
      if (r != home) peer_tail(home, r, rows);
    }
    if (!cap && warm_left > 0) {
      --warm_left;
      for (int r = 0; r < g.ranks; ++r)
        if (r != home) cards[static_cast<size_t>(r)].q->wait();
    }
  }
  void finish_peer(int home, int rows, float *y_dev) {
    Ex &E = per[static_cast<size_t>(home)];
    peer_tail(home, home, rows);
    xenithium::ep4::Card &H = cards[static_cast<size_t>(home)];
    Ptr4<uint32_t> wy;
    for (int s = 0; s < g.ranks; ++s) wy.p[s] = mflag(home, home, 5 + s);
    peer_wait(*H.q, wy, seq_of(home, home), status_of(home), xenithium::ep4::kErrYFull, true, spin_limit);
    peer_y_assemble(*H.q, reinterpret_cast<const float *>(mbp(home, home) + mb_y), y_dev, rows, g.hc(), g.ranks);
    cnt(home, 2);
    E.devx_active = false;
    if (E.held) {
      E.held = false;
      mu.unlock();
    }
  }

  // c706: a spin kernel that gave up (timeout) left the call on stale data: that is fatal to the request, never a silent wrong token. Called by the server
  // after every decode step and every prefill; reads and clears the status bits (host switch mode: the pinned words; peer mode: one device word per card).
  void check() {
    if (!devx) return;
    uint32_t st = 0;
    if (peer) {
      for (int r = 0; r < g.ranks; ++r) {
        uint32_t v = 0;
        cards[static_cast<size_t>(r)].q->memcpy(&v, status_of(r), 4).wait();
        st |= v;
        if (v) cards[static_cast<size_t>(r)].q->memset(status_of(r), 0, 4).wait();
      }
    } else {
      st = daemon->take_status();
    }
    if (st) {
      if (daemon) std::fprintf(stderr, "ep4 device exchange state at the timeout:\n%s", daemon->describe().c_str());
      for (int r = 0; r < g.ranks; ++r) {
        uint32_t d[8] = {0};
        cards[static_cast<size_t>(r)].q->memcpy(d, dseq[static_cast<size_t>(r)], static_cast<size_t>(g.ranks) * 4).wait();
        std::fprintf(stderr, "ep4 device seq of card %d per home: %u %u %u %u\n", r, d[0], d[1], d[2], d[3]);
      }
      throw std::runtime_error("ep4 device exchange: a spin kernel timed out (status bits " + std::to_string(st) + "; 1 input, 2 act, 4 output): the request is dropped");
    }
  }

  // ---- c706 step graph: the donors' share of a stage's decode chain is recorded into one graph per donor card and replayed with the stage's graph
  using DGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>;
  using DExec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct Don {
    std::unique_ptr<DGraph> g;
    std::unique_ptr<DExec> x;
  };
  std::vector<std::vector<Don>> don;  // [home][card]
  int capturing = -1;
  std::vector<int> cap_ops;  // ops recorded per card during the current capture (kernels + copies; a host wait during recording would throw)
  void cnt(int r, int n = 1) { if (capturing >= 0 && static_cast<size_t>(r) < cap_ops.size()) cap_ops[static_cast<size_t>(r)] += n; }
  void begin_capture(int home) {
    mu.lock();
    capturing = home;
    cap_ops.assign(static_cast<size_t>(g.ranks), 0);
    for (int r = 0; r < g.ranks; ++r) {
      if (r == home) continue;
      Don &D = don[static_cast<size_t>(home)][static_cast<size_t>(r)];
      D.x.reset();
      D.g = std::make_unique<DGraph>(cards[static_cast<size_t>(r)].q->get_context(), cards[static_cast<size_t>(r)].q->get_device());
      D.g->begin_recording(*cards[static_cast<size_t>(r)].q);
    }
  }
  void end_capture(int home) {
    for (int r = 0; r < g.ranks; ++r) {
      if (r == home) continue;
      Don &D = don[static_cast<size_t>(home)][static_cast<size_t>(r)];
      D.g->end_recording();
      D.x = std::make_unique<DExec>(D.g->finalize());
      D.g.reset();
    }
    std::printf("ep4 graph: home %d recorded ops per card (kernels + copies, no host wait): [%d %d %d %d] over the stage's EP4 layers; donor graphs finalized\n", home, cap_ops[0], cap_ops.size() > 1 ? cap_ops[1] : 0,
                cap_ops.size() > 2 ? cap_ops[2] : 0, cap_ops.size() > 3 ? cap_ops[3] : 0);
    std::fflush(stdout);
    capturing = -1;
    per[static_cast<size_t>(home)].devx_active = false;
    mu.unlock();
  }
  void abort_capture(int home) {
    if (capturing != home) return;
    for (int r = 0; r < g.ranks; ++r) {
      if (r == home) continue;
      Don &D = don[static_cast<size_t>(home)][static_cast<size_t>(r)];
      if (D.g) {
        try { D.g->end_recording(); } catch (...) {}
      }
      D.g.reset();
      D.x.reset();
    }
    capturing = -1;
    per[static_cast<size_t>(home)].devx_active = false;
    mu.unlock();
  }
  void begin_replay(int home) {
    mu.lock();
    for (int r = 0; r < g.ranks; ++r)  // check first: nothing is submitted unless every donor graph exists
      if (r != home && !don[static_cast<size_t>(home)][static_cast<size_t>(r)].x)
        throw std::runtime_error("ep4 step graph: donor graph missing for replay");  // mu stays held: the caller's end_replay releases it, once
    for (int r = 0; r < g.ranks; ++r) {
      if (r == home) continue;
      cards[static_cast<size_t>(r)].q->ext_oneapi_graph(*don[static_cast<size_t>(home)][static_cast<size_t>(r)].x);
    }
  }
  void end_replay(int) { mu.unlock(); }

  std::vector<uint8_t *> home_blocks(int home) const { return {blocks.begin() + home * g.ranks, blocks.begin() + (home + 1) * g.ranks}; }

 private:
  struct Ex {
    std::unique_ptr<xenithium::ep4::HostExchange> ex;
    int layer = 0;
    bool devx_active = false, held = false;  // c706
  };
  std::vector<Ex> per;
  std::mutex mu;
};

}  // namespace c686
