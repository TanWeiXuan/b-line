// The two-card sums' bits on both cards for every row count and slot width.
// The four-card forms (test_quad: the mailbox; test_quad_split: the split sum; test_quad_sum_norm: a pending owner sum
// taken into the HC mixer's combine + norm) when four cards are visible.
// pair_reduce (1-8 rows) and pair_reduce_rows (9-63 rows) on the fp32 and bf16 wires, n 2,560 / 5,120 / 1,152 (the
// widths pair_cols picks, including a halved one), several calls back to back alternating the parity with new data each
// call: out == the host's bf16(p0 + p1) (fp32 wire) or bf16(bf16(p0) + bf16(p1)) (bf16 wire) on both cards, no timeout.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/rt/fabric.hpp"

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

static int g_checks = 0, g_fail = 0;
static void expect(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_fail;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}
static uint16_t bits(bf16 v) {
  uint16_t b;
  std::memcpy(&b, &v, 2);
  return b;
}

// The four-card wires (WireQuad) on cards 0-3. Every card must write bf16((p0 + p1) + (p2 + p3))
// (fp32 wire) or bf16((bf16 p0 + bf16 p1) + (bf16 p2 + bf16 p3)) (bf16 wire): the host sums in that order through
// volatile temporaries (no reassociation). pair_reduce at 1-16 rows, pair_reduce_rows at 17-63, three calls each with the
// parity alternating; the int8 wire is refused.
static void test_quad(const xenithium::l0::Loader &loader) {
  constexpr int kC = 4, kRowsMax = 160, kNMax = 5120, kCalls = 3;
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC];
  bf16 *out[kC];
  uint32_t *err[kC];
  k::WireQuad dq, rq;  // the decode and the rows inboxes
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kNMax * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(err[c], 0, 64).wait();
    dq.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kNMax, kC) * 4));
    k::pair_wire_init(q, kNMax, dq.inbox[c], kC).wait();
    rq.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_rows_wire_words(kRowsMax, kNMax, kC) * 4));
    k::pair_rows_wire_init(q, kRowsMax, kNMax, rq.inbox[c], kC).wait();
  }
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const bool b16 : {false, true})
    for (const int n : {2560, 5120, 1152})
      for (const int rows : {1, 2, 3, 4, 5, 8, 12, 16, 17, 40, 63, 64, 65, 96, 128, 130}) {
        size_t bad = 0, differ = 0;
        for (int call = 0; call < kCalls; ++call) {
          std::vector<float> h[kC];
          for (int c = 0; c < kC; ++c) {
            h[c].resize(size_t(rows) * n);
            for (auto &v : h[c]) v = nd(rng) * (call + 1);
            f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
          }
          for (int c = 0; c < kC; ++c) {
            if (rows <= k::kPairRows) {
              k::PairWire w{nullptr, nullptr, err[c], 2800000000ull, b16};
              w.quad = dq, w.quad.card = c;
              k::pair_reduce(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            } else {
              k::PairRowsWire w;
              w.error = err[c], w.rows_max = kRowsMax, w.n_max = kNMax, w.bf16 = b16;
              w.quad = rq, w.quad.card = c;
              k::pair_reduce_rows(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            }
          }
          parity ^= 1;
          std::vector<uint16_t> got[kC];
          for (int c = 0; c < kC; ++c) {
            got[c].resize(size_t(rows) * n);
            f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
          }
          for (size_t e = 0; e < got[0].size(); ++e) {
            float v[kC];
            for (int c = 0; c < kC; ++c) v[c] = b16 ? static_cast<float>(bf16(h[c][e])) : h[c][e];
            volatile float lo = v[0] + v[1], hi = v[2] + v[3];
            volatile float sum = lo + hi;
            for (int c = 0; c < kC; ++c) bad += bits(bf16(static_cast<float>(sum))) != got[c][e], differ += got[c][e] != got[0][e];
          }
        }
        uint32_t e = 0;
        for (int c = 0; c < kC; ++c) {
          uint32_t x = 0;
          f.compute(c).memcpy(&x, err[c], 4).wait();
          e |= x;
        }
        expect(bad == 0 && differ == 0 && e == 0, std::string(rows <= k::kPairRows ? "pair_reduce" : "pair_reduce_rows") + " four cards, " + (b16 ? "bf16" : "fp32") +
                                                      " wire, n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " + std::to_string(kCalls) +
                                                      " calls: every card == host (p0 + p1) + (p2 + p3)" + (bad ? " (" + std::to_string(bad) + " differ)" : "") +
                                                      (differ ? " (cards disagree in " + std::to_string(differ) + ")" : "") + (e ? " TIMEOUT" : ""));
      }
  bool refused = false;
  try {
    k::PairWire w{nullptr, nullptr, err[0], 2800000000ull, true};
    w.i8 = true;
    w.quad = dq, w.quad.card = 0;
    k::pair_reduce(f.compute(0), 1, 2560, part[0], &w, 0, out[0]);
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "pair_reduce four cards: the int8 wire is refused");
  for (int c = 0; c < kC; ++c) {
    f.release(dq.inbox[c]), f.release(rq.inbox[c]);
    f.release(part[c]), f.release(out[c]), f.release(err[c]);
  }
}

// The split four-card sum (PairSplit:cards 4): card c owns rows [m c / 4, m (c + 1) / 4), the
// others' rows arrive by copies, the owner's rows go back by copies. Every card must hold the four-card mailbox's bits:
// bf16((p0 + p1) + (p2 + p3)) (bf16 wire: bf16 operands), with add bf16(p x scale + that sum) (fused or not: either
// rounding accepted). Two paths: pair_split_rows (copies on the compute queue) and the producers' form (pair_split_send
// on a side queue, pair_split_finish without the rows' wait, then pair_split_wait)., a third path: the
// sum left with its owner (SplitRows:owner: a card's other rows of out stay as they were), then pair_split_share of out
// + pair_split_wait: every card holds every row again.
static void test_quad_split(const xenithium::l0::Loader &loader) {
  constexpr int kC = 4, kRowsMax = 1040, kNMax = 2560, kCalls = 2;
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC], *addp[kC], *adds[kC];
  bf16 *out[kC];
  k::PairSplit sp[kC];
  k::SplitHost host_st;
  std::vector<void *> host_mem;
  std::vector<sycl::queue> side;
  for (int c = 0; c < kC; ++c) side.emplace_back(f.card_context(c), f.device(c), xenithium::Fabric::queue_props(false));
  uint32_t *shared_flags = nullptr;
  if (f.host_staged()) {
    auto host_z = [&](size_t bytes) {
      void *p = f.alloc_host(std::max<size_t>(bytes, 4096));
      std::memset(p, 0, std::max<size_t>(bytes, 4096));
      host_mem.push_back(p);
      return p;
    };
    shared_flags = static_cast<uint32_t *>(host_z(k::kPairSplitHostFlagBytes));
    const size_t pb = k::pair_split_host_part_elems(kRowsMax, kNMax, kC) * sizeof(float);
    for (int sl = 0; sl < k::SplitHost::kSlots; ++sl)
      for (int c = 0; c < kC; ++c) host_st.part[sl][c] = static_cast<float *>(host_z(pb));
    host_st.share_bytes = size_t(kRowsMax) * kNMax * 2 + 256;
    for (int sl = 0; sl < k::SplitHost::kSlots; ++sl) host_st.share[sl] = host_z(host_st.share_bytes);
  }
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kNMax * 4));
    addp[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kNMax * 4));
    adds[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kNMax * 2));
    k::PairSplit &s = sp[c];
    s.cards = kC, s.card = c, s.rows_max = kRowsMax, s.n_max = kNMax, s.spin_backoff = f.spin_backoff();
    if (f.host_staged()) {
      s.flags = shared_flags;
      s.host = &host_st;
    } else {
      s.recv = static_cast<float *>(f.alloc(c, k::pair_split_recv_elems(kRowsMax, kNMax, kC) * 4));
      s.flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes));
      q.memset(s.flags, 0, k::kPairSplitFlagBytes).wait();
    }
    s.error = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(s.error, 0, 64).wait();
    s.stage = static_cast<bf16 *>(f.alloc(c, k::pair_split_stage_elems(kRowsMax, kNMax, kC) * 2));
    auto *tab = static_cast<uint32_t *>(f.alloc(c, k::kPairSplitSeqTabBytes));
    k::pair_split_seq_tab_init(q, tab).wait();
    s.seq_tab = tab;
  }
  for (int c = 0; c < kC; ++c)
    for (int d = 0; d < kC; ++d) sp[c].recv_of[d] = sp[d].recv, sp[c].flags_of[d] = sp[d].flags;
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.f, 1.f);
  uint32_t seq = 0;
  struct Mode {
    bool b16, add;
    const char *name;
  };
  for (const Mode md : {Mode{false, false, "fp32"}, Mode{true, false, "bf16"}, Mode{false, true, "fp32 + add"}})
    for (const int n : {2560, 1152})
      for (const int rows : {24, 61, 256, 1031})
        for (const int path : {0, 1, 2}) {  // pair_split_rows; send + finish + wait; send + finish (owner) + share + wait
          const bool producers = path >= 1, owner = path == 2;
          if (md.b16 && n % 256) continue;  // the bf16 wire takes n % 256 == 0
          constexpr uint16_t kPoison = 0x7fc1;  // what the rows no copy may touch hold before an owner-only sum
          size_t bad = 0, differ = 0, touched = 0;
          for (int call = 0; call < kCalls; ++call) {
            std::vector<float> h[kC], ap[kC], as[kC];
            for (int c = 0; c < kC; ++c) {
              h[c].resize(size_t(rows) * n);
              for (auto &v : h[c]) v = nd(rng) * (call + 1);
              f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
            }
            // the add term is the same on every card (each card's own copy of the shared expert)
            ap[0].resize(size_t(rows) * n), as[0].resize(size_t(rows));
            for (auto &v : ap[0]) v = nd(rng);
            for (auto &v : as[0]) v = nd(rng);
            for (int c = 0; c < kC; ++c) {
              f.compute(c).memcpy(addp[c], ap[0].data(), ap[0].size() * 4).wait();
              f.compute(c).memcpy(adds[c], as[0].data(), as[0].size() * 4).wait();
            }
            seq = k::pair_split_next_seq(seq);
            sycl::queue *qs[kC], *sd[kC];
            const float *pp[kC];
            bf16 *oo[kC];
            k::PairSplit ss[kC];
            k::PairSplitAdd ad[kC];
            for (int c = 0; c < kC; ++c) {
              qs[c] = &f.compute(c), sd[c] = &side[static_cast<size_t>(c)], pp[c] = part[c], oo[c] = out[c];
              ss[c] = sp[c], ss[c].bf16 = md.b16;
              ad[c] = k::PairSplitAdd{addp[c], adds[c]};
            }
            if (!producers) {
              k::pair_split_rows(qs, rows, n, pp, oo, ss, seq, md.add ? ad : nullptr);
            } else if (!owner) {
              for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, n, pp[c], ss[c], seq);
              k::pair_split_finish(qs, sd, rows, n, pp, oo, ss, seq, md.add ? ad : nullptr, k::SplitRows::deferred);
              for (int c = 0; c < kC; ++c) k::pair_split_wait(*qs[c], ss[c], seq);
            } else {
              const std::vector<uint16_t> poison(size_t(rows) * n, kPoison);
              for (int c = 0; c < kC; ++c) f.compute(c).memcpy(out[c], poison.data(), poison.size() * 2).wait();
              for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, n, pp[c], ss[c], seq);
              k::pair_split_finish(qs, sd, rows, n, pp, oo, ss, seq, md.add ? ad : nullptr, k::SplitRows::owner);
              for (int c = 0; c < kC; ++c) {  // the owner's rows only: every other row is still the poison
                f.compute(c).wait_and_throw();
                side[static_cast<size_t>(c)].wait_and_throw();
                std::vector<uint16_t> now(poison.size());
                f.compute(c).memcpy(now.data(), out[c], now.size() * 2).wait();
                int lo = 0, hi = 0;
                k::pair_split_owner_rows(c, rows, &lo, &hi, kC);
                for (int r = 0; r < rows; ++r) {
                  if (r >= lo && r < hi) continue;
                  for (int e = 0; e < n; ++e) touched += now[size_t(r) * n + e] != kPoison;
                }
              }
              seq = k::pair_split_next_seq(seq);
              void *shared[kC];
              for (int c = 0; c < kC; ++c) shared[c] = out[c];
              const k::SplitShare sets[] = {{shared, size_t(n) * 2}};
              for (int c = 0; c < kC; ++c) k::pair_split_share(*qs[c], sd[c], c, rows, sets, ss[c], seq);
              for (int c = 0; c < kC; ++c) k::pair_split_wait(*qs[c], ss[c], seq);
            }
            std::vector<uint16_t> got[kC];
            for (int c = 0; c < kC; ++c) {
              f.compute(c).wait_and_throw();
              got[c].resize(size_t(rows) * n);
              f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
            }
            for (size_t e = 0; e < got[0].size(); ++e) {
              float v[kC];
              for (int c = 0; c < kC; ++c) v[c] = md.b16 ? static_cast<float>(bf16(h[c][e])) : h[c][e];
              volatile float lo = v[0] + v[1], hi = v[2] + v[3];
              volatile float sum = lo + hi;
              uint16_t want = bits(bf16(static_cast<float>(sum))), want2 = want;
              if (md.add) {
                const float pv = ap[0][e], sc = as[0][e / static_cast<size_t>(n)];
                volatile float prod = pv * sc;
                volatile float unfused = prod + sum;
                want = bits(bf16(static_cast<float>(unfused)));
                want2 = bits(bf16(std::fma(pv, sc, static_cast<float>(sum))));
              }
              for (int c = 0; c < kC; ++c) bad += got[c][e] != want && got[c][e] != want2, differ += got[c][e] != got[0][e];
            }
          }
          uint32_t e = 0;
          for (int c = 0; c < kC; ++c) {
            uint32_t x = 0;
            f.compute(c).memcpy(&x, sp[c].error, 4).wait();
            e |= x;
          }
          static const char *const kPaths[] = {"pair_split_rows", "send + finish + wait, side queues", "send + finish (owner rows) + share + wait"};
          expect(bad == 0 && differ == 0 && touched == 0 && e == 0, std::string("pair_split four cards (") + kPaths[path] +
                                                        "), " + md.name + ", n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " + std::to_string(kCalls) +
                                                        " calls: every card == host (p0 + p1) + (p2 + p3)" + (bad ? " (" + std::to_string(bad) + " differ)" : "") +
                                                        (differ ? " (cards disagree in " + std::to_string(differ) + ")" : "") +
                                                        (touched ? " (an owner-only sum wrote " + std::to_string(touched) + " words of other owners' rows)" : "") +
                                                        (e ? " TIMEOUT" : ""));
        }
  for (int c = 0; c < kC; ++c) {
    f.compute(c).wait();
    side[static_cast<size_t>(c)].wait();
  }
  for (void *p : host_mem) f.release(p);
}

// A pending four-card owner sum taken into the HC mixer's first launch (hc_sum_combine_norm) against the two-step form
// it replaces (pair_split_finish with SplitRows::owner, then hc_combine_norm_fast on the card's own rows): on every
// card the sum's own rows, the combined residual and the normalised streams byte-equal, the other rows of the sum
// untouched (a sentinel), no timeout. The fp32, bf16 and fp32 + shared-term sums; owner row counts equal and unequal.
// The last card's partials leave only after the other cards' consumers are queued, so their in-kernel waits spin.
static void test_quad_sum_norm(const xenithium::l0::Loader &loader) {
  constexpr int kC = 4, kRowsMax = 1040, kH = 2560, kS = 4, kW = kS * kH, kLora = 352, kInjCol = 320;
  const k::HcShape hs{kS, kH, kInjCol, 1e-6f};
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC], *addp[kC], *adds[kC], *inj[kC];
  bf16 *out[kC], *res[kC], *xn[kC], *normw[kC];
  k::PairSplit sp[kC];
  k::SplitHost host_st;
  std::vector<void *> host_mem;
  std::vector<sycl::queue> side;
  for (int c = 0; c < kC; ++c) side.emplace_back(f.card_context(c), f.device(c), xenithium::Fabric::queue_props(false));
  uint32_t *shared_flags = nullptr;
  if (f.host_staged()) {
    auto host_z = [&](size_t bytes) {
      void *p = f.alloc_host(std::max<size_t>(bytes, 4096));
      std::memset(p, 0, std::max<size_t>(bytes, 4096));
      host_mem.push_back(p);
      return p;
    };
    shared_flags = static_cast<uint32_t *>(host_z(k::kPairSplitHostFlagBytes));
    const size_t pb = k::pair_split_host_part_elems(kRowsMax, kH, kC) * sizeof(float);
    for (int sl = 0; sl < k::SplitHost::kSlots; ++sl)
      for (int c = 0; c < kC; ++c) host_st.part[sl][c] = static_cast<float *>(host_z(pb));
  }
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kH * 4));
    addp[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kH * 4));
    adds[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * 4));
    inj[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kLora * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kH * 2));
    res[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kW * 2));
    xn[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kW * 2));
    normw[c] = static_cast<bf16 *>(f.alloc(c, size_t(kW) * 2));
    k::PairSplit &s = sp[c];
    s.cards = kC, s.card = c, s.rows_max = kRowsMax, s.n_max = kH, s.spin_backoff = f.spin_backoff();
    if (f.host_staged()) {
      s.flags = shared_flags;
      s.host = &host_st;
    } else {
      s.recv = static_cast<float *>(f.alloc(c, k::pair_split_recv_elems(kRowsMax, kH, kC) * 4));
      s.flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes));
      q.memset(s.flags, 0, k::kPairSplitFlagBytes).wait();
    }
    s.error = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(s.error, 0, 64).wait();
    s.stage = static_cast<bf16 *>(f.alloc(c, k::pair_split_stage_elems(kRowsMax, kH, kC) * 2));
    auto *tab = static_cast<uint32_t *>(f.alloc(c, k::kPairSplitSeqTabBytes));
    k::pair_split_seq_tab_init(q, tab).wait();
    s.seq_tab = tab;
  }
  for (int c = 0; c < kC; ++c)
    for (int d = 0; d < kC; ++d) sp[c].recv_of[d] = sp[d].recv, sp[c].flags_of[d] = sp[d].flags;
  std::mt19937 rng(29);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto bf16_bits = [&](size_t n, float scale) {
    std::vector<bf16> v(n);
    for (auto &x : v) x = bf16(nd(rng) * scale);
    return v;
  };
  {
    const std::vector<bf16> w = bf16_bits(kW, 0.3f);
    for (int c = 0; c < kC; ++c) f.compute(c).memcpy(normw[c], w.data(), w.size() * 2).wait();
  }
  uint32_t seq = 0;
  struct Mode {
    bool b16, add;
    const char *name;
  };
  constexpr uint16_t kPoison = 0x7fc1;
  for (const Mode md : {Mode{false, false, "fp32"}, Mode{true, false, "bf16"}, Mode{false, true, "fp32 + add"}})
    for (const int rows : {64, 61, 256, 1031}) {
      size_t differ = 0, touched = 0;
      // the same inputs through both forms; per card: the sum's rows, res and xn of the own rows
      std::vector<uint16_t> got[2][kC][3];
      std::vector<float> h[kC], ap(size_t(rows) * kH), as(static_cast<size_t>(rows)), lg(size_t(rows) * kLora);
      for (int c = 0; c < kC; ++c) {
        h[c].resize(size_t(rows) * kH);
        for (auto &v : h[c]) v = nd(rng);
      }
      for (auto &v : ap) v = nd(rng);
      for (auto &v : as) v = nd(rng);
      for (auto &v : lg) v = nd(rng) * 2.f;
      const std::vector<bf16> r0 = bf16_bits(size_t(rows) * kW, 1.f);
      for (int form = 0; form < 2; ++form) {
        const std::vector<uint16_t> poison(size_t(rows) * kH, kPoison);
        for (int c = 0; c < kC; ++c) {
          auto &q = f.compute(c);
          q.memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
          q.memcpy(addp[c], ap.data(), ap.size() * 4).wait();
          q.memcpy(adds[c], as.data(), as.size() * 4).wait();
          q.memcpy(inj[c], lg.data(), lg.size() * 4).wait();
          q.memcpy(res[c], r0.data(), r0.size() * 2).wait();
          q.memcpy(out[c], poison.data(), poison.size() * 2).wait();
        }
        seq = k::pair_split_next_seq(seq);
        sycl::queue *qs[kC], *sd[kC];
        const float *pp[kC];
        bf16 *oo[kC];
        k::PairSplit ss[kC];
        k::PairSplitAdd ad[kC];
        for (int c = 0; c < kC; ++c) {
          qs[c] = &f.compute(c), sd[c] = &side[static_cast<size_t>(c)], pp[c] = part[c], oo[c] = out[c];
          ss[c] = sp[c], ss[c].bf16 = md.b16;
          ad[c] = k::PairSplitAdd{addp[c], adds[c]};
        }
        // the card's own rows of res / inj / xn, at its first own row
        auto at_own = [&](int c, int *own_rows) {
          int lo = 0, hi = 0;
          k::pair_split_owner_rows(c, rows, &lo, &hi, kC);
          *own_rows = hi - lo;
          return lo;
        };
        if (form == 0) {
          for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, kH, pp[c], ss[c], seq);
          k::pair_split_finish(qs, sd, rows, kH, pp, oo, ss, seq, md.add ? ad : nullptr, k::SplitRows::owner);
          for (int c = 0; c < kC; ++c) {
            int n_own = 0;
            const size_t lo = static_cast<size_t>(at_own(c, &n_own));
            k::hc_combine_norm_fast(*qs[c], hs, n_own, res[c] + lo * kW, out[c] + lo * kH, inj[c] + lo * kLora, kLora, kInjCol, normw[c], xn[c] + lo * kW);
          }
        } else {
          auto consumer = [&](int c) {
            int n_own = 0;
            const size_t lo = static_cast<size_t>(at_own(c, &n_own));
            const k::QuadOwnerSum os = k::pair_split_owner_sum(rows, kH, pp[c], oo[c], ss[c], seq, md.add ? &ad[c] : nullptr);
            k::hc_sum_combine_norm(*qs[c], hs, os, res[c] + lo * kW, inj[c] + lo * kLora, kLora, kInjCol, normw[c], xn[c] + lo * kW);
          };
          // the last card's partials leave after the other cards' consumers are queued: their waits spin in the kernel
          for (int c = 0; c < kC - 1; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, kH, pp[c], ss[c], seq);
          for (int c = 0; c < kC - 1; ++c) consumer(c);
          k::pair_split_send(*qs[kC - 1], sd[kC - 1], kC - 1, rows, kH, pp[kC - 1], ss[kC - 1], seq);
          consumer(kC - 1);
        }
        for (int c = 0; c < kC; ++c) {
          f.compute(c).wait_and_throw();
          side[static_cast<size_t>(c)].wait_and_throw();
          int lo = 0, hi = 0;
          k::pair_split_owner_rows(c, rows, &lo, &hi, kC);
          std::vector<uint16_t> o(size_t(rows) * kH), r(size_t(hi - lo) * kW), x(size_t(hi - lo) * kW);
          f.compute(c).memcpy(o.data(), out[c], o.size() * 2).wait();
          f.compute(c).memcpy(r.data(), res[c] + size_t(lo) * kW, r.size() * 2).wait();
          f.compute(c).memcpy(x.data(), xn[c] + size_t(lo) * kW, x.size() * 2).wait();
          for (int rr = 0; rr < rows; ++rr) {
            if (rr >= lo && rr < hi) continue;
            for (int e = 0; e < kH; ++e) touched += o[size_t(rr) * kH + e] != kPoison;
          }
          got[form][c][0] = std::move(o), got[form][c][1] = std::move(r), got[form][c][2] = std::move(x);
        }
      }
      for (int c = 0; c < kC; ++c)
        for (int t = 0; t < 3; ++t)
          for (size_t e = 0; e < got[0][c][t].size(); ++e) differ += got[0][c][t][e] != got[1][c][t][e];
      uint32_t e = 0;
      for (int c = 0; c < kC; ++c) {
        uint32_t x = 0;
        f.compute(c).memcpy(&x, sp[c].error, 4).wait();
        e |= x;
      }
      expect(differ == 0 && touched == 0 && e == 0, std::string("hc_sum_combine_norm four cards, ") + md.name + ", " + std::to_string(rows) +
                                                        " rows: the sum's rows, res and xn == pair_split_finish (owner) + hc_combine_norm_fast" +
                                                        (differ ? " (" + std::to_string(differ) + " words differ)" : "") +
                                                        (touched ? " (" + std::to_string(touched) + " words of other owners' rows written)" : "") + (e ? " TIMEOUT" : ""));
    }
  for (int c = 0; c < kC; ++c) {
    f.compute(c).wait();
    side[static_cast<size_t>(c)].wait();
  }
  for (void *p : host_mem) f.release(p);
}

// A decode step's rows by owner. pair_reduce on an owner wire: card c's own rows (owner_rows) of out ==
// the four-card mailbox's bits, bf16((p0 + p1) + (p2 + p3)); its other rows stay as they were (a sentinel). owner_share
// of out: every card then holds every owner's rows. Calls back to back with new data, the parity alternating, then all
// on one parity (as the model's once-a-step mailboxes use it); row counts with unequal owners (5, 9, 30); n 2,560 and
// 10,240 (the widest items), 1,152 (the share's narrowest) and 1,088 (the sum's narrowest; no share: n % 128). Row
// counts under kOwnerMinRows, the bf16 / int8 wires and an incomplete mailbox are refused.
// The copy path (OwnerSumCopy / OwnerCopy on the same wires): the same checks from kOwnerShareCopyMinRows rows (12;
// the sums from kOwnerCopyMinRows, 24) up to kPairRows, where the shares and sums go by peer copies (the widths it does
// not take fall back to the mailbox) and the reading launch waits for the flags itself, and below them (11 rows; the
// sums at 12-23), where the mailbox still runs with the copy path armed.
static void test_owner(const xenithium::l0::Loader &loader) {
  constexpr int kC = 4, kNMax = 10240, kCalls = 3;
  constexpr uint16_t kSentinel = 0x1234;
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC];
  bf16 *out[kC];
  uint32_t *err[kC];
  k::OwnerMail sum_mail, share_mail;
  // the copy path's memory: per use every card's flag lines (mailbox memory) and count line, the sum's receive buffers
  k::OwnerFlags sum_flags[kC], share_flags[kC];
  float *recv[kC];
  bf16 *stage[kC] = {};
  std::vector<void *> copy_mem;
  auto zeroed = [&](int c, size_t bytes, bool mailbox) {
    bytes = std::max<size_t>(bytes, 4096);
    void *p = mailbox ? f.alloc_mailbox(c, bytes) : f.alloc(c, bytes);
    f.compute(c).memset(p, 0, bytes).wait();
    copy_mem.push_back(p);
    return p;
  };
  const bool staged = f.host_staged();
  bf16 *share_stage = nullptr;
  if (staged) {
    const size_t sb = 2ull * k::kPairRows * kNMax * sizeof(bf16);
    share_stage = static_cast<bf16 *>(f.alloc_host(sb));
    std::memset(share_stage, 0, sb);
    copy_mem.push_back(share_stage);
  }
  for (k::OwnerFlags *use : {sum_flags, share_flags}) {
    std::array<uint32_t *, kC> lines{};
    if (staged) {
      auto *sh = static_cast<uint32_t *>(zeroed(0, k::kOwnerCopyLineBytes, true));
      for (int c = 0; c < kC; ++c) lines[static_cast<size_t>(c)] = sh;
    } else {
      for (int c = 0; c < kC; ++c) lines[static_cast<size_t>(c)] = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyLineBytes, true));
    }
    for (int c = 0; c < kC; ++c) {
      use[c].lines = lines;
      use[c].count = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyCountBytes, false));
      use[c].host_staged = staged;
      use[c].spin_backoff = f.spin_backoff();
      use[c].fused_wait = staged && f.host_tuning().flag_wait;
    }
  }
  for (int c = 0; c < kC; ++c) {
    const size_t rb = k::owner_sum_copy_elems(kNMax) * 4;
    recv[c] = static_cast<float *>(f.alloc_stage(c, rb));
    f.compute(c).memset(recv[c], 0, rb).wait();
    copy_mem.push_back(recv[c]);
    if (!staged) {
      stage[c] = static_cast<bf16 *>(f.alloc(c, size_t(k::kPairRows) * kNMax * 2));
      copy_mem.push_back(stage[c]);
    }
  }
  bool copy = false;  // the wires below carry the copy path
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(k::kPairRows) * kNMax * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(k::kPairRows) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(err[c], 0, 64).wait();
    sum_mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::owner_sum_words(kNMax) * 4));
    k::owner_mail_init(q, sum_mail.inbox[c], k::owner_sum_words(kNMax)).wait();
    share_mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::owner_share_words(kNMax) * 4));
    k::owner_mail_init(q, share_mail.inbox[c], k::owner_share_words(kNMax)).wait();
  }
  // The copy path's targets readied on every peer, as the model readies them (Fabric::ready_for_peer_copies; without it
  // the first copy into each waits out the owner's spin limit). Readying keeps a buffer's contents.
  bool kept = true;
  for (int c = 0; c < kC; ++c) {
    constexpr size_t kPatternWords = 256;
    std::vector<uint16_t> pattern(kPatternWords), back(kPatternWords);
    for (size_t i = 0; i < kPatternWords; ++i) pattern[i] = static_cast<uint16_t>(0x3c00 + 97 * c + i);
    f.compute(c).memcpy(out[c], pattern.data(), kPatternWords * 2).wait();
    f.ready_for_peer_copies(c, out[c]);
    f.ready_for_peer_copies(c, recv[c]);
    f.compute(c).memcpy(back.data(), out[c], kPatternWords * 2).wait();
    kept = kept && back == pattern;
  }
  expect(kept, "ready_for_peer_copies: every card's buffer keeps its contents");
  auto sum_wire = [&](int c, bool b16 = false) {
    k::PairWire w;
    w.error = err[c];
    w.bf16 = b16;
    w.spin_backoff = f.spin_backoff();
    w.owner = sum_mail, w.owner.card = c;
    if (copy) {
      w.copy.flags = sum_flags[c];
      for (int d = 0; d < kC; ++d) w.copy.recv[static_cast<size_t>(d)] = recv[d];
      if (!staged && b16) w.copy.stage = stage[c];
      if (staged) {
        w.copy.min_rows = xenithium::util::owner_sum_copy_min_rows(true, f.host_tuning().small_mail);
        w.copy.batch_copy = f.host_tuning().batch_copy;
      }
    }
    return w;
  };
  auto share_of = [&](int c) {
    k::OwnerShare s;
    s.mail = share_mail, s.mail.card = c;
    s.error = err[c];
    s.spin_backoff = f.spin_backoff();
    if (copy) {
      s.copy.flags = share_flags[c];
      for (int d = 0; d < kC; ++d) s.copy.buf[static_cast<size_t>(d)] = out[d];
      if (staged) {
        s.copy.host_stage = share_stage, s.copy.host_n_max = kNMax;
        s.copy.min_rows = xenithium::util::owner_share_copy_min_rows(true, f.host_tuning().small_mail);
      }
    }
    return s;
  };
  bool inverse = true;  // owner_rows and row_owner agree for every row count
  for (int rows = k::kOwnerMinRows; rows <= k::kPairRows; ++rows)
    for (int c = 0; c < kC; ++c) {
      const k::RowRange own = k::owner_rows(c, rows);
      inverse = inverse && own.rows() >= 1 && own.rows() <= k::kOwnerRowsMax;
      for (int r = own.lo; r < own.hi; ++r) inverse = inverse && k::row_owner(r, rows) == c;
    }
  expect(inverse, "owner_rows / row_owner: every card owns 1.." + std::to_string(k::kOwnerRowsMax) + " rows of 4.." + std::to_string(k::kPairRows) +
                      ", and each row's owner is the card whose range holds it");
  std::mt19937 rng(23);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const bool b16 : {false, true})
  for (const bool with_copy : {false, true})
  for (const bool same_parity : {false, true})
    for (const int n : {2560, 10240, 1152, 1088})
      for (const int rows : {4, 5, 8, 9, 11, 12, 16, 17, 23, 24, 30, 32, 33, 47, 48, 63, 64, 65, 96, 127, 128}) {
        // armed: the mailbox still runs below the copy thresholds (11; the sums at 12 .. 23), the copies from them
        if (with_copy ? rows < 11 : rows > 32 || rows == 11 || rows == 12 || rows == 23 || rows == 24) continue;
        if (b16 && (same_parity || (n != 2560 && n != 1152) || (rows != 4 && rows != 5 && rows != 8 && rows != 12 && rows != 16 && rows != 23 && rows != 24 && rows != 32 && rows != 64 && rows != 128)))
          continue;
        copy = with_copy;
        size_t bad_sum = 0, touched = 0, bad_share = 0;
        for (int call = 0; call < kCalls; ++call) {
          std::vector<float> h[kC];
          const std::vector<uint16_t> sentinel(size_t(rows) * n, kSentinel);
          for (int c = 0; c < kC; ++c) {
            h[c].resize(size_t(rows) * n);
            for (auto &v : h[c]) v = nd(rng) * (call + 1);
            f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
            f.compute(c).memcpy(out[c], sentinel.data(), sentinel.size() * 2).wait();
          }
          const int p = same_parity ? 0 : parity;
          for (int c = 0; c < kC; ++c) {
            const k::PairWire w = sum_wire(c, b16);
            k::pair_reduce(f.compute(c), rows, n, part[c], &w, p, out[c]);
          }
          std::vector<uint16_t> summed[kC], shared[kC];
          for (int c = 0; c < kC; ++c) {
            summed[c].resize(size_t(rows) * n);
            f.compute(c).memcpy(summed[c].data(), out[c], summed[c].size() * 2).wait();
          }
          if (n % 128 == 0) {
            for (int c = 0; c < kC; ++c) k::owner_share(f.compute(c), rows, n, out[c], share_of(c), p);
            for (int c = 0; c < kC; ++c) {
              shared[c].resize(size_t(rows) * n);
              f.compute(c).memcpy(shared[c].data(), out[c], shared[c].size() * 2).wait();
            }
          }
          parity ^= 1;
          for (int r = 0; r < rows; ++r)
            for (int x = 0; x < n; ++x) {
              const size_t e = size_t(r) * n + x;
              float v[kC];
              for (int c = 0; c < kC; ++c) v[c] = b16 ? static_cast<float>(bf16(h[c][e])) : h[c][e];
              volatile float lo = v[0] + v[1], hi = v[2] + v[3];
              volatile float sum = lo + hi;
              const uint16_t want = bits(bf16(static_cast<float>(sum)));
              for (int c = 0; c < kC; ++c) {
                if (k::row_owner(r, rows) == c) bad_sum += summed[c][e] != want;
                else touched += summed[c][e] != kSentinel;
                if (!shared[c].empty()) bad_share += shared[c][e] != want;
              }
            }
        }
        uint32_t e = 0;
        for (int c = 0; c < kC; ++c) {
          uint32_t x = 0;
          f.compute(c).memcpy(&x, err[c], 4).wait();
          f.compute(c).memset(err[c], 0, 4).wait();  // per check: one timed-out wait must not fail every check after it
          e |= x;
        }
        expect(bad_sum == 0 && touched == 0 && bad_share == 0 && e == 0,
               std::string(with_copy ? "copy path armed: " : "") + (b16 ? "bf16 " : "fp32 ") + "owner sum" + (n % 128 == 0 ? " + owner_share" : "") + ", n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " +
                   std::to_string(kCalls) + " calls" + (same_parity ? " on one parity" : "") +
                   ": own rows == host (p0 + p1) + (p2 + p3), other rows untouched" + (n % 128 == 0 ? ", every row on every card after the share" : "") +
                   (bad_sum ? " (" + std::to_string(bad_sum) + " sum elements differ)" : "") + (touched ? " (" + std::to_string(touched) + " foreign elements written)" : "") +
                   (bad_share ? " (" + std::to_string(bad_share) + " shared elements differ)" : "") + (e ? " TIMEOUT" : ""));
      }
  auto refuses = [&](auto &&call) {
    try {
      call();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  expect(refuses([&] {
           const k::PairWire w = sum_wire(0);
           k::pair_reduce(f.compute(0), k::kOwnerMinRows - 1, 2560, part[0], &w, 0, out[0]);
         }) && refuses([&] { k::owner_share(f.compute(0), k::kOwnerMinRows - 1, 2560, out[0], share_of(0), 0); }),
         "owner sum / owner_share: fewer rows than cards are refused");
  copy = false;
  expect(refuses([&] {
           k::PairWire w = sum_wire(0);
           w.i8 = true;
           k::pair_reduce(f.compute(0), 8, 2560, part[0], &w, 0, out[0]);
         }) && (staged || refuses([&] {
           copy = true;
           k::PairWire w = sum_wire(0, true);
           w.copy.stage = nullptr;
           k::pair_reduce(f.compute(0), k::kOwnerCopyMinRows, 2560, part[0], &w, 0, out[0]);
         })),
         "owner sum: the int8 wire (and peer copy-path bf16 without a stage buffer) are refused");
  copy = false;
  expect(refuses([&] {
           k::PairWire w = sum_wire(0);
           w.owner.inbox[2] = nullptr;
           k::pair_reduce(f.compute(0), 8, 2560, part[0], &w, 0, out[0]);
         }) && refuses([&] {
           k::OwnerShare s = share_of(0);
           s.mail.inbox[3] = nullptr;
           k::owner_share(f.compute(0), 8, 2560, out[0], s, 0);
         }),
         "owner sum / owner_share: a mailbox without every card's inbox is refused");
  copy = true;
  expect(refuses([&] {
           k::PairWire w = sum_wire(0);
           w.copy.recv[1] = nullptr;
           k::pair_reduce(f.compute(0), 64, 2560, part[0], &w, 0, out[0]);
         }) && refuses([&] {
           k::OwnerShare s = share_of(0);
           s.copy.buf[0] = out[1];
           k::owner_share(f.compute(0), 64, 2560, out[0], s, 0);
         }) && refuses([&] {
           k::OwnerShare s = share_of(0);
           s.copy.flags.lines[2] = nullptr;
           k::owner_share(f.compute(0), 64, 2560, out[0], s, 0);
         }),
         "copy path: a missing receive buffer or flag line, or another buffer named for this card, is refused");
  for (int c = 0; c < kC; ++c) f.compute(c).wait();
  for (void *p : copy_mem) f.release(p);
  for (int c = 0; c < kC; ++c) {
    f.compute(c).wait();
    f.release(sum_mail.inbox[c]), f.release(share_mail.inbox[c]);
    f.release(part[c]), f.release(out[c]), f.release(err[c]);
  }
}

// Peer-vs-host bit-exact gate (XEN_P2P_MODE=peer vs host) for TP2 and TP4 shapes, decode and prefill, SYCL graphs
// OFF and ON: runs identical inputs through two fabrics (P2pMode::Peer and P2pMode::Host) and asserts 0 differing bits
// across every card, every mode (fp32 / bf16 / +add / multi-set share / tail share / HcSumNorm) and 0 timeouts.
static void test_peer_vs_host_cards(const xenithium::l0::Loader &loader, int C) {
  namespace sx = sycl::ext::oneapi::experimental;
  constexpr int kRowsDec = k::kPairRows, kRowsPf = 260, kNMax = 10240, kNPf = 2560;
  constexpr int kS = 4, kH = 2560, kW = kS * kH, kLora = 352, kInjCol = 320;  // prefill TP4 HcSumNorm (a local class has no static members)
  std::vector<size_t> ranks;
  for (int c = 0; c < C; ++c) ranks.push_back(static_cast<size_t>(c));
  xenithium::Fabric fp(loader, ranks, false, xenithium::util::P2pMode::Peer);
  xenithium::Fabric fh(loader, ranks, false, xenithium::util::P2pMode::Host);
  expect(!fp.host_staged() && fh.host_staged(),
         "peer-vs-host TP" + std::to_string(C) + ": Fabric honors explicit P2pMode::Peer and P2pMode::Host");

  struct Env {
    xenithium::Fabric &f;
    int C = 0;
    std::vector<void *> mem;
    std::vector<sycl::queue> side;
    float *part[k::kWireCardsMax] = {}, *addp[k::kWireCardsMax] = {}, *adds[k::kWireCardsMax] = {};
    bf16 *out[k::kWireCardsMax] = {}, *aux[k::kWireCardsMax] = {};
    uint32_t *err[k::kWireCardsMax] = {}, *pw_in[k::kWireCardsMax] = {}, *rw_in[k::kWireCardsMax] = {};
    // TP4 decode owner sum / share
    k::OwnerMail sum_mail, share_mail;
    k::OwnerFlags sum_fl[k::kWireCardsMax], share_fl[k::kWireCardsMax];
    float *own_recv[k::kWireCardsMax] = {};
    bf16 *own_stage[k::kWireCardsMax] = {};
    bf16 *own_share_stage = nullptr;
    // Prefill PairSplit
    k::PairSplit sp[k::kWireCardsMax];
    k::SplitHost sp_host;
    // Prefill TP4 HcSumNorm (shapes: the function's kS / kH / kW / kLora / kInjCol)
    float *inj[k::kWireCardsMax] = {};
    bf16 *res[k::kWireCardsMax] = {}, *xn[k::kWireCardsMax] = {}, *normw[k::kWireCardsMax] = {};

    void *alloc_dev(int c, size_t bytes, bool zero = false) {
      bytes = std::max<size_t>(bytes, 4096);
      void *p = f.alloc(static_cast<size_t>(c), bytes);
      if (zero) f.compute(static_cast<size_t>(c)).memset(p, 0, bytes).wait();
      mem.push_back(p);
      return p;
    }
    void *alloc_host_z(size_t bytes) {
      bytes = std::max<size_t>(bytes, 4096);
      void *p = f.alloc_host(bytes);
      std::memset(p, 0, bytes);
      mem.push_back(p);
      return p;
    }

    Env(xenithium::Fabric &fab, int cards) : f(fab), C(cards) {
      const bool staged = f.host_staged();
      for (int c = 0; c < C; ++c) side.emplace_back(f.card_context(c), f.device(c), xenithium::Fabric::queue_props(false));
      uint32_t *sp_shared_flags = nullptr;
      if (staged) {
        sp_shared_flags = static_cast<uint32_t *>(alloc_host_z(k::kPairSplitHostFlagBytes));
        const size_t pb = k::pair_split_host_part_elems(kRowsPf, kNPf, C) * sizeof(float);
        for (int sl = 0; sl < k::SplitHost::kSlots; ++sl)
          for (int c = 0; c < C; ++c) sp_host.part[sl][c] = static_cast<float *>(alloc_host_z(pb));
        sp_host.share_bytes = static_cast<size_t>(kRowsPf) * (static_cast<size_t>(kNPf) * 2 + static_cast<size_t>(kNPf) * 2) + 512;
        for (int sl = 0; sl < k::SplitHost::kSlots; ++sl) sp_host.share[sl] = alloc_host_z(sp_host.share_bytes);
      }
      for (int c = 0; c < C; ++c) {
        auto &q = f.compute(c);
        part[c] = static_cast<float *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * kNMax * 4));
        addp[c] = static_cast<float *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * kNPf * 4));
        adds[c] = static_cast<float *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * 4));
        out[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * kNMax * 2));
        aux[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * kNPf * 2));
        err[c] = static_cast<uint32_t *>(alloc_dev(c, 4096, true));
        pw_in[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kNMax, C) * 4));
        mem.push_back(pw_in[c]);
        k::pair_wire_init(q, kNMax, pw_in[c], C).wait();
        rw_in[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_rows_wire_words(kRowsPf, kNPf, C) * 4));
        mem.push_back(rw_in[c]);
        k::pair_rows_wire_init(q, kRowsPf, kNPf, rw_in[c], C).wait();

        k::PairSplit &s = sp[c];
        s.cards = C, s.card = c, s.rows_max = kRowsPf, s.n_max = kNPf, s.error = err[c], s.spin_backoff = f.spin_backoff();
        if (staged) {
          s.flags = sp_shared_flags;
          s.host = &sp_host;
        } else {
          s.recv = static_cast<float *>(alloc_dev(c, k::pair_split_recv_elems(kRowsPf, kNPf, C) * 4, true));
          s.flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes));
          mem.push_back(s.flags);
          q.memset(s.flags, 0, k::kPairSplitFlagBytes).wait();
        }
        s.stage = static_cast<bf16 *>(alloc_dev(c, k::pair_split_stage_elems(kRowsPf, kNPf, C) * 2));
        auto *tab = static_cast<uint32_t *>(alloc_dev(c, k::kPairSplitSeqTabBytes));
        k::pair_split_seq_tab_init(q, tab).wait();
        s.seq_tab = tab;
      }
      if (!staged) {
        for (int c = 0; c < C; ++c) {
          if (C == 2) {
            sp[c].peer_recv = sp[1 - c].recv;
            sp[c].peer_flags = sp[1 - c].flags;
          } else {
            for (int d = 0; d < C; ++d) sp[c].recv_of[d] = sp[d].recv, sp[c].flags_of[d] = sp[d].flags;
          }
        }
      }
      if (C == k::kWireCardsMax) {
        if (staged) own_share_stage = static_cast<bf16 *>(alloc_host_z(2ull * kRowsDec * kNMax * sizeof(bf16)));
        for (k::OwnerFlags *use : {sum_fl, share_fl}) {
          std::array<uint32_t *, k::kWireCardsMax> lines{};
          if (staged) {
            auto *sh = static_cast<uint32_t *>(alloc_host_z(k::kOwnerCopyLineBytes));
            for (int c = 0; c < C; ++c) lines[static_cast<size_t>(c)] = sh;
          } else {
            for (int c = 0; c < C; ++c) {
              lines[static_cast<size_t>(c)] = static_cast<uint32_t *>(f.alloc_mailbox(c, std::max<size_t>(k::kOwnerCopyLineBytes, 4096)));
              mem.push_back(lines[static_cast<size_t>(c)]);
              f.compute(c).memset(lines[static_cast<size_t>(c)], 0, 4096).wait();
            }
          }
          for (int c = 0; c < C; ++c) {
            use[c].lines = lines;
            use[c].count = static_cast<uint32_t *>(alloc_dev(c, k::kOwnerCopyCountBytes, true));
            use[c].host_staged = staged;
            use[c].spin_backoff = f.spin_backoff();
            use[c].fused_wait = staged && f.host_tuning().flag_wait;
          }
        }
        for (int c = 0; c < C; ++c) {
          auto &q = f.compute(c);
          sum_mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::owner_sum_words(kNMax) * 4));
          mem.push_back(sum_mail.inbox[c]);
          k::owner_mail_init(q, sum_mail.inbox[c], k::owner_sum_words(kNMax)).wait();
          share_mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::owner_share_words(kNMax) * 4));
          mem.push_back(share_mail.inbox[c]);
          k::owner_mail_init(q, share_mail.inbox[c], k::owner_share_words(kNMax)).wait();
          const size_t rb = k::owner_sum_copy_elems(kNMax) * sizeof(float);
          own_recv[c] = static_cast<float *>(f.alloc_stage(c, rb));
          mem.push_back(own_recv[c]);
          q.memset(own_recv[c], 0, rb).wait();
          if (!staged) own_stage[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(kRowsDec) * kNMax * sizeof(bf16)));
          inj[c] = static_cast<float *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * kLora * 4));
          res[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * kW * 2));
          xn[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(kRowsPf) * kW * 2));
          normw[c] = static_cast<bf16 *>(alloc_dev(c, static_cast<size_t>(kW) * 2));
        }
        for (int c = 0; c < C; ++c) {
          const std::array<void *, 4> targets{out[c], aux[c], own_recv[c], sp[c].recv};
          std::vector<void *> clean;
          for (void *p : targets)
            if (p) clean.push_back(p);
          f.ready_for_peer_copies(static_cast<size_t>(c), clean);
        }
      } else {
        for (int c = 0; c < C; ++c) {
          std::vector<void *> clean{out[c], aux[c]};
          if (sp[c].recv) clean.push_back(sp[c].recv);
          f.ready_for_peer_copies(static_cast<size_t>(c), clean);
        }
      }
    }
    ~Env() {
      for (int c = 0; c < C; ++c) {
        f.compute(c).wait();
        side[static_cast<size_t>(c)].wait();
      }
      for (void *p : mem) f.release(p);
    }

    uint32_t take_err() {
      uint32_t any = 0;
      for (int c = 0; c < C; ++c) {
        uint32_t x = 0;
        f.compute(c).memcpy(&x, err[c], 4).wait();
        f.compute(c).memset(err[c], 0, 4).wait();
        any |= x;
      }
      return any;
    }
    k::PairWire dec_wire(int c, bool b16) const {
      k::PairWire w;
      w.error = err[c], w.bf16 = b16, w.spin_backoff = f.spin_backoff();
      if (C == 2) w.inbox = pw_in[c], w.peer_inbox = pw_in[1 - c];
      else {
        w.quad.card = c;
        for (int d = 0; d < C; ++d) w.quad.inbox[d] = pw_in[d];
      }
      return w;
    }
    k::PairRowsWire rows_wire(int c, bool b16) const {
      k::PairRowsWire w;
      w.error = err[c], w.rows_max = kRowsPf, w.n_max = kNPf, w.bf16 = b16, w.spin_backoff = f.spin_backoff();
      if (C == 2) w.inbox = rw_in[c], w.peer_inbox = rw_in[1 - c];
      else {
        w.quad.card = c;
        for (int d = 0; d < C; ++d) w.quad.inbox[d] = rw_in[d];
      }
      return w;
    }
    k::PairWire own_wire(int c, bool b16 = false) const {
      k::PairWire w;
      w.error = err[c], w.bf16 = b16, w.spin_backoff = f.spin_backoff();
      w.owner = sum_mail, w.owner.card = c;
      w.copy.flags = sum_fl[c];
      for (int d = 0; d < C; ++d) w.copy.recv[static_cast<size_t>(d)] = own_recv[d];
      if (!f.host_staged() && b16) w.copy.stage = own_stage[c];
      if (f.host_staged()) {
        w.copy.min_rows = xenithium::util::owner_sum_copy_min_rows(true, f.host_tuning().small_mail);
        w.copy.batch_copy = f.host_tuning().batch_copy;
      }
      return w;
    }
    k::OwnerShare own_share(int c) const {
      k::OwnerShare s;
      s.mail = share_mail, s.mail.card = c, s.error = err[c], s.spin_backoff = f.spin_backoff();
      s.copy.flags = share_fl[c];
      for (int d = 0; d < C; ++d) s.copy.buf[static_cast<size_t>(d)] = out[d];
      if (f.host_staged()) {
        s.copy.host_stage = own_share_stage, s.copy.host_n_max = kNMax;
        s.copy.min_rows = xenithium::util::owner_share_copy_min_rows(true, f.host_tuning().small_mail);
      }
      return s;
    }
  };

  Env ep(fp, C), eh(fh, C);
  std::mt19937 rng(700u + static_cast<unsigned>(C));
  std::normal_distribution<float> nd(0.f, 1.f);
  const std::string tag = "peer-vs-host TP" + std::to_string(C);
  auto read16 = [](sycl::queue &q, const bf16 *p, size_t n) {
    std::vector<uint16_t> v(n);
    q.memcpy(v.data(), p, n * 2).wait();
    return v;
  };
  auto run_both = [&](auto &&fn) {
    fn(ep);
    fn(eh);
  };
  auto err_tag = [](uint32_t erp, uint32_t erh) -> std::string {
    return std::string(erp ? " PEER_TIMEOUT" : "") + (erh ? " HOST_TIMEOUT" : "");
  };
  auto run_graph = [&](Env &e, int reps, auto &&record_body) {
    std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
    for (int c = 0; c < C; ++c) g.emplace_back(e.f.compute(c).get_context(), e.f.compute(c).get_device());
    for (int c = 0; c < C; ++c) g[static_cast<size_t>(c)].begin_recording(e.f.compute(c));
    record_body(e);
    for (int c = 0; c < C; ++c) g[static_cast<size_t>(c)].end_recording();
    std::vector<sx::command_graph<sx::graph_state::executable>> ex;
    for (int c = 0; c < C; ++c) ex.push_back(g[static_cast<size_t>(c)].finalize());
    for (int rep = 0; rep < reps; ++rep) {
      for (int c = 0; c < C; ++c) e.f.compute(c).ext_oneapi_graph(ex[static_cast<size_t>(c)]);
      for (int c = 0; c < C; ++c) e.f.compute(c).wait_and_throw();
    }
  };

  // 1. Decode pair_reduce (WirePair / WireQuad): graphs OFF and ON
  int dec_par = 0;
  for (const bool graph : {false, true})
    for (const bool b16 : {false, true})
      for (const int n : {2560, 1152})
        for (const int rows : {1, 2, 4, 5, 8, 16}) {
          std::vector<float> h[k::kWireCardsMax];
          for (int c = 0; c < C; ++c) {
            h[c].resize(static_cast<size_t>(rows) * n);
            for (auto &v : h[c]) v = nd(rng);
            ep.f.compute(c).memcpy(ep.part[c], h[c].data(), h[c].size() * 4).wait();
            eh.f.compute(c).memcpy(eh.part[c], h[c].data(), h[c].size() * 4).wait();
          }
          const int p0 = dec_par;
          dec_par ^= 1;
          auto submit = [&](Env &e) {
            for (int c = 0; c < C; ++c) {
              const k::PairWire w = e.dec_wire(c, b16);
              k::pair_reduce(e.f.compute(c), rows, n, e.part[c], &w, p0, e.out[c]);
            }
          };
          if (graph) {
            run_graph(ep, 2, submit);
            run_graph(eh, 2, submit);
          } else {
            run_both([&](Env &e) {
              submit(e);
              for (int c = 0; c < C; ++c) e.f.compute(c).wait_and_throw();
            });
          }
          size_t diff = 0;
          for (int c = 0; c < C; ++c) {
            const auto gp = read16(ep.f.compute(c), ep.out[c], static_cast<size_t>(rows) * n);
            const auto gh = read16(eh.f.compute(c), eh.out[c], static_cast<size_t>(rows) * n);
            for (size_t i = 0; i < gp.size(); ++i) diff += gp[i] != gh[i];
          }
          const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
          expect(diff == 0 && er == 0, tag + " decode pair_reduce (" + (b16 ? "bf16" : "fp32") + ", n=" + std::to_string(n) +
                                           ", rows=" + std::to_string(rows) + ", graph=" + (graph ? "on" : "off") + "): bit-identical" +
                                           (diff ? " (" + std::to_string(diff) + " differ)" : "") + err_tag(erp, erh));
        }

  // 2. Decode TP4 owner_reduce + owner_share (OwnerSumCopy + OwnerCopy, fp32 and bf16): graphs OFF and ON
  if (C == k::kWireCardsMax) {
    for (const bool b16 : {false, true})
    for (const bool graph : {false, true})
      for (const int n : {2560, 10240, 1024, 1152})
        for (const int rows : {4, 6, 11, 12, 23, 24, 32, 64, 65, 96, 128}) {
          if (graph && (n == 10240 || rows == 6 || rows == 11 || rows == 23 || rows == 65)) continue;  // graph subset covers mailbox/copy boundaries + widths + 128 rows
          if (b16 && ((n != 2560 && n != 1152) || (rows != 4 && rows != 12 && rows != 23 && rows != 24 && rows != 32 && rows != 64 && rows != 128))) continue;
          std::vector<float> h[k::kWireCardsMax];
          for (int c = 0; c < C; ++c) {
            h[c].resize(static_cast<size_t>(rows) * n);
            for (auto &v : h[c]) v = nd(rng);
            ep.f.compute(c).memcpy(ep.part[c], h[c].data(), h[c].size() * 4).wait();
            eh.f.compute(c).memcpy(eh.part[c], h[c].data(), h[c].size() * 4).wait();
          }
          auto step = [&](Env &e) {
            // Two consecutive parities in one submission / graph replay so both double-buffer slots exercise cleanly
            for (int p = 0; p < 2; ++p) {
              for (int c = 0; c < C; ++c) {
                const k::PairWire w = e.own_wire(c, b16);
                k::pair_reduce(e.f.compute(c), rows, n, e.part[c], &w, p, e.out[c]);
              }
              for (int c = 0; c < C; ++c) k::owner_share(e.f.compute(c), rows, n, e.out[c], e.own_share(c), p);
            }
          };
          if (graph) {
            run_graph(ep, 2, step);
            run_graph(eh, 2, step);
          } else {
            run_both([&](Env &e) {
              step(e);
              for (int c = 0; c < C; ++c) e.f.compute(c).wait_and_throw();
            });
          }
          size_t diff = 0;
          for (int c = 0; c < C; ++c) {
            const auto gp = read16(ep.f.compute(c), ep.out[c], static_cast<size_t>(rows) * n);
            const auto gh = read16(eh.f.compute(c), eh.out[c], static_cast<size_t>(rows) * n);
            for (size_t i = 0; i < gp.size(); ++i) diff += gp[i] != gh[i];
          }
          const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
          expect(diff == 0 && er == 0, tag + " decode " + (b16 ? "bf16" : "fp32") + " owner_reduce + owner_share (n=" + std::to_string(n) +
                                           ", rows=" + std::to_string(rows) + ", graph=" + (graph ? "on" : "off") + "): bit-identical" +
                                           (diff ? " (" + std::to_string(diff) + " differ)" : "") + err_tag(erp, erh));
        }
  }

  // 3. Prefill pair_reduce_rows: graphs OFF and ON
  int pf_par = 0;
  for (const bool graph : {false, true})
    for (const bool b16 : {false, true})
      for (const int rows : {17, 63}) {
        std::vector<float> h[k::kWireCardsMax];
        for (int c = 0; c < C; ++c) {
          h[c].resize(static_cast<size_t>(rows) * kNPf);
          for (auto &v : h[c]) v = nd(rng);
          ep.f.compute(c).memcpy(ep.part[c], h[c].data(), h[c].size() * 4).wait();
          eh.f.compute(c).memcpy(eh.part[c], h[c].data(), h[c].size() * 4).wait();
        }
        const int p0 = pf_par;
        pf_par ^= 1;
        auto submit = [&](Env &e) {
          for (int c = 0; c < C; ++c) {
            const k::PairRowsWire w = e.rows_wire(c, b16);
            k::pair_reduce_rows(e.f.compute(c), rows, kNPf, e.part[c], &w, p0, e.out[c]);
          }
        };
        if (graph) {
          run_graph(ep, 2, submit);
          run_graph(eh, 2, submit);
        } else {
          run_both([&](Env &e) {
            submit(e);
            for (int c = 0; c < C; ++c) e.f.compute(c).wait_and_throw();
          });
        }
        size_t diff = 0;
        for (int c = 0; c < C; ++c) {
          const auto gp = read16(ep.f.compute(c), ep.out[c], static_cast<size_t>(rows) * kNPf);
          const auto gh = read16(eh.f.compute(c), eh.out[c], static_cast<size_t>(rows) * kNPf);
          for (size_t i = 0; i < gp.size(); ++i) diff += gp[i] != gh[i];
        }
        const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
        expect(diff == 0 && er == 0, tag + " prefill pair_reduce_rows (" + (b16 ? "bf16" : "fp32") + ", rows=" + std::to_string(rows) +
                                         ", graph=" + (graph ? "on" : "off") + "): bit-identical" +
                                         (diff ? " (" + std::to_string(diff) + " differ)" : "") + err_tag(erp, erh));
      }

  // 4. Prefill PairSplit (all / deferred+side / owner+share multi-set & tail): graphs OFF and ON
  uint32_t seq = 0;
  struct SplitMode {
    bool b16, add;
    const char *name;
  };
  for (const SplitMode md : {SplitMode{false, false, "fp32"}, SplitMode{true, false, "bf16"}, SplitMode{false, true, "fp32+add"}})
    for (const int rows : {24, 61, 256})
      for (const int path : {0, 1, 2, 3}) {  // 0: rows eager; 1: rows graph; 2: deferred+side; 3: owner+multi-set share + tail share
        if (path == 1 && rows == 256) continue;
        std::vector<float> h[k::kWireCardsMax], ap(static_cast<size_t>(rows) * kNPf), as(static_cast<size_t>(rows));
        std::vector<uint16_t> aux_init[k::kWireCardsMax];
        for (int c = 0; c < C; ++c) {
          h[c].resize(static_cast<size_t>(rows) * kNPf);
          aux_init[c].resize(static_cast<size_t>(rows) * kNPf);
          for (auto &v : h[c]) v = nd(rng);
          for (auto &v : aux_init[c]) v = bits(bf16(nd(rng)));
        }
        for (auto &v : ap) v = nd(rng);
        for (auto &v : as) v = nd(rng);
        auto upload = [&](Env &e) {
          for (int c = 0; c < C; ++c) {
            auto &q = e.f.compute(c);
            q.memcpy(e.part[c], h[c].data(), h[c].size() * 4).wait();
            q.memcpy(e.addp[c], ap.data(), ap.size() * 4).wait();
            q.memcpy(e.adds[c], as.data(), as.size() * 4).wait();
            q.memcpy(e.aux[c], aux_init[c].data(), aux_init[c].size() * 2).wait();
          }
        };
        upload(ep);
        upload(eh);
        const uint32_t s1 = seq = k::pair_split_next_seq(seq);
        const uint32_t s2 = seq = k::pair_split_next_seq(seq);
        const uint32_t s3 = seq = k::pair_split_next_seq(seq);
        auto prep = [&](Env &e, sycl::queue *qs[], sycl::queue *sd[], const float *pp[], bf16 *oo[], k::PairSplit ss[], k::PairSplitAdd ad[]) {
          for (int c = 0; c < C; ++c) {
            qs[c] = &e.f.compute(c), sd[c] = &e.side[static_cast<size_t>(c)], pp[c] = e.part[c], oo[c] = e.out[c];
            ss[c] = e.sp[c], ss[c].bf16 = md.b16;
            ad[c] = k::PairSplitAdd{e.addp[c], e.adds[c]};
          }
        };
        auto exec_path = [&](Env &e) {
          sycl::queue *qs[k::kWireCardsMax], *sd[k::kWireCardsMax];
          const float *pp[k::kWireCardsMax];
          bf16 *oo[k::kWireCardsMax];
          k::PairSplit ss[k::kWireCardsMax];
          k::PairSplitAdd ad[k::kWireCardsMax];
          prep(e, qs, sd, pp, oo, ss, ad);
          if (path == 0) {
            k::pair_split_rows(qs, rows, kNPf, pp, oo, ss, s1, md.add ? ad : nullptr);
          } else if (path == 1) {
            // Two distinct seqs in one prompt-call graph so replay #2 synchronizes on fresh flags (as Model::pf_record_graph)
            k::pair_split_rows(qs, rows, kNPf, pp, oo, ss, s1, md.add ? ad : nullptr);
            k::pair_split_rows(qs, rows, kNPf, pp, oo, ss, s2, md.add ? ad : nullptr);
          } else if (path == 2) {
            for (int c = 0; c < C; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, kNPf, pp[c], ss[c], s1);
            k::pair_split_finish(qs, sd, rows, kNPf, pp, oo, ss, s1, md.add ? ad : nullptr, k::SplitRows::deferred);
            for (int c = 0; c < C; ++c) k::pair_split_wait(*qs[c], ss[c], s1);
          } else {
            for (int c = 0; c < C; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, kNPf, pp[c], ss[c], s1);
            k::pair_split_finish(qs, sd, rows, kNPf, pp, oo, ss, s1, md.add ? ad : nullptr, k::SplitRows::owner);
            void *b0[k::kWireCardsMax], *b1[k::kWireCardsMax];
            for (int c = 0; c < C; ++c) b0[c] = e.out[c], b1[c] = e.aux[c];
            const k::SplitShare sets2[] = {{b0, static_cast<size_t>(kNPf) * 2}, {b1, static_cast<size_t>(kNPf) * 2}};
            for (int c = 0; c < C; ++c) k::pair_split_share(*qs[c], sd[c], c, rows, sets2, ss[c], s2);
            for (int c = 0; c < C; ++c) k::pair_split_wait(*qs[c], ss[c], s2);
            // Drain before a second independent share on the same out_flag lines so a faster card cannot overwrite
            // s2 with s3 while a slower card is still inside pair_split_wait(s2).
            for (int c = 0; c < C; ++c) qs[c]->wait_and_throw(), sd[c]->wait_and_throw();
            // Tail share (PLE conv-ring boundary pattern: tail=3)
            const k::SplitShare sets1[] = {{b1, static_cast<size_t>(kNPf) * 2}};
            for (int c = 0; c < C; ++c) k::pair_split_share(*qs[c], sd[c], c, rows, sets1, ss[c], s3, nullptr, 3);
            for (int c = 0; c < C; ++c) k::pair_split_wait(*qs[c], ss[c], s3);
          }
        };
        if (path == 1) {
          run_graph(ep, 2, exec_path);
          run_graph(eh, 2, exec_path);
        } else {
          run_both([&](Env &e) {
            exec_path(e);
            for (int c = 0; c < C; ++c) {
              e.f.compute(c).wait_and_throw();
              e.side[static_cast<size_t>(c)].wait_and_throw();
            }
          });
        }
        size_t diff = 0;
        for (int c = 0; c < C; ++c) {
          const auto gp = read16(ep.f.compute(c), ep.out[c], static_cast<size_t>(rows) * kNPf);
          const auto gh = read16(eh.f.compute(c), eh.out[c], static_cast<size_t>(rows) * kNPf);
          for (size_t i = 0; i < gp.size(); ++i) diff += gp[i] != gh[i];
          if (path == 3) {
            const auto ap_out = read16(ep.f.compute(c), ep.aux[c], static_cast<size_t>(rows) * kNPf);
            const auto ah_out = read16(eh.f.compute(c), eh.aux[c], static_cast<size_t>(rows) * kNPf);
            for (size_t i = 0; i < ap_out.size(); ++i) diff += ap_out[i] != ah_out[i];
          }
        }
        const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
        static const char *const kPNames[] = {"pair_split_rows (graph=off)", "pair_split_rows (graph=on)",
                                              "send+finish(deferred)+wait (side)", "send+finish(owner)+share(2-set+tail)+wait"};
        expect(diff == 0 && er == 0, tag + " prefill " + kPNames[path] + " " + md.name + ", rows=" + std::to_string(rows) + ": bit-identical" +
                                         (diff ? " (" + std::to_string(diff) + " differ)" : "") + err_tag(erp, erh));
      }

  // 5. Prefill TP4 hc_sum_combine_norm (QuadOwnerSum): graphs OFF and ON
  if (C == k::kWireCardsMax) {
    const k::HcShape hs{kS, kH, kInjCol, 1e-6f};
    std::vector<bf16> w(kW);
    for (auto &x : w) x = bf16(nd(rng) * 0.3f);
    for (int c = 0; c < C; ++c) {
      ep.f.compute(c).memcpy(ep.normw[c], w.data(), w.size() * 2).wait();
      eh.f.compute(c).memcpy(eh.normw[c], w.data(), w.size() * 2).wait();
    }
    for (const bool graph : {false, true})
      for (const SplitMode md : {SplitMode{false, false, "fp32"}, SplitMode{true, false, "bf16"}, SplitMode{false, true, "fp32+add"}})
        for (const int rows : {61, 256}) {
          if (graph && rows == 256) continue;
          std::vector<float> h[k::kWireCardsMax], ap(static_cast<size_t>(rows) * kH), as(static_cast<size_t>(rows)),
              lg(static_cast<size_t>(rows) * kLora);
          std::vector<bf16> r0(static_cast<size_t>(rows) * kW);
          for (int c = 0; c < C; ++c) {
            h[c].resize(static_cast<size_t>(rows) * kH);
            for (auto &v : h[c]) v = nd(rng);
          }
          for (auto &v : ap) v = nd(rng);
          for (auto &v : as) v = nd(rng);
          for (auto &v : lg) v = nd(rng) * 2.f;
          for (auto &v : r0) v = bf16(nd(rng));
          for (Env *pe : {&ep, &eh})
            for (int c = 0; c < C; ++c) {
              auto &q = pe->f.compute(c);
              q.memcpy(pe->part[c], h[c].data(), h[c].size() * 4).wait();
              q.memcpy(pe->addp[c], ap.data(), ap.size() * 4).wait();
              q.memcpy(pe->adds[c], as.data(), as.size() * 4).wait();
              q.memcpy(pe->inj[c], lg.data(), lg.size() * 4).wait();
              q.memcpy(pe->res[c], r0.data(), r0.size() * 2).wait();
            }
          const uint32_t s1 = seq = k::pair_split_next_seq(seq);
          const uint32_t s2 = seq = k::pair_split_next_seq(seq);
          auto run_once = [&](Env &e, uint32_t sq) {
            k::PairSplit ss[k::kWireCardsMax];
            k::PairSplitAdd ad[k::kWireCardsMax];
            for (int c = 0; c < C; ++c) {
              ss[c] = e.sp[c], ss[c].bf16 = md.b16;
              ad[c] = k::PairSplitAdd{e.addp[c], e.adds[c]};
              k::pair_split_send(e.f.compute(c), nullptr, c, rows, kH, e.part[c], ss[c], sq);
            }
            for (int c = 0; c < C; ++c) {
              int lo = 0, hi = 0;
              k::pair_split_owner_rows(c, rows, &lo, &hi, C);
              const k::QuadOwnerSum os = k::pair_split_owner_sum(rows, kH, e.part[c], e.out[c], ss[c], sq, md.add ? &ad[c] : nullptr);
              k::hc_sum_combine_norm(e.f.compute(c), hs, os, e.res[c] + static_cast<size_t>(lo) * kW,
                                     e.inj[c] + static_cast<size_t>(lo) * kLora, kLora, kInjCol, e.normw[c],
                                     e.xn[c] + static_cast<size_t>(lo) * kW);
            }
          };
          if (graph) {
            auto share_barrier = [&](Env &e, uint32_t sq) {
              void *shared[k::kWireCardsMax];
              k::PairSplit ss[k::kWireCardsMax];
              for (int c = 0; c < C; ++c) shared[c] = e.out[c], ss[c] = e.sp[c], ss[c].bf16 = md.b16;
              const k::SplitShare sets[] = {{shared, static_cast<size_t>(kH) * sizeof(bf16)}};
              for (int c = 0; c < C; ++c) k::pair_split_share(e.f.compute(c), nullptr, c, rows, sets, ss[c], sq);
              for (int c = 0; c < C; ++c) k::pair_split_wait(e.f.compute(c), ss[c], sq);
            };
            auto rec = [&](Env &e) {
              // hc_sum_combine_norm is SplitRows::owner (waits on recv_flags only): match prefill's
              // pf_lane_mixers -> pf_lane_attention protocol with an out_flag barrier before the next send on the same flags.
              run_once(e, s1);
              share_barrier(e, s1);
              run_once(e, s2);
              share_barrier(e, s2);
            };
            run_graph(ep, 2, rec);
            run_graph(eh, 2, rec);
          } else {
            run_both([&](Env &e) {
              run_once(e, s1);
              for (int c = 0; c < C; ++c) e.f.compute(c).wait_and_throw();
            });
          }
          size_t diff = 0;
          for (int c = 0; c < C; ++c) {
            int lo = 0, hi = 0;
            k::pair_split_owner_rows(c, rows, &lo, &hi, C);
            const size_t rn = static_cast<size_t>(hi - lo);
            const auto op = read16(ep.f.compute(c), ep.out[c] + static_cast<size_t>(lo) * kH, rn * kH);
            const auto oh = read16(eh.f.compute(c), eh.out[c] + static_cast<size_t>(lo) * kH, rn * kH);
            const auto rp = read16(ep.f.compute(c), ep.res[c] + static_cast<size_t>(lo) * kW, rn * kW);
            const auto rh = read16(eh.f.compute(c), eh.res[c] + static_cast<size_t>(lo) * kW, rn * kW);
            const auto xp = read16(ep.f.compute(c), ep.xn[c] + static_cast<size_t>(lo) * kW, rn * kW);
            const auto xh = read16(eh.f.compute(c), eh.xn[c] + static_cast<size_t>(lo) * kW, rn * kW);
            for (size_t i = 0; i < op.size(); ++i) diff += op[i] != oh[i];
            for (size_t i = 0; i < rp.size(); ++i) diff += rp[i] != rh[i];
            for (size_t i = 0; i < xp.size(); ++i) diff += xp[i] != xh[i];
          }
          const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
          expect(diff == 0 && er == 0, tag + " prefill hc_sum_combine_norm (" + md.name + ", rows=" + std::to_string(rows) +
                                           ", graph=" + (graph ? "on" : "off") + "): bit-identical" +
                                           (diff ? " (" + std::to_string(diff) + " differ)" : "") + err_tag(erp, erh));
        }

    // 5b. Regression gate for the TP4 host-staged hc_sum_combine_norm (fp32+add, rows=61, graph=on) hang:
    //   (a) 4 replays with distinct partials on s1 vs s2 and a tight 500 ms wait bound (fails fast if any flag overwrite
    //       or double-buffer/stale-flag replay bug returns);
    //   (b) bounded-wait fail-fast proof: a missed/overwritten host flag under graph replay sets error[0]=1 and returns
    //       within its ~100 ms GPU cycle bound instead of hanging the GPU or waiting for a process watchdog.
    {
      constexpr int rows = 61;
      constexpr uint64_t kFastWaitCycles = 1400000000ull;   // ~500 ms at 2.8 GHz
      constexpr uint64_t kFailFastCycles = 280000000ull;    // ~100 ms at 2.8 GHz (50x below xe job timeout)
      const size_t part_elems = static_cast<size_t>(rows) * kH;
      std::vector<float> h0[k::kWireCardsMax], h1[k::kWireCardsMax], ap(part_elems), as(rows), lg(static_cast<size_t>(rows) * kLora);
      std::vector<bf16> r0(static_cast<size_t>(rows) * kW);
      for (int c = 0; c < C; ++c) {
        h0[c].resize(part_elems), h1[c].resize(part_elems);
        for (auto &v : h0[c]) v = nd(rng);
        for (auto &v : h1[c]) v = nd(rng) * 1.3f;
      }
      for (auto &v : ap) v = nd(rng);
      for (auto &v : as) v = nd(rng);
      for (auto &v : lg) v = nd(rng) * 2.f;
      for (auto &v : r0) v = bf16(nd(rng));
      for (Env *pe : {&ep, &eh})
        for (int c = 0; c < C; ++c) {
          auto &q = pe->f.compute(c);
          q.memcpy(pe->part[c], h0[c].data(), part_elems * 4).wait();
          q.memcpy(pe->part[c] + part_elems, h1[c].data(), part_elems * 4).wait();
          q.memcpy(pe->addp[c], ap.data(), ap.size() * 4).wait();
          q.memcpy(pe->adds[c], as.data(), as.size() * 4).wait();
          q.memcpy(pe->inj[c], lg.data(), lg.size() * 4).wait();
          q.memcpy(pe->res[c], r0.data(), r0.size() * 2).wait();
        }
      const uint32_t s1 = seq = k::pair_split_next_seq(seq);
      const uint32_t s2 = seq = k::pair_split_next_seq(seq);
      auto rec_reg = [&](Env &e) {
        auto phase = [&](uint32_t sq, size_t part_off) {
          k::PairSplit ss[k::kWireCardsMax];
          k::PairSplitAdd ad[k::kWireCardsMax];
          void *shared[k::kWireCardsMax];
          for (int c = 0; c < C; ++c) {
            ss[c] = e.sp[c], ss[c].bf16 = false, ss[c].wait_cycles = kFastWaitCycles;
            ad[c] = k::PairSplitAdd{e.addp[c], e.adds[c]};
            shared[c] = e.out[c];
            k::pair_split_send(e.f.compute(c), nullptr, c, rows, kH, e.part[c] + part_off, ss[c], sq);
          }
          for (int c = 0; c < C; ++c) {
            int lo = 0, hi = 0;
            k::pair_split_owner_rows(c, rows, &lo, &hi, C);
            const k::QuadOwnerSum os = k::pair_split_owner_sum(rows, kH, e.part[c] + part_off, e.out[c], ss[c], sq, &ad[c]);
            k::hc_sum_combine_norm(e.f.compute(c), hs, os, e.res[c] + static_cast<size_t>(lo) * kW,
                                   e.inj[c] + static_cast<size_t>(lo) * kLora, kLora, kInjCol, e.normw[c],
                                   e.xn[c] + static_cast<size_t>(lo) * kW);
          }
          const k::SplitShare sets[] = {{shared, static_cast<size_t>(kH) * sizeof(bf16)}};
          for (int c = 0; c < C; ++c) k::pair_split_share(e.f.compute(c), nullptr, c, rows, sets, ss[c], sq);
          for (int c = 0; c < C; ++c) k::pair_split_wait(e.f.compute(c), ss[c], sq);
        };
        phase(s1, 0);
        phase(s2, part_elems);
      };
      const auto t0 = std::chrono::steady_clock::now();
      run_graph(ep, 4, rec_reg);
      run_graph(eh, 4, rec_reg);
      const double reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      size_t diff = 0;
      for (int c = 0; c < C; ++c) {
        int lo = 0, hi = 0;
        k::pair_split_owner_rows(c, rows, &lo, &hi, C);
        const size_t rn = static_cast<size_t>(hi - lo);
        const auto op = read16(ep.f.compute(c), ep.out[c] + static_cast<size_t>(lo) * kH, rn * kH);
        const auto oh = read16(eh.f.compute(c), eh.out[c] + static_cast<size_t>(lo) * kH, rn * kH);
        const auto rp = read16(ep.f.compute(c), ep.res[c] + static_cast<size_t>(lo) * kW, rn * kW);
        const auto rh = read16(eh.f.compute(c), eh.res[c] + static_cast<size_t>(lo) * kW, rn * kW);
        const auto xp = read16(ep.f.compute(c), ep.xn[c] + static_cast<size_t>(lo) * kW, rn * kW);
        const auto xh = read16(eh.f.compute(c), eh.xn[c] + static_cast<size_t>(lo) * kW, rn * kW);
        for (size_t i = 0; i < op.size(); ++i) diff += op[i] != oh[i];
        for (size_t i = 0; i < rp.size(); ++i) diff += rp[i] != rh[i];
        for (size_t i = 0; i < xp.size(); ++i) diff += xp[i] != xh[i];
      }
      const uint32_t erp = ep.take_err(), erh = eh.take_err(), er = erp | erh;
      expect(diff == 0 && er == 0 && reg_ms < 5000.0,
             tag + " regression hc_sum_combine_norm (fp32+add, rows=61, graph=on, 4x distinct replay, 500ms wait bound <5s wall): bit-identical" +
                 (diff ? " (" + std::to_string(diff) + " differ)" : "") + err_tag(erp, erh) +
                 " (" + std::to_string(static_cast<int>(reg_ms)) + " ms)");

      const uint32_t s_missed = seq = k::pair_split_next_seq(seq);
      const uint32_t s_overwritten = seq = k::pair_split_next_seq(seq);
      k::PairSplit sp0 = eh.sp[0];
      sp0.bf16 = false;
      sp0.wait_cycles = kFailFastCycles;
      k::pair_split_send(eh.f.compute(0), nullptr, 0, rows, kH, eh.part[0], sp0, s_overwritten);
      eh.f.compute(0).wait_and_throw();
      const k::PairSplitAdd ad0{eh.addp[0], eh.adds[0]};
      const k::QuadOwnerSum os_miss = k::pair_split_owner_sum(rows, kH, eh.part[0], eh.out[0], sp0, s_missed, &ad0);
      sx::command_graph<sx::graph_state::modifiable> gmiss(eh.f.compute(0).get_context(), eh.f.compute(0).get_device());
      gmiss.begin_recording(eh.f.compute(0));
      k::hc_sum_combine_norm(eh.f.compute(0), hs, os_miss, eh.res[0], eh.inj[0], kLora, kInjCol, eh.normw[0], eh.xn[0]);
      gmiss.end_recording();
      auto ex_miss = gmiss.finalize();
      const auto tf0 = std::chrono::steady_clock::now();
      eh.f.compute(0).ext_oneapi_graph(ex_miss);
      eh.f.compute(0).wait_and_throw();
      const double miss_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
      const uint32_t miss_err = eh.take_err();
      expect(miss_err != 0 && miss_ms < 2000.0,
             tag + " regression hc_sum_combine_norm (fp32+add, rows=61, graph=on, missed flag): bounded wait fails fast (" +
                 std::to_string(static_cast<int>(miss_ms)) + " ms, err=" + std::to_string(miss_err) + ")");
    }
  }
}

// Fused decode all-reduce + HC combine+norm (XEN_HC_PAIR_NORM: hc_pair_combine_norm) for TP2 (H=2048/2560, rows 1..32)
// and TP4 (H=2560, rows 1..16): asserts 0 differing bits vs pair_reduce + hc_combine_norm_fast on out, res, and xn
// across every card, both fp32 and bf16 wires, and verifies row/shape/wire refusals.
static void test_pair_norm(const xenithium::l0::Loader &loader, int C) {
  constexpr int kS = 4, kLora = 352, kInjCol = 320, kHMax = 2560, kWMax = kS * kHMax;
  const int max_rows = k::hc_pair_norm_max_rows(C);
  std::vector<size_t> ranks;
  for (int c = 0; c < C; ++c) ranks.push_back(static_cast<size_t>(c));
  xenithium::Fabric f(loader, ranks, false);
  float *part[k::kWireCardsMax] = {}, *inj[k::kWireCardsMax] = {};
  bf16 *out[k::kWireCardsMax] = {}, *res[k::kWireCardsMax] = {}, *xn[k::kWireCardsMax] = {}, *normw[k::kWireCardsMax] = {};
  uint32_t *inbox[k::kWireCardsMax] = {}, *err[k::kWireCardsMax] = {};
  for (int c = 0; c < C; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, static_cast<size_t>(max_rows) * kHMax * 4));
    inj[c] = static_cast<float *>(f.alloc(c, static_cast<size_t>(max_rows) * kLora * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(max_rows) * kHMax * 2));
    res[c] = static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(max_rows) * kWMax * 2));
    xn[c] = static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(max_rows) * kWMax * 2));
    normw[c] = static_cast<bf16 *>(f.alloc(c, static_cast<size_t>(kWMax) * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(err[c], 0, 64).wait();
    inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kHMax, C) * 4));
    k::pair_wire_init(q, kHMax, inbox[c], C).wait();
  }
  auto make_wire = [&](int c, bool b16) {
    k::PairWire w;
    w.error = err[c], w.bf16 = b16, w.spin_backoff = f.spin_backoff();
    if (C == 2) w.inbox = inbox[c], w.peer_inbox = inbox[1 - c];
    else {
      w.quad.card = c;
      for (int d = 0; d < C; ++d) w.quad.inbox[d] = inbox[d];
    }
    return w;
  };
  std::mt19937 rng(910u + static_cast<unsigned>(C));
  std::normal_distribution<float> nd(0.f, 1.f);
  const std::vector<int> hiddens = C == 4 ? std::vector<int>{2560} : std::vector<int>{2560, 2048};
  const std::vector<int> row_list = C == 4 ? std::vector<int>{1, 2, 4, 5, 7, 8, 12, 16} : std::vector<int>{1, 2, 4, 8, 16, 32};
  int parity = 0;
  for (const int H : hiddens) {
    const int W = kS * H;
    const k::HcShape hs{kS, H, kInjCol, 1e-6f};
    std::vector<bf16> wvec(static_cast<size_t>(W));
    for (auto &v : wvec) v = bf16(nd(rng) * 0.3f);
    for (int c = 0; c < C; ++c) f.compute(c).memcpy(normw[c], wvec.data(), wvec.size() * 2).wait();
    for (const bool b16 : {false, true})
      for (const int rows : row_list) {
        std::vector<float> h[k::kWireCardsMax], lg(static_cast<size_t>(rows) * kLora);
        std::vector<bf16> r0(static_cast<size_t>(rows) * W);
        for (int c = 0; c < C; ++c) {
          h[c].resize(static_cast<size_t>(rows) * H);
          for (auto &v : h[c]) v = nd(rng);
        }
        for (auto &v : lg) v = nd(rng) * 2.f;
        for (auto &v : r0) v = bf16(nd(rng));
        std::vector<uint16_t> got[2][k::kWireCardsMax][3];
        for (int form = 0; form < 2; ++form) {
          for (int c = 0; c < C; ++c) {
            auto &q = f.compute(c);
            q.memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
            q.memcpy(inj[c], lg.data(), lg.size() * 4).wait();
            q.memcpy(res[c], r0.data(), r0.size() * 2).wait();
          }
          const int p0 = parity;
          parity ^= 1;
          for (int c = 0; c < C; ++c) {
            const k::PairWire w = make_wire(c, b16);
            if (form == 0) {
              k::pair_reduce(f.compute(c), rows, H, part[c], &w, p0, out[c]);
              k::hc_combine_norm_fast(f.compute(c), hs, rows, res[c], out[c], inj[c], kLora, kInjCol, normw[c], xn[c]);
            } else {
              const k::HcPairSum psum{part[c], &w, p0, out[c]};
              k::hc_pair_combine_norm(f.compute(c), hs, rows, psum, res[c], inj[c], kLora, kInjCol, normw[c], xn[c]);
            }
          }
          for (int c = 0; c < C; ++c) {
            f.compute(c).wait_and_throw();
            got[form][c][0].resize(static_cast<size_t>(rows) * H);
            got[form][c][1].resize(static_cast<size_t>(rows) * W);
            got[form][c][2].resize(static_cast<size_t>(rows) * W);
            f.compute(c).memcpy(got[form][c][0].data(), out[c], got[form][c][0].size() * 2).wait();
            f.compute(c).memcpy(got[form][c][1].data(), res[c], got[form][c][1].size() * 2).wait();
            f.compute(c).memcpy(got[form][c][2].data(), xn[c], got[form][c][2].size() * 2).wait();
          }
        }
        size_t diff = 0;
        for (int c = 0; c < C; ++c)
          for (int t = 0; t < 3; ++t)
            for (size_t i = 0; i < got[0][c][t].size(); ++i) diff += got[0][c][t][i] != got[1][c][t][i];
        uint32_t e = 0;
        for (int c = 0; c < C; ++c) {
          uint32_t x = 0;
          f.compute(c).memcpy(&x, err[c], 4).wait();
          f.compute(c).memset(err[c], 0, 4).wait();
          e |= x;
        }
        expect(diff == 0 && e == 0, "hc_pair_combine_norm TP" + std::to_string(C) + " H=" + std::to_string(H) + " " +
                                        (b16 ? "bf16" : "fp32") + ", rows=" + std::to_string(rows) +
                                        ": bit-identical to pair_reduce + hc_combine_norm_fast" +
                                        (diff ? " (" + std::to_string(diff) + " differ)" : "") + (e ? " TIMEOUT" : ""));
      }
  }
  // Refusal checks
  auto refuses = [&](auto &&fn) {
    try {
      fn();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  const k::HcShape hs2560{kS, 2560, kInjCol, 1e-6f};
  const k::PairWire w0 = make_wire(0, false);
  k::PairWire wi8 = w0;
  wi8.i8 = true;
  k::PairWire wown = w0;
  wown.owner.card = 0;
  expect(k::hc_pair_norm_supported(hs2560, &w0) && !k::hc_pair_norm_supported(hs2560, &wi8) &&
             !k::hc_pair_norm_supported(hs2560, &wown) &&
             (C == 2 || !k::hc_pair_norm_supported(k::HcShape{kS, 2048, kInjCol, 1e-6f}, &w0)) &&
             refuses([&] {
               const k::HcPairSum psum{part[0], &w0, 0, out[0]};
               k::hc_pair_combine_norm(f.compute(0), hs2560, max_rows + 1, psum, res[0], inj[0], kLora, kInjCol, normw[0], xn[0]);
             }),
         "hc_pair_combine_norm TP" + std::to_string(C) + ": refuses i8, owner, unsupported hidden, and rows > " + std::to_string(max_rows));
  for (int c = 0; c < C; ++c) {
    f.compute(c).wait();
    f.release(part[c]), f.release(inj[c]), f.release(out[c]), f.release(res[c]), f.release(xn[c]), f.release(normw[c]), f.release(inbox[c]), f.release(err[c]);
  }
}

int main() {
  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric f(loader, {0, 1}, false);
  constexpr int kRowsMax = 160, kNMax = 5120, kCalls = 3;
  float *part[2];
  bf16 *out[2];
  uint32_t *inbox[2], *rinbox[2], *err[2];
  for (int c = 0; c < 2; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kNMax * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 64));
    q.memset(err[c], 0, 64).wait();
    inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kNMax) * 4));
    k::pair_wire_init(q, kNMax, inbox[c]).wait();
    rinbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_rows_wire_words(kRowsMax, kNMax) * 4));
    k::pair_rows_wire_init(q, kRowsMax, kNMax, rinbox[c]).wait();
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const bool b16 : {false, true})
    for (const int n : {2560, 5120, 1152})
      for (const int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 23, 40, 63, 64, 96, 128, 130}) {
        size_t bad = 0;
        for (int call = 0; call < kCalls; ++call) {
          std::vector<float> h[2];
          for (int c = 0; c < 2; ++c) {
            h[c].resize(size_t(rows) * n);
            for (auto &v : h[c]) v = nd(rng) * (call + 1);
            f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
          }
          for (int c = 0; c < 2; ++c) {
            if (rows <= k::kPairRows) {  // the decode wire: up to a step's rows
              k::PairWire w{inbox[c], inbox[1 - c], err[c], 2800000000ull, b16};
              k::pair_reduce(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            } else {
              k::PairRowsWire w;
              w.inbox = rinbox[c], w.peer_inbox = rinbox[1 - c], w.error = err[c], w.rows_max = kRowsMax, w.n_max = kNMax, w.bf16 = b16;
              k::pair_reduce_rows(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            }
          }
          parity ^= 1;
          for (int c = 0; c < 2; ++c) {
            std::vector<uint16_t> got(size_t(rows) * n);
            f.compute(c).memcpy(got.data(), out[c], got.size() * 2).wait();
            for (size_t e = 0; e < got.size(); ++e) {
              const float a = b16 ? static_cast<float>(bf16(h[0][e])) : h[0][e], b = b16 ? static_cast<float>(bf16(h[1][e])) : h[1][e];
              bad += bits(bf16(a + b)) != got[e];
            }
          }
        }
        uint32_t e[2];
        for (int c = 0; c < 2; ++c) f.compute(c).memcpy(&e[c], err[c], 4).wait();
        expect(bad == 0 && e[0] == 0 && e[1] == 0, std::string(rows <= k::kPairRows ? "pair_reduce" : "pair_reduce_rows") + " " + (b16 ? "bf16" : "fp32") + " wire, n " +
                                                       std::to_string(n) + ", " + std::to_string(rows) + " rows (" + std::to_string(k::pair_cols(rows, n, b16)) +
                                                       " columns per item), " + std::to_string(kCalls) + " calls: both cards == host" +
                                                       (bad ? " (" + std::to_string(bad) + " differ)" : "") + (e[0] | e[1] ? " TIMEOUT" : ""));
      }
  // The int8 wire (PairWire:i8, pair_reduce at 1-32 rows). Both cards write the same bits; an
  // element is the sum of the two partials each rounded to 8-bit codes of its 32-column group (scale s = bf16(absmax /
  // 127)): |out - (p0 + p1)| <= (s0 + s1) / 2 + the bf16 rounding of the sum; the sum of two all-zero groups is 0; an
  // outlier column does not disturb another group.
  for (const int n : {2560, 5120, 1152})
    for (const int rows : {1, 2, 5, 8, 9, 16, 20, 32}) {
      size_t differ = 0, over = 0;
      double se = 0, sv = 0;
      for (int call = 0; call < kCalls; ++call) {
        std::vector<float> h[2];
        for (int c = 0; c < 2; ++c) {
          h[c].resize(size_t(rows) * n);
          for (auto &v : h[c]) v = nd(rng) * (call + 1);
          for (size_t e = 0; e < h[c].size(); e += 97) h[c][e] *= 40.f;  // outlier columns
          for (int e = 0; e < 64 && call == 1; ++e) h[c][size_t(64) + e] = 0.f;  // two all-zero groups (both cards)
          f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
        }
        for (int c = 0; c < 2; ++c) {
          k::PairWire w{inbox[c], inbox[1 - c], err[c], 2800000000ull, true};
          w.i8 = true;
          k::pair_reduce(f.compute(c), rows, n, part[c], &w, parity, out[c]);
        }
        parity ^= 1;
        std::vector<uint16_t> got[2];
        for (int c = 0; c < 2; ++c) {
          got[c].resize(size_t(rows) * n);
          f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
        }
        for (size_t g0 = 0; g0 < got[0].size(); g0 += 32) {
          float s[2];
          for (int c = 0; c < 2; ++c) {
            float mx = 0;
            for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(h[c][g0 + i]));
            s[c] = static_cast<float>(bf16(mx * (1.f / 127.f)));
          }
          for (int i = 0; i < 32; ++i) {
            differ += got[0][g0 + i] != got[1][g0 + i];
            bf16 o;
            std::memcpy(&o, &got[0][g0 + i], 2);
            const double ex = static_cast<double>(h[0][g0 + i]) + h[1][g0 + i], d = std::fabs(static_cast<double>(static_cast<float>(o)) - ex);
            over += !(d <= 0.5 * (static_cast<double>(s[0]) + s[1]) * 1.02 + std::fabs(ex) / 128.0 + 1e-30);
            se += d * d, sv += ex * ex;
          }
        }
      }
      uint32_t e[2];
      for (int c = 0; c < 2; ++c) f.compute(c).memcpy(&e[c], err[c], 4).wait();
      char rel[32];
      std::snprintf(rel, sizeof rel, "%.4f", std::sqrt(se / sv));
      expect(differ == 0 && over == 0 && e[0] == 0 && e[1] == 0, "pair_reduce int8 wire, n " + std::to_string(n) + ", " + std::to_string(rows) + " rows (" +
                                                                    std::to_string(k::pair_cols_i8(rows, n)) + " columns per item), " + std::to_string(kCalls) +
                                                                    " calls: both cards equal, every element within its groups' half steps (rel rms err " + rel + ")" +
                                                                    (differ ? " (" + std::to_string(differ) + " words differ between the cards)" : "") +
                                                                    (over ? " (" + std::to_string(over) + " over the bound)" : "") + (e[0] | e[1] ? " TIMEOUT" : ""));
    }
  test_pair_norm(loader, 2);
  test_peer_vs_host_cards(loader, 2);
  if (loader.size() >= 4) test_quad(loader), test_quad_split(loader), test_quad_sum_norm(loader), test_owner(loader), test_pair_norm(loader, 4), test_peer_vs_host_cards(loader, 4);
  else std::printf("[SKIP] four-card wires: %zu card(s) visible\n", loader.size());
  std::printf("wire: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
