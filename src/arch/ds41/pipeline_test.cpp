// Xenithium · ds41 pipeline host test (M7): stage split + KV dependencies on the real config, TP slicing of experts, expert pool + hot cache semantics,
// hand-off links, schedule, the --plan numbers, and the end-to-end HOST EMULATION of a small truncated model (6 layers, 2 / 2 / 2 over 3 stages x 2 cards)
// against the single-stage path, bit for bit. No SYCL, no device, no download; reads tests/data/ds41/config.json only.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <thread>

#include "pipeline_mini.hpp"
#include "xenithium/model/config.hpp"

namespace d = xenithium::arch::deepseek41;
namespace r = xenithium::arch::ds41;
namespace m = xenithium::arch::ds41::mini;
namespace k = xenithium::kernels::ds41;

#ifndef XENITHIUM_SOURCE_DIR
#define XENITHIUM_SOURCE_DIR "."
#endif

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}
template <class F>
static bool throws(F &&f) {
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

// ---- stage split on the real config -----------------------------------------------------------------------------------------------------
static void test_split(const d::Config &c) {
  std::printf("-- split + kv dependencies (real config)\n");
  check(r::split_by_cost(std::vector<double>(40, 1.0), 3) == (std::vector<int>{0, 14, 27}), "40 equal layers over 3 stages = 14 / 13 / 13");
  std::vector<double> sk(40, 1.0);
  for (int i = 20; i < 40; ++i) sk[static_cast<size_t>(i)] = 2.0;
  check(r::split_by_cost(sk, 3) == (std::vector<int>{0, 20, 30}), "heavier back half: 20 / 10 / 10 (cost 20 each)");
  check(r::split_by_cost(std::vector<double>(6, 1.0), 3) == (std::vector<int>{0, 2, 4}), "6 layers over 3 stages = 2 / 2 / 2");
  check(r::split_by_cost(std::vector<double>(7, 1.0), 3) == (std::vector<int>{0, 3, 5}), "7 layers over 3 stages = 3 / 2 / 2");
  check(throws([] { r::split_by_cost(std::vector<double>(2, 1.0), 3); }), "fewer layers than stages refused");
  check(throws([] { r::split_by_cost(std::vector<double>{1, -1, 1}, 2); }), "non-positive cost refused");

  r::PipeOptions po;
  const r::StagePlan p = r::plan_stages(c, po);
  std::printf("%s", p.text().c_str());
  check(p.stages.size() == 3 && p.stages[0].first == 0 && p.stages[0].last == 14 && p.stages[1].last == 27 && p.stages[2].last == 40, "stages 0-13 / 14-26 / 27-39");
  check(p.stages[0].kv_owned == (std::vector<int>{2, 8}) && p.stages[1].kv_owned == (std::vector<int>{14, 20}) && p.stages[2].kv_owned.empty(), "kv owners: 2, 8 | 14, 20 | none");
  check(p.stages[0].kv_replica.empty() && p.stages[1].kv_replica.empty() && p.stages[2].kv_replica == std::vector<int>{20}, "the only replica is layer 20's cache on stage 3");
  check(p.carry.size() == 2 && p.carry[0].empty() && p.carry[1] == std::vector<int>{20}, "only the 1 -> 2 border carries rows (source 20)");
  check(p.stages[0].engram == std::vector<int>{1} && p.stages[1].engram == std::vector<int>{14} && p.stages[2].engram.empty(), "engram layers 1 | 14 | none");
  check(p.stages[0].has_embed && !p.stages[2].has_embed && p.stages[2].has_head && !p.stages[0].has_head, "embed on stage 0, head on stage 2");
  check(p.stages[1].cards == (std::vector<int>{2, 3}) && p.stage_of(20) == 1 && p.stage_of(39) == 2, "cards and stage_of");
  // a split at layer 13 would make stage 2's layers 14..19 hold layer 14 while stage 1 holds 8: still fine; a split at 9 puts layer 8's readers (9..13) on stage 2: replica 8
  r::PipeOptions po2;
  po2.first_layers = {0, 9, 27};
  const r::StagePlan p2 = r::plan_stages(c, po2);
  check(p2.stages[1].kv_replica == std::vector<int>{8} && p2.carry[0] == std::vector<int>{8} && p2.carry[1] == std::vector<int>{20}, "split at 9: layer 8's cache is replicated on stage 2 and carried 0 -> 1");
  // an explicit bad split is refused
  r::PipeOptions po3;
  po3.first_layers = {0, 14};
  check(throws([&] { r::plan_stages(c, po3); }), "first_layers with the wrong size refused");
  // reading a cache of a later stage
  check(throws([] { r::plan_stages(4, {-1, 3, -1, 3}, r::PipeOptions{2, 1, {}, {}}); }), "a layer that reads a source on a later stage is refused");
  // KV bytes per stage (bf16 and nvfp4)
  for (auto kv : {d::KvFormat::bf16, d::KvFormat::nvfp4}) {
    const r::StageKvSpec a = r::make_stage_kv_spec(c, p.stages[1], 1000000, kv), b = r::make_stage_kv_spec(c, p.stages[2], 1000000, kv);
    check(a.pools.size() == 2 && b.pools.size() == 1 && !b.pools[0].owner && b.pools[0].layer == 20, "kv spec pools of stage 2 / 3");
    std::printf("   kv %s ctx 1M per stage: stage 2 %.2f GiB, stage 3 %.2f GiB\n", kv == d::KvFormat::bf16 ? "bf16 " : "nvfp4", static_cast<double>(a.bytes_per_slot()) / r::kGiB,
                static_cast<double>(b.bytes_per_slot()) / r::kGiB);
  }
}

// ---- schedule + link --------------------------------------------------------------------------------------------------------------------
static void test_sched_link() {
  std::printf("-- schedule + link\n");
  const auto s = r::make_schedule(3, 5);
  check(r::schedule_ticks(3, 5) == 7 && s.size() == 15, "3 stages x 5 micros: 7 ticks, 15 items");
  bool busy = true, order = true;
  std::set<std::pair<int, int>> seen;
  for (const auto &a : s) {
    if (!seen.insert({a.tick, a.stage}).second) busy = false;
    if (a.tick != a.micro + a.stage) order = false;
  }
  check(busy, "no stage holds two micro-batches in one tick");
  check(order, "micro m reaches stage s at tick m + s");
  int full = 0;
  for (int t = 0; t < 7; ++t) {
    int n = 0;
    for (const auto &a : s) n += a.tick == t;
    full += n == 3;
  }
  check(full == 3, "all three stages busy in 3 of the 7 ticks (5 - 3 + 1)");

  r::HostAllocator host;
  r::StageLink l(host, 2, 4, 64);
  r::Packet &a = l.acquire();
  r::Packet &b = l.acquire();
  check(a.index != b.index, "two distinct packets");
  std::atomic<int> got{-1};
  std::thread t([&] { got = l.acquire().index; });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  check(got.load() == -1, "a third acquire blocks until a packet is released");
  a.rows = 2, a.job = 0;
  b.rows = 3, b.job = 1;
  l.submit(b);
  l.submit(a);
  r::Packet *x = l.take();
  check(x && x->job == 1, "FIFO by submit order");
  l.release(*x);
  t.join();
  check(got.load() == x->index, "the released packet wakes the waiter");
  r::Packet *y = l.take();
  check(y && y->job == 0, "second packet");
  l.close();
  check(l.take() == nullptr, "closed and empty gives nullptr");
  check(throws([&] { l.acquire(); }), "acquire after close throws");
  l.reset();
  check(!throws([&] { l.acquire(); }), "reset reopens the link");
  check(l.hidden_bytes() == (2 + 3) * 64u, "link counted the hidden bytes of the submitted packets");
}

// ---- slicing ---------------------------------------------------------------------------------------------------------------------------
static void test_slicing(r::ExpertFmt fmt) {
  std::printf("-- TP slicing of an expert (%s)\n", r::expert_fmt_name(fmt));
  m::Dims dm;
  dm.fmt = fmt;
  m::Net net(dm);
  const r::ExpertSlot F = r::ExpertSlot::make(dm.D, dm.inter, fmt);
  std::vector<uint8_t> full(static_cast<size_t>(F.bytes));
  net.full_expert(2, 5, full.data());
  m::Rng rng(5);
  std::vector<float> x(static_cast<size_t>(dm.D));
  for (float &v : x) v = rng.uni();
  const int K = dm.D / 128;
  for (int tp : {1, 2, 4}) {
    const int nc = dm.inter / tp;
    const r::ExpertSlot S = r::slice_slot(dm.D, dm.inter, tp, fmt);
    bool same = true;
    for (int rank = 0; rank < tp; ++rank) {
      std::vector<uint8_t> sl(static_cast<size_t>(S.bytes), 0xAB);
      r::slice_expert_slot(full.data(), dm.D, dm.inter, tp, rank, fmt, sl.data());
      const int c0 = rank * nc;
      auto gu = [&](const uint8_t *codes, const void *sc, int n, int col, int ks) {
        return fmt == r::ExpertFmt::int4 ? k::w4_col_groups(codes, static_cast<const uint16_t *>(sc), n, col, ks, 8, K, x.data(), 0) : k::xf4_col_groups(codes, static_cast<const uint8_t *>(sc), n, col, ks, 8, K, x.data(), 0);
      };
      const void *fsc = fmt == r::ExpertFmt::int4 ? static_cast<const void *>(full.data() + F.gu_scales) : static_cast<const void *>(full.data() + F.gu_s8);
      const void *ssc = fmt == r::ExpertFmt::int4 ? static_cast<const void *>(sl.data() + S.gu_scales) : static_cast<const void *>(sl.data() + S.gu_s8);
      std::vector<float> act(static_cast<size_t>(nc));
      for (int c = 0; c < nc; ++c) {
        float g0 = 0, u0 = 0, g1 = 0, u1 = 0;
        for (int ks = 0; ks < 8; ++ks) {
          g0 += gu(full.data() + F.gu_codes, fsc, 2 * dm.inter, c0 + c, ks), u0 += gu(full.data() + F.gu_codes, fsc, 2 * dm.inter, dm.inter + c0 + c, ks);
          g1 += gu(sl.data() + S.gu_codes, ssc, 2 * nc, c, ks), u1 += gu(sl.data() + S.gu_codes, ssc, 2 * nc, nc + c, ks);
        }
        if (std::memcmp(&g0, &g1, 4) || std::memcmp(&u0, &u1, 4)) same = false;
        act[static_cast<size_t>(c)] = k::swiglu_clamped(g0, u0, 10.f, 1.f);
      }
      for (int dd = 0; dd < dm.D; ++dd) {  // the down partial of the unsliced expert over k groups [c0 / 128, ...) vs the slice (all groups)
        float a0, a1;
        if (fmt == r::ExpertFmt::int4) {
          a0 = k::w4_col_groups(full.data() + F.dn_codes, reinterpret_cast<const uint16_t *>(full.data() + F.dn_scales), dm.D, dd, c0 / 128, 1, (c0 + nc) / 128, act.data(), c0 / 128);
          a1 = k::w4_col_groups(sl.data() + S.dn_codes, reinterpret_cast<const uint16_t *>(sl.data() + S.dn_scales), dm.D, dd, 0, 1, nc / 128, act.data(), 0);
        } else {
          a0 = k::xf4_col_groups(full.data() + F.dn_codes, full.data() + F.dn_s8, dm.D, dd, c0 / 128, 1, (c0 + nc) / 128, act.data(), c0 / 128);
          a1 = k::xf4_col_groups(sl.data() + S.dn_codes, sl.data() + S.dn_s8, dm.D, dd, 0, 1, nc / 128, act.data(), 0);
        }
        if (std::memcmp(&a0, &a1, 4)) same = false;
      }
    }
    check(same, std::string("tp ") + std::to_string(tp) + ": every slice's gate/up/down result equals the c0/nc slice of the unsliced expert, bit for bit");
    if (tp == 1) {
      std::vector<uint8_t> sl(static_cast<size_t>(S.bytes));
      r::slice_expert_slot(full.data(), dm.D, dm.inter, 1, 0, fmt, sl.data());
      check(S.bytes == F.bytes && std::memcmp(sl.data(), full.data(), sl.size()) == 0, "tp 1 slice == the full slot");
    }
  }
  check(throws([&] { std::vector<uint8_t> o(1 << 20); r::slice_expert_slot(full.data(), dm.D, dm.inter, 8, 0, fmt, o.data()); }), "a slice that is not a multiple of 128 is refused");
  check(throws([&] { r::slice_slot(dm.D, dm.inter, 3, fmt); }), "tp that does not divide inter refused");
  // the real shape: 2304 / 2 = 1152 = 9 groups (legal); / 4 = 576 = 4.5 groups (illegal)
  check(r::slice_slot(5120, 2304, 2, fmt).bytes * 2 >= r::ExpertSlot::make(5120, 2304, fmt).bytes - 1024, "real shape tp 2: slice bytes = half the slot");
  check(throws([&] { r::slice_slot(5120, 2304, 4, fmt); }) == false, "slice_slot itself is arithmetic only (576 per slice) ...");
  check(throws([&] { std::vector<uint8_t> o(1), f(1); r::slice_expert_slot(f.data(), 5120, 2304, 4, 0, fmt, o.data()); }), "... slice_expert_slot refuses tp 4 (576 is not a multiple of 128)");
}

// ---- cache semantics --------------------------------------------------------------------------------------------------------------------
static void test_cache(r::ExpertFmt fmt) {
  std::printf("-- expert pool + hot cache (%s)\n", r::expert_fmt_name(fmt));
  m::Dims dm;
  dm.fmt = fmt;
  m::Net net(dm);
  const int E = 10;
  r::HostAllocator host, card_raw;
  r::BudgetAllocator card(card_raw, 64u << 20);
  r::PoolOptions po;
  po.hidden = dm.D, po.inter = dm.inter, po.tp = 2, po.fmt = fmt, po.threads = 3, po.blob_bytes = 3 * static_cast<int64_t>(r::slice_slot(dm.D, dm.inter, 2, fmt).bytes);  // 3 slots per blob
  r::SlicingSource src(dm.D, dm.inter, 2, fmt, [&](int l, int e, uint8_t *o) { net.full_expert(l, e, o); });
  const std::set<r::ExpertKey> pins = {{0, 0}, {0, 1}, {1, 2}};
  r::ExpertPool pool(host, po);
  for (int l : {0, 1}) pool.add_layer(l, E, src, [&](int e) { return !pins.count({l, e}); });
  check(pool.pooled(0) == 8 && pool.pooled(1) == 9 && pool.pooled_total() == 17, "pool holds the cold experts only (8 + 9)");
  check(!pool.has(0, 0) && pool.has(0, 2) && !pool.has(1, 2) && !pool.has(2, 0) && !pool.has(0, E), "has(): pinned experts are not pooled");
  check(pool.bytes() == 17 * 2 * pool.slice().bytes, "pool bytes = cold experts x ranks x slice");
  check(throws([&] { pool.add_layer(0, E, src); }), "a layer added twice is refused");
  // content of a pooled slot = the source's slice
  {
    std::vector<uint8_t> ref(static_cast<size_t>(pool.slice().bytes));
    bool ok = true;
    for (int rank = 0; rank < 2; ++rank)
      for (int e : {3, 5, 9}) {
        std::fill(ref.begin(), ref.end(), 0);
        src.fill_slice(1, e, rank, ref.data());
        ok = ok && std::memcmp(pool.slot(1, e, rank), ref.data(), ref.size()) == 0;
      }
    check(ok, "pooled slots (several blobs, both ranks) equal the source slices");
  }
  r::CacheOptions co;
  co.rank = 1;
  co.slots = 6;
  r::HotCache cache(card, pool, {0, 1}, co);
  cache.pin(src, {{0, 0}, {0, 1}, {1, 2}});
  check(cache.pinned_count() == 3 && cache.resident(0, 0) && cache.pinned(1, 2) && cache.slab_bytes() == 6 * cache.slot_bytes(), "3 pinned experts resident, slab = 6 slots");
  check(throws([&] { cache.pin(src, {{0, 5}, {0, 6}, {0, 7}, {1, 5}}); }) && cache.pinned_count() == 3 && !cache.resident(0, 5), "pinning past the free slots is refused, and loads nothing");
  {
    r::CacheOptions c2 = co;
    c2.slots = 6;
    r::HotCache c3(card, pool, {0, 1}, c2);  // pinned experts never loaded: a pick of one is an error, not a silent wrong read
    const int pk[1] = {0};
    check(throws([&] { c3.prepare(0, pk, 1); }), "a pick that is neither resident nor pooled throws");
  }
  auto S = [&](int layer, std::vector<int> p) { return cache.prepare(layer, p.data(), static_cast<int>(p.size())); };
  r::FetchStats s1 = S(0, {0, 1, 5});
  check(s1.hits == 2 && s1.misses == 1 && s1.evictions == 0 && s1.in_place == 0 && s1.fetched_bytes == cache.slot_bytes(), "step 1: 2 pinned hits, 1 fetch, nothing evicted");
  cache.check_invariants();
  S(0, {6, 7});
  r::FetchStats s3 = S(0, {8});
  check(s3.misses == 1 && s3.evictions == 1 && !cache.resident(0, 5) && cache.resident(0, 8) && cache.resident(0, 6) && cache.resident(0, 7), "step 3: the least recently used (0,5) goes");
  check(cache.slot_ptr(0, 5) == pool.slot(0, 5, 1), "an evicted expert's table entry points back at its pooled copy");
  cache.check_invariants();
  r::FetchStats s4 = S(1, {3, 4, 9, 2});
  check(s4.hits == 1 && s4.misses == 3 && s4.evictions == 3 && s4.fetched_bytes == 3 * cache.slot_bytes() && cache.resident(1, 3) && cache.resident(1, 9), "step 4 (layer 1): pinned hit + 3 fetches evict the 3 oldest");
  check(cache.pinned(0, 0) && cache.pinned(0, 1) && cache.resident(1, 2), "pinned experts are never evicted");
  cache.check_invariants();
  r::FetchStats s5 = S(0, {2, 3, 4, 5, 6, 7, 8, 9, 9, -1, 2});
  check(s5.hits == 0 && s5.misses == 8 && s5.evictions == 3 && s5.in_place == 5 && s5.fetched_bytes == 3 * cache.slot_bytes(), "step 5: 8 unique misses, only 3 slots can be freed: 3 fetched, 5 read in place");
  {
    int slab = 0, inplace = 0;
    for (int e = 2; e <= 9; ++e) {
      if (cache.resident(0, e)) {
        ++slab;
        check(cache.slab_contains(cache.table(0).gu_codes[e]), "resident expert's table entry is in the slab");
      } else {
        ++inplace;
        check(cache.table(0).gu_codes[e] == pool.slot(0, e, 1), "in-place expert's table entry is its pooled copy");
      }
    }
    check(slab == 3 && inplace == 5, "3 on the card, 5 in place");
  }
  cache.check_invariants();
  // integrity: every resident slot == the source slice
  {
    bool ok = true;
    std::vector<uint8_t> ref(static_cast<size_t>(cache.slot_bytes()));
    for (int l : {0, 1})
      for (int e = 0; e < E; ++e)
        if (cache.resident(l, e)) {
          std::fill(ref.begin(), ref.end(), 0);
          src.fill_slice(l, e, 1, ref.data());
          ok = ok && std::memcmp(cache.slot_ptr(l, e), ref.data(), ref.size()) == 0;
        }
    check(ok, "every resident slot is byte-identical to the source's slice of that expert and rank");
  }
  const r::FetchStats tot = cache.stats();
  check(tot.calls == 5 && tot.pinned_loads == 3 && tot.fetched_bytes == (1 + 2 + 1 + 3 + 3) * cache.slot_bytes(), "totals: 5 calls, 3 pinned loads, 10 slots fetched");
  const int pk2[4] = {-1, 3, 3, -1};
  const r::FetchStats d2 = cache.prepare(0, pk2, 4);
  check(d2.hits + d2.misses == 1, "duplicates and negative ids count once / not at all");
  check(throws([&] { const int bad[1] = {E}; cache.prepare(0, bad, 1); }) && throws([&] { const int one[1] = {0}; cache.prepare(7, one, 1); }), "pick outside the layer / unknown layer throws");
  // the pointer tables live in the card allocator (accounted)
  check(card.live() >= static_cast<uint64_t>(cache.slab_bytes()), "card allocator accounts the slab and tables");
  // select_hot
  const auto hot = r::select_hot({0, 1}, {{1, 5, 5, 0}, {5, 9, 0}}, 4);
  check(hot.size() == 4 && hot[0] == (r::ExpertKey{1, 1}) && hot[1] == (r::ExpertKey{0, 1}) && hot[2] == (r::ExpertKey{0, 2}) && hot[3] == (r::ExpertKey{1, 0}), "select_hot: by score, ties lower layer then lower expert");
}

// ---- end to end ------------------------------------------------------------------------------------------------------------------------
struct RigCfg {
  int stages = 3, tp = 2;
  int pinned = 0;  // pinned hot experts per stage (-1: all of them)
  int lru = 4;
  r::ExpertFmt fmt = r::ExpertFmt::int4;
  int kv_slots = 3, packets = 3;
  int flip_stage = -1;  // fault injection: this stage's uploads get a flipped bit
};
struct FlipTransport final : r::HostTransport {
  void h2d(void *dv, const void *h, size_t n) override {
    r::HostTransport::h2d(dv, h, n);
    static_cast<uint8_t *>(dv)[n / 2] ^= 0x40;
  }
};
struct Rig {
  RigCfg rc;
  m::Dims dm;
  r::HostAllocator host;
  std::vector<std::unique_ptr<r::HostAllocator>> raw;
  std::vector<std::unique_ptr<r::BudgetAllocator>> cards;
  std::unique_ptr<m::Net> net;
  std::unique_ptr<r::SlicingSource> src;
  std::unique_ptr<r::ExpertPool> pool;
  r::StagePlan plan;
  std::unique_ptr<m::MiniModel> model;
  std::vector<std::unique_ptr<r::HostTransport>> tr;
  std::unique_ptr<r::Pipeline> pipe;
  int64_t slots_per_card = 0;

  explicit Rig(const RigCfg &cfg) : rc(cfg) {
    dm.fmt = rc.fmt;
    net = std::make_unique<m::Net>(dm);
    r::PipeOptions po;
    po.stages = rc.stages, po.tp = rc.tp;
    plan = r::plan_stages(dm.L, net->kv_from, po);
    const int NC = rc.stages * rc.tp;
    for (int i = 0; i < NC; ++i) {
      raw.push_back(std::make_unique<r::HostAllocator>());
      cards.push_back(std::make_unique<r::BudgetAllocator>(*raw.back(), 1ull << 30));
    }
    r::PoolOptions pp;
    pp.hidden = dm.D, pp.inter = dm.inter, pp.tp = rc.tp, pp.fmt = rc.fmt, pp.threads = 4, pp.blob_bytes = 8 << 20;
    src = std::make_unique<r::SlicingSource>(dm.D, dm.inter, rc.tp, rc.fmt, [this](int l, int e, uint8_t *o) { net->full_expert(l, e, o); });
    pool = std::make_unique<r::ExpertPool>(host, pp);
    model = std::make_unique<m::MiniModel>(*net, rc.tp);
    std::vector<std::vector<r::ExpertKey>> keys(plan.stages.size());
    for (size_t s = 0; s < plan.stages.size(); ++s) {
      const auto &layers = plan.stages[s].layers;
      std::vector<std::vector<float>> score;
      for (int l : layers) {
        std::vector<float> sc(static_cast<size_t>(dm.E));
        for (int e = 0; e < dm.E; ++e) sc[static_cast<size_t>(e)] = static_cast<float>(m::Rng(static_cast<uint64_t>(l) * 131 + static_cast<uint64_t>(e)).next() % 1000);
        score.push_back(sc);
      }
      const int64_t want = rc.pinned < 0 ? static_cast<int64_t>(layers.size()) * dm.E : rc.pinned;
      keys[s] = r::select_hot(layers, score, want);
      const std::set<r::ExpertKey> pins(keys[s].begin(), keys[s].end());
      for (int l : layers) pool->add_layer(l, dm.E, *src, [&, l](int e) { return !pins.count({l, e}); });
    }
    std::vector<std::unique_ptr<r::Stage>> stages;
    for (size_t s = 0; s < plan.stages.size(); ++s) {
      r::StageOptions so;
      so.tp = rc.tp, so.max_rows = 16, so.token_bytes = static_cast<int64_t>(dm.S) * dm.D * 2, so.kv_slots = rc.kv_slots;
      so.cache_slots = static_cast<int64_t>(keys[s].size()) + rc.lru;
      slots_per_card = so.cache_slots;
      std::vector<r::DeviceAllocator *> al;
      for (int c : plan.stages[s].cards) al.push_back(cards[static_cast<size_t>(c)].get());
      stages.push_back(std::make_unique<r::Stage>(plan.stages[s], so, *pool, al, model->kv_spec(plan.stages[s])));
      for (int rk = 0; rk < rc.tp; ++rk) stages.back()->card(rk).cache->pin(*src, keys[s]);
    }
    std::vector<r::Transport *> trp;
    for (size_t s = 0; s < plan.stages.size(); ++s) {
      if (static_cast<int>(s) == rc.flip_stage) tr.push_back(std::make_unique<FlipTransport>());
      else tr.push_back(std::make_unique<r::HostTransport>());
      trp.push_back(tr.back().get());
    }
    r::PipelineOptions po2;
    po2.max_rows = 16, po2.packets = rc.packets;
    pipe = std::make_unique<r::Pipeline>(plan, std::move(stages), *model, trp, host, po2);
  }
};

struct Trace {
  std::vector<std::vector<float>> logits;  // after each call
  std::vector<int> toks;                   // greedy token after each call
};
static int argmax(const std::vector<float> &v) {
  int b = 0;
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i] > v[static_cast<size_t>(b)]) b = static_cast<int>(i);
  return b;
}
static bool same_bits(const std::vector<float> &a, const std::vector<float> &b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

// prompt in chunks of `chunk` tokens (0 = one call), then `steps` greedy decode steps (or the forced tokens)
static Trace run_seq(Rig &rig, int slot, const std::vector<int> &prompt, int chunk, int steps, const std::vector<int> *forced = nullptr) {
  Trace tr;
  int64_t pos = 0;
  int jid = 0;
  size_t i = 0;
  while (i < prompt.size()) {
    const size_t n = chunk > 0 ? std::min<size_t>(static_cast<size_t>(chunk), prompt.size() - i) : prompt.size() - i;
    r::Job j;
    j.slot = slot, j.pos0 = pos;
    j.ids.assign(prompt.begin() + static_cast<long>(i), prompt.begin() + static_cast<long>(i + n));
    const r::JobResult res = rig.pipe->run(j, jid++);
    pos += static_cast<int64_t>(n), i += n;
    tr.logits.push_back(res.logits), tr.toks.push_back(argmax(res.logits));
  }
  for (int s = 0; s < steps; ++s) {
    r::Job j;
    j.slot = slot, j.pos0 = pos;
    j.ids = {forced ? (*forced)[static_cast<size_t>(s)] : tr.toks.back()};
    const r::JobResult res = rig.pipe->run(j, jid++);
    ++pos;
    tr.logits.push_back(res.logits), tr.toks.push_back(argmax(res.logits));
  }
  return tr;
}
static bool traces_equal(const Trace &a, const Trace &b, std::string *why = nullptr) {
  if (a.logits.size() != b.logits.size()) return false;
  for (size_t i = 0; i < a.logits.size(); ++i)
    if (!same_bits(a.logits[i], b.logits[i]) || a.toks[i] != b.toks[i]) {
      if (why) *why = "call " + std::to_string(i);
      return false;
    }
  return true;
}

static std::vector<int> prompt_of(int seed, int n) {
  m::Rng rg(static_cast<uint64_t>(seed));
  std::vector<int> p;
  for (int i = 0; i < n; ++i) p.push_back(static_cast<int>(rg.next() % 96));
  return p;
}

static void report(const char *name, Rig &rig) {
  const r::FetchStats f = rig.pipe->fetch_total();
  uint64_t d2h = 0, h2d = 0;
  for (auto &t : rig.tr) d2h += t->d2h_bytes, h2d += t->h2d_bytes;
  std::printf("   %-34s experts: hits %lld misses %lld (in place %lld) evictions %lld, fetched %.2f MB; hand-off %.1f KiB (d2h %.1f, h2d %.1f); slab reads %lld, in-place reads %lld\n", name, static_cast<long long>(f.hits),
              static_cast<long long>(f.misses), static_cast<long long>(f.in_place), static_cast<long long>(f.evictions), static_cast<double>(f.fetched_bytes) / 1e6,
              static_cast<double>(rig.pipe->handoff_bytes()) / 1024, static_cast<double>(d2h) / 1024, static_cast<double>(h2d) / 1024, static_cast<long long>(rig.model->ctr.slab_reads.load()),
              static_cast<long long>(rig.model->ctr.pool_reads.load()));
}

// ---- the in-place switch (GAP-PLAN row 6b): forbid_in_place / DS41_FORBID_IN_PLACE -------------------------------------------------------------------------
// What the job promises, and what these checks pin. All of it is host-only: this file opens no device and runs no SYCL, so every line below proves the
// algorithm on the host and none of it is proven on a card.
//   OFF  the old counts are unchanged, the in-place one included. That counter is `++st.in_place` in HotCache::prepare - expert_pool.cpp:368, inside the
//        block :366-370 of the tree before this job - reached only when take_slot() found no slot to free.
//   ON   a miss for which no slot can be freed raises InPlaceForbidden AT that point (same call, same expert), naming layer, expert and free slots, and
//        adds nothing to the stats. The runner maps it to exit code 4 (tools/ds41_m2/README.md:17, "exit 4 if too small").
//   ON with room to spare  nothing is raised and every counter, every residency flag and every table entry is identical to the OFF run.
// The last block of each pair is the mutation: delete the guard (the option stops doing anything) or flip the library default to ON (the OFF path stops
// being the old path) and a check below fails, so a silent no-op implementation cannot pass this gate.

// The exit-code mapping, factored out of main() so the gate can test it in process instead of only by watching a shell exit code. 4 is the runner
// family's "no room, stop": 0 ok, 1 a check failed, 2 usage, 3 refused, 4 no room, 5 a crash.
static int in_place_exit_code() { return 4; }
static int final_code(int rc, int fail) { return rc ? rc : (fail ? 1 : 0); }

namespace {

// DS41_FORBID_IN_PLACE is process-wide (pipeline_mini.hpp reads it), so every rig that must see one side says so explicitly, and the guard puts the
// environment back however the block ends: a check that throws must not leak "1" into the next rig.
struct EnvSwitch {
  std::string had;
  bool had_it = false;
  EnvSwitch() {
    if (const char *e = std::getenv("DS41_FORBID_IN_PLACE")) {
      had = e;
      had_it = true;
    }
  }
  ~EnvSwitch() {
    if (had_it) ::setenv("DS41_FORBID_IN_PLACE", had.c_str(), 1);
    else ::unsetenv("DS41_FORBID_IN_PLACE");
  }
  static void on() { ::setenv("DS41_FORBID_IN_PLACE", "1", 1); }
  static void value(const char *v) { ::setenv("DS41_FORBID_IN_PLACE", v, 1); }
  static void off() { ::unsetenv("DS41_FORBID_IN_PLACE"); }
};

// The small rig of the direct-cache checks: 2 layers x 10 experts, 3 of them pinned (never evicted), one cache of `slots` slots - the shape test_cache
// uses, small enough that a few picks are more than the slab holds. `forbid` is the option under test; the environment plays no part here.
struct ForbidFx {
  m::Dims dm;
  int E = 10;
  std::set<r::ExpertKey> pins{{0, 0}, {0, 1}, {1, 2}};
  std::unique_ptr<m::Net> net;
  std::unique_ptr<r::SlicingSource> src;
  std::unique_ptr<r::ExpertPool> pool;
  r::HostAllocator host, card_raw;
  std::unique_ptr<r::BudgetAllocator> card;
  std::unique_ptr<r::HotCache> cache;
};
static std::unique_ptr<ForbidFx> forbid_fx(r::ExpertFmt fmt, int64_t slots, bool forbid) {
  auto fx = std::make_unique<ForbidFx>();
  fx->dm.fmt = fmt;
  fx->net = std::make_unique<m::Net>(fx->dm);
  m::Net *net = fx->net.get();
  r::PoolOptions po;
  po.hidden = fx->dm.D, po.inter = fx->dm.inter, po.tp = 2, po.fmt = fmt, po.threads = 3;
  po.blob_bytes = 3 * static_cast<int64_t>(r::slice_slot(fx->dm.D, fx->dm.inter, 2, fmt).bytes);
  fx->src = std::make_unique<r::SlicingSource>(fx->dm.D, fx->dm.inter, 2, fmt, [net](int l, int e, uint8_t *o) { net->full_expert(l, e, o); });
  fx->pool = std::make_unique<r::ExpertPool>(fx->host, po);
  for (int l : {0, 1}) fx->pool->add_layer(l, fx->E, *fx->src, [f = fx.get(), l](int e) { return !f->pins.count(r::ExpertKey{l, e}); });
  fx->card = std::make_unique<r::BudgetAllocator>(fx->card_raw, 64u << 20);
  r::CacheOptions co;
  co.rank = 1, co.slots = slots, co.forbid_in_place = forbid;
  fx->cache = std::make_unique<r::HotCache>(*fx->card, *fx->pool, std::vector<int>{0, 1}, co);
  fx->cache->pin(*fx->src, std::vector<r::ExpertKey>(fx->pins.begin(), fx->pins.end()));
  return fx;
}
static r::FetchStats fx_prepare(ForbidFx &fx, int layer, std::vector<int> picks) {
  return fx.cache->prepare(layer, picks.data(), static_cast<int>(picks.size()));
}
}  // namespace

static void test_forbid_in_place() {
  std::printf("-- forbid_in_place: the switch that forbids in-place host reads (row 6b, host only)\n");
  const r::ExpertFmt fmt = r::ExpertFmt::int4;

  // 1. the option, its default, and the counter it replaces -----------------------------------------------------------
  check(!r::CacheOptions{}.forbid_in_place, "library default OFF: CacheOptions{} carries forbid_in_place == false (MUTATION: a default flipped to ON fails here)");
  int first_in_place = -1;
  {
    auto fx = forbid_fx(fmt, 4, false);
    check(!fx->cache->forbid_in_place() && fx->cache->slots() == 4, "a cache built without the option reports forbid_in_place() == false and 4 slots");
    check(fx->cache->free_slots() == 1, "free_slots() == 1 of 4 once the 3 pinned experts are loaded (the slots that hold no expert)");
    const r::FetchStats a = fx_prepare(*fx, 0, {2});
    check(a.misses == 1 && a.evictions == 0 && a.in_place == 0 && a.fetched_bytes == fx->cache->slot_bytes() && fx->cache->free_slots() == 0,
          "OFF step 1: the single free slot takes the miss, nothing evicted, nothing in place");
    const r::FetchStats b = fx_prepare(*fx, 0, {3, 4, 5});
    for (int e : {3, 4, 5})
      if (!fx->cache->resident(0, e)) {
        first_in_place = e;
        break;
      }
    check(b.misses == 3 && b.evictions == 1 && b.in_place == 2 && b.fetched_bytes == fx->cache->slot_bytes(),
          "OFF step 2: 3 misses, 1 eviction, 2 read in place - the old count of expert_pool.cpp:368 is unchanged with the option OFF");
    check(first_in_place == 4, "OFF step 2: the first pick no slot could be freed for is expert 4, the one the ON run must name");
    check(fx->cache->table(0).gu_codes[4] == fx->pool->slot(0, 4, 1) && fx->cache->table(0).gu_codes[5] == fx->pool->slot(0, 5, 1) &&
              !fx->cache->slab_contains(fx->cache->table(0).gu_codes[4]),
          "OFF: an in-place expert's table entry is still its pooled host copy, outside the slab (the old path is untouched)");
    fx->cache->check_invariants();
    const r::FetchStats t = fx->cache->stats();
    check(t.calls == 2 && t.misses == 4 && t.in_place == 2 && t.evictions == 1, "OFF: the totals fold the in-place count (2 calls, 4 misses, 1 eviction, 2 in place)");
  }

  // 2. ON with a pool too small: the typed error, at the old counting point, with nothing added to the stats ----------
  {
    auto fx = forbid_fx(fmt, 4, true);
    check(fx->cache->forbid_in_place(), "a cache built with the option ON reports forbid_in_place() == true");
    const r::FetchStats a = fx_prepare(*fx, 0, {2});
    check(a.misses == 1 && a.in_place == 0 && a.fetched_bytes == fx->cache->slot_bytes(), "ON step 1: a miss that CAN be freed is still fetched - the switch only replaces the in-place read");
    bool threw = false;
    int lay = -1, exp = -1;
    int64_t fr = -1, sl = -1;
    std::string msg;
    try {
      fx_prepare(*fx, 0, {3, 4, 5});
    } catch (const r::InPlaceForbidden &e) {
      threw = true;
      lay = e.layer(), exp = e.expert(), fr = e.free_slots(), sl = e.slots(), msg = e.what();
    }
    check(threw, "ON step 2: a miss for which no slot can be freed raises InPlaceForbidden instead of being served in place");
    check(lay == 0, "the error carries the layer (0)");
    check(exp == first_in_place && first_in_place == 4,
          "the error carries the expert (4) that the OFF run counted in place at expert_pool.cpp:368 - same call, same expert, so the throw is exactly at the old counting point");
    check(fr == 0 && sl == 4, "the error carries the free slots (0) and the slab size (4)");
    check(msg.find("forbid_in_place") != std::string::npos && msg.find("layer 0") != std::string::npos, "the message names the switch and the layer: " + msg);
    check(msg.find("expert 4") != std::string::npos, "the message names the expert");
    check(msg.find("0 free slots of 4") != std::string::npos && msg.find("in-place host read forbidden") != std::string::npos,
          "the message names the free slots of the slab and states that the in-place read is forbidden");
    const r::FetchStats t = fx->cache->stats();
    check(t.calls == 1 && t.misses == 1 && t.in_place == 0 && t.fetched_bytes == fx->cache->slot_bytes(),
          "the call that threw added nothing to stats(): no partial miss, and in_place stays 0 for the whole run");
    fx->cache->check_invariants();
    check(fx->cache->resident(0, 3) && !fx->cache->resident(0, 4) && !fx->cache->resident(0, 5) && fx->cache->table(0).gu_codes[4] == fx->pool->slot(0, 4, 1),
          "after the throw the cache is consistent: expert 3 was fetched, 4 and 5 were not loaded and still point at their pooled copies");
    // MUTATION 1 - the guard deleted, i.e. the option ignored. Identical fixture and identical sequence with the option OFF must count the two
    // experts in place again; without the guard the ON run above would look exactly like this and `threw` would be false.
    auto mut = forbid_fx(fmt, 4, false);
    fx_prepare(*mut, 0, {2});
    const r::FetchStats mb = fx_prepare(*mut, 0, {3, 4, 5});
    check(mb.in_place == 2 && mb.misses == 3 && mb.evictions == 1 && fx->cache->forbid_in_place(),
          "MUTATION caught (guard removed / option ignored): the identical fixture and sequence with the option OFF count 2 in place (3 misses, 1 eviction) while the ON cache threw");
    mut->cache->set_forbid_in_place(true);
    bool re_exp = false;
    try {
      fx_prepare(*mut, 0, {6, 7, 8});
    } catch (const r::InPlaceForbidden &e) {
      re_exp = e.expert() == 7;
    }
    check(re_exp, "the setter flips both ways on one cache: OFF counted 2 in place, ON again throws - at expert 7, the next pick no slot could be freed for");
    // the same error through its base class: a plain runtime_error handler (what every existing catch site in the tree uses) still catches it
    auto base = forbid_fx(fmt, 4, true);
    fx_prepare(*base, 0, {2});
    bool as_base = false;
    std::string base_msg;
    try {
      fx_prepare(*base, 0, {3, 4, 5});
    } catch (const std::runtime_error &e) {
      as_base = true;
      base_msg = e.what();
    }
    check(as_base && base_msg == msg, "InPlaceForbidden is a std::runtime_error: a plain runtime_error handler catches it and sees the same message");
  }

  // 3. ON with enough free slots: nothing raised, and nothing changed -------------------------------------------------
  {
    auto off = forbid_fx(fmt, 8, false);
    auto on = forbid_fx(fmt, 8, true);
    const std::vector<std::vector<int>> seq{{2}, {3, 4, 5}, {6, 7, 8, 9}};
    std::vector<r::FetchStats> o, n;
    bool threw = false;
    for (const std::vector<int> &picks : seq) {
      o.push_back(fx_prepare(*off, 0, picks));
      r::FetchStats s;
      try {
        s = fx_prepare(*on, 0, picks);
      } catch (const r::InPlaceForbidden &) {
        threw = true;
      }
      n.push_back(s);
    }
    check(!threw, "ON with 8 slots (3 pinned + 5 free): nothing is raised over the same 3 calls");
    bool same = true;
    for (size_t i = 0; i < o.size(); ++i)
      same = same && o[i].hits == n[i].hits && o[i].misses == n[i].misses && o[i].evictions == n[i].evictions && o[i].in_place == n[i].in_place &&
             o[i].fetched_bytes == n[i].fetched_bytes && o[i].calls == n[i].calls && o[i].pinned_loads == n[i].pinned_loads;
    check(same, "ON with room to spare: all seven counters of every one of the 3 calls are identical to the OFF run");
    const r::FetchStats ot = off->cache->stats(), nt = on->cache->stats();
    check(ot.misses > 0 && ot.evictions > 0 && ot.fetched_bytes > 0 && ot.in_place == 0 && nt.in_place == 0,
          "the comparison is a real run, not a trivial one: misses, evictions and fetched bytes > 0 and in_place == 0 in both");
    // two fixtures, two pools: compare the SHAPE of the pointer table (slab address when resident, this pool's own copy when not), not the addresses
    bool same_res = true, same_tbl = true;
    for (int l : {0, 1})
      for (int e = 0; e < 10; ++e) same_res = same_res && off->cache->resident(l, e) == on->cache->resident(l, e);
    for (int e = 0; e < 10; ++e) {
      const bool ro = off->cache->resident(0, e);
      const uint8_t *po = off->cache->table(0).gu_codes[e], *pn = on->cache->table(0).gu_codes[e];
      same_tbl = same_tbl && ro == on->cache->resident(0, e) &&
                 (ro ? off->cache->slab_contains(po) && on->cache->slab_contains(pn) : po == off->pool->slot(0, e, 1) && pn == on->pool->slot(0, e, 1));
    }
    check(same_res && same_tbl,
          "ON with room to spare: the same experts end up on the card, and every entry of layer 0's pointer table is a slab address when resident and its own pooled host copy when not");
    check(off->cache->free_slots() == on->cache->free_slots() && off->cache->free_slots() == 0, "and both leave the slab equally full (0 free slots)");
    off->cache->check_invariants(), on->cache->check_invariants();
    check(true, "both caches pass check_invariants() after the ON run (no half-loaded slot, no stale table entry)");
  }

  // 4. the environment wiring (sub-3) and the appliers --------------------------------------------------------------
  {
    EnvSwitch g;
    EnvSwitch::off();
    check(!m::env_forbid_in_place(), "env absent: OFF, the library default and the old path");
    EnvSwitch::value("0");
    check(!m::env_forbid_in_place(), "DS41_FORBID_IN_PLACE=0: OFF");
    EnvSwitch::value("");
    check(!m::env_forbid_in_place(), "DS41_FORBID_IN_PLACE= (empty): OFF, not an error");
    EnvSwitch::value("1");
    check(m::env_forbid_in_place(), "DS41_FORBID_IN_PLACE=1: ON");
    EnvSwitch::value("yes");
    check(m::env_forbid_in_place(), "DS41_FORBID_IN_PLACE=yes: ON");
    EnvSwitch::value("YES");
    check(m::env_forbid_in_place(), "DS41_FORBID_IN_PLACE=YES: ON, case insensitive");
    for (const char *bad : {"off", "2", "on", "true"}) {
      EnvSwitch::value(bad);
      bool t = false;
      try {
        m::env_forbid_in_place();
      } catch (const std::invalid_argument &) {
        t = true;
      }
      check(t, std::string("DS41_FORBID_IN_PLACE=") + bad + ": an error, not a silent OFF (a typo must not turn the first-card rule off)");
    }
    EnvSwitch::on();
    r::CacheOptions co;
    m::apply_forbid_in_place(co);
    check(co.forbid_in_place, "apply_forbid_in_place(CacheOptions&) with the env on turns the option on");
    EnvSwitch::off();
    r::CacheOptions co2;
    m::apply_forbid_in_place(co2);
    check(!co2.forbid_in_place, "and with the env absent it leaves the library default OFF");
    EnvSwitch::on();
    auto fx = forbid_fx(fmt, 4, false);
    check(!fx->cache->forbid_in_place(), "a cache built by hand before the switch is applied starts OFF, whatever the env says");
    m::apply_forbid_in_place(*fx->cache);
    check(fx->cache->forbid_in_place(), "apply_forbid_in_place(HotCache&) turns an existing cache on - the runner's late-wiring path (BASELINE 4.1)");
  }

  // 5. the same switch through the mini pipeline, read from the environment (sub-3's path) ----------------------------
  {
    const std::vector<int> prompt = prompt_of(11, 9);
    const int steps = 12;
    RigCfg ref_c, thr_c, big_c;
    ref_c.stages = 1, ref_c.tp = 2, ref_c.pinned = -1, ref_c.lru = 1, ref_c.fmt = fmt;
    thr_c.stages = 3, thr_c.tp = 2, thr_c.pinned = 0, thr_c.lru = 4, thr_c.fmt = fmt;
    big_c = thr_c, big_c.pinned = 40, big_c.lru = 16;
    Trace ref_off, thr_off, big_off;
    r::FetchStats ref_f, thr_f, big_f;
    int64_t thr_off_pool_reads = -1;
    {
      EnvSwitch g;
      EnvSwitch::off();
      Rig a(ref_c);
      ref_off = run_seq(a, 0, prompt, 0, steps), ref_f = a.pipe->fetch_total();
      Rig b(thr_c);
      thr_off = run_seq(b, 0, prompt, 0, steps), thr_f = b.pipe->fetch_total();
      thr_off_pool_reads = b.model->ctr.pool_reads.load();
      Rig c(big_c);
      big_off = run_seq(c, 0, prompt, 0, steps), big_f = c.pipe->fetch_total();
    }
    check(thr_f.in_place > 0 && big_f.in_place == 0 && ref_f.in_place == 0,
          "OFF through the pipeline: the thrash rig counts in-place reads (" + std::to_string(static_cast<long long>(thr_f.in_place)) + "), the 40-pinned and the all-hot rigs count none");
    {
      EnvSwitch g;
      EnvSwitch::on();
      Rig hot(ref_c);
      bool threw = false;
      Trace T;
      try {
        T = run_seq(hot, 0, prompt, 0, steps);
      } catch (const r::InPlaceForbidden &) {
        threw = true;
      }
      check(!threw, "ON + every expert hot (1 stage, all pinned): nothing is raised through the mini pipeline");
      std::string why;
      check(traces_equal(ref_off, T, &why), "ON + every hot: the prefill and 12 decode logits are bit-identical to the OFF run " + why);
      const r::FetchStats f = hot.pipe->fetch_total();
      check(f.hits == ref_f.hits && f.misses == ref_f.misses && f.evictions == ref_f.evictions && f.fetched_bytes == ref_f.fetched_bytes && f.calls == ref_f.calls &&
                f.pinned_loads == ref_f.pinned_loads && f.in_place == 0,
            "ON + every hot: all seven counters identical to OFF and in_place 0");
      check(hot.model->ctr.pool_reads.load() == 0 && hot.model->ctr.slab_reads.load() > 0, "and no expert was read from host RAM in place (pool_reads == 0) while the card was read");
    }
    {
      EnvSwitch g;
      EnvSwitch::on();
      Rig big(big_c);
      bool threw = false;
      Trace T;
      r::FetchStats f;
      try {
        T = run_seq(big, 0, prompt, 0, steps), f = big.pipe->fetch_total();
      } catch (const r::InPlaceForbidden &) {
        threw = true;
      }
      check(!threw, "ON + 40 pinned and 16 LRU per card (it misses, but every miss can be freed): nothing is raised");
      check(f.misses == big_f.misses && f.hits == big_f.hits && f.evictions == big_f.evictions && f.fetched_bytes == big_f.fetched_bytes && f.calls == big_f.calls &&
                f.pinned_loads == big_f.pinned_loads && f.in_place == 0 && big_f.in_place == 0 && f.misses > 0,
            "ON + 40 pinned: all seven counters identical to the OFF run, in_place 0 in both, and the run really misses (" + std::to_string(static_cast<long long>(f.misses)) + ")");
      std::string why;
      check(traces_equal(big_off, T, &why), "ON + 40 pinned: the logits are bit-identical to the OFF run " + why);
      check(big.model->ctr.pool_reads.load() == 0, "ON + 40 pinned: no in-place read either (pool_reads == 0)");
    }
    {
      EnvSwitch g;
      EnvSwitch::on();
      Rig thr(thr_c);
      bool threw = false, layer_ok = false;
      int lay = -1, exp = -1;
      int64_t fr = -1, sl = -1;
      try {
        run_seq(thr, 0, prompt, 0, steps);
      } catch (const r::InPlaceForbidden &e) {
        threw = true;
        lay = e.layer(), exp = e.expert(), fr = e.free_slots(), sl = e.slots();
        for (const auto &s : thr.plan.stages)
          for (int l : s.layers) layer_ok = layer_ok || l == lay;
      }
      check(threw, "ON + the thrash rig (0 pinned, 4 LRU per card): the first miss no slot can be freed for raises InPlaceForbidden out of Pipeline::run");
      check(layer_ok && fr == 0 && sl == thr.slots_per_card && exp >= 0,
          "the error names a layer of the pipeline, 0 free slots of the " + std::to_string(static_cast<long long>(thr.slots_per_card)) + " slots per card, and an expert id");
      check(thr.model->ctr.pool_reads.load() == 0 && thr_off_pool_reads > 0,
            "ON + thrash: nothing was served in place (pool_reads == 0) on a rig whose OFF run served " + std::to_string(static_cast<long long>(thr_off_pool_reads)) +
                " in-place reads; the ON run stopped at the first miss no slot could be freed for, after " + std::to_string(static_cast<long long>(thr.model->ctr.slab_reads.load())) + " slab reads");
    }
  }

  // 6. the exit-code mapping, in process -----------------------------------------------------------------------------
  check(in_place_exit_code() == 4, "the runner maps InPlaceForbidden to exit code 4 (m2's 'no room, stop': tools/ds41_m2/README.md:17, m2_device.cpp:123-125)");
  check(final_code(4, 0) == 4 && final_code(4, 7) == 4, "exit 4 wins even when checks failed: 4 is never downgraded to 1");
  check(final_code(0, 0) == 0 && final_code(0, 3) == 1, "the old mapping is unchanged: 0 when every check passed, 1 when one failed");
}

static void test_e2e(r::ExpertFmt fmt) {
  std::printf("-- end to end, host emulation of a 6-layer model (%s experts)\n", r::expert_fmt_name(fmt));
  const std::vector<int> prompt = prompt_of(11, 9);
  const int steps = 12;
  RigCfg ref_c;
  ref_c.stages = 1, ref_c.tp = 2, ref_c.pinned = -1, ref_c.lru = 1, ref_c.fmt = fmt;
  Rig ref(ref_c);
  check(ref.plan.stages.size() == 1 && ref.plan.stages[0].layers.size() == 6 && ref.plan.stages[0].kv_replica.empty(), "reference: one stage, 6 layers, 2 cards, every expert hot");
  const Trace T = run_seq(ref, 0, prompt, 0, steps);
  check(T.logits.size() == 1 + steps, "reference run: 1 prefill + 12 decode calls");
  {
    bool varied = false;
    for (size_t i = 1; i < T.toks.size(); ++i) varied = varied || T.toks[i] != T.toks[0];
    check(varied, "the reference's greedy tokens are not constant (the model computes something)");
    const auto f = ref.pipe->fetch_total();
    check(f.misses == 0 && f.in_place == 0 && f.fetched_bytes == 0, "reference: all experts resident, nothing fetched");
  }
  report("1 stage, all hot (reference)", ref);

  struct Case {
    const char *name;
    RigCfg c;
    int chunk;
  };
  RigCfg c3;
  c3.stages = 3, c3.tp = 2, c3.fmt = fmt;
  std::vector<Case> cases;
  { RigCfg c = c3; c.pinned = -1, c.lru = 1; cases.push_back({"3 stages, all hot", c, 0}); }
  { RigCfg c = c3; c.pinned = 40; c.lru = 16; cases.push_back({"3 stages, 40 pinned + 16 LRU / stage", c, 0}); }
  { RigCfg c = c3; c.pinned = 0; c.lru = 4; cases.push_back({"3 stages, 0 pinned, 4 LRU (thrash)", c, 0}); }
  { RigCfg c = c3; c.pinned = 12; c.lru = 3; cases.push_back({"3 stages, 12 pinned + 3 LRU, chunks 5+4", c, 5}); }
  { RigCfg c = c3; c.stages = 2; c.pinned = 30; c.lru = 6; cases.push_back({"2 stages (3 / 3 layers)", c, 0}); }
  { RigCfg c = c3; c.stages = 6; c.pinned = 4; c.lru = 3; cases.push_back({"6 stages (1 layer each)", c, 3}); }
  for (Case &cs : cases) {
    Rig rig(cs.c);
    const Trace X = run_seq(rig, 0, prompt, cs.chunk, steps);
    // chunked prefill returns one more logits entry: compare from the last prefill call on
    Trace A = T, B = X;
    if (cs.chunk > 0) {
      const size_t drop = B.logits.size() - A.logits.size();
      B.logits.erase(B.logits.begin(), B.logits.begin() + static_cast<long>(drop));
      B.toks.erase(B.toks.begin(), B.toks.begin() + static_cast<long>(drop));
    }
    std::string why;
    check(traces_equal(A, B, &why), std::string(cs.name) + ": logits of prefill + 12 decode steps bit-identical to the single-stage path " + why);
    report(cs.name, rig);
    for (int s = 0; s < static_cast<int>(rig.plan.stages.size()); ++s)
      for (int rk = 0; rk < cs.c.tp; ++rk) rig.pipe->stage(s).card(rk).cache->check_invariants();
    if (&cs == &cases[1]) {
      const r::FetchStats f = rig.pipe->fetch_total();
      check(f.misses > 0 && f.fetched_bytes > 0, "a small cache really fetches (misses > 0)");
    }
    if (&cs == &cases[2]) {
      const r::FetchStats f = rig.pipe->fetch_total();
      check(f.evictions > 0 && f.in_place > 0, "the thrash case exercises eviction and in-place reads");
    }
    // hand-off accounting: no byte moves except hidden states and kv rows, always through the host transports
    if (cs.c.stages == 3 && cs.chunk == 0) {
      const uint64_t calls_tok = static_cast<uint64_t>(prompt.size()) + steps;  // tokens that crossed each border
      const uint64_t tb = static_cast<uint64_t>(rig.dm.S) * rig.dm.D * 2;
      uint64_t d2h0 = rig.tr[0]->d2h_bytes, d2h1 = rig.tr[1]->d2h_bytes, h2d1 = rig.tr[1]->h2d_bytes, h2d2 = rig.tr[2]->h2d_bytes, d2h2 = rig.tr[2]->d2h_bytes;
      check(d2h0 == calls_tok * tb && d2h1 == calls_tok * tb && d2h2 == 0 && rig.tr[0]->h2d_bytes == 0, "hand-off: each border moves tokens x 4 streams x hidden x bf16 once off the card ...");
      check(h2d1 == 2 * calls_tok * tb && h2d2 == 2 * calls_tok * tb, "... and once onto each of the 2 cards of the next pair");
      check(rig.pipe->link(0).hidden_bytes() == calls_tok * tb, "link counters agree");
      // kv rows carried: source 1 (ratio 2) over 0->1 and 1->2, source 3 (ratio 1) over 1->2
      const uint64_t row = static_cast<uint64_t>(rig.dm.dh) * 2;
      const uint64_t n = calls_tok;
      const uint64_t s1 = (n + 1) / 2, s3 = n;
      check(rig.pipe->link(0).kv_bytes() == s1 * row && rig.pipe->link(1).kv_bytes() == (s1 + s3) * row, "kv rows carried across the borders: source 1 on both, source 3 on the second");
    }
  }

  // tp 1 (one card per stage): a different pair-sum order, so not bit-identical, but the same model
  {
    RigCfg c = c3;
    c.tp = 1, c.pinned = 20, c.lru = 4;
    Rig rig(c);
    const Trace X = run_seq(rig, 0, prompt, 0, steps);
    double worst = 0, mx = 0;
    for (size_t i = 0; i < T.logits.size(); ++i)
      for (size_t j = 0; j < T.logits[i].size(); ++j) {
        worst = std::max(worst, static_cast<double>(std::fabs(T.logits[i][j] - X.logits[i][j])));
        mx = std::max(mx, static_cast<double>(std::fabs(T.logits[i][j])));
      }
    check(worst / mx < 2e-2, "tp 1 (one card per stage) agrees with tp 2 to 2e-2 of the logit range (a different sum order, bf16 roundings amplify it)");
    std::printf("   tp 1 vs tp 2: max |dlogit| / max |logit| = %.2e, greedy tokens %s\n", worst / mx, X.toks == T.toks ? "equal" : "differ");
  }

  // overlapped execution: one thread per stage, 3 sequences in flight, bounded links; every logits vector equals the sequential single-stage run
  {
    std::vector<std::vector<int>> prompts = {prompt_of(21, 7), prompt_of(22, 11), prompt_of(23, 4)};
    std::vector<Trace> refs;
    std::vector<std::vector<int>> forced;
    for (int sl = 0; sl < 3; ++sl) {
      refs.push_back(run_seq(ref, sl, prompts[static_cast<size_t>(sl)], 0, 8));
      std::vector<int> f(refs.back().toks.begin(), refs.back().toks.end() - 1);
      forced.push_back(f);
    }
    RigCfg c = c3;
    c.pinned = 30, c.lru = 8, c.packets = 2;
    Rig rig(c);
    std::vector<r::Job> jobs;
    std::vector<int> owner;
    std::vector<int64_t> pos(3, 0);
    for (int sl = 0; sl < 3; ++sl) {
      r::Job j;
      j.slot = sl, j.pos0 = 0, j.ids.assign(prompts[static_cast<size_t>(sl)].begin(), prompts[static_cast<size_t>(sl)].end());
      pos[static_cast<size_t>(sl)] = static_cast<int64_t>(j.ids.size());
      jobs.push_back(j), owner.push_back(sl);
    }
    for (int s = 0; s < 8; ++s)
      for (int sl = 0; sl < 3; ++sl) {
        r::Job j;
        j.slot = sl, j.pos0 = pos[static_cast<size_t>(sl)]++, j.ids = {forced[static_cast<size_t>(sl)][static_cast<size_t>(s)]};
        jobs.push_back(j), owner.push_back(sl);
      }
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<r::JobResult> out = rig.pipe->run_overlapped(jobs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    bool ok = out.size() == jobs.size();
    std::vector<size_t> nth(3, 0);
    std::string why;
    for (size_t ji = 0; ok && ji < jobs.size(); ++ji) {
      const int sl = owner[ji];
      if (!same_bits(out[ji].logits, refs[static_cast<size_t>(sl)].logits[nth[static_cast<size_t>(sl)]++])) {
        ok = false;
        why = "job " + std::to_string(ji);
      }
    }
    check(ok, "overlapped (3 stage threads, 3 sequences, 2 packets per link): every logits vector bit-identical to the sequential reference " + why);
    const uint64_t before = rig.pipe->handoff_bytes();
    Rig seq(c);
    for (size_t ji = 0; ji < jobs.size(); ++ji) seq.pipe->run(jobs[ji], static_cast<int>(ji));
    check(seq.pipe->handoff_bytes() == before, "sequential and overlapped runs move the same hand-off bytes");
    check(rig.pipe->fetch_total().misses == seq.pipe->fetch_total().misses && rig.pipe->fetch_total().evictions == seq.pipe->fetch_total().evictions, "and make the same cache decisions");
    std::printf("   overlapped: %zu jobs in %.0f ms\n", jobs.size(), ms);
    report("overlapped, 30 pinned + 8 LRU", rig);
  }

  // the test must be able to fail: corrupt a pooled expert, drop the kv replica rows, flip a bit in a hand-off
  {
    RigCfg c = c3;
    c.pinned = 0, c.lru = 4;
    Rig a(c);
    for (int l : a.plan.stages[1].layers)
      for (int e = 0; e < a.dm.E; ++e)
        for (int rk = 0; rk < 2; ++rk) a.pool->mutable_slot(l, e, rk)[17] ^= 0x10;
    check(!traces_equal(T, run_seq(a, 0, prompt, 0, steps)), "fault injection: a flipped bit in every pooled expert of stage 2 changes the logits");
    Rig b(c);
    b.model->skip_import = true;
    check(!traces_equal(T, run_seq(b, 0, prompt, 0, steps)), "fault injection: replicas that miss their kv rows change the logits");
    RigCfg cf = c;
    cf.flip_stage = 1;
    Rig f(cf);
    check(!traces_equal(T, run_seq(f, 0, prompt, 0, steps)), "fault injection: one flipped bit in a hand-off upload changes the logits");
  }
}


// ---- real converted data (when on this machine) ----------------------------------------------------------------------------------------
static void test_real() {
  std::printf("-- real data: the store source, sliced, equals the established upload path\n");
  const char *h = std::getenv("HOME");
  const std::string base = std::string(h ? h : "") + "/octoserver-tests/xenithium-upgrades/";
  const std::vector<std::string> i4 = {base + "xen-ds41-data/m1", base + "xen-ds41-data/m2"};
  const std::vector<std::string> x4 = {base + "xen-ds41-data/m1", base + "xen-ds41-data/m2", base + "xen-ds41-data-xf4"};
  for (int pass = 0; pass < 2; ++pass) {
    const r::ExpertFmt fmt = pass ? r::ExpertFmt::xf4 : r::ExpertFmt::int4;
    try {
      const r::Store st = r::Store::open(pass ? x4 : i4);
      const int layer = 2;
      if (pass ? !st.has_experts_xf4(layer) : !st.has_experts(layer)) {
        std::printf("   (skipped: no %s experts of layer %d here)\n", r::expert_fmt_name(fmt), layer);
        continue;
      }
      const d::Config &c = st.config();
      r::UploadOptions uo;
      uo.experts = fmt;
      uo.threads = 4;
      uo.verify_sha = false;
      r::HostAllocator ha;
      r::DeviceWeights dw(st, ha, uo);
      const r::ExpertSet full = dw.upload_experts(layer, 0, 6);
      const auto src = r::make_store_source(st, 2, fmt, false);
      bool ok = true;
      for (int e : {0, 3, 5})
        for (int rank = 0; rank < 2; ++rank) {
          const r::ExpertSlot S = r::slice_slot(c.hidden, c.moe_inter, 2, fmt);
          std::vector<uint8_t> got(static_cast<size_t>(S.bytes), 0x5A), want(static_cast<size_t>(S.bytes));
          src->fill_slice(layer, e, rank, got.data());
          r::slice_expert_slot(static_cast<const uint8_t *>(full.blobs[0].data()) + static_cast<int64_t>(e) * full.slot.bytes, c.hidden, c.moe_inter, 2, rank, fmt, want.data());
          ok = ok && got == want;
        }
      check(ok, std::string("layer 2 real ") + r::expert_fmt_name(fmt) + " experts 0 / 3 / 5, both ranks: store source == slice of the uploaded full slot");
      // a pool + cache over real experts: fill, fetch, bytes intact
      r::PoolOptions po;
      po.hidden = c.hidden, po.inter = c.moe_inter, po.tp = 2, po.fmt = fmt, po.threads = 4;
      r::HostAllocator host, card;
      r::ExpertPool pool(host, po);
      pool.add_layer(layer, 6, *src, [](int e) { return e != 1; });  // expert 1 stays out (hot on a card)
      r::CacheOptions co;
      co.rank = 1, co.slots = 3;
      r::HotCache cache(card, pool, {layer}, co);
      cache.pin(*src, {{layer, 1}});
      const int pk[3] = {1, 4, 2};
      const r::FetchStats f = cache.prepare(layer, pk, 3);
      check(f.hits == 1 && f.misses == 2 && f.in_place == 0, "real experts: 1 pinned hit, 2 fetched");
      std::vector<uint8_t> want(static_cast<size_t>(pool.slice().bytes));
      bool bytes_ok = true;
      for (int e : {1, 4, 2}) {
        r::slice_expert_slot(static_cast<const uint8_t *>(full.blobs[0].data()) + static_cast<int64_t>(e) * full.slot.bytes, c.hidden, c.moe_inter, 2, 1, fmt, want.data());
        bytes_ok = bytes_ok && std::memcmp(cache.slot_ptr(layer, e), want.data(), want.size()) == 0;
      }
      check(bytes_ok, "real experts on the 'card' are byte-identical to the slice of the established upload");
      std::printf("   real %s slice slot = %lld bytes (full slot %lld)\n", r::expert_fmt_name(fmt), static_cast<long long>(pool.slice().bytes), static_cast<long long>(full.slot.bytes));
    } catch (const std::exception &e) {
      std::printf("   (skipped %s: %s)\n", r::expert_fmt_name(fmt), e.what());
    }
  }
}

// ---- plan ------------------------------------------------------------------------------------------------------------------------------
static void test_plan(const d::Config &c) {
  std::printf("-- --plan numbers (real config)\n");
  r::PipePlanOptions o;
  const r::PipePlan P = r::make_pipe_plan(c, o);
  std::fputs(r::format_pipe_plan(P).c_str(), stdout);
  check(P.st.size() == 3 && P.fixed_gib.size() == 6, "3 stages, 6 cards");
  bool pair_equal = true, fixed_ok = true;
  for (int s = 0; s < 3; ++s) pair_equal = pair_equal && P.fixed_gib[static_cast<size_t>(2 * s)] == P.fixed_gib[static_cast<size_t>(2 * s + 1)] && P.hot_slots[static_cast<size_t>(2 * s)] == P.hot_slots[static_cast<size_t>(2 * s + 1)];
  for (double f : P.fixed_gib) fixed_ok = fixed_ok && f > 1.0 && f < 29.8;
  check(pair_equal && fixed_ok, "the two cards of a pair are planned alike; fixed parts fit every card");
  check(P.st[0].handoff_out_bytes == 40960 && P.st[1].handoff_out_bytes == 40960 && P.st[2].handoff_out_bytes == 0 && P.st[0].handoff_in_bytes == 0 && P.st[2].handoff_in_bytes == 40960,
        "hand-off = 40 KiB per token per border");
  check(P.st[0].carry_bytes == 0 && P.st[1].carry_bytes > 0, "kv carry only on the 2 -> 3 border (layer 20: one row per token)");
  check(P.slice_bytes * 2 >= r::ExpertSlot::make(c.hidden, c.moe_inter).bytes - 2048 && P.slice_bytes * 2 <= r::ExpertSlot::make(c.hidden, c.moe_inter).bytes + 2048, "a slice is half a slot");
  check(P.st[0].share > 0.2 && P.st[0].share < 0.8 && P.st[0].hit > P.st[0].share, "hot share and hit rate in a sane band");
  check(P.host_pinned_gib < o.host_gib && P.fits, "pinned host RAM within the 250 GiB budget");
  check(P.pcie_h2d_per_token > P.expert_bytes_total && P.tok_s_1user > 0 && P.tok_s_aggregate > P.tok_s_1user, "totals and speed estimates present");
  // xf4 and a tight card
  r::PipePlanOptions ox = o;
  ox.experts = r::ExpertFmt::xf4;
  const r::PipePlan X = r::make_pipe_plan(c, ox);
  check(X.slice_bytes > P.slice_bytes && static_cast<double>(X.slice_bytes) / static_cast<double>(P.slice_bytes) < 1.04, "xf4 slice is about 3% bigger than int4");
  check(X.hot_slots[0] < P.hot_slots[0], "so fewer xf4 experts fit on a card");
  r::PipePlanOptions ot = o;
  ot.card_gib = 5.0;
  check(!r::make_pipe_plan(c, ot).fits, "a 5 GiB card does not fit");
  r::PipePlanOptions oh = o;
  oh.host_gib = 20;
  check(!r::make_pipe_plan(c, oh).fits, "a 20 GiB host budget does not fit");
}

// ---- c537: the lazy pool (m3 stream loader) + the hot cache on top of it ----------------------------------------------------------------
static void test_lazy(r::ExpertFmt fmt) {
  std::printf("-- lazy expert pool + hot cache (%s)\n", r::expert_fmt_name(fmt));
  m::Dims dm;
  dm.fmt = fmt;
  m::Net net(dm);
  const int E = 10;
  r::HostAllocator host, card_raw;
  r::BudgetAllocator card(card_raw, 64u << 20);
  const int64_t sb = r::slice_slot(dm.D, dm.inter, 1, fmt).bytes;
  r::PoolOptions po;
  po.hidden = dm.D, po.inter = dm.inter, po.tp = 1, po.fmt = fmt, po.threads = 3, po.blob_bytes = 3 * sb, po.cap_bytes = 7 * sb;  // 3 slots a blob, 7 slots cap
  std::atomic<int> reads{0};
  r::SlicingSource src(dm.D, dm.inter, 1, fmt, [&](int l, int e, uint8_t *o) { ++reads; net.full_expert(l, e, o); });
  r::ExpertPool pool(host, po);
  for (int l : {0, 1}) pool.add_layer_lazy(l, E);
  check(pool.lazy(0) && pool.pooled_total() == 0 && pool.bytes() == 0 && !pool.has(0, 3), "lazy layers start empty: nothing read, nothing allocated");
  check(throws([&] { pool.add_layer_lazy(0, E); }), "a lazy layer added twice is refused");
  const int p1[5] = {3, 3, -1, 5, 3};
  check(pool.ensure(0, p1, 5, src) == 2 && reads == 2 && pool.has(0, 3) && pool.has(0, 5) && pool.pooled(0) == 2 && pool.bytes() == 2 * sb, "ensure: duplicates and -1 ignored, 2 experts read");
  check(pool.ensure(0, p1, 5, src) == 0 && reads == 2, "a second ensure of the same picks reads nothing");
  {
    std::vector<uint8_t> ref(static_cast<size_t>(sb));
    bool ok = true;
    for (int e : {3, 5}) {
      std::fill(ref.begin(), ref.end(), 0);
      src.fill_slice(0, e, 0, ref.data());
      ok = ok && std::memcmp(pool.slot(0, e, 0), ref.data(), ref.size()) == 0;
    }
    check(ok, "lazily read slots equal the source");
  }
  const int bad[1] = {E};
  check(throws([&] { pool.ensure(0, bad, 1, src); }) && pool.pooled(0) == 2, "a pick outside the layer throws, nothing read");
  const int p2[4] = {0, 1, 2, 4};
  check(pool.ensure(1, p2, 4, src) == 4 && pool.pooled_total() == 6, "layer 1: 4 more (a second blob is carved)");
  const int p3[2] = {7, 8};
  bool full = false;
  try {
    pool.ensure(1, p3, 2, src);
  } catch (const r::PoolFull &) {
    full = true;
  }
  check(full && !pool.has(1, 7) && !pool.has(1, 8) && pool.pooled_total() == 6, "past the cap: PoolFull, nothing of that call read");
  const int p4[1] = {7};
  check(pool.ensure(1, p4, 1, src) == 1 && pool.pooled_total() == 7, "exactly at the cap is allowed");
  {  // an eager layer refuses ensure()
    r::ExpertPool eager(host, po);
    eager.add_layer(0, 2, src);
    const int pk[1] = {0};
    check(throws([&] { eager.ensure(0, pk, 1, src); }) && !eager.lazy(0), "ensure() on an eager layer throws");
  }
  {  // c537: an EVICTING lazy pool (PoolOptions::evict): at the cap the least recently ensured experts give up their slots
    r::PoolOptions pe = po;
    pe.cap_bytes = 3 * sb;
    pe.evict = true;
    r::ExpertPool ep(host, pe);
    ep.add_layer_lazy(0, E);
    ep.add_layer_lazy(1, E);
    const int a1[2] = {1, 2}, a2[1] = {3}, a3[2] = {2, 4};
    check(ep.ensure(0, a1, 2, src) == 2 && ep.ensure(1, a2, 1, src) == 1 && ep.bytes() == 3 * sb && ep.evicted() == 0, "evicting pool: 3 experts fill the 3-slot cap");
    check(ep.ensure(0, a3, 2, src) == 1 && ep.evicted() == 1 && !ep.has(0, 1) && ep.has(0, 2) && ep.has(0, 4) && ep.has(1, 3),
          "at the cap: the oldest (0,1) is evicted, the hit (0,2) of the same call is kept");
    std::vector<uint8_t> ref(static_cast<size_t>(sb));
    src.fill_slice(0, 4, 0, ref.data());
    check(std::memcmp(ep.slot(0, 4, 0), ref.data(), ref.size()) == 0, "the reused slot holds the new expert");
    const int a4[4] = {5, 6, 7, 8};
    bool full = false;
    try {
      ep.ensure(1, a4, 4, src);
    } catch (const r::PoolFull &) {
      full = true;
    }
    check(full && ep.has(0, 2) && ep.has(0, 4) && ep.has(1, 3), "4 new picks in a 3-slot pool: PoolFull, nothing evicted");
    // a forbid_in_place cache over it: an evicted expert comes back through ensure + prepare
    r::CacheOptions ce;
    ce.slots = 2;
    ce.forbid_in_place = true;
    r::HotCache hc(card, ep, {0, 1}, ce);
    const int b1[1] = {2}, b2[1] = {1};
    hc.prepare(0, b1, 1);
    check(ep.ensure(0, b2, 1, src) == 1 && hc.prepare(0, b2, 1).misses == 1 && hc.resident(0, 1), "an evicted expert is re-read and fetched to the slab");
    src.fill_slice(0, 1, 0, ref.data());
    check(std::memcmp(hc.slot_ptr(0, 1), ref.data(), ref.size()) == 0, "... with its own bytes");
    hc.check_invariants();
  }
  // the hot cache over the lazy pool: the m3 runner's order is ensure() then prepare() for the same picks
  r::CacheOptions co;
  co.rank = 0;
  co.slots = 3;
  co.forbid_in_place = true;
  co.slab_piece_bytes = 2 * sb;  // c537: the slab in pieces (2 slots + 1 slot), as on a card where one allocation must stay small
  r::HotCache cache(card, pool, {0, 1}, co);
  check(cache.slab_bytes() == 3 * cache.slot_bytes(), "slab in 2 pieces still holds 3 slots");
  const int q1[2] = {3, 5};
  r::FetchStats s1 = cache.prepare(0, q1, 2);
  check(s1.misses == 2 && s1.fetched_bytes == 2 * cache.slot_bytes() && cache.resident(0, 3) && cache.resident(0, 5), "cache: 2 lazily pooled experts fetched to the slab");
  check(std::memcmp(cache.slot_ptr(0, 3), pool.slot(0, 3, 0), static_cast<size_t>(sb)) == 0 && cache.slab_contains(cache.slot_ptr(0, 3)), "the slab copy equals the pooled slot");
  const int q2[3] = {0, 1, 2};
  r::FetchStats s2 = cache.prepare(1, q2, 3);
  check(s2.misses == 3 && s2.evictions == 2 && cache.resident(1, 0) && cache.resident(1, 2) && !cache.resident(0, 3), "layer 1 call evicts layer 0's two (LRU)");
  {
    bool ok = true;
    for (int e : {0, 1, 2}) ok = ok && cache.slab_contains(cache.slot_ptr(1, e)) && std::memcmp(cache.slot_ptr(1, e), pool.slot(1, e, 0), static_cast<size_t>(sb)) == 0;
    check(ok, "all 3 slots (across both slab pieces) hold the right expert");
    cache.check_invariants();
  }
  check(cache.slot_ptr(0, 3) == pool.slot(0, 3, 0), "the evicted expert points back at its pooled copy");
  const int q3[4] = {0, 1, 2, 4};
  bool forbid = false;
  try {
    cache.prepare(1, q3, 4);
  } catch (const r::InPlaceForbidden &e) {
    forbid = e.layer() == 1 && e.expert() == 4;
  }
  check(forbid, "4 picks in a 3-slot slab with forbid_in_place: InPlaceForbidden names layer 1 expert 4 (never read in place)");
  const int q4[1] = {9};
  check(throws([&] { cache.prepare(0, q4, 1); }), "a pick that was never ensure()d is neither resident nor pooled: throws");
  {  // in-place allowed: a lazily pooled, never-resident expert gets its table entry when it is served in place
    r::CacheOptions c2 = co;
    c2.slots = 1;
    c2.forbid_in_place = false;
    r::HotCache c3(card, pool, {0, 1}, c2);
    const int q5[2] = {3, 5};
    r::FetchStats s5 = c3.prepare(0, q5, 2);
    check(s5.in_place == 1 && c3.slot_ptr(0, 5) == pool.slot(0, 5, 0), "in place (switch off): the pooled copy is where the table points");
    c3.check_invariants();
  }
  {  // c542: asynchronous promotion (the CPU-expert path): begin -> the caller copies -> finish
    r::CacheOptions c4 = co;
    c4.slots = 2;
    r::HotCache hc(card, pool, {0, 1}, c4);
    const int a1[1] = {3};
    hc.prepare(0, a1, 1);  // (0,3) resident, one free slot left; stamp of this call protects (0,3)
    uint8_t *dst = hc.begin_promote(0, 5);
    check(dst && hc.slab_contains(dst) && !hc.resident(0, 5) && hc.pending_count() == 1 && hc.free_slots() == 0,
          "begin_promote takes the free slot, the expert is NOT resident yet, the slot is no longer free");
    check(hc.begin_promote(0, 5) == nullptr && hc.begin_promote(0, 3) == nullptr, "a pending or resident expert is not promoted twice");
    check(hc.begin_promote(0, 9) == nullptr, "an expert that is not pooled is not promoted");
    const int a2[1] = {3};
    hc.prepare(0, a2, 1);  // new call: (0,3) picked again; the pending slot must not be taken by anything
    check(hc.begin_promote(1, 0) == nullptr, "nothing freeable: the only resident slot was picked by this call, the other is pending");
    std::memcpy(dst, pool.slot(0, 5, 0), static_cast<size_t>(sb));  // the caller's copy
    hc.finish_promote(0, 5);
    check(hc.resident(0, 5) && hc.pending_count() == 0 && hc.slot_ptr(0, 5) == dst && hc.promoted() == 1, "finish_promote: resident in the copied slot");
    hc.check_invariants();
    const int a3[1] = {5};
    check(hc.prepare(0, a3, 1).hits == 1, "the promoted expert is a hit");
    uint8_t *d2 = hc.begin_promote(1, 0);  // evicts (0,3): the least recently used, not picked by this call
    check(d2 && !hc.resident(0, 3) && hc.slot_ptr(0, 3) == pool.slot(0, 3, 0), "a promotion evicts the LRU slot; the evicted expert points back at its pool copy");
    check(throws([&] { hc.finish_promote(1, 1); }), "finish_promote of an expert that is not pending throws");
    const int a4[1] = {3};
    const r::FetchStats f4 = hc.prepare(0, a4, 1);  // (0,3) again through the synchronous path while (1,0) is pending: must not take the pending slot
    check(f4.misses == 1 && hc.resident(0, 3) && hc.slot_ptr(0, 3) != d2, "the synchronous path never takes a pending slot");
    std::memcpy(d2, pool.slot(1, 0, 0), static_cast<size_t>(sb));
    hc.finish_promote(1, 0);
    hc.check_invariants();
    check(hc.resident(1, 0) && std::memcmp(hc.slot_ptr(1, 0), pool.slot(1, 0, 0), static_cast<size_t>(sb)) == 0, "the second promotion lands with its own bytes");
  }
}

int main() {
  int rc = 0;
  try {
    const d::Config c = d::Config::parse(xenithium::model::ModelConfig::load(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/ds41"));
    test_split(c);
    test_sched_link();
    test_slicing(r::ExpertFmt::int4);
    test_slicing(r::ExpertFmt::xf4);
    // row 6b, before the two test_cache runs on purpose: with the library default flipped to ON (mutation M2) the first check below is the one
    // that fails, and it is reported as a FAIL instead of being cut short by the exception test_cache would then raise.
    test_forbid_in_place();
    test_cache(r::ExpertFmt::int4);
    test_cache(r::ExpertFmt::xf4);
    test_lazy(r::ExpertFmt::int4);
    test_lazy(r::ExpertFmt::xf4);
    test_e2e(r::ExpertFmt::int4);
    test_e2e(r::ExpertFmt::xf4);
    test_real();
    test_plan(c);
  } catch (const r::InPlaceForbidden &e) {
    // Gap row 6b: DS41_FORBID_IN_PLACE=1 and a miss for which no slot could be freed. This main is the only one in the tree that can reach
    // HotCache::prepare today (pipeline_mini.hpp, MiniModel::layer), so it is where the typed error becomes a process exit code. 4 is the runner
    // family's "no room, stop" code (0 ok, 1 a check failed, 2 usage, 3 refused, 4 no room, 5 a crash); the numbers come from the exception.
    std::printf("EXCEPTION %s\n", e.what());
    std::printf("exit 4: in-place host read forbidden (layer %d expert %d, %lld free slots of %lld); host-only gate, no card work was done\n", e.layer(),
                e.expert(), static_cast<long long>(e.free_slots()), static_cast<long long>(e.slots()));
    rc = in_place_exit_code();  // the same constant test_forbid_in_place() checks, so the mapping is tested in process too
  } catch (const std::exception &e) {
    std::printf("EXCEPTION %s\n", e.what());
    ++g_fail;
  }
  std::printf("\nds41-pipeline: %d passed, %d failed\n", g_pass, g_fail);
  return final_code(rc, g_fail);
}
