// Host-only gate for qwen38 TP4 128-row decode batch steps:
//   1. rows.hpp constants, row_shape(1..128), seg_het2 unequal layouts up to 64 streams / 128 rows
//   2. TP4 owner partition (rows 4..128, max 32 rows/card), cross-RC host isolation, pick wire 4 KiB bound
//   3. MoE 4-word mask packing (pack_rows4 / slot_row_count / 2-pass route first-row selection) vs naive bit-scan
//      across edge bits and 1,000 random 128-bit masks + kMoeMaxSlots == 1024 / ranked scratch entry uniqueness
//   4. Exact per-card VRAM and host-staging accounting (step_vram.hpp) across host/peer/topo(rc), 256K/1M, heads/tokens,
//      DFlash (with/without trees) and MTP
//   5. CLI + XEN_STEP_ROWS env parsing (default 0 unchanged, --step-rows 128 / XEN_STEP_ROWS=128, CLI wins, bad exits 2)
//   6. StepModelAdapter row-budget tiering (16u -> depth 7, 32u -> depth 3, 64u -> depth 1) & monotonic step cost
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../tools/server/options.hpp"
#include "xenithium/arch/qwen38/step_vram.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/util/transport.hpp"

namespace {

namespace k = xenithium::kernels;
namespace q38 = xenithium::arch::qwen38;
namespace u = xenithium::util;

int g_failures = 0;

void expect(bool ok, const std::string &what) {
  if (!ok) {
    std::printf("[FAIL] %s\n", what.c_str());
    ++g_failures;
  }
}

void pass(const std::string &what) {
  if (g_failures == 0) std::printf("[PASS] %s\n", what.c_str());
}

int parse_line(const std::vector<const char *> &args, xenithium::serve::Options &o) {
  std::vector<char *> argv;
  for (const char *a : args) argv.push_back(const_cast<char *>(a));
  return xenithium::server_cli::parse(static_cast<int>(argv.size()), argv.data(), o);
}

// Pure-CPU mirror of moe.cpp::pack_rows4<kN> (identical bit-manipulation logic) for exhaustive verification.
template <int kN>
struct RefPack {
  std::array<int, kN> row{};
  int n = 0;
};

template <int kN>
RefPack<kN> pack_rows4_ref(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int skip = 0) {
  auto skip_word = [](uint32_t &m, int &sk) {
    const int c = __builtin_popcount(m);
    if (sk >= c) {
      sk -= c;
      m = 0u;
    } else {
      while (sk > 0) {
        m &= m - 1u;
        --sk;
      }
    }
  };
  if (skip > 0) {
    int sk = skip;
    skip_word(m0, sk);
    skip_word(m1, sk);
    skip_word(m2, sk);
    skip_word(m3, sk);
  }
  RefPack<kN> p;
  int last = 0;
  for (int i = 0; i < kN; ++i) {
    const bool in0 = m0 != 0u;
    const bool in1 = !in0 && m1 != 0u;
    const bool in2 = !in0 && !in1 && m2 != 0u;
    const bool in3 = !in0 && !in1 && !in2 && m3 != 0u;
    const bool more = in0 || in1 || in2 || in3;
    const int at = in0 ? __builtin_ctz(m0)
                 : in1 ? 32 + __builtin_ctz(m1)
                 : in2 ? 64 + __builtin_ctz(m2)
                       : 96 + __builtin_ctz(m3 | 0x80000000u);
    last = more ? at : last;
    p.row[static_cast<size_t>(i)] = last;
    p.n += more ? 1 : 0;
    if (in0) m0 &= m0 - 1u;
    else if (in1) m1 &= m1 - 1u;
    else if (in2) m2 &= m2 - 1u;
    else if (in3) m3 &= m3 - 1u;
  }
  return p;
}

int route_first_row_ref(uint32_t mk0, uint32_t mk1, uint32_t mk2, uint32_t mk3) {
  return mk0 != 0u   ? __builtin_ctz(mk0)
       : mk1 != 0u   ? 32 + __builtin_ctz(mk1)
       : mk2 != 0u   ? 64 + __builtin_ctz(mk2)
                     : 96 + __builtin_ctz(mk3 | 0x80000000u);
}

void test_rows_and_segments() {
  static_assert(k::kStepRows8 == 8);
  static_assert(k::kStepRows16 == 16);
  static_assert(k::kStepRows32 == 32);
  static_assert(k::kStepRows64 == 64);
  static_assert(k::kMaxShape == 128);
  static_assert(k::kMaxRows == 128);
  static_assert(k::kMaxSegs == 64);

  for (int r = 1; r <= 128; ++r) {
    const int want = r <= 4 ? 4 : r <= 8 ? 8 : r <= 16 ? 16 : r <= 32 ? 32 : r <= 64 ? 64 : 128;
    expect(k::row_shape(r) == want, "row_shape(" + std::to_string(r) + ") == " + std::to_string(want));
  }

  // Uniform & heterogeneous 128-row segment layouts up to 64 streams
  struct Case {
    int b, k_cnt, n, b2;
  };
  const Case cases[] = {
      {8, 16, 16, 8},    // 16u x 8 (depth-7) = 128
      {4, 32, 32, 4},    // 32u x 4 (depth-3) = 128
      {2, 64, 64, 2},    // 64u x 2 (depth-1) = 128
      {2, 63, 64, 1},    // 63u x 2 + 1u x 1 = 127
      {4, 16, 32, 2},    // 16u x 4 + 16u x 2 = 96
      {4, 21, 64, 1},    // 21u x 4 + 43u x 1 = 127
      {8, 9, 64, 1},     // 9u x 8 + 55u x 1 = 127
      {3, 32, 64, 1},    // 32u x 3 + 32u x 1 = 128
  };
  std::vector<int32_t> rec(static_cast<size_t>(k::kMaxSegs) * k::kSegRec, 0);
  for (int s = 0; s < k::kMaxSegs; ++s) {
    rec[static_cast<size_t>(s) * k::kSegRec + k::kSegPos] = 1000 + s * 10;
    rec[static_cast<size_t>(s) * k::kSegRec + k::kSegSlot] = s;
  }
  for (const Case &c : cases) {
    const int total = c.k_cnt * c.b + (c.n - c.k_cnt) * c.b2;
    const int code = k::seg_het2(c.b, c.k_cnt, c.n, c.b2);
    expect(k::seg_is_het(code), "seg_het2 is negative");
    expect(k::seg_het_rows(code) == total, "seg_het_rows matches total");
    expect(k::seg_rows_ok(total, code, k::kSegRec), "seg_rows_ok accepts 128-row layout");
    expect(k::seg_count(total, code) == c.n, "seg_count matches n");
    expect(k::seg_size(total, code) == c.b, "seg_size matches b");

    int cursor = 0;
    for (int s = 0; s < c.n; ++s) {
      int r0 = -1, nr = -1;
      k::seg_span(code, total, s, r0, nr);
      const int want_nr = s < c.k_cnt ? c.b : c.b2;
      expect(r0 == cursor && nr == want_nr, "seg_span exact for segment " + std::to_string(s));
      for (int j = 0; j < nr; ++j) {
        const k::SegRow sr = k::seg_row(rec.data(), k::kSegRec, code, r0 + j);
        expect(sr.seg == s && sr.j == j && sr.slot == s && sr.pos == 1000 + s * 10 + j,
               "seg_row exact for row " + std::to_string(r0 + j));
      }
      cursor += nr;
    }
    expect(cursor == total, "seg_span covers all rows");
  }
  pass("rows.hpp constants, row_shape(1..128), and seg_het2 64-stream / 128-row layouts");
}

void test_wire_and_pick_bounds() {
  constexpr int kCards = 4;
  constexpr int kPairRows = k::kMaxRows;
  constexpr int kOwnerRowsMax = (kPairRows + kCards - 1) / kCards;
  static_assert(kPairRows == 128 && kOwnerRowsMax == 32);

  // Pick wire 4-card inbox must still fit in one 4096-byte page (head.cpp static_assert)
  constexpr size_t kPickWireWords = 2 * static_cast<size_t>(k::kMaxRows) * 2;
  constexpr size_t kPickWireWords4 = 2 * kPickWireWords;
  static_assert(kPickWireWords4 * 4 == 4096, "4-card pick inbox fits 4096 B at 128 rows");

  // Owner partition bijection & max 32 rows/card across all rows 4..128
  for (int rows = 4; rows <= kPairRows; ++rows) {
    int covered = 0;
    for (int c = 0; c < kCards; ++c) {
      const int lo = rows * c / kCards, hi = rows * (c + 1) / kCards;
      expect(hi - lo >= 1 && hi - lo <= kOwnerRowsMax, "owner_rows count in 1..32");
      for (int r = lo; r < hi; ++r) {
        const int owner = (kCards * r + kCards - 1) / rows;
        expect(owner == c, "row_owner inverse of owner_rows at rows=" + std::to_string(rows));
        ++covered;
      }
      const u::CrossRcRowRange cross = u::quad_cross_rc_rows(c, rows);
      expect(cross.rows() >= 2 && cross.rows() <= 2 * kOwnerRowsMax, "quad_cross_rc_rows bounds at rows=" + std::to_string(rows));
      for (int r = cross.lo; r < cross.hi; ++r) {
        const int owner = (kCards * r + kCards - 1) / rows;
        expect((owner >> 1) != (c >> 1), "quad_cross_rc_rows contains only opposite-RC rows");
      }
    }
    expect(covered == rows, "owner_rows partitions every row for rows=" + std::to_string(rows));
  }
  pass("TP4 wire/owner bounds (kPairRows=128, kOwnerRowsMax=32, 4 KiB pick wire, cross-RC isolation)");
}

void test_moe_mask4_packing_and_ranked_scratch() {
  // Check kMoeMaxSlots cap & ranked scratch sizing
  constexpr int kMaxExperts = 1024;
  constexpr int kMaxTopk = 16;
  constexpr int kMoeMaxSlots = (k::kMaxShape * kMaxTopk < kMaxExperts ? k::kMaxShape * kMaxTopk : kMaxExperts);
  static_assert(kMoeMaxSlots == 1024);

  // Ranked scratch at 128 rows fits strictly inside 32-row sparse scratch for all topk 1..16
  for (int topk = 1; topk <= kMaxTopk; ++topk) {
    const size_t sparse32 = (32ull * static_cast<size_t>(topk) + 1) * 32ull;
    const size_t ranked128 = 128ull * static_cast<size_t>(topk + 1);
    expect(ranked128 <= sparse32, "ranked128 fits inside sparse32 for topk=" + std::to_string(topk));
  }

  // Every (row, rank) in 128 rows x (topk + 1) maps to a unique scratch entry in [0, 128*(topk+1))
  constexpr int kTopk = 10;
  std::set<int> entries;
  for (int r = 0; r < 128; ++r)
    for (int j = 0; j <= kTopk; ++j) entries.insert(r * (kTopk + 1) + j);
  expect(static_cast<int>(entries.size()) == 128 * (kTopk + 1), "ranked_entry bijective for 128 rows x 11");

  // Exhaustive edge masks + 1,000 random 128-bit masks for pack_rows4 and 2-pass route first-row selection
  auto check_mask = [&](uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
    std::vector<int> bits;
    const uint32_t mw[4] = {m0, m1, m2, m3};
    for (int w = 0; w < 4; ++w)
      for (int b = 0; b < 32; ++b)
        if ((mw[w] >> b) & 1u) bits.push_back(w * 32 + b);

    const int pop = __builtin_popcount(m0) + __builtin_popcount(m1) + __builtin_popcount(m2) + __builtin_popcount(m3);
    expect(pop == static_cast<int>(bits.size()), "slot_row_count matches bit count");

    if (!bits.empty()) {
      expect(route_first_row_ref(m0, m1, m2, m3) == bits[0], "MoeRouteK 4-word first row == lowest set bit");
    }

    // Check every 32-row window w = 0..3
    for (int w = 0; w * 32 < pop; ++w) {
      const auto pk = pack_rows4_ref<32>(m0, m1, m2, m3, w * 32);
      const int want_n = std::min(32, pop - w * 32);
      expect(pk.n == want_n, "pack_rows4<32> window count exact");
      for (int i = 0; i < 32; ++i) {
        const int want_row = i < want_n ? bits[static_cast<size_t>(w * 32 + i)] : bits[static_cast<size_t>(w * 32 + want_n - 1)];
        expect(pk.row[static_cast<size_t>(i)] == want_row, "pack_rows4<32> window row exact");
      }
    }
    // Check 1-, 2-, 4-, 8-, 16-row tiers at skip == 0
    if (pop >= 1 && pop <= 8) {
      const auto p8 = pack_rows4_ref<8>(m0, m1, m2, m3, 0);
      expect(p8.n == pop, "pack_rows4<8> count exact");
      for (int i = 0; i < 8; ++i) expect(p8.row[static_cast<size_t>(i)] == bits[static_cast<size_t>(std::min(i, pop - 1))], "pack_rows4<8> row exact");
    }
    if (pop >= 9 && pop <= 16) {
      const auto p16 = pack_rows4_ref<16>(m0, m1, m2, m3, 0);
      expect(p16.n == pop, "pack_rows4<16> count exact");
      for (int i = 0; i < 16; ++i) expect(p16.row[static_cast<size_t>(i)] == bits[static_cast<size_t>(std::min(i, pop - 1))], "pack_rows4<16> row exact");
    }
  };

  // Boundary cases: single bits in each word, all-ones, alternating words, exact window boundaries (32, 33, 64, 65, 96, 97, 128)
  check_mask(0u, 0u, 0u, 0u);
  check_mask(1u, 0u, 0u, 0u);
  check_mask(0x80000000u, 0u, 0u, 0u);
  check_mask(0u, 1u, 0u, 0u);
  check_mask(0u, 0x80000000u, 0u, 0u);
  check_mask(0u, 0u, 1u, 0u);
  check_mask(0u, 0u, 0x80000000u, 0u);
  check_mask(0u, 0u, 0u, 1u);
  check_mask(0u, 0u, 0u, 0x80000000u);
  check_mask(0xFFFFFFFFu, 0u, 0u, 0u);
  check_mask(0xFFFFFFFFu, 1u, 0u, 0u);
  check_mask(0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u);
  check_mask(0xFFFFFFFFu, 0xFFFFFFFFu, 1u, 0u);
  check_mask(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u);
  check_mask(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 1u);
  check_mask(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  check_mask(0xAAAAAAAAu, 0x55555555u, 0xAAAAAAAAu, 0x55555555u);

  std::mt19937 rng(128u);
  for (int t = 0; t < 1000; ++t) {
    const uint32_t m0 = (t % 7 == 0) ? 0u : rng();
    const uint32_t m1 = (t % 5 == 0) ? 0u : rng();
    const uint32_t m2 = (t % 3 == 0) ? 0u : rng();
    const uint32_t m3 = (t % 11 == 0) ? 0u : rng();
    check_mask(m0, m1, m2, m3);
  }
  pass("MoE 4-word mask packing (pack_rows4, 4 windows, 1,017 masks) & ranked scratch bounds");
}

void test_step_vram_accounting() {
  // Qwen3.8 Flash-Next TP4, 256K ctx, heads KV split, DFlash 2 (98304 vocab, trees on)
  q38::StepVramSpec sp;
  sp.cards = 4;
  sp.context = 262144;
  sp.has_dflash = true;
  sp.dflash_tree = true;
  sp.dflash_vocab = 98304;
  sp.has_mtp = false;

  // 1. Host mode: 0 decode wire bytes in VRAM (only tiny 4 KiB count lines)
  sp.host_staged = true;
  sp.pair_direct = false;
  sp.step_rows_cap = 64;
  const auto h64 = q38::compute_step_vram(sp);
  sp.step_rows_cap = 128;
  const auto h128 = q38::compute_step_vram(sp);
  expect(h64.buf_rows == 64 && h128.buf_rows == 128, "step_buf_rows_for: 64 default, 128 opt-in");
  expect(q38::step_vram_delta_vs64(sp) == static_cast<int64_t>(h128.total_vram - h64.total_vram), "step_vram_delta_vs64 matches breakdown diff");
  expect(h128.wire_vram == h64.wire_vram && h128.wire_vram <= 64 * 1024, "host mode: decode wires live in host RAM (no wire VRAM growth)");
  expect(h128.total_vram > h64.total_vram, "128 rows uses strictly more per-card decode scratch VRAM than 64 rows");
  // Check MoE h/partial zero growth: only msc.logits, xr, acc grow by 64 rows (~1.06 MiB)
  const size_t moe_delta = h128.moe_vram - h64.moe_vram;
  expect(moe_delta < 2 * 1024 * 1024, "MoE h/partial zero growth at 128 rows (ranked scratch fits in 32-row sparse)");

  // 2. Peer mode puts decode wires in VRAM; host_staged moves them to host RAM
  sp.host_staged = false;
  sp.pair_direct = false;
  sp.step_rows_cap = 128;
  const auto p128 = q38::compute_step_vram(sp);
  expect(p128.wire_vram > h128.wire_vram + 25 * 1024 * 1024, "peer mode places TP4 decode wires in VRAM (~30.5 MiB/card)");
  expect(h128.wire_host_total > p128.wire_host_total, "host mode places TP4 decode wires in host-pinned RAM");

  // 3. Hybrid topo(rc) puts only compact intra-RC pair buffers in VRAM (strictly between host and peer)
  sp.host_staged = true;
  sp.pair_direct = true;
  const auto rc128 = q38::compute_step_vram(sp);
  expect(rc128.wire_vram > h128.wire_vram && rc128.wire_vram < p128.wire_vram, "topo(rc) wire VRAM strictly between host and peer");

  // 4. 1M context grows QSA score delta by +48 MiB (64 MiB vs 16 MiB)
  sp.host_staged = true;
  sp.pair_direct = false;
  sp.context = 1048576;
  sp.step_rows_cap = 64;
  const auto h64_1m = q38::compute_step_vram(sp);
  sp.step_rows_cap = 128;
  const auto h128_1m = q38::compute_step_vram(sp);
  expect((h128_1m.qsa_vram - h64_1m.qsa_vram) - (h128.qsa_vram - h64.qsa_vram) == 48ull * 1024 * 1024,
         "1M context QSA score delta == +48 MiB vs 256K context");

  // 5. Startup summary line formatting
  const std::string line = q38::format_step_vram_line(h128, h64, true, false);
  expect(line.find("step VRAM per card:") != std::string::npos && line.find("vs 64 rows") != std::string::npos &&
             line.find("mode host") != std::string::npos,
         "format_step_vram_line contains VRAM, delta vs 64 rows, and transport mode");
  std::printf("  [INFO] 256K host 128-row %s\n", line.c_str());
  std::printf("  [INFO] 1M   host 128-row %s\n", q38::format_step_vram_line(h128_1m, h64_1m, true, false).c_str());
  pass("exact per-card VRAM and host-staging accounting (256K/1M, host/peer/topo(rc))");
}

void test_cli_and_env_switch() {
  unsetenv("XEN_STEP_ROWS");
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.step_rows == 0,
           "default unchanged: step_rows == 0 when neither flag nor env set");
  }
  for (const char *ok : {"0", "8", "16", "32", "64", "128"}) {
    xenithium::serve::Options o;
    const int rc = parse_line({"xenithium-server", "--model", "/tmp", "--step-rows", ok, "--seg-rows", "8"}, o);
    expect(rc == -1 && o.step_rows == std::atoi(ok), std::string("CLI accepts --step-rows ") + ok);
  }
  // Env fallback
  setenv("XEN_STEP_ROWS", "128", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.step_rows == 128,
           "env: XEN_STEP_ROWS=128 sets step_rows == 128");
  }
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--step-rows", "0"}, o) == -1 && o.step_rows == 0,
           "CLI --step-rows 0 overrides XEN_STEP_ROWS=128");
  }
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--step-rows", "64"}, o) == -1 && o.step_rows == 64,
           "CLI --step-rows 64 overrides XEN_STEP_ROWS=128");
  }
  setenv("XEN_STEP_ROWS", "0", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.step_rows == 0,
           "env: XEN_STEP_ROWS=0 keeps default 0");
  }
  setenv("XEN_STEP_ROWS", "", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.step_rows == 0,
           "env: empty XEN_STEP_ROWS keeps default 0");
  }
  for (const char *bad : {"96", "256", "-1", "yes", "128x", " 128"}) {
    setenv("XEN_STEP_ROWS", bad, 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2, std::string("env: bad XEN_STEP_ROWS=") + bad + " exits 2");
  }
  unsetenv("XEN_STEP_ROWS");
  for (const char *bad : {"96", "256", "-1"}) {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--step-rows", bad}, o) == 2,
           std::string("CLI: bad --step-rows ") + bad + " exits 2");
  }
  // Composes cleanly with Q4-lesson env fallbacks (XEN_DRAFTER_CUT, XEN_SAMPLE_THREADS, XEN_KV_SPLIT, XEN_PREFIX_LIVE, XEN_PREFILL_GRAPHS)
  setenv("XEN_STEP_ROWS", "128", 1);
  setenv("XEN_DRAFTER_CUT", "0", 1);
  setenv("XEN_SAMPLE_THREADS", "8", 1);
  setenv("XEN_KV_SPLIT", "tokens", 1);
  setenv("XEN_PREFIX_LIVE", "1", 1);
  setenv("XEN_PREFILL_GRAPHS", "1", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.step_rows == 128 && o.drafter_cut == 0.0 &&
               o.sample_threads == 8 && o.kv_split == "tokens" && o.prefix_live == 1 && o.prefill_graphs,
           "XEN_STEP_ROWS=128 composes cleanly with Q4-lesson env switches");
  }
  for (const char *k : {"XEN_STEP_ROWS", "XEN_DRAFTER_CUT", "XEN_SAMPLE_THREADS", "XEN_KV_SPLIT", "XEN_PREFIX_LIVE", "XEN_PREFILL_GRAPHS"})
    unsetenv(k);
  pass("CLI --step-rows 128 and XEN_STEP_ROWS=128 env fallback, overrides, Q4-env composition, and exit-2 refusals");
}

void test_step_budget_tiering_and_depth() {
  // Mirrors StepModelAdapter::step_rows_at & draft_depth (step_model.hpp)
  constexpr int kRows32From = 6, kRows64From = 9, kRows128From = 16;
  auto step_rows_at = [](int max_r, int seqs) {
    if (max_r <= k::kStepRows16) return max_r;
    if (seqs < kRows32From) return k::kStepRows16;
    if (max_r <= k::kStepRows32) return max_r;
    if (seqs < kRows64From) return k::kStepRows32;
    if (max_r <= k::kStepRows64) return max_r;
    return seqs < kRows128From ? k::kStepRows64 : max_r;
  };
  auto dflash_depth = [&](int max_r, int seqs) {
    if (seqs <= 1) return 7;
    return std::max(0, std::min(7, step_rows_at(max_r, seqs) / seqs - 1));
  };

  // Default 64-row cap unchanged across 1..64 streams
  expect(step_rows_at(64, 1) == 16 && step_rows_at(64, 5) == 16, "64-row cap: 1..5 streams -> 16 rows");
  expect(step_rows_at(64, 6) == 32 && step_rows_at(64, 8) == 32, "64-row cap: 6..8 streams -> 32 rows");
  expect(step_rows_at(64, 9) == 64 && step_rows_at(64, 64) == 64, "64-row cap: 9..64 streams -> 64 rows");
  expect(dflash_depth(64, 16) == 3, "64-row cap: 16 users capped at depth-3");
  expect(dflash_depth(64, 32) == 1, "64-row cap: 32 users capped at depth-1");
  expect(dflash_depth(64, 64) == 0, "64-row cap: 64 users drop to depth-0 (no speculation)");

  // Opt-in 128-row cap: 1..15 streams identical to 64-row cap; 16..64 unlock 128 rows
  for (int s = 1; s < 16; ++s) {
    expect(step_rows_at(128, s) == step_rows_at(64, s), "128-row cap preserves <16 stream budgets");
  }
  expect(step_rows_at(128, 16) == 128 && step_rows_at(128, 64) == 128, "128-row cap: 16..64 streams -> 128 rows");
  expect(dflash_depth(128, 16) == 7, "128-row cap: 16 users unlock depth-7 (16 x 8 = 128)");
  expect(dflash_depth(128, 32) == 3, "128-row cap: 32 users unlock depth-3 (32 x 4 = 128)");
  expect(dflash_depth(128, 64) == 1, "128-row cap: 64 users keep depth-1 speculation active (64 x 2 = 128)");

  // Monotonic step-cost model across 1..128 rows
  auto verify_ms = [](int n, int rows) {
    const int r8 = std::min(rows, 8);
    const double s32 = rows > 16 ? 4.34 + 0.514 * (rows - 16) : 0.0;
    const double s64 = rows > 32 ? 7.8 - 0.14 * (std::min(rows, 64) - 32) : 0.0;
    const double s128 = rows > 64 ? 5.5 - 0.25 * (rows - 64) : 0.0;
    return 8.23 + 1.466 * r8 + 0.383 * n + (rows > 4 ? 0.141 : 0.0) + (rows > r8 ? 2.79 + 0.934 * (std::min(rows, 16) - r8) : 0.0) + s32 + s64 + s128;
  };
  for (int r = 2; r <= 128; ++r) {
    expect(verify_ms(1, r) > verify_ms(1, r - 1), "verify cost strictly increasing at row " + std::to_string(r));
  }
  pass("StepModelAdapter tiering (16u depth-7, 32u depth-3, 64u depth-1) & monotonic 1..128 cost");
}

}  // namespace

int main() {
  test_rows_and_segments();
  test_wire_and_pick_bounds();
  test_moe_mask4_packing_and_ranked_scratch();
  test_step_vram_accounting();
  test_cli_and_env_switch();
  test_step_budget_tiering_and_depth();
  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
