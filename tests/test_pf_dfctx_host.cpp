// Host gate for the DFlash context pass switches (include/xenithium/arch/qwen38/pf_exact.hpp
// PfDfCtx, XEN_PF_DFLASH_CTX), no GPU. Checks the host decisions:
//  - the env parse: unset / empty / "0" = off, 1 / 2 / 3 = after / ring / both, anything else refused
//  - what applies: only with the DFlash drafter loaded, never on a calibration load
//  - `after` keeps only the pass of a prompt's last call (next_after < 0) or a merged call where all members end
//  - `ring`'s rule: the rows a call skips are exactly those whose ring entries a later row of the same call writes
//    again, and the kept rows stay inside the borrowed buffers (row0 + rows <= the chunk) and the call's positions.
//    A ring simulation (entry = position % ring) over random prompts of fresh calls and continuations verifies the
//    ring holds the exact same positions entry for entry with and without `ring`.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/pf_exact.hpp"

namespace q38 = xenithium::arch::qwen38;
namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  if (!ok) std::printf("[FAIL] %s\n", what.c_str());
  if (!ok) ++g_failures;
}
void pass(const std::string &what) { std::printf("[PASS] %s\n", what.c_str()); }

q38::PfDfCtx parse(const std::map<std::string, std::string> &env) {
  return q38::pf_dfctx_parse([&](const char *n) -> const char * {
    auto it = env.find(n);
    if (it == env.end() || it->second.empty() || it->second == "0") return nullptr;  // util::env_value
    return it->second.c_str();
  });
}

bool refused(const std::string &v) {
  try {
    (void)parse({{"XEN_PF_DFLASH_CTX", v}});
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

void test_parse() {
  expect(parse({}) == q38::PfDfCtx{}, "parse: unset = off");
  expect(parse({{"XEN_PF_DFLASH_CTX", ""}}) == q38::PfDfCtx{} && parse({{"XEN_PF_DFLASH_CTX", "0"}}) == q38::PfDfCtx{}, "parse: empty and 0 = off");
  const q38::PfDfCtx a = parse({{"XEN_PF_DFLASH_CTX", "1"}}), r = parse({{"XEN_PF_DFLASH_CTX", "2"}}), b = parse({{"XEN_PF_DFLASH_CTX", "3"}});
  expect(a.after && !a.ring && a.mask() == 1, "parse: 1 = after");
  expect(!r.after && r.ring && r.mask() == 2, "parse: 2 = ring");
  expect(b.after && b.ring && b.mask() == 3 && b.any(), "parse: 3 = both");
  expect(!q38::PfDfCtx{}.any() && q38::PfDfCtx{}.mask() == 0, "parse: the default is off");
  for (const char *v : {"4", "-1", "7", "x", "1x", "1.0", "0x1", "3 "}) expect(refused(v), std::string("parse: refuses '") + v + "'");
  pass("env parse");
}

void test_effective() {
  const q38::PfDfCtx both{.after = true, .ring = true};
  expect(q38::pf_dfctx_effective(both, true, false) == both, "effective: with the drafter, as asked");
  expect(q38::pf_dfctx_effective(both, false, false) == q38::PfDfCtx{}, "effective: no DFlash drafter = off");
  expect(q38::pf_dfctx_effective(both, true, true) == q38::PfDfCtx{}, "effective: a calibration load = off");
  expect(q38::pf_dfctx_effective(q38::PfDfCtx{}, true, false) == q38::PfDfCtx{}, "effective: off stays off");
  pass("what applies on a load");
}

void test_keep() {
  const q38::PfDfCtx after{.after = true}, ring{.ring = true}, both{.after = true, .ring = true};
  expect(q38::pf_dfctx_keep(after, -1), "keep: after, the prompt's last call");
  expect(!q38::pf_dfctx_keep(after, 0) && !q38::pf_dfctx_keep(after, 12345), "keep: never a call the prompt continues after");
  expect(!q38::pf_dfctx_keep(q38::PfDfCtx{}, -1) && !q38::pf_dfctx_keep(ring, -1), "keep: off and ring alone never keep");
  expect(q38::pf_dfctx_keep_merged(after, true) && q38::pf_dfctx_keep_merged(both, true), "keep_merged: after/both with all_last=true");
  expect(!q38::pf_dfctx_keep_merged(after, false) && !q38::pf_dfctx_keep_merged(ring, true) && !q38::pf_dfctx_keep_merged(q38::PfDfCtx{}, true),
         "keep_merged: off / ring-only / partial never keep");
  pass("which passes `after` keeps (single and merged)");
}

// The ring rule against the ring itself. ring_pos[e] = the position whose K / V entry e holds (-1: never written).
struct Ring {
  std::vector<int64_t> pos;
  explicit Ring(int R) : pos(static_cast<size_t>(R), -1) {}
  void pass(int64_t p0, int64_t p1) {
    const int64_t R = static_cast<int64_t>(pos.size());
    for (int64_t p = p0; p < p1; ++p) pos[static_cast<size_t>(p % R)] = p;
  }
};

void test_ring_rule() {
  const q38::PfDfCtx off{}, ring{.ring = true};
  int checked = 0;
  for (const int R : {2176, 2048, 128, 2304}) {
    for (int m = 1; m <= 8192; ++m) {
      const int s0 = q38::pf_dfctx_skip(off, m, R), s = q38::pf_dfctx_skip(ring, m, R);
      expect(s0 == 0, "ring rule: off skips nothing");
      expect(s == (m > R ? m - R : 0), "ring rule: m - ring rows when the call is longer than the ring, else none (m " + std::to_string(m) + ")");
      expect(s >= 0 && s < m && m - s >= std::min(m, R) && s + (m - s) == m, "ring rule: the kept rows are the call's last min(m, ring), inside the borrowed rows");
      ++checked;
    }
    expect(q38::pf_dfctx_skip(ring, 4096, 0) == 0, "ring rule: no ring, no skip");
  }
  std::mt19937 rng(20261204);
  const int R = 2176, W = 2048, chunk = 4096;
  const int sizes[] = {1, 3, 4, 64, 130, 700, W - 1, W, W + 1, R - 1, R, R + 1, 2500, 3001, chunk - 1, chunk};
  int calls = 0, ends = 0;
  for (int t = 0; t < 4000; ++t) {
    Ring eager(R), skip(R);
    int64_t pos = 0;
    std::vector<uint8_t> prompt_row;
    const int n_calls = 1 + static_cast<int>(rng() % 12);
    for (int k = 0; k < n_calls; ++k) {
      if (k > 0 && rng() % 5 == 0) {
        pos += 1 + rng() % 40;
        prompt_row.resize(static_cast<size_t>(pos), 0);
      }
      const int m = rng() % 3 == 0 ? sizes[rng() % std::size(sizes)] : 1 + static_cast<int>(rng() % chunk);
      eager.pass(pos, pos + m);
      const int s = q38::pf_dfctx_skip(ring, m, R);
      skip.pass(pos + s, pos + m);
      pos += m;
      prompt_row.resize(static_cast<size_t>(pos), 1);
      ++calls;
      const bool same = eager.pos == skip.pos;
      bool window = true;
      for (int64_t p = std::max<int64_t>(0, pos - W); p < pos; ++p)
        if (prompt_row[static_cast<size_t>(p)]) window &= skip.pos[static_cast<size_t>(p % R)] == p;
      expect(same, "ring sim: the ring after a call is the same with the rule (trial " + std::to_string(t) + ", call " + std::to_string(k) + ", m " + std::to_string(m) + ")");
      expect(window, "ring sim: the draft window's positions of the call are in the ring (trial " + std::to_string(t) + ")");
      ++ends;
    }
  }
  std::printf("ring rule: %d (m, ring) pairs; ring sim: %d prompts' calls, %d ring states compared\n", checked, calls, ends);
  pass("ring rule (skip = m - ring) and the ring it leaves");
}

void test_lanes_max() {
  auto parse_l = [](const std::map<std::string, std::string> &env) {
    return q38::pf_lanes_max_parse([&](const char *n) -> const char * {
      auto it = env.find(n);
      if (it == env.end() || it->second.empty() || it->second == "0") return nullptr;
      return it->second.c_str();
    });
  };
  auto refused_l = [&](const std::string &v) {
    try {
      (void)parse_l({{"XEN_PF_LANES_MAX", v}});
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  expect(parse_l({}) == 0 && parse_l({{"XEN_PF_LANES_MAX", ""}}) == 0 && parse_l({{"XEN_PF_LANES_MAX", "0"}}) == 0,
         "lanes_max parse: unset/empty/0 = default (0)");
  for (int n = 1; n <= 4; ++n)
    expect(parse_l({{"XEN_PF_LANES_MAX", std::to_string(n)}}) == n, "lanes_max parse: " + std::to_string(n));
  for (const char *v : {"-1", "5", "8", "x", "2x", "1.0", "0x2", "2 "})
    expect(refused_l(v), std::string("lanes_max parse: refuses '") + v + "'");

  // Default (lanes_max = 0): <128 -> 0, 128..639 -> 1, 640..2047 -> 2, >=2048 -> 4
  expect(q38::pf_tp4_lane_count(0, 0) == 0 && q38::pf_tp4_lane_count(127, 0) == 0, "lanes default: <128 -> 0");
  expect(q38::pf_tp4_lane_count(128, 0) == 1 && q38::pf_tp4_lane_count(639, 0) == 1, "lanes default: 128..639 -> 1");
  expect(q38::pf_tp4_lane_count(640, 0) == 2 && q38::pf_tp4_lane_count(2047, 0) == 2, "lanes default: 640..2047 -> 2");
  expect(q38::pf_tp4_lane_count(2048, 0) == 4 && q38::pf_tp4_lane_count(4096, 0) == 4, "lanes default: >=2048 -> 4");

  // Cap never raises lane count above default and never activates below owner_min (128)
  for (int cap = 1; cap <= 4; ++cap) {
    expect(q38::pf_tp4_lane_count(64, cap) == 0 && q38::pf_tp4_lane_count(127, cap) == 0, "lanes cap: <128 stays 0");
    expect(q38::pf_tp4_lane_count(128, cap) == 1 && q38::pf_tp4_lane_count(639, cap) == 1, "lanes cap: 128..639 stays 1");
    expect(q38::pf_tp4_lane_count(640, cap) == std::min(2, cap), "lanes cap: 640 -> min(2, cap)");
    expect(q38::pf_tp4_lane_count(2047, cap) == std::min(2, cap), "lanes cap: 2047 -> min(2, cap)");
    expect(q38::pf_tp4_lane_count(2048, cap) == cap, "lanes cap: 2048 -> cap");
    expect(q38::pf_tp4_lane_count(4096, cap) == cap, "lanes cap: 4096 -> cap");
  }
  pass("XEN_PF_LANES_MAX parse and TP4 lane cap");
}
}  // namespace

int main() {
  test_parse();
  test_effective();
  test_keep();
  test_ring_rule();
  test_lanes_max();
  std::printf(g_failures ? "FAILED: %d failure(s)\n" : "ALL PASS\n", g_failures);
  return g_failures ? 1 : 0;
}
