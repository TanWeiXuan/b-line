// Xenithium · ds41 host gate (ds-22 sub-3): the fast attention core (src/kernels/ds41/attn_core_fast.cpp, phase code
// src/arch/ds41/attn_core_fast.hpp, host twin src/arch/ds41/attn_core_fast_cpu.cpp) is BIT-IDENTICAL to the old core's
// CPU path (src/arch/ds41/attn_cpu.cpp core_cpu) on the c501b decode shapes at ctx 4K: rows 1 / 4 / 16 x hgroups
// 1 / 4 (TP4 / TP1) x nsplit 5 / 10, full and partial window tiles, window-only layers, -1 cid holes, sharp softmax,
// round_p both ways, empty splits (nsplit > tiles), the XEN_DS41_CORE_FAST switch (default ON, "0" = old core for A/B)
// and the fast geometry (work-group 256 = 2 dims x 16 heads, 32 private accumulators, V shared across heads).
// What it proves: the fast ALGORITHM (the c501b mapping: the 64-key tile loaded once and shared, P transposed and
// bf16-rounded once, the split softmax with core_softmax's arithmetic and sum order, P V over the keys 0 .. 63 with
// no fma) is bit-identical to the old core on those shapes - out AND the part_o / part_m / part_l partials, word for
// word. What it does NOT prove: the card. The SYCL kernels are compile-only; "not proven on a card" until a B70
// window runs them (c501b's 21x and 0-differing-words were measured in the c501 harness, not here). The full matrix
// (ctx 256K, 2 runs, the c501b generator) is sub-4's; this gate is the port's own smoke proof.
// Build and run: tests/ds41_core_fast_build.sh build && tests/ds41_core_fast_build.sh run
//   (octo CPUs: nice -n 19 taskset -c 49-63,113-127; on omarchy run through a fake-taskset wrapper dir, see the script)
// Our port on Niluthon's Xenithium (Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "attn_args.hpp"
#include "attn_core_fast.hpp"

namespace A = xenithium::ds41::attn;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

std::mt19937_64 rng(20261210);  // the ds-22 date; the same seed every run
float nrand(float s) { return std::normal_distribution<float>(0.f, s)(rng); }
std::vector<uint16_t> to_bf(const std::vector<float> &v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = A::f2bf(v[i]);
  return o;
}
std::vector<uint16_t> rand_rows(int64_t rows, int dim, float s) {  // random bf16 rows, as c501b's synthetic data
  std::vector<float> v(static_cast<size_t>(rows) * dim);
  for (auto &x : v) x = nrand(s);
  return to_bf(v);
}

struct Cfg {
  std::string name;
  int R = 1, hgroups = 1, nsplit = 5;
  int64_t pos0 = 4096 - 1;  // positions pos0 .. pos0 + R - 1 (>= 127: full window tiles)
  int pool_rows = 2048;     // compressed rows per layer (0 = window-only)
  bool holes = false;       // -1 ids inside the cid list (as the slm_bits gate)
  float mag = 1.f;          // input magnitude (3 = sharp softmax, many p == 0)
  bool round_p = true;
};

// one config through both CPU paths on the same inputs; out and the partials must match bit for bit
void run_cfg(const Cfg &c) {
  const int64_t per_wg_o = A::kHG * A::kD;
  const int64_t ngroups = static_cast<int64_t>(c.R) * c.hgroups * c.nsplit;
  // inputs (shared by both paths)
  std::vector<int64_t> pos(static_cast<size_t>(c.R));
  for (int t = 0; t < c.R; ++t) pos[static_cast<size_t>(t)] = c.pos0 + t;
  std::vector<uint16_t> q = rand_rows(static_cast<int64_t>(c.R) * c.hgroups * A::kHG * A::kD, 1, c.mag);
  std::vector<uint16_t> win = rand_rows(static_cast<int64_t>(c.R) * A::kWindow * A::kD, 1, c.mag);  // per-token ring rows
  std::vector<uint16_t> pool = c.pool_rows ? rand_rows(c.pool_rows, A::kD, c.mag) : std::vector<uint16_t>();
  std::vector<int32_t> cid, ncid(static_cast<size_t>(c.R));
  if (c.pool_rows) {
    cid.assign(static_cast<size_t>(c.R) * A::kTopk, -1);
    for (int t = 0; t < c.R; ++t) {  // c501b's ids: distinct ascending, -1 padding; the holes variant: -1 inside
      std::vector<int32_t> v;
      if (c.holes) {
        for (int i = 0; i < A::kTopk; ++i) v.push_back((rng() % 7 == 0) ? -1 : static_cast<int32_t>(rng() % static_cast<uint64_t>(c.pool_rows)));
        ncid[static_cast<size_t>(t)] = A::kTopk;  // core_key_row treats the -1 holes as invalid rows
      } else {
        std::vector<int32_t> pool_ids;
        for (int i = 0; i < c.pool_rows; ++i) pool_ids.push_back(i);
        for (int i = static_cast<int>(pool_ids.size()) - 1; i > 0; --i) std::swap(pool_ids[static_cast<size_t>(i)], pool_ids[static_cast<size_t>(rng() % static_cast<uint64_t>(i + 1))]);
        pool_ids.resize(static_cast<size_t>(std::min<int>(A::kTopk, c.pool_rows)));
        std::sort(pool_ids.begin(), pool_ids.end());
        v = pool_ids;
        v.resize(static_cast<size_t>(A::kTopk), -1);
        int n = 0;
        for (int32_t x : v) n += x >= 0;
        ncid[static_cast<size_t>(t)] = n;
      }
      std::copy(v.begin(), v.end(), cid.begin() + static_cast<int64_t>(t) * A::kTopk);
    }
  }
  std::vector<float> sink(static_cast<size_t>(c.hgroups) * A::kHG, 0.5f);
  const std::vector<float> inv = A::inv_freq_f32(64, 160000.0, 65536, 16.0, 32.0, 1.0);
  // one CoreArgs; the two paths get their own out + scratch
  A::CoreArgs ca;
  ca.tokens = c.R;
  ca.hgroups = c.hgroups;
  ca.nsplit = c.nsplit;
  ca.q = q.data();
  ca.pos = pos.data();
  ca.win_ring = true;
  ca.win = win.data();
  ca.win_tok_stride = static_cast<int64_t>(A::kWindow) * A::kD;
  ca.lin0 = 0;
  if (c.pool_rows) {
    ca.pool = pool.data();
    ca.pool_tok_stride = 0;
    ca.cid = cid.data();
    ca.cid_w = A::kTopk;
    ca.ncid = ncid.data();
  }
  ca.sink = sink.data();
  ca.inv = inv.data();
  ca.scale = 0.044194174f;  // 512^-0.5, the CoreArgs default
  ca.round_p = c.round_p;
  ca.inv_rope = true;
  ca.fq_o = false;
  const int64_t osz = static_cast<int64_t>(c.R) * c.hgroups * A::kHG * A::kD;
  std::vector<uint16_t> out_old(static_cast<size_t>(osz), 0xdead), out_new(static_cast<size_t>(osz), 0xbeef);
  std::vector<float> sc_old(A::core_scratch_floats(ca), 0.f), sc_new(A::core_scratch_floats(ca), 0.f);
  auto scratch = [&](std::vector<float> &sc, uint16_t *out) {
    ca.out = out;
    const int64_t per_o = ngroups * per_wg_o, per_ml = ngroups * A::kHG;
    ca.part_o = sc.data();
    ca.part_m = sc.data() + per_o;
    ca.part_l = sc.data() + per_o + per_ml;
  };
  scratch(sc_old, out_old.data());
  A::core_cpu(ca);
  scratch(sc_new, out_new.data());
  A::core_fast_cpu(ca);
  // compare: out word for word, then the partials (the stronger check: it catches divergences the merge would hide)
  size_t nd = 0;
  for (int64_t i = 0; i < osz; ++i) nd += out_old[static_cast<size_t>(i)] != out_new[static_cast<size_t>(i)];
  const bool sc_same = sc_old == sc_new;
  std::printf("cfg %-38s out words differing %zu of %lld, partials %s\n", c.name.c_str(), nd, static_cast<long long>(osz), sc_same ? "identical" : "DIFFER");
  check(nd == 0, c.name + ": out bit-identical");
  check(sc_same, c.name + ": part_o / part_m / part_l bit-identical");
}
}  // namespace

int main() {
  // ---- the geometry the task names: work-group 256 = 2 dims x 16 heads, 32 private accumulators, V shared ----
  std::printf("[geometry] kFWG %d (work-group), kFDims %d dims/item, kHG %d heads/item -> %d private accumulators; FastCoreReg %zu B, FastCoreSlm %zu B (%.1f KiB), old CoreSlm %zu B (%.1f KiB)\n", A::kFWG, A::kFDims, A::kHG,
              A::kHG * A::kFDims, sizeof(A::FastCoreReg), sizeof(A::FastCoreSlm), sizeof(A::FastCoreSlm) / 1024.0, sizeof(A::CoreSlm), sizeof(A::CoreSlm) / 1024.0);
  check(A::kFWG == 256 && A::kFDims == 2 && A::kHG * A::kFDims == 32, "work-group 256 = 2 dims x 16 heads, 32 accumulators");
  check(sizeof(A::FastCoreReg) == 32 * sizeof(float), "FastCoreReg is exactly the 32 fp32 accumulators");

  // ---- the c501b decode-shape grid at ctx 4K: rows {1, 4, 16} x hgroups {1, 4} x nsplit {5, 10} ----
  for (int R : {1, 4, 16})
    for (int hg : {1, 4})
      for (int ns : {5, 10})
        run_cfg(Cfg{"rows" + std::to_string(R) + " hg" + std::to_string(hg) + " ns" + std::to_string(ns), R, hg, ns});

  // ---- the edges the old core's gates cover, on the fast mapping ----
  run_cfg(Cfg{"round_p off", 4, 4, 10, 4096 - 1, 2048, false, 1.f, false});
  run_cfg(Cfg{"round_p off small", 1, 1, 5});
  run_cfg(Cfg{"sharp softmax (mag 3)", 4, 4, 5, 4096 - 1, 2048, false, 3.f, true});
  run_cfg(Cfg{"cid -1 holes inside", 4, 1, 10, 4096 - 1, 2048, true, 1.f, true});
  run_cfg(Cfg{"window-only layer", 16, 4, 5, 4096 - 1, 0, false, 1.f, true});
  run_cfg(Cfg{"pos 0, window-only, ns 10 (empty splits)", 1, 1, 10, 0, 0, false, 1.f, true});
  run_cfg(Cfg{"partial window tile (pos 0..3)", 4, 1, 5, 0, 2048, false, 1.f, true});
  {
    // explicit ncid-zero variant: the cid array present but every selected row invalid (window only through the cid path)
    const int R = 2, hg = 1, ns = 5;
    std::vector<int64_t> pos(R, 4096);
    std::vector<uint16_t> q = rand_rows(static_cast<int64_t>(R) * hg * A::kHG * A::kD, 1, 1.f);
    std::vector<uint16_t> win = rand_rows(static_cast<int64_t>(R) * A::kWindow * A::kD, 1, 1.f);
    std::vector<uint16_t> pool = rand_rows(2048, A::kD, 1.f);
    std::vector<int32_t> cid(static_cast<size_t>(R) * A::kTopk, 7), ncid(static_cast<size_t>(R), 0);
    std::vector<float> sink(static_cast<size_t>(hg) * A::kHG, 0.5f);
    const std::vector<float> inv = A::inv_freq_f32(64, 160000.0, 65536, 16.0, 32.0, 1.0);
    A::CoreArgs ca;
    ca.tokens = R;
    ca.hgroups = hg;
    ca.nsplit = ns;
    ca.q = q.data();
    ca.pos = pos.data();
    ca.win_ring = true;
    ca.win = win.data();
    ca.win_tok_stride = static_cast<int64_t>(A::kWindow) * A::kD;
    ca.pool = pool.data();
    ca.cid = cid.data();
    ca.cid_w = A::kTopk;
    ca.ncid = ncid.data();
    ca.sink = sink.data();
    ca.inv = inv.data();
    ca.scale = 0.044194174f;
    const int64_t osz = static_cast<int64_t>(R) * hg * A::kHG * A::kD;
    std::vector<uint16_t> o1(static_cast<size_t>(osz), 0), o2(static_cast<size_t>(osz), 0);
    std::vector<float> s1(A::core_scratch_floats(ca), 0.f), s2(A::core_scratch_floats(ca), 0.f);
    const int64_t per_o = static_cast<int64_t>(R) * hg * ns * A::kHG * A::kD, per_ml = static_cast<int64_t>(R) * hg * ns * A::kHG;
    ca.out = o1.data();
    ca.part_o = s1.data();
    ca.part_m = s1.data() + per_o;
    ca.part_l = s1.data() + per_o + per_ml;
    A::core_cpu(ca);
    ca.out = o2.data();
    ca.part_o = s2.data();
    ca.part_m = s2.data() + per_o;
    ca.part_l = s2.data() + per_o + per_ml;
    A::core_fast_cpu(ca);
    size_t nd = 0;
    for (int64_t i = 0; i < osz; ++i) nd += o1[static_cast<size_t>(i)] != o2[static_cast<size_t>(i)];
    std::printf("cfg %-38s out words differing %zu of %lld, partials %s\n", "ncid 0 zeroed (explicit)", nd, static_cast<long long>(osz), s1 == s2 ? "identical" : "DIFFER");
    check(nd == 0 && s1 == s2, "ncid 0 zeroed (explicit): bit-identical");
  }

  // ---- the A/B switch: XEN_DS41_CORE_FAST default ON, "0" = the old core for A/B (as idx_fast.hpp) ----
  std::printf("[switch] XEN_DS41_CORE_FAST: default ON, \"0\" = the old core for A/B\n");
  unsetenv("XEN_DS41_CORE_FAST");
  check(xenithium::ds41::core_fast::enabled(), "unset = ON (default)");
  setenv("XEN_DS41_CORE_FAST", "", 1);
  check(xenithium::ds41::core_fast::enabled(), "empty = ON (default)");
  setenv("XEN_DS41_CORE_FAST", "1", 1);
  check(xenithium::ds41::core_fast::enabled(), "\"1\" = ON");
  setenv("XEN_DS41_CORE_FAST", "0", 1);
  check(!xenithium::ds41::core_fast::enabled(), "\"0\" = OFF (old core)");
  unsetenv("XEN_DS41_CORE_FAST");

  std::printf("ds41-core-fast: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}