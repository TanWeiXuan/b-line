// Xenithium · ds41 expert-grouped prefill MoE (moe_gate_up_grouped / moe_down_grouped): bitwise gate against the per-row kernels (host only).
// The per-row side transcribes moe_gate_up / moe_down of src/kernels/ds41/moe.cpp (the explicit branch chain); the grouped side mirrors the grouped
// kernels' control flow (counting sort with a shuffled slot order standing in for the atomics, chunks of kSlotChunk slots per slm round, 8 slot
// sub-lanes in the down kernel, the bf16-bits part buffer, the combine) on the same moe_body.hpp column functions.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41/moe_body.hpp"
#include "xf4_v8.hpp"

using namespace xenithium::kernels::ds41;
static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char *what, long long i = -1) {
  if (ok) ++g_pass;
  else { ++g_fail; if (g_fail < 30) std::printf("FAIL %s %lld\n", what, i); }
}
static uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
static bool same(float a, float b) { return bits(a) == bits(b); }
static std::mt19937_64 rng(777);

constexpr int kItems = 128, kLanes = 16, kSplits = 8, kSlotChunk = 4;
struct Shape { int hidden = 512, inter = 256, topk = 6, c0 = 0, nc = 256; float limit = 10.f; };

struct Expert {
  std::vector<uint8_t> gu_codes, gu_s8, gu_s8v8, dn_codes, dn_s8, dn_s8v8;
  std::vector<uint16_t> gu_sc, dn_sc;
};
static uint16_t rand_half() { return static_cast<uint16_t>(((rng() & 1) << 15) | ((8 + rng() % 14) << 10) | (rng() & 1023)); }
static uint8_t rand_scale() { const int r = static_cast<int>(rng() % 50); return r == 0 ? 0 : (r == 1 ? 254 : static_cast<uint8_t>(112 + rng() % 24)); }
static Expert make_expert(const Shape &s) {
  Expert e;
  const int gn = 2 * s.inter, gk = s.hidden, dn = s.hidden, dk = s.inter;
  e.gu_codes.resize(static_cast<size_t>(gn) * gk / 2); e.dn_codes.resize(static_cast<size_t>(dn) * dk / 2);
  for (auto &c : e.gu_codes) c = static_cast<uint8_t>(rng());
  for (auto &c : e.dn_codes) c = static_cast<uint8_t>(rng());
  e.gu_s8.resize(static_cast<size_t>(gk / 32) * gn); e.dn_s8.resize(static_cast<size_t>(dk / 32) * dn);
  for (auto &c : e.gu_s8) c = rand_scale();
  for (auto &c : e.dn_s8) c = rand_scale();
  e.gu_s8v8.resize(e.gu_s8.size()); e.dn_s8v8.resize(e.dn_s8.size());
  xenithium::ds41::xf4_v8::relayout(e.gu_s8.data(), e.gu_s8v8.data(), gn, gk / 128);
  xenithium::ds41::xf4_v8::relayout(e.dn_s8.data(), e.dn_s8v8.data(), dn, dk / 128);
  e.gu_sc.resize(static_cast<size_t>(gk / 128) * gn); e.dn_sc.resize(static_cast<size_t>(dk / 128) * dn);
  for (auto &c : e.gu_sc) c = rand_half();
  for (auto &c : e.dn_sc) c = rand_half();
  return e;
}
static float rand_x() {
  std::uniform_real_distribution<float> u(-2.f, 2.f);
  const int r = static_cast<int>(rng() % 60);
  if (r == 0) return -0.0f;
  if (r == 1) return bf16_round(u(rng) * 1e-30f);
  return bf16_round(u(rng));
}

// ---- the per-row kernels, transcribed --------------------------------------------------------------------------------------------------
static void ref_gate_up(const Shape &s, bool xf4, int mode, int rows, const std::vector<float> &x, const std::vector<int> &idx, const std::vector<float> &w,
                        const std::vector<Expert> &ex, const std::vector<int> &ext, std::vector<float> &act) {
  const int ntile = s.nc / kMoeTile;
  act.assign(static_cast<size_t>(rows) * s.topk * s.nc, 0.f);
  for (int rj = 0; rj < rows * s.topk; ++rj)
    for (int tile = 0; tile < ntile; ++tile) {
      std::vector<float> slm(2 * kItems);
      const int row = rj / s.topk;
      const int e = (!ext.empty() && ext[rj] >= 0) ? -1 : idx[rj];
      const int nt = 2 * s.inter, kg = s.hidden / kMoeGroup;
      for (int lid = 0; lid < kItems; ++lid) {
        const int lane = lid % kLanes, ks = lid / kLanes, col = s.c0 + tile * kMoeTile + lane;
        float pg = 0.f, pu = 0.f;
        if (e >= 0) {
          const float *xr = x.data() + static_cast<int64_t>(row) * s.hidden;
          const Expert &E = ex[e];
          if (xf4) {
            if (mode == 3) {
              xf4_col2_groups_h(E.gu_codes.data(), E.gu_s8v8.data(), nt, col, s.inter + col, ks, kSplits, kg, xr, 0, pg, pu);
            } else if (mode == 2) {
              pg = xf4_col_groups_v8(E.gu_codes.data(), E.gu_s8v8.data(), nt, col, ks, kSplits, kg, xr, 0);
              pu = xf4_col_groups_v8(E.gu_codes.data(), E.gu_s8v8.data(), nt, s.inter + col, ks, kSplits, kg, xr, 0);
            } else if (mode == 1) {
              pg = xf4_col_groups_fast(E.gu_codes.data(), E.gu_s8.data(), nt, col, ks, kSplits, kg, xr, 0);
              pu = xf4_col_groups_fast(E.gu_codes.data(), E.gu_s8.data(), nt, s.inter + col, ks, kSplits, kg, xr, 0);
            } else {
              pg = xf4_col_groups(E.gu_codes.data(), E.gu_s8.data(), nt, col, ks, kSplits, kg, xr, 0);
              pu = xf4_col_groups(E.gu_codes.data(), E.gu_s8.data(), nt, s.inter + col, ks, kSplits, kg, xr, 0);
            }
          } else {
            pg = w4_col_groups(E.gu_codes.data(), E.gu_sc.data(), nt, col, ks, kSplits, kg, xr, 0);
            pu = w4_col_groups(E.gu_codes.data(), E.gu_sc.data(), nt, s.inter + col, ks, kSplits, kg, xr, 0);
          }
        }
        slm[lid] = pg; slm[kItems + lid] = pu;
      }
      for (int lane = 0; lane < kLanes; ++lane) {
        float g = 0.f, u = 0.f;
        for (int j = 0; j < kSplits; ++j) { g += slm[j * kLanes + lane]; u += slm[kItems + j * kLanes + lane]; }
        float v = 0.f;
        if (e >= 0) v = swiglu_clamped_ref(g, u, s.limit, w[rj]);
        act[static_cast<int64_t>(rj) * s.nc + tile * kMoeTile + lane] = v;
      }
    }
}
static void ref_down(const Shape &s, bool xf4, int mode, int rows, const std::vector<int> &idx, const std::vector<Expert> &ex, const std::vector<float> &act,
                     const std::vector<int> &ext_sel, const std::vector<float> &ext, std::vector<float> &y) {
  const int ntile = s.hidden / kMoeTile;
  y.assign(static_cast<size_t>(rows) * s.hidden, 0.f);
  for (int row = 0; row < rows; ++row)
    for (int tile = 0; tile < ntile; ++tile) {
      std::vector<float> slm(kItems);
      const int g0 = s.c0 / kMoeGroup, g1 = g0 + s.nc / kMoeGroup;
      for (int lid = 0; lid < kItems; ++lid) {
        const int lane = lid % kLanes, j = lid / kLanes, col = tile * kMoeTile + lane;
        float part = 0.f;
        if (j < s.topk) {
          const int e = idx[static_cast<int64_t>(row) * s.topk + j];
          const float *ax = act.data() + (static_cast<int64_t>(row) * s.topk + j) * s.nc;
          const int xs = ext_sel.empty() ? -1 : ext_sel[static_cast<int64_t>(row) * s.topk + j];
          if (e >= 0 && xs >= 0) part = ext[static_cast<int64_t>(xs) * s.hidden + col];
          else if (e >= 0) {
            const Expert &E = ex[e];
            if (!xf4) part = w4_col_groups(E.dn_codes.data(), E.dn_sc.data(), s.hidden, col, g0, 1, g1, ax, g0);
            else if (mode == 3) part = xf4_col_groups_h(E.dn_codes.data(), E.dn_s8v8.data(), s.hidden, col, g0, 1, g1, ax, g0);
            else if (mode == 2) part = xf4_col_groups_v8(E.dn_codes.data(), E.dn_s8v8.data(), s.hidden, col, g0, 1, g1, ax, g0);
            else if (mode == 1) part = xf4_col_groups_fast(E.dn_codes.data(), E.dn_s8.data(), s.hidden, col, g0, 1, g1, ax, g0);
            else part = xf4_col_groups(E.dn_codes.data(), E.dn_s8.data(), s.hidden, col, g0, 1, g1, ax, g0);
          }
        }
        slm[lid] = bf16_round(part);
      }
      for (int lane = 0; lane < kLanes; ++lane) {
        float a = 0.f;
        int ord[8];
        const int n = moe_pick_order(idx.data() + static_cast<int64_t>(row) * s.topk, s.topk, ord);
        for (int i = 0; i < n; ++i) a += slm[ord[i] * kLanes + lane];
        y[static_cast<int64_t>(row) * s.hidden + tile * kMoeTile + lane] = a;
      }
    }
}

// ---- the grouped kernels, mirrored ----------------------------------------------------------------------------------------------------
struct Grp { int nd = 0; std::vector<int> ex_id, start, slots; };
static Grp build(int rows, int topk, int n_routed, const std::vector<int> &idx, const std::vector<int> &ext) {
  Grp g;
  std::vector<int> cur(n_routed, 0), slots_tmp;
  const int np = rows * topk;
  auto valid = [&](int rj) { const int e = idx[rj]; return e >= 0 && e < n_routed && !(!ext.empty() && ext[rj] >= 0); };
  for (int rj = 0; rj < np; ++rj) if (valid(rj)) ++cur[idx[rj]];
  g.start.assign(n_routed + 1, 0); g.ex_id.assign(n_routed, 0);
  int pos = 0;
  for (int e = 0; e < n_routed; ++e) if (cur[e] > 0) { g.ex_id[g.nd] = e; g.start[g.nd] = pos; const int c = cur[e]; cur[e] = pos; pos += c; ++g.nd; }
  g.start[g.nd] = pos;
  g.slots.assign(np, -1);
  std::vector<int> order(np);  // the atomics' arrival order is arbitrary: shuffle it
  for (int i = 0; i < np; ++i) order[i] = i;
  std::shuffle(order.begin(), order.end(), rng);
  for (int rj : order) if (valid(rj)) g.slots[cur[idx[rj]]++] = rj;
  return g;
}
static void grouped_gate_up(const Shape &s, bool xf4, int mode, int rows, int n_routed, const std::vector<float> &x, const std::vector<int> &idx, const std::vector<float> &w,
                            const std::vector<Expert> &ex, const std::vector<int> &ext, const Grp &g, std::vector<float> &act) {
  const int ntile = s.nc / kMoeTile, np = rows * s.topk;
  act.assign(static_cast<size_t>(np) * s.nc, 12345.f);  // poison: every element must be written
  for (int rj = 0; rj < np; ++rj) {
    const int e = idx[rj];
    if (!(e >= 0 && e < n_routed) || (!ext.empty() && ext[rj] >= 0)) for (int c = 0; c < s.nc; ++c) act[static_cast<int64_t>(rj) * s.nc + c] = 0.f;
  }
  for (int gid = 0; gid < std::max(1, std::min(np, n_routed)); ++gid) {
    if (gid >= g.nd) continue;
    const int e = g.ex_id[gid], s0 = g.start[gid], s1 = g.start[gid + 1];
    const Expert &E = ex[e];
    for (int tile = 0; tile < ntile; ++tile) {
      std::vector<float> slm(2 * kItems * kSlotChunk);
      const int nt = 2 * s.inter, kg = s.hidden / kMoeGroup;
      for (int base = s0; base < s1; base += kSlotChunk) {
        const int nb = std::min(kSlotChunk, s1 - base);
        for (int lid = 0; lid < kItems; ++lid) {
          const int lane = lid % kLanes, ks = lid / kLanes, col = s.c0 + tile * kMoeTile + lane;
          for (int b = 0; b < nb; ++b) {
            const int rj = g.slots[base + b];
            const float *xr = x.data() + static_cast<int64_t>(rj / s.topk) * s.hidden;
            const float pg = moe_col_dot(xf4, mode, E.gu_codes.data(), E.gu_sc.data(), mode >= 2 ? E.gu_s8v8.data() : E.gu_s8.data(), nt, col, ks, kSplits, kg, xr, 0);
            const float pu = moe_col_dot(xf4, mode, E.gu_codes.data(), E.gu_sc.data(), mode >= 2 ? E.gu_s8v8.data() : E.gu_s8.data(), nt, s.inter + col, ks, kSplits, kg, xr, 0);
            slm[b * 2 * kItems + lid] = pg; slm[b * 2 * kItems + kItems + lid] = pu;
          }
        }
        for (int lane = 0; lane < kLanes; ++lane)
          for (int b = 0; b < nb; ++b) {
            float gg = 0.f, u = 0.f;
            for (int j = 0; j < kSplits; ++j) { gg += slm[b * 2 * kItems + j * kLanes + lane]; u += slm[b * 2 * kItems + kItems + j * kLanes + lane]; }
            const int rj = g.slots[base + b];
            act[static_cast<int64_t>(rj) * s.nc + tile * kMoeTile + lane] = swiglu_clamped_ref(gg, u, s.limit, w[rj]);
          }
      }
    }
  }
}
static void grouped_down(const Shape &s, bool xf4, int mode, int rows, int n_routed, const std::vector<int> &idx, const std::vector<Expert> &ex, const std::vector<float> &act,
                         const std::vector<int> &ext_sel, const std::vector<float> &ext, const Grp &g, std::vector<float> &y) {
  const int ntile = s.hidden / kMoeTile, np = rows * s.topk;
  std::vector<uint16_t> part(static_cast<size_t>(np) * s.hidden, 0xdead);
  const int g0 = s.c0 / kMoeGroup, g1 = g0 + s.nc / kMoeGroup;
  for (int gid = 0; gid < g.nd; ++gid) {
    const int e = g.ex_id[gid], s0 = g.start[gid], s1 = g.start[gid + 1];
    const Expert &E = ex[e];
    for (int tile = 0; tile < ntile; ++tile)
      for (int lid = 0; lid < kItems; ++lid) {
        const int lane = lid % kLanes, sub = lid / kLanes, col = tile * kMoeTile + lane;
        for (int si = s0 + sub; si < s1; si += kSplits) {
          const int rj = g.slots[si];
          const float *ax = act.data() + static_cast<int64_t>(rj) * s.nc;
          const float p = moe_col_dot(xf4, mode, E.dn_codes.data(), E.dn_sc.data(), mode >= 2 ? E.dn_s8v8.data() : E.dn_s8.data(), s.hidden, col, g0, 1, g1, ax, g0);
          part[static_cast<int64_t>(rj) * s.hidden + col] = static_cast<uint16_t>(bits(bf16_round(p)) >> 16);
        }
      }
  }
  y.assign(static_cast<size_t>(rows) * s.hidden, 777.f);
  for (int64_t i = 0; i < static_cast<int64_t>(rows) * s.hidden; ++i) {
    const int row = static_cast<int>(i / s.hidden), col = static_cast<int>(i % s.hidden);
    int ord[8];
    const int n = moe_pick_order(idx.data() + static_cast<int64_t>(row) * s.topk, s.topk, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) {
      const int64_t rj = static_cast<int64_t>(row) * s.topk + ord[k];
      const int xs = ext_sel.empty() ? -1 : ext_sel[rj];
      a += xs >= 0 ? bf16_round(ext[static_cast<int64_t>(xs) * s.hidden + col]) : std::bit_cast<float>(static_cast<uint32_t>(part[rj * s.hidden + col]) << 16);
    }
    y[i] = a;
  }
  (void)ntile; (void)n_routed;
}

static void run_case(const char *name, const Shape &s, int n_routed, int ndistinct, int rows, bool xf4, int mode, bool with_ext, const std::vector<Expert> &ex, const std::vector<int> &pool) {
  const int np = rows * s.topk;
  std::vector<float> x(static_cast<size_t>(rows) * s.hidden), w(np);
  for (auto &v : x) v = rand_x();
  for (auto &v : w) v = bf16_round(std::uniform_real_distribution<float>(0.f, 2.f)(rng));
  std::vector<int> idx(np);
  for (int r = 0; r < rows; ++r) {
    for (int j = 0; j < s.topk; ++j) {
      int e;
      if (rng() % 17 == 0) e = -1;
      else e = pool[rng() % std::min<size_t>(pool.size(), ndistinct)];
      idx[static_cast<size_t>(r) * s.topk + j] = e;
    }
  }
  std::vector<int> ext_sel; std::vector<float> ext;
  if (with_ext) {
    ext_sel.assign(np, -1);
    int k = 0;
    for (int rj = 0; rj < np && k < 8; rj += 5) if (idx[rj] >= 0) ext_sel[rj] = k++;
    ext.resize(static_cast<size_t>(8) * s.hidden);
    for (auto &v : ext) v = bf16_round(std::uniform_real_distribution<float>(-3.f, 3.f)(rng));
  }
  std::vector<float> act_r, act_g, y_r, y_g;
  ref_gate_up(s, xf4, mode, rows, x, idx, w, ex, ext_sel, act_r);
  const Grp g = build(rows, s.topk, n_routed, idx, ext_sel);
  grouped_gate_up(s, xf4, mode, rows, n_routed, x, idx, w, ex, ext_sel, g, act_g);
  bool ok = act_r.size() == act_g.size();
  for (size_t i = 0; ok && i < act_r.size(); ++i) ok = same(act_r[i], act_g[i]);
  check(ok, name);
  // the down input is the (shared) act; also feed a scrambled-but-bf16 act so the down is not only tested on swiglu output
  std::vector<float> act_in = act_r;
  for (size_t i = 0; i < act_in.size(); i += 3) act_in[i] = rand_x();
  ref_down(s, xf4, mode, rows, idx, ex, act_in, ext_sel, ext, y_r);
  grouped_down(s, xf4, mode, rows, n_routed, idx, ex, act_in, ext_sel, ext, g, y_g);
  ok = y_r.size() == y_g.size();
  for (size_t i = 0; ok && i < y_r.size(); ++i) ok = same(y_r[i], y_g[i]);
  check(ok, (std::string(name) + " y").c_str());
  // list sanity: every valid slot appears exactly once
  std::vector<int> seen(np, 0);
  for (int i = 0; i < g.start[g.nd]; ++i) ++seen[g.slots[i]];
  int expect = 0;
  for (int rj = 0; rj < np; ++rj) { const bool v = idx[rj] >= 0 && !(with_ext && ext_sel[rj] >= 0); expect += v; check(seen[rj] == (v ? 1 : 0), "slot once", rj); }
  check(g.start[g.nd] == expect, "slot total");
}

int main() {
  Shape s;
  const int rows_list[] = {2, 8, 37, 300};
  for (int n_routed : {16, 384}) {
    std::vector<Expert> ex;
    for (int e = 0; e < n_routed; ++e) ex.push_back(make_expert(s));
    std::vector<int> pool(n_routed);
    for (int e = 0; e < n_routed; ++e) pool[e] = e;
    std::shuffle(pool.begin(), pool.end(), rng);
    const int ndistinct = n_routed == 16 ? 16 : 5;  // 384: a prefill hits few distinct experts
    for (int fmt = 0; fmt < 2; ++fmt)
      for (int mode = 0; mode < 4; ++mode) {
        if (fmt == 0 && mode > 0) continue;  // int4 has one column function
        for (int rows : rows_list) {
          char nm[96];
          std::snprintf(nm, sizeof nm, "nr%d %s mode%d rows%d", n_routed, fmt ? "xf4" : "w4", mode, rows);
          run_case(nm, s, n_routed, ndistinct, rows, fmt == 1, mode, false, ex, pool);
          if (rows == 8 || rows == 37) { std::strcat(nm, " ext"); run_case(nm, s, n_routed, ndistinct, rows, fmt == 1, mode, true, ex, pool); }
        }
      }
  }
  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail != 0;
}
