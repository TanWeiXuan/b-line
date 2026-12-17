// Xenithium · ds41 XF4 fast MoE column: bitwise gate against the old functions (host only).
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41/moe_body.hpp"

using namespace xenithium::kernels::ds41;
static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char *what, long long i = -1) {
  if (ok) ++g_pass;
  else { ++g_fail; std::printf("FAIL %s %lld\n", what, i); }
}
static uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
static bool same(float a, float b) { return bits(a) == bits(b) || (std::isnan(a) && std::isnan(b)); }

static std::mt19937_64 rng(12345);
static float bf16_val(float f) { return bf16_round(f); }
static float rand_x(int mode) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const int r = static_cast<int>(rng() % 40);
  if (r == 0) return -0.0f;
  if (r == 1) return 0.0f;
  if (r == 2) return bf16_val(u(rng) * 3.0e37f);
  if (r == 3) return bf16_val(u(rng) * 1.0e-30f);
  return bf16_val(u(rng) * (mode ? 8.f : 1.f));
}
static uint8_t rand_scale() {
  const int r = static_cast<int>(rng() % 50);
  if (r == 0) return 0;
  if (r == 1) return 1;
  if (r == 2) return 254;
  return static_cast<uint8_t>(110 + rng() % 30);
}
struct Expert {
  int n, k;
  std::vector<uint8_t> codes, s8;
  Expert(int n_, int k_) : n(n_), k(k_), codes(static_cast<size_t>(n_) * k_ / 2), s8(static_cast<size_t>(k_ / 32) * n_) {
    for (auto &c : codes) c = static_cast<uint8_t>(rng());
    for (auto &s : s8) s = rand_scale();
  }
};

int main() {
  // (a) decode
  for (unsigned c = 0; c < 16; ++c) check(bits(e2m1_fast(c)) == bits(e2m1_value(c)), "e2m1", c);
  for (unsigned b = 0; b < 256; ++b) check(same(e8m0_fast(static_cast<uint8_t>(b)), e8m0_value(static_cast<uint8_t>(b))), "e8m0", b);
  check(bits(e2m1_fast(8)) == 0x80000000u, "e2m1 -0");
  check(bits(e8m0_fast(0)) == 0x00400000u, "e8m0 subnormal");

  // (b) columns
  struct Shape { const char *name; int n, k, step; };
  const Shape shapes[] = {{"gate_up", 4608, 5120, 8}, {"down", 5120, 2304, 1}};
  for (const auto &sh : shapes) {
    Expert ex(sh.n, sh.k);
    const int kg = sh.k / kMoeGroup;
    for (int mode = 0; mode < 2; ++mode) {
      std::vector<float> x(sh.k);
      for (auto &v : x) v = rand_x(mode);
      for (int t = 0; t < 120; ++t) {
        const int col = t == 0 ? 0 : t == 1 ? sh.n - 1 : static_cast<int>(rng() % sh.n);
        for (int first = 0; first < sh.step && first < 8; first += (sh.step > 1 ? 3 : 1)) {
          const float o = xf4_col_groups(ex.codes.data(), ex.s8.data(), sh.n, col, first, sh.step, kg, x.data(), 0);
          const float f = xf4_col_groups_fast(ex.codes.data(), ex.s8.data(), sh.n, col, first, sh.step, kg, x.data(), 0);
          check(same(o, f), sh.name, col);
        }
      }
    }
    // all-negative-zero / zero x, all codes zero-ish: sign of zero
    std::vector<float> xz(sh.k, -0.0f);
    for (int col = 0; col < 64; ++col)
      check(same(xf4_col_groups(ex.codes.data(), ex.s8.data(), sh.n, col, 0, sh.step, kg, xz.data(), 0),
                 xf4_col_groups_fast(ex.codes.data(), ex.s8.data(), sh.n, col, 0, sh.step, kg, xz.data(), 0)), "negzero", col);
  }

  // (c) full emulation, 6 picks
  {
    const int hidden = 5120, inter = 2304, nt = 2 * inter, kgu = hidden / kMoeGroup, kgd = inter / kMoeGroup, topk = 6, splits = 8;
    std::vector<Expert> gu, dn;
    for (int i = 0; i < topk; ++i) { gu.emplace_back(nt, hidden); dn.emplace_back(hidden, inter); }
    const int ids[6] = {17, 3, 250, 99, 4, 130};
    std::vector<float> x(hidden);
    for (auto &v : x) v = rand_x(0);
    const float wts[6] = {0.3f, 1.2f, 0.07f, 2.5f, 0.9f, 0.5f};
    auto gate_up = [&](bool fast, int p, int col) {
      float parts_g[8], parts_u[8];
      for (int ks = 0; ks < splits; ++ks) {
        auto f = fast ? xf4_col_groups_fast<float> : xf4_col_groups<float>;
        parts_g[ks] = f(gu[p].codes.data(), gu[p].s8.data(), nt, col, ks, splits, kgu, x.data(), 0);
        parts_u[ks] = f(gu[p].codes.data(), gu[p].s8.data(), nt, inter + col, ks, splits, kgu, x.data(), 0);
      }
      float g = 0.f, u = 0.f;
      for (int j = 0; j < splits; ++j) { g += parts_g[j]; u += parts_u[j]; }
      return swiglu_clamped_ref(g, u, 10.f, wts[p]);
    };
    for (int t = 0; t < 24; ++t) {
      const int dcol = static_cast<int>(rng() % hidden);
      const int gcols[6] = {0, 1, 2303, static_cast<int>(rng() % inter), static_cast<int>(rng() % inter), static_cast<int>(rng() % inter)};
      (void)gcols;
      // act for all inter columns would be 2304 x 6 x 16 col fns; instead check act at 3 random cols per pick and down on random acts built from them
      for (int p = 0; p < topk; ++p) {
        const int c = static_cast<int>(rng() % inter);
        check(same(gate_up(false, p, c), gate_up(true, p, c)), "gate_up", c);
      }
      // down: act[p] full (nc = inter) vector, from random bf16 values
      std::vector<std::vector<float>> act(topk, std::vector<float>(inter));
      for (auto &a : act) for (auto &v : a) v = rand_x(0);
      for (int fastsel = 0; fastsel < 2; ++fastsel) (void)fastsel;
      float res[2];
      for (int fast = 0; fast < 2; ++fast) {
        float parts[8] = {};
        for (int p = 0; p < topk; ++p) {
          const float part = fast ? xf4_col_groups_fast(dn[p].codes.data(), dn[p].s8.data(), hidden, dcol, 0, 1, kgd, act[p].data(), 0)
                                  : xf4_col_groups(dn[p].codes.data(), dn[p].s8.data(), hidden, dcol, 0, 1, kgd, act[p].data(), 0);
          parts[p] = bf16_round(part);
        }
        int ord[8];
        const int n = moe_pick_order(ids, topk, ord);
        float a = 0.f;
        for (int i = 0; i < n; ++i) a += parts[ord[i]];
        res[fast] = a;
      }
      check(same(res[0], res[1]), "down", dcol);
    }
  }
  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
