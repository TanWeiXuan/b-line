// Xenithium · ds41 XF4 H column test (host only): xf4_col_groups_h / xf4_col2_groups_h == xf4_col_groups == xf4_col_groups_v8, bitwise.
#include <cstdio>
#include <random>
#include <vector>

#include "ds41/moe_body.hpp"
#include "xf4_h.hpp"
#include "xf4_v8.hpp"

using namespace xenithium::kernels::ds41;
static long g_pass = 0, g_fail = 0;
static void check(bool ok, const char *what, long long i = -1, long long j = -1) {
  if (ok) ++g_pass;
  else { ++g_fail; if (g_fail < 30) std::printf("FAIL %s %lld %lld\n", what, i, j); }
}
static uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
static bool same(float a, float b) { return bits(a) == bits(b) || (a != a && b != b); }  // NaN scale (255) gives some NaN
static std::mt19937_64 rng(4242);

static uint8_t rand_scale() {
  static const uint8_t special[] = {0, 1, 100, 127, 140, 200, 254};
  const int r = static_cast<int>(rng() % 10);
  if (r < 3) return special[rng() % 7];
  return static_cast<uint8_t>(110 + rng() % 35);
}
static float rand_mag() {
  const int r = static_cast<int>(rng() % 40);
  if (r == 0) return 0.f;
  if (r == 1) return -0.f;
  std::uniform_real_distribution<float> e(-6.f, 4.f), u(0.f, 1.f);
  float v = std::pow(10.f, e(rng)) * (0.5f + u(rng));
  return (rng() & 1) ? v : -v;
}
static float rand_x_fp32() { return rand_mag(); }
static float rand_x_bf16() { return bf16_round(rand_mag()); }

struct Mat { int k, n; std::vector<uint8_t> codes, s8, s8v8; };
static Mat make(int k, int n) {
  Mat m{k, n, {}, {}, {}};
  m.codes.resize(static_cast<size_t>(k) * n / 2);
  for (auto &c : m.codes) c = static_cast<uint8_t>(rng());
  m.s8.resize(static_cast<size_t>(k / 32) * n);
  for (auto &c : m.s8) c = rand_scale();
  m.s8v8.resize(m.s8.size());
  xenithium::ds41::xf4_v8::relayout(m.s8.data(), m.s8v8.data(), n, k / 128);
  return m;
}

template <class T, class F>
static void run_shape(const char *name, int k, int n, int ks_count, int step, int ncols, F gen, bool vs_ref = true) {
  const Mat m = make(k, n);
  std::vector<T> x(k);
  for (int rep = 0; rep < 3; ++rep) {
    for (auto &v : x) v = static_cast<T>(gen());
    for (int i = 0; i < ncols; ++i) {
      const int col = static_cast<int>(rng() % n), col2 = static_cast<int>(rng() % n);
      for (int ks = 0; ks < ks_count; ++ks) {
        const int gs = step;  // k-split stride
        const float ref = xf4_col_groups(m.codes.data(), m.s8.data(), n, col, ks, gs, k / 128, x.data(), 0);
        const float v8 = xf4_col_groups_v8(m.codes.data(), m.s8v8.data(), n, col, ks, gs, k / 128, x.data(), 0);
        const float h = xf4_col_groups_h(m.codes.data(), m.s8v8.data(), n, col, ks, gs, k / 128, x.data(), 0);
        if (vs_ref) check(same(h, ref), name, col, ks);
        check(same(h, v8), name, col, ks);
        float ra, rb;
        xf4_col2_groups_h(m.codes.data(), m.s8v8.data(), n, col, col2, ks, gs, k / 128, x.data(), 0, ra, rb);
        const float h2 = xf4_col_groups_h(m.codes.data(), m.s8v8.data(), n, col2, ks, gs, k / 128, x.data(), 0);
        check(same(ra, h), "col2.a", col, ks);
        check(same(rb, h2), "col2.b", col2, ks);
      }
    }
  }
  std::printf("%s done\n", name);
}

int main() {
  // (1) the 16 codes
  for (unsigned c = 0; c < 16; ++c) {
    const uint32_t hp = e2m1_pair_half_bits(c | (((15u - c) & 15u) << 4));
    const float lo = xf4_h_to_float(hp & 0xFFFFu) * 16384.f, hi = xf4_h_to_float(hp >> 16) * 16384.f;
    check(bits(lo) == bits(e2m1_value(c)), "code lo", c);
    check(bits(hi) == bits(e2m1_value(15u - c)), "code hi", c);
  }
  // (2) + (3)
  run_shape<float>("gate_up bf16x", 5120, 4608, 8, 8, 400, rand_x_bf16);
  // full-mantissa fp32 x: w * x is not exact in fp32, so the fma V8 column itself differs from xf4_col_groups; H must equal V8 only
  run_shape<float>("gate_up fp32x (vs v8)", 5120, 4608, 8, 8, 200, rand_x_fp32, false);
  run_shape<float>("down fp32x (vs v8)", 2304, 5120, 1, 1, 800, rand_x_fp32, false);
  run_shape<float>("down bf16-valued x", 2304, 5120, 1, 1, 800, rand_x_bf16);
    // x as real bf16 type too, if the kernels take it (device type); here the host twin uses float
  std::printf("pass %ld fail %ld\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
