// Xenithium · ds41 XF4 V8 test (XEN_DS41_XF4_V8): host only, plain g++, never opens a device. The switch flips three things together;
// every output must stay bit identical to the switch-off path:
//   (1) relayout round trip; (2) repack_expert_xf4 with the switch off / on: same codes, permuted scales; slice_expert_slot on re-laid slots;
//   (3) xf4_col_groups_v8 on re-laid scales == xf4_col_groups on the original scales, bitwise (gate_up and down shapes, edge scale bytes, NaN as NaN);
//   (4) the CPU expert kernel with the switch on, on re-laid slots == the kernel with the switch off on the original slots.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "cpu_experts.hpp"
#include "device_weights.hpp"
#include "expert_pool.hpp"
#include "ds41/moe_body.hpp"
#include "xf4_v8.hpp"

namespace A = xenithium::arch::ds41;
namespace K = xenithium::kernels::ds41;
namespace V = xenithium::ds41::xf4_v8;
static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static uint16_t f2bf_bits(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
static float bf2f(uint16_t b) { const uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static bool same_nan(float a, float b) { return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, 4) == 0; }

// scale byte: random in [lo, hi] with sprinkled edge values 0, 1, 254 and (nan) 255
static uint8_t scale_byte(std::mt19937 &rng, int lo, int hi, bool edge, bool nan) {
  int v = lo + static_cast<int>(rng() % (hi - lo + 1));
  if (edge && rng() % 40 == 0) { const int e[3] = {0, 1, 254}; v = e[rng() % 3]; }
  if (nan && rng() % 500 == 0) v = 255;
  return static_cast<uint8_t>(v);
}

// ---- (1) relayout -----------------------------------------------------------------------------------------------------------------
static void test_relayout() {
  std::mt19937 rng(1);
  for (int64_t n : {16, 32, 48, 4608, 5120}) for (int64_t groups : {1, 2, 5, 18}) {
    const int64_t bytes = 4 * groups * n;
    std::vector<uint8_t> in(bytes), fwd(bytes), back(bytes);
    for (auto &b : in) b = rng() & 255;
    V::relayout(in.data(), fwd.data(), n, groups);
    V::relayout_inverse(fwd.data(), back.data(), n, groups);
    CHECK(in == back, "relayout round trip n=%lld groups=%lld", (long long)n, (long long)groups);
    // the documented mapping [k/128][n/16][lane][4]: byte of (g, tile, lane, sb) = in[(g * 4 + sb) * n + tile * 16 + lane]
    bool ok = true;
    for (int64_t g = 0; g < groups && ok; ++g) for (int64_t t = 0; t < n / 16 && ok; ++t) for (int l = 0; l < 16; ++l) for (int sb = 0; sb < 4; ++sb)
      ok &= fwd[((g * (n / 16) + t) * 16 + l) * 4 + sb] == in[(g * 4 + sb) * n + t * 16 + l];
    CHECK(ok, "relayout mapping n=%lld groups=%lld", (long long)n, (long long)groups);
  }
}

// ---- scalar decode checks ----------------------------------------------------------------------------------------------------------
static void test_decode() {
  bool ok = true;
  for (unsigned c = 0; c < 16; ++c) { const float a = std::bit_cast<float>(K::e2m1_bits_v8(c)), b = K::e2m1_value(c); ok &= std::memcmp(&a, &b, 4) == 0; }
  CHECK(ok, "e2m1_bits_v8 == e2m1_value for all 16 codes (incl. -0.0)");
  ok = true;
  for (unsigned b = 0; b < 256; ++b) { const float x = K::e8m0_fast(static_cast<uint8_t>(b)), y = K::e8m0_value(static_cast<uint8_t>(b)); ok &= same_nan(x, y); }
  CHECK(ok, "e8m0_fast == e8m0_value for all 256 bytes");
  ok = true;  // no denormal input anywhere in the e2m1 decode
  for (unsigned c = 0; c < 16; ++c) { const uint32_t u = K::e2m1_bits_v8(c); ok &= (((u >> 23) & 255u) != 0) || (u & 0x7fffffffu) == 0; }
  CHECK(ok, "e2m1 decode yields only normal numbers or zero");
}

// ---- (3) the column ----------------------------------------------------------------------------------------------------------------
static void col_case(const char *tag, int n, int k, int gstep, std::mt19937 &rng, bool nan) {
  const int ng = k / 128, ntile = n / 16;
  std::vector<uint8_t> codes(static_cast<size_t>(ng) * ntile * 1024), s8(static_cast<size_t>(k / 32) * n), s8v(s8.size());
  for (auto &b : codes) b = rng() & 255;
  for (auto &b : s8) b = scale_byte(rng, 112, 130, true, nan);
  V::relayout(s8.data(), s8v.data(), n, ng);
  std::vector<float> x(k);
  std::normal_distribution<float> nd(0.f, 1.5f);
  for (auto &v : x) v = (rng() % 20 == 0) ? 0.f : bf2f(f2bf_bits(nd(rng)));
  int64_t cmp = 0, bad = 0, nans = 0;
  for (int first = 0; first < gstep; ++first)
    for (int col = 0; col < n; ++col) {
      const float a = K::xf4_col_groups(codes.data(), s8.data(), n, col, first, gstep, ng, x.data(), 0);
      const float b = K::xf4_col_groups_v8(codes.data(), s8v.data(), n, col, first, gstep, ng, x.data(), 0);
      ++cmp, bad += !same_nan(a, b), nans += std::isnan(a);
    }
  CHECK(bad == 0, "%s: v8 column == original column bitwise (%lld columns, %lld mismatches, %lld NaN)", tag, (long long)cmp, (long long)bad, (long long)nans);
  CHECK(!nan || nans > 0, "%s: NaN scales reach the output (%lld NaN; without NaN scales the 254 edge byte may still overflow to inf/NaN, both paths agree)", tag, (long long)nans);
  // TP-slice style call: x pointer at group x_group0, groups [g0, g1)
  const int g0 = ng / 3, g1 = ng;
  bad = 0;
  for (int col = 0; col < n; col += 7) {
    const float a = K::xf4_col_groups(codes.data(), s8.data(), n, col, g0, 1, g1, x.data() + g0 * 128, g0);
    const float b = K::xf4_col_groups_v8(codes.data(), s8v.data(), n, col, g0, 1, g1, x.data() + g0 * 128, g0);
    bad += !same_nan(a, b);
  }
  CHECK(bad == 0, "%s: v8 column with x_group0 == original (%lld mismatches)", tag, (long long)bad);
}
static void test_columns() {
  std::mt19937 rng(7);
  col_case("gate_up n=4608 k=5120 split 8", 4608, 5120, 8, rng, false);
  col_case("gate_up n=4608 k=5120 split 8 + NaN scales", 4608, 5120, 8, rng, true);
  col_case("down n=5120 k=2304", 5120, 2304, 1, rng, false);
  col_case("down n=5120 k=2304 + NaN scales", 5120, 2304, 1, rng, true);
}

// ---- (2) repack + slice ------------------------------------------------------------------------------------------------------------
struct Mat { int64_t n, k; std::vector<uint8_t> w, s; };
static Mat make_mat(int64_t n, int64_t k, std::mt19937 &rng) {
  Mat m; m.n = n; m.k = k; m.w.resize(n * k / 2); m.s.resize(n * k / 32);
  for (auto &b : m.w) b = rng() & 255;
  for (auto &b : m.s) b = scale_byte(rng, 100, 140, true, false);
  return m;
}
static A::Xf4View view(const Mat &m) { A::Xf4View v; v.n = m.n; v.k = m.k; v.w = m.w.data(); v.s = m.s.data(); return v; }

static void test_repack_slice(int hidden, int inter) {
  std::mt19937 rng(11);
  Mat g = make_mat(inter, hidden, rng), u = make_mat(inter, hidden, rng), d = make_mat(hidden, inter, rng);
  const A::ExpertSlot slot = A::ExpertSlot::make(hidden, inter, A::ExpertFmt::xf4);
  std::vector<uint8_t> off(slot.bytes, 0xAB), on(slot.bytes, 0xCD);
  A::repack_expert_xf4(view(g), view(u), view(d), hidden, inter, slot, off.data(), 0);
  A::repack_expert_xf4(view(g), view(u), view(d), hidden, inter, slot, on.data(), 1);
  CHECK(std::memcmp(off.data(), on.data(), slot.gu_s8) == 0, "repack %dx%d: gu codes identical on/off", hidden, inter);
  CHECK(std::memcmp(off.data() + slot.dn_codes, on.data() + slot.dn_codes, slot.dn_s8 - slot.dn_codes) == 0, "repack %dx%d: dn codes identical on/off", hidden, inter);
  CHECK(slot.gu_s8 % 256 == 0 && slot.dn_s8 % 256 == 0, "scale arrays 256-aligned (uint32 read)");
  const int64_t gu_e = static_cast<int64_t>(hidden / 32) * 2 * inter, dn_e = static_cast<int64_t>(inter / 32) * hidden;
  std::vector<uint8_t> xg(gu_e), xd(dn_e);
  V::relayout(off.data() + slot.gu_s8, xg.data(), 2 * inter, hidden / 128);
  V::relayout(off.data() + slot.dn_s8, xd.data(), hidden, inter / 128);
  CHECK(std::memcmp(xg.data(), on.data() + slot.gu_s8, gu_e) == 0, "repack %dx%d: on gu scales == relayout(off gu scales)", hidden, inter);
  CHECK(std::memcmp(xd.data(), on.data() + slot.dn_s8, dn_e) == 0, "repack %dx%d: on dn scales == relayout(off dn scales)", hidden, inter);
  // zero pad bytes (up256) are untouched in both
  CHECK(std::memcmp(off.data() + slot.gu_s8 + gu_e, on.data() + slot.gu_s8 + gu_e, 1) == 0, "pad byte equal");
  // slicing a re-laid full slot == re-laying a slice of the original (tp 1, 2)
  for (int tp : {1, 2}) {
    if (inter % (128 * tp)) continue;
    for (int rank = 0; rank < tp; ++rank) {
      const A::ExpertSlot S = A::slice_slot(hidden, inter, tp, A::ExpertFmt::xf4);
      std::vector<uint8_t> so(S.bytes), sn(S.bytes), want(S.bytes);
      A::slice_expert_slot(off.data(), hidden, inter, tp, rank, A::ExpertFmt::xf4, so.data(), 0);
      A::slice_expert_slot(on.data(), hidden, inter, tp, rank, A::ExpertFmt::xf4, sn.data(), 1);
      const int nc = inter / tp;
      want = so;
      V::relayout(so.data() + S.gu_s8, want.data() + S.gu_s8, 2 * nc, hidden / 128);
      V::relayout(so.data() + S.dn_s8, want.data() + S.dn_s8, hidden, nc / 128);
      CHECK(want == sn, "slice tp=%d rank=%d: slice(relaid) == relayout(slice(orig)) (whole slot)", tp, rank);
    }
  }
}

// ---- (4) the CPU kernel ------------------------------------------------------------------------------------------------------------
static void test_cpu(const char *tag, int hidden, int inter, bool nan, float limit) {
  std::mt19937 rng(23);
  const A::CpuExpertLayout L = A::cpu_expert_layout(hidden, inter);
  const int nmax = 6;
  std::vector<std::vector<uint8_t>> orig(nmax), relaid(nmax);
  for (int j = 0; j < nmax; ++j) {
    auto &s = orig[j]; s.assign(L.bytes, 0);
    for (int64_t i = 0; i < L.gu_s8; ++i) s[i] = rng() & 255;
    for (int64_t i = L.dn_codes; i < L.dn_s8; ++i) s[i] = rng() & 255;
    for (int64_t i = 0; i < static_cast<int64_t>(hidden / 32) * 2 * inter; ++i) s[L.gu_s8 + i] = scale_byte(rng, 118, 128, true, nan);
    for (int64_t i = 0; i < static_cast<int64_t>(inter / 32) * hidden; ++i) s[L.dn_s8 + i] = scale_byte(rng, 118, 128, true, nan);
    relaid[j] = s;
    V::relayout(s.data() + L.gu_s8, relaid[j].data() + L.gu_s8, 2 * inter, hidden / 128);
    V::relayout(s.data() + L.dn_s8, relaid[j].data() + L.dn_s8, hidden, inter / 128);
  }
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> x(hidden);
  for (auto &v : x) v = (rng() % 20 == 0) ? 0 : f2bf_bits(nd(rng));
  const float ws[6] = {0.37f, 1.f, 0.0625f, 2.5f, 0.9f, 0.11f};
  // scalar refs: original ref (off) vs v8 ref (on, re-laid)
  std::vector<std::vector<float>> ref(nmax, std::vector<float>(hidden));
  for (int j = 0; j < nmax; ++j) {
    std::vector<float> rv(hidden);
    A::cpu_expert_xf4_ref(orig[j].data(), hidden, inter, limit, x.data(), ws[j], ref[j].data(), 0);
    A::cpu_expert_xf4_ref(relaid[j].data(), hidden, inter, limit, x.data(), ws[j], rv.data(), 1);
    bool ok = true; for (int i = 0; i < hidden; ++i) ok &= same_nan(ref[j][i], rv[i]);
    CHECK(ok, "%s: v8 scalar ref on re-laid slot == ref on original (job %d)", tag, j);
  }
  for (int n : {1, 3, 6}) for (int th : {1, 14}) {
    A::CpuExpertPool poff(hidden, inter, limit, th, {}, 0), pon(hidden, inter, limit, th, {}, 1);
    std::vector<std::vector<float>> oo(n, std::vector<float>(hidden, -7.f)), on(n, std::vector<float>(hidden, -9.f));
    std::vector<A::CpuExpertJob> jo(n), jn(n);
    for (int j = 0; j < n; ++j) { jo[j] = {orig[j].data(), ws[j], oo[j].data()}; jn[j] = {relaid[j].data(), ws[j], on[j].data()}; }
    poff.run(x.data(), jo.data(), n);
    pon.run(x.data(), jn.data(), n);
    bool ok = true, okref = true;
    for (int j = 0; j < n; ++j) for (int i = 0; i < hidden; ++i) { ok &= same_nan(oo[j][i], on[j][i]); okref &= same_nan(ref[j][i], on[j][i]); }
    CHECK(ok, "%s n=%d th=%d: v8 CPU kernel on re-laid slots == kernel on original slots", tag, n, th);
    CHECK(okref, "%s n=%d th=%d: v8 CPU kernel == scalar ref", tag, n, th);
  }
}

int main() {
  test_relayout();
  test_decode();
  test_columns();
  test_repack_slice(256, 512);
  test_repack_slice(512, 768);
  test_cpu("cpu 1024x512", 1024, 512, false, 10.f);
  test_cpu("cpu 1024x512 nan", 1024, 512, true, 10.f);
  test_cpu("cpu 512x256 nolimit", 512, 256, false, 0.f);
  std::printf("xf4 v8 test: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
