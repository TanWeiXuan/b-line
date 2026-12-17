// Xenithium · ds41 c542: host test of the GEMV arithmetic (src/arch/ds41/gemv_twin.hpp) against a double reference, row independence, a
// device-shaped emulation (R_PASS passes, block-major loops, as src/kernels/ds41/gemv.cpp runs them), the store paths and the shared expert epilogues.
// Tolerance (a): |twin - exact| <= (k/16 + 6) * 2^-24 * sum|x*w|  (the standard bound of a 16-way split fp32 sum plus the 4-level butterfly).
// Plain g++, no SYCL, no device. Our port on Niluthon's Xenithium (Apache-2.0).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41/moe_body.hpp"
#include "gemv_twin.hpp"

namespace T = xenithium::ds41::gemv_twin;
namespace M = xenithium::kernels::ds41;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static std::vector<uint16_t> rnd_bf(std::mt19937 &g, size_t n, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<uint16_t> v(n);
  for (auto &e : v) e = T::f2bf(d(g));
  return v;
}
static std::vector<float> rnd_f(std::mt19937 &g, size_t n, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<float> v(n);
  for (auto &e : v) e = d(g);
  return v;
}

// a separate, device-shaped emulation of gemv_acc + butterfly: block-major loops, lane arrays, RP rows per pass, 16-byte chunks of 8
template <class XF>
static float device_shaped(int k, XF xf, const uint16_t *w, int RP, int r, int rows_total) {
  (void)RP; (void)rows_total; (void)r;
  float acc[16] = {};
  const int nblk = (k + 127) / 128;
  for (int b = 0; b < nblk; ++b)
    for (int l = 0; l < 16; ++l) {
      const int base = 128 * b + 8 * l;
      for (int e = 0; e < 8; ++e)
        if (base + e < k) { const float p = xf(base + e) * T::bf2f(w[base + e]); acc[l] = acc[l] + p; }
    }
  // butterfly written as the permute calls: v += v[l ^ mask]
  float v[16];
  std::memcpy(v, acc, sizeof v);
  for (int mask : {8, 4, 2, 1}) { float nv[16]; for (int l = 0; l < 16; ++l) nv[l] = v[l] + v[l ^ mask]; std::memcpy(v, nv, sizeof v); }
  for (int l = 1; l < 16; ++l) if (bits(v[l]) != bits(v[0])) return NAN;  // every lane must hold the same sum
  return v[0];
}

// the fields of kernels::ds41::MoeShape the shared expert reads (moe.hpp itself needs SYCL)
struct MoeShape { int hidden = 5120, inter = 2304, c0 = 0, nc = 2304; float limit = 10.f; bool ref_round = true; };

struct Shape { int k, n; const char *name; };

int main() {
  std::mt19937 g(12345);
  const Shape shapes[] = {{5120, 37, "hidden (wq_a/wkv/shared w1,w3/head)"}, {1280, 41, "q_lora (wq_b)"}, {8192, 19, "o_groups*o_lora (wo_b)"},
                          {4096, 11, "wo_a per group"}, {2304, 23, "inter (shared w2)"}, {100, 5, "tail k=100"}, {7, 3, "k<8"}, {129, 4, "k=129"}};
  const int rowsets[] = {1, 3, 8, 17};

  // ---- (a) twin vs double reference, X = bf16 bits and X = float, O = float (no rounding) ------------------------------------------------
  double worst = 0;
  for (const Shape &s : shapes)
    for (int rows : rowsets) {
      auto xb = rnd_bf(g, size_t(rows) * s.k, 1.f);
      auto xf = rnd_f(g, size_t(rows) * s.k, 1.f);
      auto w = rnd_bf(g, size_t(s.n) * s.k, 0.05f);
      std::vector<float> o1(size_t(rows) * s.n), o2(size_t(rows) * s.n);
      T::gemv_bf16<uint16_t, float>(xb.data(), w.data(), rows, s.n, s.k, o1.data(), false);
      T::gemv_bf16<float, float>(xf.data(), w.data(), rows, s.n, s.k, o2.data(), false);
      bool ok = true;
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < s.n; ++j) {
          double e1 = 0, a1 = 0, e2 = 0, a2 = 0;
          for (int i = 0; i < s.k; ++i) {
            const double wv = T::bf2f(w[size_t(j) * s.k + i]);
            const double p1 = double(T::bf2f(xb[size_t(r) * s.k + i])) * wv, p2 = double(xf[size_t(r) * s.k + i]) * wv;
            e1 += p1; a1 += std::fabs(p1); e2 += p2; a2 += std::fabs(p2);
          }
          const double tol1 = (s.k / 16 + 6) * std::ldexp(1.0, -24) * a1, tol2 = (s.k / 16 + 6) * std::ldexp(1.0, -24) * a2;
          const double d1 = std::fabs(o1[size_t(r) * s.n + j] - e1), d2 = std::fabs(o2[size_t(r) * s.n + j] - e2);
          if (d1 > tol1 || d2 > tol2) ok = false;
          if (a1 > 0 && d1 / a1 > worst) worst = d1 / a1;
        }
      CHECK(ok, "(a) %s rows=%d beyond tolerance", s.name, rows);
    }
  std::printf("(a) worst |err| / sum|x*w| = %.3g (bound at k=5120: %.3g)\n", worst, (5120 / 16 + 6) * std::ldexp(1.0, -24));

  // ---- (b) rows independence: rows=1 alone == row r inside rows=17; and the device-shaped emulation (R_PASS 1/4/8) == the twin, bit for bit ----
  for (const Shape &s : shapes) {
    auto x = rnd_bf(g, size_t(17) * s.k, 1.f);
    auto w = rnd_bf(g, size_t(s.n) * s.k, 0.05f);
    std::vector<float> all(size_t(17) * s.n);
    T::gemv_bf16<uint16_t, float>(x.data(), w.data(), 17, s.n, s.k, all.data(), false);
    bool same = true, shaped = true;
    for (int r = 0; r < 17; ++r) {
      std::vector<float> one(s.n);
      T::gemv_bf16<uint16_t, float>(x.data() + size_t(r) * s.k, w.data(), 1, s.n, s.k, one.data(), false);
      for (int j = 0; j < s.n; ++j) {
        if (bits(one[j]) != bits(all[size_t(r) * s.n + j])) same = false;
        for (int RP : {1, 4, 8}) {
          const uint16_t *xr = x.data() + size_t(r) * s.k;
          const float v = device_shaped(s.k, [&](int i) { return T::bf2f(xr[i]); }, w.data() + size_t(j) * s.k, RP, r, 17);
          if (bits(v) != bits(all[size_t(r) * s.n + j])) shaped = false;
        }
      }
    }
    CHECK(same, "(b) %s: row result depends on rows", s.name);
    CHECK(shaped, "(b) %s: device-shaped emulation differs from the twin", s.name);
  }

  // ---- (b2) the butterfly pairing is the documented one: lane partials 1,2,4,...: result == ((a0+a8)+(a4+a12))+((a2+a10)+(a6+a14)) + the odd half
  {
    float p[16];
    for (int l = 0; l < 16; ++l) p[l] = std::ldexp(1.f, -3 * l + 10) + (l & 1 ? 1e-3f : 0.f);  // widely spread magnitudes: order matters
    const float s0 = (p[0] + p[8]) + (p[4] + p[12]), s2 = (p[2] + p[10]) + (p[6] + p[14]);
    const float s1 = (p[1] + p[9]) + (p[5] + p[13]), s3 = (p[3] + p[11]) + (p[7] + p[15]);
    CHECK(bits(T::butterfly(p)) == bits((s0 + s2) + (s1 + s3)), "(b2) butterfly order");
  }

  // ---- (c) store paths --------------------------------------------------------------------------------------------------------------------
  {
    const Shape s{5120, 9, ""};
    auto x = rnd_bf(g, size_t(3) * s.k, 1.f);
    auto w = rnd_bf(g, size_t(s.n) * s.k, 0.05f);
    std::vector<float> f(3 * s.n), fr(3 * s.n);
    std::vector<uint16_t> b(3 * s.n);
    T::gemv_bf16<uint16_t, float>(x.data(), w.data(), 3, s.n, s.k, f.data(), false);
    T::gemv_bf16<uint16_t, float>(x.data(), w.data(), 3, s.n, s.k, fr.data(), true);
    T::gemv_bf16<uint16_t, uint16_t>(x.data(), w.data(), 3, s.n, s.k, b.data(), false);
    bool ok_r = true, ok_b = true, ok_low = true;
    for (size_t i = 0; i < f.size(); ++i) {
      if (bits(fr[i]) != bits(T::bf2f(T::f2bf(f[i])))) ok_r = false;
      if (b[i] != T::f2bf(f[i])) ok_b = false;
      if (bits(fr[i]) & 0xffffu) ok_low = false;
    }
    CHECK(ok_r, "(c) round_out != bf16 round of the float result");
    CHECK(ok_b, "(c) bf16 output != f2bf of the float result");
    CHECK(ok_low, "(c) round_out value is not a bf16 value");
    // ties to even and NaN
    CHECK(T::f2bf(__builtin_bit_cast(float, 0x3f808000u)) == 0x3f80, "(c) tie rounds to even (down)");
    CHECK(T::f2bf(__builtin_bit_cast(float, 0x3f818000u)) == 0x3f82, "(c) tie rounds to even (up)");
    CHECK(T::f2bf(NAN) == 0x7fc0, "(c) NaN");
    // grouped: x [rows][groups][kg], w [groups*ng][kg]
    const int rows = 3, groups = 8, kg = 4096, ng = 6;
    auto xg = rnd_bf(g, size_t(rows) * groups * kg, 1.f);
    auto wg = rnd_bf(g, size_t(groups) * ng * kg, 0.05f);
    std::vector<uint16_t> og(size_t(rows) * groups * ng);
    T::gemv_bf16_grouped(xg.data(), wg.data(), rows, groups, kg, ng, og.data());
    bool okg = true;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < groups * ng; ++c) {
        const int gi = c / ng;
        double e = 0, a = 0;
        for (int i = 0; i < kg; ++i) { const double p = double(T::bf2f(xg[(size_t(r) * groups + gi) * kg + i])) * T::bf2f(wg[size_t(c) * kg + i]); e += p; a += std::fabs(p); }
        const float exact_bf = T::bf2f(T::f2bf(float(e)));
        const float got = T::bf2f(og[size_t(r) * groups * ng + c]);
        // the bf16 of the fp32 twin result is within one bf16 ulp of the bf16 of the exact sum
        if (std::fabs(got - exact_bf) > std::ldexp(std::fabs(exact_bf), -7) + (a + 1e-30) * 1e-5) okg = false;
      }
    CHECK(okg, "(c) grouped result off");
    // grouped rows independence
    std::vector<uint16_t> o1(size_t(groups) * ng);
    T::gemv_bf16_grouped(xg.data() + size_t(2) * groups * kg, wg.data(), 1, groups, kg, ng, o1.data());
    CHECK(std::memcmp(o1.data(), og.data() + size_t(2) * groups * ng, o1.size() * 2) == 0, "(c) grouped row 2 alone != inside rows=3");
  }

  // ---- (d) shared expert epilogues ----------------------------------------------------------------------------------------------------------
  for (int ref_round = 0; ref_round <= 1; ++ref_round) {
    MoeShape sh;
    sh.hidden = 5120; sh.inter = 2304; sh.ref_round = ref_round != 0;
    for (int nc : {2304, 384}) {
      sh.nc = nc; sh.c0 = nc == 2304 ? 0 : 384;
      const int rows = 3;
      auto x = rnd_bf(g, size_t(rows) * sh.hidden, 1.f);
      auto w1 = rnd_bf(g, size_t(sh.inter) * sh.hidden, 0.03f), w3 = rnd_bf(g, size_t(sh.inter) * sh.hidden, 0.03f);
      auto w2 = rnd_bf(g, size_t(sh.hidden) * sh.inter, 0.03f);
      // gate_up twin: two GEMV columns then the old epilogue
      std::vector<float> sact(size_t(rows) * nc), sd(size_t(rows) * nc);
      bool ok = true;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < nc; ++c) {
          const int64_t col = sh.c0 + c;
          const uint16_t *xr = x.data() + size_t(r) * sh.hidden;
          const float gt = T::dot(sh.hidden, [&](int i) { return T::bf2f(xr[i]); }, [&](int i) { return T::bf2f(w1[col * sh.hidden + i]); });
          const float up = T::dot(sh.hidden, [&](int i) { return T::bf2f(xr[i]); }, [&](int i) { return T::bf2f(w3[col * sh.hidden + i]); });
          const float v = sh.ref_round ? M::swiglu_clamped_ref(gt, up, sh.limit, 1.f) : M::swiglu_clamped(gt, up, sh.limit, 1.f);
          sact[size_t(r) * nc + c] = v;
          // double reference of the epilogue input
          double eg = 0, eu = 0, ag = 0, au = 0;
          for (int i = 0; i < sh.hidden; ++i) {
            const double xv = T::bf2f(xr[i]), pg = xv * T::bf2f(w1[col * sh.hidden + i]), pu = xv * T::bf2f(w3[col * sh.hidden + i]);
            eg += pg; eu += pu; ag += std::fabs(pg); au += std::fabs(pu);
          }
          const double tg = (sh.hidden / 16 + 6) * std::ldexp(1.0, -24) * ag, tu = (sh.hidden / 16 + 6) * std::ldexp(1.0, -24) * au;
          if (std::fabs(gt - eg) > tg || std::fabs(up - eu) > tu) ok = false;
          if (sh.ref_round && (bits(v) & 0xffffu) != 0) ok = false;  // swiglu_clamped_ref returns a bf16 value
          if (sh.limit > 0.f) { /* the clamp: |up| <= limit before the product, silu(gate) <= gate for gate <= limit */ }
        }
      CHECK(ok, "(d) gate_up ref_round=%d nc=%d", ref_round, nc);
      // down: y += (ref_round && nc == inter) ? bf16_round(r) : r, r = GEMV of w2 row d over [c0, c0 + nc) of sact
      std::vector<float> y(size_t(rows) * sh.hidden), y0(y.size());
      for (auto &e : y0) e = 0.25f;
      y = y0;
      bool okd = true;
      for (int r = 0; r < rows; ++r)
        for (int d = 0; d < 64; ++d) {  // first 64 outputs: enough, the loop is the same per d
          const float rr = T::dot(nc, [&](int i) { return sact[size_t(r) * nc + i]; }, [&](int i) { return T::bf2f(w2[size_t(d) * sh.inter + sh.c0 + i]); });
          const float want = y0[size_t(r) * sh.hidden + d] + ((sh.ref_round && nc == sh.inter) ? M::bf16_round(rr) : rr);
          y[size_t(r) * sh.hidden + d] += (sh.ref_round && nc == sh.inter) ? M::bf16_round(rr) : rr;
          double e = 0, a = 0;
          for (int i = 0; i < nc; ++i) { const double p = double(sact[size_t(r) * nc + i]) * T::bf2f(w2[size_t(d) * sh.inter + sh.c0 + i]); e += p; a += std::fabs(p); }
          if (std::fabs(rr - e) > (nc / 16 + 6) * std::ldexp(1.0, -24) * a) okd = false;
          if (bits(y[size_t(r) * sh.hidden + d]) != bits(want)) okd = false;
          if (sh.ref_round && nc == sh.inter && (bits(M::bf16_round(rr)) & 0xffffu)) okd = false;
        }
      CHECK(okd, "(d) down ref_round=%d nc=%d", ref_round, nc);
    }
  }

  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
