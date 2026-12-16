// Xenithium · ds41 attention math: host test of the precise device forms (attn_math.hpp) against an exact long double reference, and an
// EMULATION of the hardware approximations (XEN_DS41_ATTN_MATH=2) to show the error to expect before and after the switch.
// Build and run: tests/ds41_attn_math_build.sh (builds the three modes 0 / 1 / 2 and prints the tables). Host only, no device.
// Our port on Xenithium (Niluthon, Apache-2.0).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "attn_core.hpp"

namespace A = xenithium::ds41::attn;
namespace M = xenithium::ds41::attn::math;

static double ulp_err(float got, long double ref) {  // error in ulps of the float nearest to ref
  const float rf = static_cast<float>(ref);
  if (rf == 0.f) return got == 0.f ? 0.0 : 1e9;
  const float u = std::nextafter(std::fabs(rf), 1e30f) - std::fabs(rf);
  return static_cast<double>(std::fabs(static_cast<long double>(got) - ref)) / u;
}
static double abs_u24(float got, long double ref) { return static_cast<double>(std::fabs(static_cast<long double>(got) - ref)) / 5.9604645e-8; }  // units of 2^-24
struct Stat {
  double mx = 0, sum = 0;
  long n = 0, over1 = 0;
  void add(double e) { mx = std::max(mx, e); sum += e; ++n; if (e > 1.0) ++over1; }
  void print(const char *name) const { std::printf("  %-34s n=%-8ld max %.2f ulp  mean %.3f ulp  >1ulp: %.2f%%\n", name, n, mx, sum / std::max(1L, n), 100.0 * over1 / std::max(1L, n)); }
};

static int fails = 0;
static void check(bool ok, const char *what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } }

int main() {
  std::mt19937_64 rng(12345);
  std::printf("mode XEN_DS41_ATTN_MATH=%d (0 legacy host std, 1 precise device forms, 2 emulated hardware approximations)\n", XEN_DS41_ATTN_MATH);

  // ---- unit: exp -----------------------------------------------------------------------------------------------------------------
  {
    Stat s_p, s_f;
    std::uniform_real_distribution<float> d1(-30.f, 0.f), d2(0.f, 5.f), d3(-87.f, -30.f);
    for (int i = 0; i < 600000; ++i) {
      const float x = i % 3 == 0 ? d1(rng) : (i % 3 == 1 ? d2(rng) : d3(rng));
      const long double ref = expl(static_cast<long double>(x));
      s_p.add(ulp_err(M::pexp(x), ref));
      s_f.add(ulp_err(A::fexp(x), ref));
    }
    s_p.print("pexp (precise device form)");
    s_f.print("fexp (the wrapper in this mode)");
    check(s_p.mx <= 1.5, "pexp max error <= 1.5 ulp");
    check(M::pexp(-1e30f) == 0.f && M::pexp(-__builtin_huge_valf()) == 0.f && M::pexp(0.f) == 1.f, "pexp edge cases");
    check(std::isinf(M::pexp(100.f)) && M::pexp(NAN) != M::pexp(NAN), "pexp inf / nan");
  }
  // ---- unit: sin / cos: the rope angles float32(pos) * inv --------------------------------------------------------------------------
  {
    float inv[32];
    for (int i = 0; i < 32; ++i) inv[i] = static_cast<float>(std::pow(10000.0, -2.0 * i / 64.0));
    Stat sp_s, sp_c, sf_s, sf_c, sp_s_big, sp_c_big;
    auto one = [&](float ang, bool big) {
      const long double rs = sinl(static_cast<long double>(ang)), rc = cosl(static_cast<long double>(ang));
      float ps, pc, fs, fc;
      M::psincos(ang, ps, pc);
      A::fsincos(ang, fs, fc);
      // absolute error in units of 2^-24 (the rope needs absolute accuracy; the ulp count is meaningless next to a zero of sin / cos)
      (big ? sp_s_big : sp_s).add(abs_u24(ps, rs));
      (big ? sp_c_big : sp_c).add(abs_u24(pc, rc));
      sf_s.add(abs_u24(fs, rs));
      sf_c.add(abs_u24(fc, rc));
    };
    for (int pos = 0; pos < 2048; ++pos)
      for (int i = 0; i < 32; ++i) one(static_cast<float>(pos) * inv[i], false);
    std::uniform_real_distribution<float> dd(-8000.f, 8000.f);
    for (int i = 0; i < 200000; ++i) one(dd(rng), false);
    for (int i = 0; i < 20000; ++i) one(static_cast<float>(8192 + (rng() % 1000000)) * inv[rng() % 32], true);
    sp_s.print("psincos sin |x|<=8192 [abs, 2^-24]");
    sp_c.print("psincos cos |x|<=8192 [abs, 2^-24]");
    sf_s.print("fsincos sin (wrapper) [abs, 2^-24]");
    sf_c.print("fsincos cos (wrapper) [abs, 2^-24]");
    sp_s_big.print("psincos sin >8192 libcall [abs]");
    check(sp_s.mx <= 2.0 && sp_c.mx <= 2.0, "psincos abs error <= 2 * 2^-24");
  }
  // ---- unit: rsqrt (norm: rsqrt(mean(x^2) + eps)) ----------------------------------------------------------------------------------
  {
    Stat s_p, s_f;
    std::uniform_real_distribution<float> d(1e-3f, 50.f);
    for (int i = 0; i < 300000; ++i) {
      const float x = d(rng);
      const long double ref = 1.0L / sqrtl(static_cast<long double>(x));
      s_p.add(ulp_err(M::prsqrt(x), ref));
      s_f.add(ulp_err(A::frsqrt(x), ref));
    }
    s_p.print("prsqrt (1 / sqrt, two IEEE ops)");
    s_f.print("frsqrt (the wrapper in this mode)");
  }

  // ---- pipeline 1: softmax + split merge with the REAL phase code (core_softmax, merge_item) vs long double -----------------------------
  {
    using namespace A;
    auto L = std::make_unique<CoreSlm>();
    const int kKeys = 640, kSplits = 2, kTilesPerSplit = kKeys / kTile / kSplits;
    double sums[3][2] = {};  // [sigma][num, den]
    double flips[3] = {}, tot[3] = {}, maxrel[3] = {};
    const float sigmas[3] = {1.f, 3.f, 6.f};
    for (int si = 0; si < 3; ++si) {
      const int trials = 40;
      for (int tr = 0; tr < trials; ++tr) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> sc(kHG * kKeys), V(static_cast<size_t>(kKeys) * kD), sink(kHG);
        for (auto &x : sc) x = nd(rng) * sigmas[si];
        for (auto &x : V) x = bfround(nd(rng));
        for (auto &x : sink) x = nd(rng) * 2.f;
        std::vector<float> po(static_cast<size_t>(kSplits) * kHG * kD), pm(kSplits * kHG), pl(kSplits * kHG);
        for (int sp = 0; sp < kSplits; ++sp) {
          std::vector<float> acc(kHG * kD, 0.f);
          for (int li = 0; li < kHG; ++li) { L->m[li] = kNegInf; L->l[li] = 0.f; L->alpha[li] = 1.f; }
          for (int t = 0; t < kTilesPerSplit; ++t) {
            const int k0 = (sp * kTilesPerSplit + t) * kTile;
            for (int h = 0; h < kHG; ++h)
              for (int r = 0; r < kTile; ++r) L->s[h * kTile + r] = sc[h * kKeys + k0 + r];
            for (int li = 0; li < kHG; ++li) core_softmax(*L, li);
            for (int h = 0; h < kHG; ++h) {
              for (int d = 0; d < kD; ++d) acc[h * kD + d] *= L->alpha[h];
              for (int r = 0; r < kTile; ++r) {
                const float p = L->s[h * kTile + r];
                if (p == 0.f) continue;
                const float *v = &V[static_cast<size_t>(k0 + r) * kD];
                for (int d = 0; d < kD; ++d) acc[h * kD + d] += p * v[d];
              }
            }
          }
          std::copy(acc.begin(), acc.end(), po.begin() + static_cast<size_t>(sp) * kHG * kD);
          for (int h = 0; h < kHG; ++h) { pm[sp * kHG + h] = L->m[h]; pl[sp * kHG + h] = L->l[h]; }
        }
        // reference
        MergeOpts raw; raw.inverse_rope = false; raw.round_pre = false; raw.round_post = false;
        MergeOpts bf; bf.inverse_rope = false; bf.round_pre = true; bf.round_post = false;
        std::vector<uint16_t> out(kHG * kD), outbf(kHG * kD);
        std::vector<float> inv(32, 0.f);
        for (int li = 0; li < kWG; ++li) {
          merge_item(li, kSplits, po.data(), pm.data(), pl.data(), kHG * kD, sink.data(), inv.data(), 0, bf, outbf.data());
        }
        (void)raw; (void)out;
        for (int h = 0; h < kHG; ++h) {
          long double mx = sink[h];
          for (int k = 0; k < kKeys; ++k) mx = std::max<long double>(mx, sc[h * kKeys + k]);
          long double den = expl(sink[h] - mx);
          std::vector<long double> w(kKeys);
          for (int k = 0; k < kKeys; ++k) { w[k] = expl(sc[h * kKeys + k] - mx); den += w[k]; }
          for (int d = 0; d < kD; ++d) {
            long double o = 0;
            for (int k = 0; k < kKeys; ++k) o += w[k] * V[static_cast<size_t>(k) * kD + d];
            o /= den;
            const float got = bf16f(outbf[h * kD + d]);
            const float want = bfround(static_cast<float>(o));
            sums[si][0] += static_cast<double>((got - o) * (got - o));
            sums[si][1] += static_cast<double>(o * o);
            flips[si] += got != want;
            tot[si] += 1;
          }
        }
      }
    }
    std::printf("  pipeline softmax+merge (16 heads x 512 dims, 640 keys, 2 splits, o stored as bf16, vs long double):\n");
    for (int si = 0; si < 3; ++si)
      std::printf("    logit sigma %.0f: rel_l2 %.3e (bf16 grid alone is ~2.3e-3)  bf16 outputs differing from the exactly-rounded value: %.3f%%\n", sigmas[si],
                  std::sqrt(sums[si][0] / sums[si][1]), 100.0 * flips[si] / tot[si]);
    (void)maxrel;
  }

  // ---- pipeline 1b: the full o chain of the merge (bf16 round, inverse rope on the tail, bf16 round, fp8 round trip) vs the same chain on the exact o ---
  {
    using namespace A;
    float inv[32];
    for (int i = 0; i < 32; ++i) inv[i] = static_cast<float>(std::pow(10000.0, -2.0 * i / 64.0));
    const int kSplits = 2, kKeys = 640, kTilesPerSplit = kKeys / kTile / kSplits;
    auto L = std::make_unique<CoreSlm>();
    for (int posi = 0; posi < 2; ++posi) {
      const int64_t pos = posi == 0 ? 40 : 1700;
      double num = 0, den = 0, diff = 0, tot = 0, blkdiff = 0, blks = 0;
      for (int tr = 0; tr < 60; ++tr) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> sc(kHG * kKeys), V(static_cast<size_t>(kKeys) * kD), sink(kHG);
        for (auto &x : sc) x = nd(rng) * 3.f;
        for (auto &x : V) x = A::bfround(nd(rng));
        for (auto &x : sink) x = nd(rng) * 2.f;
        std::vector<float> po(static_cast<size_t>(kSplits) * kHG * kD), pm(kSplits * kHG), pl(kSplits * kHG);
        for (int sp = 0; sp < kSplits; ++sp) {
          std::vector<float> acc(kHG * kD, 0.f);
          for (int li = 0; li < kHG; ++li) { L->m[li] = kNegInf; L->l[li] = 0.f; L->alpha[li] = 1.f; }
          for (int t = 0; t < kTilesPerSplit; ++t) {
            const int k0 = (sp * kTilesPerSplit + t) * kTile;
            for (int h = 0; h < kHG; ++h) for (int r = 0; r < kTile; ++r) L->s[h * kTile + r] = sc[h * kKeys + k0 + r];
            for (int li = 0; li < kHG; ++li) core_softmax(*L, li);
            for (int h = 0; h < kHG; ++h) {
              for (int d = 0; d < kD; ++d) acc[h * kD + d] *= L->alpha[h];
              for (int r = 0; r < kTile; ++r) {
                const float p = L->s[h * kTile + r];
                if (p == 0.f) continue;
                const float *v = &V[static_cast<size_t>(k0 + r) * kD];
                for (int d = 0; d < kD; ++d) acc[h * kD + d] += p * v[d];
              }
            }
          }
          std::copy(acc.begin(), acc.end(), po.begin() + static_cast<size_t>(sp) * kHG * kD);
          for (int h = 0; h < kHG; ++h) { pm[sp * kHG + h] = L->m[h]; pl[sp * kHG + h] = L->l[h]; }
        }
        MergeOpts full;  // defaults: inverse rope, both bf16 roundings
        full.fq_fp8 = true;
        std::vector<uint16_t> out(kHG * kD);
        for (int li = 0; li < kWG; ++li) merge_item(li, kSplits, po.data(), pm.data(), pl.data(), kHG * kD, sink.data(), inv, pos, full, out.data());
        for (int h = 0; h < kHG; ++h) {
          long double mx = sink[h];
          for (int k = 0; k < kKeys; ++k) mx = std::max<long double>(mx, sc[h * kKeys + k]);
          long double dn = expl(sink[h] - mx);
          std::vector<long double> w(kKeys);
          for (int k = 0; k < kKeys; ++k) { w[k] = expl(sc[h * kKeys + k] - mx); dn += w[k]; }
          float ref[kD];
          for (int d = 0; d < kD; ++d) {
            long double o = 0;
            for (int k = 0; k < kKeys; ++k) o += w[k] * V[static_cast<size_t>(k) * kD + d];
            ref[d] = A::bfround(static_cast<float>(o / dn));
          }
          for (int i = 0; i < 32; ++i) {  // inverse rope on the tail in long double of the float angle, bf16 round
            const long double ang = static_cast<float>(pos) * inv[i], c = cosl(ang), s = -sinl(ang);
            const long double a = ref[kD - kRope + 2 * i], b = ref[kD - kRope + 2 * i + 1];
            ref[kD - kRope + 2 * i] = A::bfround(static_cast<float>(a * c - b * s));
            ref[kD - kRope + 2 * i + 1] = A::bfround(static_cast<float>(a * s + b * c));
          }
          fq_fp8_block(ref, kD, 32);
          for (int d = 0; d < kD; ++d) {
            const float got = bf16f(out[h * kD + d]);
            num += static_cast<double>((got - ref[d]) * (got - ref[d]));
            den += static_cast<double>(ref[d] * ref[d]);
            diff += got != ref[d];
            tot += 1;
          }
          for (int b = 0; b < kD; b += 32) {
            bool bd = false;
            for (int j = 0; j < 32; ++j) bd |= bf16f(out[h * kD + b + j]) != ref[b + j];
            blkdiff += bd;
            blks += 1;
          }
        }
      }
      std::printf("  full o chain (bf16, inverse rope, bf16, fp8 round trip) at pos %lld vs the same chain on exact o: rel_l2 %.3e, o values differing %.3f%%, 32-blocks with any difference %.2f%%\n",
                  static_cast<long long>(pos), std::sqrt(num / den), 100.0 * diff / tot, 100.0 * blkdiff / blks);
    }
  }

  // ---- pipeline 2: rope tail on random vectors vs a double-angle reference, bf16 rounded ---------------------------------------------
  {
    float inv[32];
    for (int i = 0; i < 32; ++i) inv[i] = static_cast<float>(std::pow(10000.0, -2.0 * i / 64.0));
    for (int range = 0; range < 3; ++range) {
      const int64_t lo = range == 0 ? 0 : (range == 1 ? 1500 : 100000), hi = range == 0 ? 128 : (range == 1 ? 2047 : 200000);
      double num = 0, den = 0, flips = 0, tot = 0;
      std::normal_distribution<float> nd(0.f, 1.f);
      for (int tr = 0; tr < 4000; ++tr) {
        const int64_t pos = lo + static_cast<int64_t>(rng() % static_cast<uint64_t>(hi - lo + 1));
        float x[64], ref[64];
        for (int i = 0; i < 64; ++i) x[i] = ref[i] = A::bfround(nd(rng));
        A::rope_tail<false>(x, inv, pos);
        for (int i = 0; i < 32; ++i) {  // reference: float32 angle (same as torch), exact sin / cos of that float
          const long double ang = static_cast<float>(pos) * inv[i];
          const long double c = cosl(ang), s = sinl(ang);
          const long double a = ref[2 * i], b = ref[2 * i + 1];
          const long double r0 = a * c - b * s, r1 = a * s + b * c;
          num += static_cast<double>((x[2 * i] - r0) * (x[2 * i] - r0) + (x[2 * i + 1] - r1) * (x[2 * i + 1] - r1));
          den += static_cast<double>(r0 * r0 + r1 * r1);
          flips += (A::bfround(x[2 * i]) != A::bfround(static_cast<float>(r0))) + (A::bfround(x[2 * i + 1]) != A::bfround(static_cast<float>(r1)));
          tot += 2;
        }
      }
      std::printf("  rope tail, pos %lld..%lld: rel_l2 (fp32, before the bf16 round) %.3e, bf16 values that differ from exact %.3f%%\n", static_cast<long long>(lo),
                  static_cast<long long>(hi), std::sqrt(num / den), 100.0 * flips / tot);
    }
  }
  std::printf("%s (%d failed checks)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
