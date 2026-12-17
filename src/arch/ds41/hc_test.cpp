// Xenithium · ds41 hc kernels, host emulation test: runs the kernel bodies (hc_body.hpp) in the kernels' own work decomposition
// (split-K work-groups of 256 items, strided elements, partial sums added in order) on the CPU and compares with the M1 host
// refs (src/arch/deepseek41/ref_hc.cpp). No SYCL, no device. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference (MIT).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "ds41/hc_body.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"

namespace k = xenithium::kernels::ds41;
namespace ref = xenithium::arch::deepseek41::ref;
static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...)                                  \
  do {                                                 \
    if (c) ++g_pass;                                   \
    else {                                             \
      ++g_fail;                                        \
      std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

// kernel hc_mix_partial + hc_mix_finish, one row, as the device runs them
static void emu_hc_mix(const float *x, int D, int nsplit, const float *fn, const float *base, const k::HcParams &p, float *coef) {
  const int64_t K = int64_t(k::kHcS) * D, chunk = k::hc_chunk(K, nsplit);
  std::vector<float> partial(size_t(nsplit) * k::kHcPartial);
  for (int sp = 0; sp < nsplit; ++sp) {
    const int64_t k0 = int64_t(sp) * chunk, k1 = std::min<int64_t>(k0 + chunk, K);
    float tot[k::kHcMix] = {}, tss = 0.f;
    for (int lid = 0; lid < 256; ++lid) {  // group reduce, any order: here ascending lid
      float acc[k::kHcMix] = {}, ss = 0.f;
      k::hc_mix_accum(x, fn, K, k0, k1, lid, 256, acc, ss);
      for (int m = 0; m < k::kHcMix; ++m) tot[m] += acc[m];
      tss += ss;
    }
    for (int m = 0; m < k::kHcMix; ++m) partial[size_t(sp) * k::kHcPartial + m] = tot[m];
    partial[size_t(sp) * k::kHcPartial + k::kHcMix] = tss;
  }
  k::hc_finish_row(partial.data(), nsplit, K, base, p, coef);
}

int main() {
  std::mt19937 rng(41);
  std::normal_distribution<float> nd(0.f, 1.f);
  double worst_mix = 0, worst_col = 0, worst_row = 0, worst_pp = 0;
  for (int D : {512, 5120})
    for (int nsplit : {1, 7, 20})
      for (int trial = 0; trial < 3; ++trial) {
        const int K = 4 * D;
        std::vector<float> x(K), fn(size_t(24) * K), base(24);
        for (auto &v : x) v = nd(rng) * (trial == 2 ? 30.f : 1.f);  // large activations too
        for (auto &v : fn) v = nd(rng) * 0.02f;
        for (auto &v : base) v = nd(rng) * 0.5f;
        k::HcParams p;
        p.scale[0] = 0.5f + 0.3f * trial;
        p.scale[1] = 0.8f;
        p.scale[2] = 1.1f - 0.2f * trial;
        float coef[24], rpre[4], rpost[4], rcomb[16];
        emu_hc_mix(x.data(), D, nsplit, fn.data(), base.data(), p, coef);
        ref::hc_mixes(x.data(), 4, D, fn.data(), p.scale, base.data(), p.iters, p.norm_eps, p.eps, rpre, rpost, rcomb);
        double d = 0;
        for (int i = 0; i < 4; ++i) d = std::max({d, double(std::fabs(coef[i] - rpre[i])), double(std::fabs(coef[4 + i] - rpost[i]))});
        for (int i = 0; i < 16; ++i) d = std::max(d, double(std::fabs(coef[8 + i] - rcomb[i])));
        worst_mix = std::max(worst_mix, d);
        CHECK(d < 1e-5, "D=%d nsplit=%d trial=%d max|coef-ref|=%g", D, nsplit, trial, d);
        // Sinkhorn: the last step is a column normalisation: columns sum to 1; rows are close
        for (int c = 0; c < 4; ++c) {
          double cs = 0, rs = 0;
          for (int j = 0; j < 4; ++j) cs += coef[8 + j * 4 + c], rs += coef[8 + c * 4 + j];
          worst_col = std::max(worst_col, std::fabs(cs - 1));
          worst_row = std::max(worst_row, std::fabs(rs - 1));
          CHECK(std::fabs(cs - 1) < 1e-5, "col sum %g", cs);
          CHECK(std::fabs(rs - 1) < 1e-2, "row sum %g", rs);  // ends on the column step: rows are near 1, not exact (the ref has the same 2e-3)
        }
        // hc_pre / hc_post
        std::vector<float> y(D), ry(D), res(K), out(K), rout(K);
        for (int i = 0; i < D; ++i) y[i] = k::hc_pre_elem(x.data(), D, coef, i);
        ref::hc_pre(x.data(), 4, D, coef, ry.data());
        double dp = 0;
        for (int i = 0; i < D; ++i) dp = std::max(dp, double(std::fabs(y[i] - ry[i]) / (1.0 + std::fabs(ry[i]))));
        CHECK(dp < 1e-5, "hc_pre rel %g", dp);
        for (auto &v : res) v = nd(rng);
        ref::hc_post(ry.data(), res.data(), 4, D, coef + 4, coef + 8, rout.data());
        out = res;  // in place: write each column's 4 streams after reading all four
        for (int i = 0; i < D; ++i) {
          float v[4];
          for (int h = 0; h < 4; ++h) v[h] = k::hc_post_elem(y[i], out.data(), D, coef, h, i);
          for (int h = 0; h < 4; ++h) out[size_t(h) * D + i] = v[h];
        }
        double dq = 0;
        for (int i = 0; i < K; ++i) dq = std::max(dq, double(std::fabs(out[i] - rout[i]) / (1.0 + std::fabs(rout[i]))));
        worst_pp = std::max(worst_pp, std::max(dp, dq));
        CHECK(dq < 1e-5, "hc_post (in place) rel %g", dq);
      }
  // fewer Sinkhorn iterations and eps variants follow the reference too
  {
    const int D = 512, K = 4 * D;
    std::vector<float> x(K), fn(size_t(24) * K), base(24);
    for (auto &v : x) v = nd(rng);
    for (auto &v : fn) v = nd(rng) * 0.02f;
    for (auto &v : base) v = nd(rng);
    for (int iters : {1, 2, 5, 20}) {
      k::HcParams p;
      p.iters = iters;
      p.eps = 1e-4f;
      float coef[24], a[4], b[4], c[16];
      emu_hc_mix(x.data(), D, 5, fn.data(), base.data(), p, coef);
      ref::hc_mixes(x.data(), 4, D, fn.data(), p.scale, base.data(), iters, p.norm_eps, p.eps, a, b, c);
      double d = 0;
      for (int i = 0; i < 16; ++i) d = std::max(d, double(std::fabs(coef[8 + i] - c[i])));
      CHECK(d < 1e-5, "iters=%d comb diff %g", iters, d);
    }
  }
  std::printf("ds41-hc: worst |coef-ref|=%.3g  col-sum err=%.3g  row-sum err=%.3g  pre/post rel=%.3g\n", worst_mix, worst_col, worst_row, worst_pp);
  std::printf("ds41-hc: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
