// Xenithium · ds41 compressor projection (m7): the device GEMM order (128 strided lanes + tree reduce, fp32) against an exact (long double) reference, with and
// without the bf16 output round, and the policy (ratio 1 rounds, ratio > 1 does not). Host only, no SYCL. Our port on Xenithium (Niluthon, Apache-2.0).
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "attn_core.hpp"
#include "comp_proj.hpp"

using namespace xenithium::ds41::attn;
using xenithium::arch::ds41::comp_proj_round_bf16;

static int fails = 0;
static void check(bool ok, const char *what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++fails; }

// forward_ops.cpp gemm_bf16: lane li sums i = li, li+128, ...; reduce_over_group (modelled as a pairwise tree)
static float dev_dot(const uint16_t *x, const uint16_t *w, int k) {
  float lane[128];
  for (int li = 0; li < 128; ++li) { float a = 0.f; for (int i = li; i < k; i += 128) a += bf16f(x[i]) * bf16f(w[i]); lane[li] = a; }
  for (int s = 64; s > 0; s >>= 1) for (int i = 0; i < s; ++i) lane[i] += lane[i + s];
  return lane[0];
}

int main() {
  const int D = 4096, N = 512, rows = 4;
  std::mt19937 g(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> x(static_cast<size_t>(rows) * D), w(static_cast<size_t>(N) * D);
  for (auto &v : x) v = f2bf(nd(g));
  for (auto &v : w) v = f2bf(nd(g) / std::sqrt(static_cast<float>(D)));
  double e_raw = 0, e_rnd = 0, ref2 = 0;
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < N; ++j) {
      long double ex = 0;
      for (int i = 0; i < D; ++i) ex += static_cast<long double>(bf16f(x[r * D + i])) * bf16f(w[static_cast<size_t>(j) * D + i]);
      const float d = dev_dot(&x[static_cast<size_t>(r) * D], &w[static_cast<size_t>(j) * D], D);
      const double a = static_cast<double>(d) - static_cast<double>(ex), b = static_cast<double>(bfround(d)) - static_cast<double>(ex);
      e_raw += a * a; e_rnd += b * b; ref2 += static_cast<double>(ex) * static_cast<double>(ex);
    }
  const double rr = std::sqrt(e_raw / ref2), rb = std::sqrt(e_rnd / ref2);
  std::printf("rel_l2 vs exact: fp32 output %.3e, bf16-rounded output %.3e\n", rr, rb);
  check(rr < 1e-6, "device GEMM order, fp32 output within 1e-6 of exact");
  check(rb > 8e-4 && rb < 3e-3, "bf16-rounded output is the ~1.6e-3 drift seen on the card (window 2)");
  check(!comp_proj_round_bf16(2) && !comp_proj_round_bf16(4) && !comp_proj_round_bf16(128), "ratio > 1: projections stay fp32");
  check(comp_proj_round_bf16(1), "ratio 1: bf16 Linear rounds");
  std::printf("%s\n", fails ? "FAILED" : "all passed");
  return fails ? 1 : 0;
}
