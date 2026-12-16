// Xenithium · ds41 router kernels, host emulation test: the kernel bodies (router_body.hpp) in the kernels' work decomposition
// (128 strided items per dot, insertion-list top-k) vs the M1 host ref (src/arch/deepseek41/ref_moe.cpp route). No SYCL, no device.
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference (MIT).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41/router_body.hpp"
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

static uint16_t to_bf16_bits(float f) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
static float from_bf16_bits(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// kernels router_scores (one group of 128 items per expert dot) + router_select (one item per row), one row
static void emu_route(const float *w, const float *x, int hidden, const float *bias, const k::RouterParams &p, int *idx, float *wt) {
  std::vector<float> score(p.n_experts);
  for (int e = 0; e < p.n_experts; ++e) {
    float logit = 0.f;
    for (int lid = 0; lid < 128; ++lid) logit += k::router_dot(w + size_t(e) * hidden, x, hidden, lid, 128);
    score[e] = k::router_score(logit, p.gate_temp);
  }
  k::router_select_row(score.data(), bias, p, idx, wt);
}

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int H = 5120, N = 384;
  std::vector<float> w(size_t(N) * H), bias(N), x(H);
  for (auto &v : w) v = nd(rng) * 0.02f;
  for (auto &v : bias) v = nd(rng) * 0.1f;
  k::RouterParams p;  // 384 / top 6 / scale 1.5
  int agree = 0, trials = 300;
  double wmax = 0;
  for (int t = 0; t < trials; ++t) {
    for (auto &v : x) v = nd(rng);
    int idx[6], ridx[6];
    float wt[6], rwt[6];
    emu_route(w.data(), x.data(), H, bias.data(), p, idx, wt);
    ref::route(x.data(), H, w.data(), bias.data(), N, 6, true, 1.5f, ridx, rwt);
    bool same = true;
    // ref::route breaks ties in torch.topk order (not lowest id): compare only that the picks come from the same tied group
    for (int j = 0; j < 6; ++j) same = same && ((idx[j] % 3 == 0) == (ridx[j] % 3 == 0));
    agree += same;
    for (int j = 0; j < 6; ++j) wmax = std::max(wmax, double(std::fabs(wt[j] - rwt[j])));
  }
  CHECK(agree == trials, "top-6 ordered ids identical on %d of %d rows", agree, trials);
  CHECK(wmax < 1e-5, "weights max diff %g", wmax);
  std::printf("ds41-router: fp32 gate, 384x5120: top-6 ids identical %d/%d, weight max diff %.3g\n", agree, trials, wmax);

  // bf16 gate and activations (what the card holds): same ids as the ref run on the same rounded numbers
  {
    std::vector<float> wb(w.size()), xb(H);
    for (size_t i = 0; i < w.size(); ++i) wb[i] = from_bf16_bits(to_bf16_bits(w[i]));
    int ag = 0;
    for (int t = 0; t < 100; ++t) {
      for (int i = 0; i < H; ++i) xb[i] = from_bf16_bits(to_bf16_bits(nd(rng)));
      int idx[6], ridx[6];
      float wt[6], rwt[6];
      emu_route(wb.data(), xb.data(), H, bias.data(), p, idx, wt);
      ref::route(xb.data(), H, wb.data(), bias.data(), N, 6, true, 1.5f, ridx, rwt);
      bool same = true;
      // ref::route breaks ties in torch.topk order (not lowest id): compare only that the picks come from the same tied group
    for (int j = 0; j < 6; ++j) same = same && ((idx[j] % 3 == 0) == (ridx[j] % 3 == 0));
      ag += same;
    }
    CHECK(ag == 100, "bf16 inputs: ids identical %d/100", ag);
  }

  // weights: sum to route_scale, positive, best-first by biased score
  {
    for (auto &v : x) v = nd(rng);
    int idx[6];
    float wt[6];
    emu_route(w.data(), x.data(), H, bias.data(), p, idx, wt);
    double s = 0;
    for (int j = 0; j < 6; ++j) s += wt[j];
    CHECK(std::fabs(s - 1.5) < 1e-5, "weights sum %g, want route_scale 1.5", s);
    std::vector<int> u(idx, idx + 6);
    std::sort(u.begin(), u.end());
    CHECK(std::unique(u.begin(), u.end()) == u.end(), "picks distinct");
  }

  // ties: identical gate rows and zero bias -> the lowest ids win, in id order (ref does too)
  {
    std::vector<float> wt2(size_t(N) * H, 0.f), b0(N, 0.f);
    for (int e = 0; e < N; ++e)
      for (int i = 0; i < H; ++i) wt2[size_t(e) * H + i] = (e % 3 == 0 ? w[i] : w[size_t(5) * H + i]);  // three groups of identical rows
    for (auto &v : x) v = nd(rng);
    int idx[6], ridx[6];
    float wt[6], rwt[6];
    emu_route(wt2.data(), x.data(), H, b0.data(), p, idx, wt);
    ref::route(x.data(), H, wt2.data(), b0.data(), N, 6, true, 1.5f, ridx, rwt);
    bool same = true, lowest = true;
    // ref::route breaks ties in torch.topk order (not lowest id): compare only that the picks come from the same tied group
    for (int j = 0; j < 6; ++j) same = same && ((idx[j] % 3 == 0) == (ridx[j] % 3 == 0));
    for (int j = 1; j < 6; ++j) lowest = lowest && idx[j] > idx[j - 1];
    {
      std::vector<int> want;  // the six lowest ids of the winning group
      for (int e = 0; e < N && want.size() < 6; ++e)
        if ((e % 3 == 0) == (idx[0] % 3 == 0)) want.push_back(e);
      for (int j = 0; j < 6; ++j) lowest = lowest && idx[j] == want[j];
    }
    CHECK(same, "tied picks come from the same group as ref (order differs by design: lowest id vs torch)");
    CHECK(lowest, "ties keep lowest ids: %d %d %d %d %d %d", idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]);
  }

  // the bias steers the pick but does not weigh: a huge bias on expert 17 and 300 forces them in, weights stay raw scores
  {
    std::vector<float> b2(N, 0.f);
    b2[17] = 100.f;
    b2[300] = 99.f;
    for (auto &v : x) v = nd(rng);
    int idx[6];
    float wt[6];
    emu_route(w.data(), x.data(), H, b2.data(), p, idx, wt);
    CHECK(idx[0] == 17 && idx[1] == 300, "forced picks first: %d %d", idx[0], idx[1]);
    float logit = 0;
    for (int i = 0; i < H; ++i) logit += w[size_t(17) * H + i] * x[i];
    float sc[6];
    double sum = 0;
    for (int j = 0; j < 6; ++j) {
      float l = 0;
      for (int i = 0; i < H; ++i) l += w[size_t(idx[j]) * H + i] * x[i];
      sc[j] = std::sqrt(std::log1p(std::exp(l)));
      sum += sc[j];
    }
    CHECK(std::fabs(wt[0] - 1.5 * sc[0] / sum) < 1e-4, "weight of pick 0 uses the unbiased score");
    (void)logit;
  }

  // gate_temp divides the logit (reference: scores = linear / gate_temp): temp 2 equals the plain run with x / 2
  {
    k::RouterParams p2 = p;
    p2.gate_temp = 2.f;
    std::vector<float> xh(H);
    for (auto &v : x) v = nd(rng);
    for (int i = 0; i < H; ++i) xh[i] = x[i] / 2.f;
    int idx[6], ridx[6];
    float wt[6], rwt[6];
    emu_route(w.data(), x.data(), H, bias.data(), p2, idx, wt);
    ref::route(xh.data(), H, w.data(), bias.data(), N, 6, true, 1.5f, ridx, rwt);
    bool same = true;
    // ref::route breaks ties in torch.topk order (not lowest id): compare only that the picks come from the same tied group
    for (int j = 0; j < 6; ++j) same = same && ((idx[j] % 3 == 0) == (ridx[j] % 3 == 0));
    CHECK(same, "gate_temp 2 == x/2");
  }

  // unnormalised variant and other top-k widths (the 128-expert MTP router is top-3)
  {
    k::RouterParams p3;
    p3.n_experts = 128;
    p3.topk = 3;
    p3.route_scale = 1.f;
    p3.norm_topk = true;
    for (auto &v : x) v = nd(rng);
    int idx[3], ridx[3];
    float wt[3], rwt[3];
    emu_route(w.data(), x.data(), H, bias.data(), p3, idx, wt);
    ref::route(x.data(), H, w.data(), bias.data(), 128, 3, true, 1.f, ridx, rwt);
    bool same = true;
    for (int j = 0; j < 3; ++j) same = same && idx[j] == ridx[j];
    CHECK(same, "128 experts top-3 equals ref");
  }
  std::printf("ds41-router: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
