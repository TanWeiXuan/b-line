// Xenithium · ds41 router math, portable bodies (SYCL kernels in router.cpp and host emulation tests share them).
// DeepSeek-V4.1 Gate (model.py; DeepSeek, MIT): scores = sqrt(softplus(W x / gate_temp)); the correction bias picks the top-k
// but does not weigh; weights = raw scores of the picks, / (sum + 1e-20), * route_scale. Ties in the biased score: lowest id.
// Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <cmath>
#include <cstdint>

namespace xenithium::kernels::ds41 {

inline constexpr int kRouterMaxTopk = 8;

struct RouterParams {
  int n_experts = 384;
  int topk = 6;
  float route_scale = 1.5f;
  float gate_temp = 1.f;   // reference default 1.0 (config.cpp refuses anything else for now); the logit is divided by it
  bool norm_topk = true;   // norm_topk_prob
  float norm_eps = 1e-20f; // "not norm_eps, matches training"
};

inline float router_softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }
inline float router_score(float logit, float gate_temp) { return std::sqrt(router_softplus(logit / gate_temp)); }

// Elements i = first, first + step, ... < k of the dot product of W[k] and x[k] in fp32.
template <class W, class T>
inline float router_dot(const W *w, const T *x, int64_t k, int64_t first, int64_t step) {
  float a = 0.f;
  for (int64_t i = first; i < k; i += step) a += static_cast<float>(w[i]) * static_cast<float>(x[i]);
  return a;
}

// Top-k of score + bias over n experts with an insertion list: candidates arrive in ascending id and enter only on a strictly
// larger biased score, so ties keep the lowest id (a stable descending sort). Weights from the raw scores of the picks.
inline void router_select_row(const float *score, const float *bias, const RouterParams &p, int *idx, float *weight) {
  float key[kRouterMaxTopk];
  int id[kRouterMaxTopk];
  const int k = p.topk;
  for (int j = 0; j < k; ++j) {
    key[j] = -3.4e38f;
    id[j] = -1;
  }
  for (int e = 0; e < p.n_experts; ++e) {
    const float b = score[e] + bias[e];
    if (!(b > key[k - 1]) && id[k - 1] >= 0) continue;
    int pos = k - 1;
    while (pos > 0 && (b > key[pos - 1] || id[pos - 1] < 0)) {
      key[pos] = key[pos - 1];
      id[pos] = id[pos - 1];
      --pos;
    }
    key[pos] = b;
    id[pos] = e;
  }
  float sum = 0.f;
  for (int j = 0; j < k; ++j) {
    idx[j] = id[j];
    weight[j] = score[id[j]];
    sum += weight[j];
  }
  for (int j = 0; j < k; ++j) {
    if (p.norm_topk && k > 1) weight[j] = weight[j] / (sum + p.norm_eps);
    weight[j] *= p.route_scale;
  }
}

}  // namespace xenithium::kernels::ds41
