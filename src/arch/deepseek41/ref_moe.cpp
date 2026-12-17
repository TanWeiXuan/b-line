// Host reference ops, part 3: router (sqrtsoftplus, bias picks, scores weigh), SwiGLU experts with the clamp, the shared expert.
// Formulas from the DeepSeek-V4.1 reference (model.py Gate / Expert / MoE; DeepSeek, MIT licence). Our port on Xenithium (Niluthon, Apache-2.0).
#include <algorithm>
#include <cmath>
#include <numeric>

#include "xenithium/arch/deepseek41/ref.hpp"
#include "xenithium/arch/deepseek41/topk.hpp"

namespace xenithium::arch::deepseek41::ref {

void route(const float *x, int d, const float *gate_w, const float *bias, int n_experts, int topk, bool norm_topk, float route_scale, int *idx, float *weight) {
  std::vector<float> score(static_cast<size_t>(n_experts)), biased(static_cast<size_t>(n_experts));
  for (int e = 0; e < n_experts; ++e) {
    double a = 0;
    for (int i = 0; i < d; ++i) a += static_cast<double>(gate_w[static_cast<int64_t>(e) * d + i]) * x[i];
    score[e] = std::sqrt(softplus(static_cast<float>(a)));
    biased[e] = score[e] + bias[e];
  }
  // (scores + bias).topk(topk, dim=-1): ties break exactly like torch CPU (topk_torch_cpu), best first
  std::vector<int> order(static_cast<size_t>(topk));
  topk_torch_cpu(biased.data(), n_experts, topk, true, order.data());
  double sum = 0;
  for (int j = 0; j < topk; ++j) {
    idx[j] = order[j];
    weight[j] = score[order[j]];
    sum += weight[j];
  }
  for (int j = 0; j < topk; ++j) {
    if (norm_topk && topk > 1) weight[j] = static_cast<float>(weight[j] / (sum + 1e-20));
    weight[j] *= route_scale;
  }
}

void expert(const float *x, int d, int inter, const float *w1, const float *w3, const float *w2, float limit, float weight, float *out) {
  std::vector<float> g(static_cast<size_t>(inter)), u(static_cast<size_t>(inter));
  linear(w1, inter, d, x, g.data());
  linear(w3, inter, d, x, u.data());
  for (int i = 0; i < inter; ++i) {
    float gate = g[i], up = u[i];
    if (limit > 0) {
      up = std::min(std::max(up, -limit), limit);
      gate = std::min(gate, limit);
    }
    g[i] = silu(gate) * up * weight;
  }
  linear(w2, d, inter, g.data(), out);
}

void moe(const MoeWeights &m, const float *x, float *y, int *idx_out, float *w_out) {
  std::vector<int> idx(static_cast<size_t>(m.topk));
  std::vector<float> w(static_cast<size_t>(m.topk));
  route(x, m.d, m.gate_w.data(), m.bias.data(), m.n_experts, m.topk, true, m.route_scale, idx.data(), w.data());
  std::vector<double> acc(static_cast<size_t>(m.d), 0.0);
  std::vector<float> o(static_cast<size_t>(m.d));
  for (int j = 0; j < m.topk; ++j) {
    expert(x, m.d, m.inter, m.w1[idx[j]].data(), m.w3[idx[j]].data(), m.w2[idx[j]].data(), m.limit, w[j], o.data());
    for (int i = 0; i < m.d; ++i) acc[i] += o[i];
  }
  expert(x, m.d, m.inter, m.s1.data(), m.s3.data(), m.s2.data(), m.limit, 1.f, o.data());  // shared: no gate, no weight
  for (int i = 0; i < m.d; ++i) y[i] = static_cast<float>(acc[i] + o[i]);
  if (idx_out) std::copy(idx.begin(), idx.end(), idx_out);
  if (w_out) std::copy(w.begin(), w.end(), w_out);
}

}  // namespace xenithium::arch::deepseek41::ref
