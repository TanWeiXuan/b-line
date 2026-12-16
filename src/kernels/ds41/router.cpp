// Xenithium · ds41 router launches. See router.hpp. Compile-only on this branch (no GPU use before M2).
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek-V4.1 reference (MIT).
#include "ds41/router.hpp"
#include "arch/ds41/launch_stats.hpp"
#include "ds41/id_range_guard.hpp"

#include <cstdlib>
#include <stdexcept>

namespace xenithium::kernels::ds41 {
namespace {
constexpr int kItems = 128;
constexpr int kExpertsPerGroup = 4;
template <class W, class T, int EPG>
class Ds41RouterScores;
// c542: XEN_DS41_ROUTER_WIDE=1: one expert per work-group (384 work-groups at one row instead of 96); each expert's dot is the same
// 128-item strided sum and work-group reduce as before. Default off until a card window shows the bits / tokens unchanged.
inline bool router_wide() {
  static const bool v = [] {
    const char *e = std::getenv("XEN_DS41_ROUTER_WIDE");
    return e && *e && e[0] == '1';
  }();
  return v;
}
class Ds41RouterSelect;
template <class W, class T, int EPG, bool FUSED>
class Ds41RouterFast;
class Ds41RouterSelectPar;

// ---- c734 ----
inline float to_f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }
inline float to_f(float v) { return v; }
template <class V>
struct raw_of { using type = V; };
template <>
struct raw_of<bf16> { using type = uint16_t; };
// the dot of router_dot (element lid, lid + 128, ... < k; a += w * x in that order) with 8 independent loads in flight
template <class WR, class XR>
inline float dot8(const WR *w, const XR *x, int k, int lid) {
  float a = 0.f;
  int i = lid;
  for (; i + 7 * kItems < k; i += 8 * kItems) {
    float wv[8], xv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      wv[j] = to_f(w[i + j * kItems]);
      xv[j] = to_f(x[i + j * kItems]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = wv[j] * xv[j];
      a = a + p;
    }
  }
  for (; i < k; i += kItems) a += to_f(w[i]) * to_f(x[i]);
  return a;
}
inline uint64_t pack_key(float b, int e) {
  if (b == 0.f) b = 0.f;  // -0 == +0 in the serial compare
  if (b != b) b = -__builtin_inff();  // c738 (audit): a NaN must not outrank real scores; as -inf its key (~u = 0x7fffff) is still non-zero, so it can never collide with the 0 of an unused lane
  uint32_t u = __builtin_bit_cast(uint32_t, b);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(e));
}
// the selection for one row, executed by a whole work-group of kItems: 6 rounds of arg-max over the packed (biased score, ~id) keys.
template <class Grp>
inline void select_row_wg(const Grp &grp, int lid, const RouterParams &p, const float *score, const float *bias, int *idx, float *weight) {
  constexpr int kCand = 4;  // 4 * 128 = 512 experts at most
  uint64_t key[kCand];
  for (int c = 0; c < kCand; ++c) {
    const int e = lid + c * kItems;
    key[c] = e < p.n_experts ? pack_key(score[e] + bias[e], e) : 0ull;
  }
  int pick[kRouterMaxTopk];
  const int k = p.topk;
  for (int r = 0; r < kRouterMaxTopk; ++r) {
    if (r >= k) break;
    uint64_t best = key[0];
    for (int c = 1; c < kCand; ++c) best = key[c] > best ? key[c] : best;
    const uint64_t g = sycl::reduce_over_group(grp, best, sycl::maximum<uint64_t>());
    pick[r] = static_cast<int>(0xffffffffu - static_cast<uint32_t>(g & 0xffffffffu));
    for (int c = 0; c < kCand; ++c)
      if (key[c] == g) key[c] = 0ull;
  }
  if (lid == 0) {
    float sum = 0.f;
    float w[kRouterMaxTopk];
    for (int j = 0; j < k; ++j) {
      idx[j] = pick[j];
      w[j] = score[pick[j]];
      sum += w[j];
    }
    for (int j = 0; j < k; ++j) {
      if (p.norm_topk && k > 1) w[j] = w[j] / (sum + p.norm_eps);
      weight[j] = w[j] * p.route_scale;
    }
  }
}
}  // namespace

template <class W, class T, int EPG>
sycl::event router_scores_t(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, float *score) {
  constexpr int kExpertsPerGroup = EPG;
  const int n = p.n_experts;
  const int groups = (n + kExpertsPerGroup - 1) / kExpertsPerGroup;
  const float temp = p.gate_temp;
  return q.parallel_for<Ds41RouterScores<W, T, EPG>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(groups) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
        const int64_t row = static_cast<int64_t>(it.get_group(0));
        const int eg = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        for (int j = 0; j < kExpertsPerGroup; ++j) {
          const int e = eg * kExpertsPerGroup + j;
          const float part = e < n ? router_dot(gate_w + static_cast<int64_t>(e) * hidden, x + row * hidden, hidden, lid, kItems) : 0.f;
          const float logit = sycl::reduce_over_group(it.get_group(), part, sycl::plus<float>());
          if (lid == 0 && e < n) score[row * n + e] = router_score(logit, temp);
        }
      });
}

template <class W, class T>
sycl::event router_scores(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, float *score) {
  if (router_wide()) return router_scores_t<W, T, 1>(q, p, hidden, rows, gate_w, x, score);
  return router_scores_t<W, T, kExpertsPerGroup>(q, p, hidden, rows, gate_w, x, score);
}

sycl::event router_select(sycl::queue &q, const RouterParams &p, int rows, const float *score, const float *bias, int *idx, float *weight) {
  return q.parallel_for<Ds41RouterSelect>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) {
    const int64_t row = static_cast<int64_t>(id[0]);
    router_select_row(score + row * p.n_experts, bias, p, idx + row * p.topk, weight + row * p.topk);
  });
}

template <class W, class T>
sycl::event router_route(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, const float *bias, float *score, int *idx, float *weight) {
  ::xenithium::arch::ds41::note_launch(2);
  router_scores<W, T>(q, p, hidden, rows, gate_w, x, score);
  return router_select(q, p, rows, score, bias, idx, weight);
}

template <class W, class T, int EPG, bool FUSED>
static sycl::event router_fast_t(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, const float *bias, float *score, int *idx,
                                 float *weight, int *counter) {
  using WR = typename raw_of<W>::type;
  using XR = typename raw_of<T>::type;
  const int n = p.n_experts;
  const int groups = (n + EPG - 1) / EPG;
  const float temp = p.gate_temp;
  const WR *wr = reinterpret_cast<const WR *>(gate_w);
  const XR *xr = reinterpret_cast<const XR *>(x);
  const RouterParams pp = p;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int, 1> last(sycl::range<1>(1), h);
    h.parallel_for<Ds41RouterFast<W, T, EPG, FUSED>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(groups) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
          const int64_t row = static_cast<int64_t>(it.get_group(0));
          const int eg = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
          const auto grp = it.get_group();
          const XR *xrow = xr + row * hidden;
          float part[EPG];
#pragma unroll
          for (int j = 0; j < EPG; ++j) {
            const int e = eg * EPG + j;
            part[j] = e < n ? dot8(wr + static_cast<int64_t>(e) * hidden, xrow, hidden, lid) : 0.f;
          }
#pragma unroll
          for (int j = 0; j < EPG; ++j) {
            const int e = eg * EPG + j;
            const float logit = sycl::reduce_over_group(grp, part[j], sycl::plus<float>());
            if (lid == 0 && e < n) score[row * n + e] = router_score(logit, temp);
          }
          if constexpr (FUSED) {
            if (lid == 0) {
              sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
              sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space> c(counter[row]);
              last[0] = (c.fetch_add(1) == groups - 1) ? 1 : 0;
            }
            sycl::group_barrier(grp);
            if (last[0] == 0) return;
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
            select_row_wg(grp, lid, pp, score + row * n, bias, idx + row * pp.topk, weight + row * pp.topk);
            if (lid == 0) counter[row] = 0;
          }
        });
  });
}

sycl::event router_select_par(sycl::queue &q, const RouterParams &p, int rows, const float *score, const float *bias, int *idx, float *weight) {
  // c738 (audit): 4 candidates per lane x 128 lanes = 512 experts at most; fewer experts than topk would leave pick = -1 (bias[-1])
  if (p.n_experts > 512 || p.n_experts < p.topk || p.topk < 1 || p.topk > kRouterMaxTopk) throw std::invalid_argument("router_select_par: n_experts must be in [topk, 512] and topk in [1, kRouterMaxTopk]");
  const RouterParams pp = p;
  return q.parallel_for<Ds41RouterSelectPar>(sycl::nd_range<1>(static_cast<size_t>(rows) * kItems, kItems), [=](sycl::nd_item<1> it) {
    const int64_t row = static_cast<int64_t>(it.get_group(0));
    select_row_wg(it.get_group(), static_cast<int>(it.get_local_id(0)), pp, score + row * pp.n_experts, bias, idx + row * pp.topk, weight + row * pp.topk);
  });
}

template <class W, class T>
sycl::event router_route_fast(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, const float *bias, float *score, int *idx,
                              float *weight, int *counter, int epg, bool fused) {
  auto split_select = [&]() { return router_select_par(q, p, rows, score, bias, idx, weight); };
#define R_CASE(E)                                                                                                       \
  case E:                                                                                                               \
    if (fused) return router_fast_t<W, T, E, true>(q, p, hidden, rows, gate_w, x, bias, score, idx, weight, counter);   \
    router_fast_t<W, T, E, false>(q, p, hidden, rows, gate_w, x, bias, score, idx, weight, counter);                     \
    return split_select();
  switch (epg) {
    R_CASE(1)
    R_CASE(2)
    R_CASE(4)
    R_CASE(8)
    default: throw std::runtime_error("router_route_fast: epg must be 1, 2, 4 or 8");
  }
#undef R_CASE
}

// c738: scores only (TP4 slice: the gate rows of this card), the same bits as router_scores (dot8 keeps the router_dot order), 8 loads in flight, one expert per work-group
template <class W, class T>
sycl::event router_scores_fast(sycl::queue &q, const RouterParams &p, int hidden, int rows, const W *gate_w, const T *x, float *score) {
  return router_fast_t<W, T, 1, false>(q, p, hidden, rows, gate_w, x, nullptr, score, nullptr, nullptr, nullptr);
}

#define DS41_ROUTER_INST(W, T)                                                                                                                                       \
  template sycl::event router_scores<W, T>(sycl::queue &, const RouterParams &, int, int, const W *, const T *, float *);                                           \
  template sycl::event router_route<W, T>(sycl::queue &, const RouterParams &, int, int, const W *, const T *, const float *, float *, int *, float *);         \
  template sycl::event router_scores_fast<W, T>(sycl::queue &, const RouterParams &, int, int, const W *, const T *, float *);                                      \
  template sycl::event router_route_fast<W, T>(sycl::queue &, const RouterParams &, int, int, const W *, const T *, const float *, float *, int *, float *, int *, int, bool);
DS41_ROUTER_INST(bf16, bf16)
DS41_ROUTER_INST(bf16, float)
DS41_ROUTER_INST(float, float)
#undef DS41_ROUTER_INST

}  // namespace xenithium::kernels::ds41
