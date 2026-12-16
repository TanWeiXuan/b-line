// Xenithium · ds41 routed + shared expert launches. See moe.hpp. Compile-only on this branch (no GPU use before M2).
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek-V4.1 reference (MIT).
#include "ds41/moe.hpp"
#include "ds41/id_range_guard.hpp"
#include "ds41/gemv.hpp"
#include "gemv_fast.hpp"
#include "moe_fast.hpp"
#include "xf4_v8.hpp"
#include "xf4_h.hpp"

#include <algorithm>
#include <type_traits>

namespace xenithium::kernels::ds41 {
namespace {
constexpr int kItems = 128;      // 16 lanes x 8 k-splits (gate_up) or 8 picks (down)
constexpr int kLanes = kMoeTile;
constexpr int kSplits = kItems / kLanes;
constexpr int kColsPerGroup = 4;  // shared kernels: columns per work-group
template <class T>
class Ds41MoeGateUp;
class Ds41MoeDown;
class Ds41MoeGroupBuild;
template <class T>
class Ds41MoeGroupZero;
template <class T>
class Ds41MoeGuGrouped;
class Ds41MoeDnGrouped;
class Ds41MoeDnCombine;
template <class W, class T>
class Ds41SharedGateUp;
template <class W>
class Ds41SharedDown;
}  // namespace

template <class T>
sycl::event moe_gate_up(sycl::queue &q, const MoeShape &s, int rows, const T *x, const int *idx, const float *weight, const ExpertTable &t, float *act,
                        const int *ext_sel) {
  const MoeShape sh = s;
  const bool fast = xenithium::ds41::moe_fast::enabled();  // XEN_DS41_MOE_FAST
  const bool v8 = xenithium::ds41::xf4_v8::enabled();      // XEN_DS41_XF4_V8: re-laid e8m0 scales + the V8 column (wins over fast)
  const bool hh = xenithium::ds41::xf4_h::enabled();       // XEN_DS41_XF4_H (needs V8 scales): the fp16-decode column, wins over V8
  const int ntile = s.nc / kMoeTile;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(2 * kItems), h);
    h.parallel_for<Ds41MoeGateUp<T>>(
        sycl::nd_range<2>({static_cast<size_t>(rows) * s.topk, static_cast<size_t>(ntile) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
          const int rj = static_cast<int>(it.get_group(0)), tile = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
          const int row = rj / sh.topk, lane = lid % kLanes, ks = lid / kLanes;
          const int e = (ext_sel && ext_sel[rj] >= 0) ? -1 : idx[rj];  // c542: a CPU-served pick is skipped (zeros)
          const int nt = 2 * sh.inter, kg = sh.hidden / kMoeGroup;
          const int col = sh.c0 + tile * kMoeTile + lane;
          float pg = 0.f, pu = 0.f;
          if (e >= 0) {
            const T *xr = x + static_cast<int64_t>(row) * sh.hidden;
            if (sh.fmt == kMoeFmtXF4) {
              if (hh) {
                xf4_col2_groups_h(t.gu_codes[e], t.gu_s8[e], nt, col, sh.inter + col, ks, kSplits, kg, xr, 0, pg, pu);
              } else if (v8) {
                pg = xf4_col_groups_v8(t.gu_codes[e], t.gu_s8[e], nt, col, ks, kSplits, kg, xr, 0);
                pu = xf4_col_groups_v8(t.gu_codes[e], t.gu_s8[e], nt, sh.inter + col, ks, kSplits, kg, xr, 0);
              } else if (fast) {
                pg = xf4_col_groups_fast(t.gu_codes[e], t.gu_s8[e], nt, col, ks, kSplits, kg, xr, 0);
                pu = xf4_col_groups_fast(t.gu_codes[e], t.gu_s8[e], nt, sh.inter + col, ks, kSplits, kg, xr, 0);
              } else {
                pg = xf4_col_groups(t.gu_codes[e], t.gu_s8[e], nt, col, ks, kSplits, kg, xr, 0);
                pu = xf4_col_groups(t.gu_codes[e], t.gu_s8[e], nt, sh.inter + col, ks, kSplits, kg, xr, 0);
              }
            } else {
              pg = w4_col_groups(t.gu_codes[e], t.gu_scales[e], nt, col, ks, kSplits, kg, xr, 0);
              pu = w4_col_groups(t.gu_codes[e], t.gu_scales[e], nt, sh.inter + col, ks, kSplits, kg, xr, 0);
            }
          }
          slm[lid] = pg;
          slm[kItems + lid] = pu;
          sycl::group_barrier(it.get_group());
          if (ks == 0) {
            float g = 0.f, u = 0.f;
            for (int j = 0; j < kSplits; ++j) {
              g += slm[j * kLanes + lane];
              u += slm[kItems + j * kLanes + lane];
            }
            float v = 0.f;
            if (e >= 0) v = sh.ref_round ? swiglu_clamped_ref(g, u, sh.limit, weight[rj]) : swiglu_clamped(g, u, sh.limit, weight[rj]);
            act[static_cast<int64_t>(rj) * sh.nc + tile * kMoeTile + lane] = v;
          }
        });
  });
}

sycl::event moe_down(sycl::queue &q, const MoeShape &s, int rows, const int *idx, const ExpertTable &t, const float *act, float *y, const int *ext_sel,
                     const float *ext) {
  const MoeShape sh = s;
  const bool fast = xenithium::ds41::moe_fast::enabled();  // XEN_DS41_MOE_FAST
  const bool v8 = xenithium::ds41::xf4_v8::enabled();      // XEN_DS41_XF4_V8
  const bool hh = xenithium::ds41::xf4_h::enabled();       // XEN_DS41_XF4_H (needs V8 scales)
  const int ntile = s.hidden / kMoeTile;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kItems), h);
    h.parallel_for<Ds41MoeDown>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(ntile) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
      const int row = static_cast<int>(it.get_group(0)), tile = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
      const int lane = lid % kLanes, j = lid / kLanes;
      const int col = tile * kMoeTile + lane;
      const int g0 = sh.c0 / kMoeGroup, g1 = g0 + sh.nc / kMoeGroup;
      float part = 0.f;
      if (j < sh.topk) {
        const int e = idx[static_cast<int64_t>(row) * sh.topk + j];
        const float *ax = act + (static_cast<int64_t>(row) * sh.topk + j) * sh.nc;
        const int xs = ext_sel ? ext_sel[static_cast<int64_t>(row) * sh.topk + j] : -1;
        if (e >= 0 && xs >= 0) part = ext[static_cast<int64_t>(xs) * sh.hidden + col];  // c542: the CPU's output of this pick (bf16 values)
        else if (e >= 0) {
          if (sh.fmt != kMoeFmtXF4) part = w4_col_groups(t.dn_codes[e], t.dn_scales[e], sh.hidden, col, g0, 1, g1, ax, g0);
          else if (hh) part = xf4_col_groups_h(t.dn_codes[e], t.dn_s8[e], sh.hidden, col, g0, 1, g1, ax, g0);
          else if (v8) part = xf4_col_groups_v8(t.dn_codes[e], t.dn_s8[e], sh.hidden, col, g0, 1, g1, ax, g0);
          else if (fast) part = xf4_col_groups_fast(t.dn_codes[e], t.dn_s8[e], sh.hidden, col, g0, 1, g1, ax, g0);
          else part = xf4_col_groups(t.dn_codes[e], t.dn_s8[e], sh.hidden, col, g0, 1, g1, ax, g0);
        }
      }
      const bool whole = sh.ref_round && sh.nc == sh.inter;  // no TP slicing: the expert output is complete here
      slm[lid] = whole ? bf16_round(part) : part;
      sycl::group_barrier(it.get_group());
      if (j == 0) {
        float a = 0.f;
        if (whole) {  // ascending expert id
          int ord[8];
          const int n = moe_pick_order(idx + static_cast<int64_t>(row) * sh.topk, sh.topk, ord);
          for (int i = 0; i < n; ++i) a += slm[ord[i] * kLanes + lane];
        } else {
          for (int i = 0; i < sh.topk; ++i) a += slm[i * kLanes + lane];
        }
        y[static_cast<int64_t>(row) * sh.hidden + col] = a;
      }
    });
  });
}

// ---- c545 expert-grouped prefill kernels (see moe.hpp) ----------------------------------------------------------------------------------
namespace {
constexpr int kBuildItems = 512;
constexpr int kSlotChunk = 4;  // slots whose k-split partials share one slm round
inline int grp_off_id() { return 4; }
inline int grp_off_start(int n) { return 4 + n; }
inline int grp_off_cur(int n) { return 4 + n + n + 1; }
inline int64_t grp_off_slots(int n) { return 4 + 3 * static_cast<int64_t>(n) + 1; }
}  // namespace

sycl::event moe_group_build(sycl::queue &q, int rows, int topk, int n_routed, const int *idx, const int *ext_sel, int *grp) {
  const int np = rows * topk;
  return q.parallel_for<Ds41MoeGroupBuild>(sycl::nd_range<1>(kBuildItems, kBuildItems), [=](sycl::nd_item<1> it) {
    using Atom = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::global_space>;
    const int lid = static_cast<int>(it.get_local_id(0));
    int *ex_id = grp + grp_off_id(), *start = grp + grp_off_start(n_routed), *cur = grp + grp_off_cur(n_routed);
    int *slots = grp + grp_off_slots(n_routed);
    for (int e = lid; e < n_routed; e += kBuildItems) cur[e] = 0;
    sycl::group_barrier(it.get_group());
    for (int rj = lid; rj < np; rj += kBuildItems) {
      const int e = idx[rj];
      if (e >= 0 && e < n_routed && !(ext_sel && ext_sel[rj] >= 0)) Atom(cur[e]).fetch_add(1);
    }
    sycl::group_barrier(it.get_group());
    if (lid == 0) {  // ascending expert id
      int nd = 0, pos = 0;
      for (int e = 0; e < n_routed; ++e) {
        const int c = cur[e];
        if (c > 0) {
          ex_id[nd] = e;
          start[nd] = pos;
          cur[e] = pos;
          pos += c;
          ++nd;
        }
      }
      start[nd] = pos;
      grp[0] = nd;
    }
    sycl::group_barrier(it.get_group());
    for (int rj = lid; rj < np; rj += kBuildItems) {
      const int e = idx[rj];
      if (e >= 0 && e < n_routed && !(ext_sel && ext_sel[rj] >= 0)) slots[Atom(cur[e]).fetch_add(1)] = rj;
    }
  });
}

template <class T>
sycl::event moe_gate_up_grouped(sycl::queue &q, const MoeShape &s, int rows, const T *x, const int *idx, const float *weight, const ExpertTable &t, float *act,
                                const int *grp, int n_routed, const int *ext_sel) {
  const MoeShape sh = s;
  const int mode = xenithium::ds41::xf4_h::enabled() ? kMoeColH : xenithium::ds41::xf4_v8::enabled() ? kMoeColV8 : (xenithium::ds41::moe_fast::enabled() ? kMoeColFast : kMoeColPlain);
  const int ntile = s.nc / kMoeTile, np = rows * s.topk;
  const int ngroups = std::max(1, std::min(np, n_routed));
  // skipped picks (idx < 0, ext) write zeros exactly like the per-row kernel
  q.parallel_for<Ds41MoeGroupZero<T>>(sycl::range<1>(static_cast<size_t>(np) * s.nc), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int rj = static_cast<int>(i / sh.nc);
    const int e = idx[rj];
    if (!(e >= 0 && e < n_routed) || (ext_sel && ext_sel[rj] >= 0)) act[i] = 0.f;
  });
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(2 * kItems * kSlotChunk), h);
    h.parallel_for<Ds41MoeGuGrouped<T>>(
        sycl::nd_range<2>({static_cast<size_t>(ngroups), static_cast<size_t>(ntile) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
          const int gid = static_cast<int>(it.get_group(0)), tile = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
          if (gid >= grp[0]) return;  // uniform per work-group
          const int lane = lid % kLanes, ks = lid / kLanes;
          const int e = grp[grp_off_id() + gid];
          const int s0 = grp[grp_off_start(n_routed) + gid], s1 = grp[grp_off_start(n_routed) + gid + 1];
          const int *slots = grp + grp_off_slots(n_routed);
          const int nt = 2 * sh.inter, kg = sh.hidden / kMoeGroup;
          const int col = sh.c0 + tile * kMoeTile + lane;
          const bool xf4 = sh.fmt == kMoeFmtXF4;
          for (int base = s0; base < s1; base += kSlotChunk) {
            const int nb = (s1 - base) < kSlotChunk ? (s1 - base) : kSlotChunk;
            for (int b = 0; b < nb; ++b) {
              const int rj = slots[base + b];
              const T *xr = x + static_cast<int64_t>(rj / sh.topk) * sh.hidden;
              const float pg = moe_col_dot(xf4, mode, t.gu_codes[e], t.gu_scales ? t.gu_scales[e] : nullptr, t.gu_s8 ? t.gu_s8[e] : nullptr, nt, col, ks, kSplits, kg, xr, 0);
              const float pu = moe_col_dot(xf4, mode, t.gu_codes[e], t.gu_scales ? t.gu_scales[e] : nullptr, t.gu_s8 ? t.gu_s8[e] : nullptr, nt, sh.inter + col, ks, kSplits, kg, xr, 0);
              slm[b * 2 * kItems + lid] = pg;
              slm[b * 2 * kItems + kItems + lid] = pu;
            }
            sycl::group_barrier(it.get_group());
            if (ks == 0) {
              for (int b = 0; b < nb; ++b) {
                float g = 0.f, u = 0.f;
                for (int j = 0; j < kSplits; ++j) {
                  g += slm[b * 2 * kItems + j * kLanes + lane];
                  u += slm[b * 2 * kItems + kItems + j * kLanes + lane];
                }
                const int rj = slots[base + b];
                const float v = sh.ref_round ? swiglu_clamped_ref(g, u, sh.limit, weight[rj]) : swiglu_clamped(g, u, sh.limit, weight[rj]);
                act[static_cast<int64_t>(rj) * sh.nc + tile * kMoeTile + lane] = v;
              }
            }
            sycl::group_barrier(it.get_group());
          }
        });
  });
}

sycl::event moe_down_grouped(sycl::queue &q, const MoeShape &s, int rows, const int *idx, const ExpertTable &t, const float *act, float *y, const int *grp,
                             int n_routed, uint16_t *part, const int *ext_sel, const float *ext) {
  const MoeShape sh = s;
  const int mode = xenithium::ds41::xf4_h::enabled() ? kMoeColH : xenithium::ds41::xf4_v8::enabled() ? kMoeColV8 : (xenithium::ds41::moe_fast::enabled() ? kMoeColFast : kMoeColPlain);
  const int ntile = s.hidden / kMoeTile, np = rows * s.topk;
  const int ngroups = std::max(1, std::min(np, n_routed));
  q.parallel_for<Ds41MoeDnGrouped>(
      sycl::nd_range<2>({static_cast<size_t>(ngroups), static_cast<size_t>(ntile) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
        const int gid = static_cast<int>(it.get_group(0)), tile = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        if (gid >= grp[0]) return;
        const int lane = lid % kLanes, sub = lid / kLanes;
        const int col = tile * kMoeTile + lane;
        const int g0 = sh.c0 / kMoeGroup, g1 = g0 + sh.nc / kMoeGroup;
        const int e = grp[grp_off_id() + gid];
        const int s0 = grp[grp_off_start(n_routed) + gid], s1 = grp[grp_off_start(n_routed) + gid + 1];
        const int *slots = grp + grp_off_slots(n_routed);
        const bool xf4 = sh.fmt == kMoeFmtXF4;
        for (int si = s0 + sub; si < s1; si += kSplits) {
          const int rj = slots[si];
          const float *ax = act + static_cast<int64_t>(rj) * sh.nc;
          const float p = moe_col_dot(xf4, mode, t.dn_codes[e], t.dn_scales ? t.dn_scales[e] : nullptr, t.dn_s8 ? t.dn_s8[e] : nullptr, sh.hidden, col, g0, 1, g1, ax, g0);
          part[static_cast<int64_t>(rj) * sh.hidden + col] = static_cast<uint16_t>(std::bit_cast<uint32_t>(bf16_round(p)) >> 16);  // exact: already bf16-valued
        }
      });
  return q.parallel_for<Ds41MoeDnCombine>(sycl::range<1>(static_cast<size_t>(rows) * s.hidden), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int row = static_cast<int>(i / sh.hidden), col = static_cast<int>(i % sh.hidden);
    int ord[8];
    const int n = moe_pick_order(idx + static_cast<int64_t>(row) * sh.topk, sh.topk, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) {
      const int64_t rj = static_cast<int64_t>(row) * sh.topk + ord[k];
      const int xs = ext_sel ? ext_sel[rj] : -1;
      a += xs >= 0 ? bf16_round(ext[static_cast<int64_t>(xs) * sh.hidden + col]) : std::bit_cast<float>(static_cast<uint32_t>(part[rj * sh.hidden + col]) << 16);
    }
    y[i] = a;
  });
}

template <class W, class T>
sycl::event shared_gate_up(sycl::queue &q, const MoeShape &s, int rows, const T *x, const W *w1, const W *w3, float *sact) {
  // c542: XEN_DS41_GEMV (default on): the bf16 decode path runs the sub-group GEMV (src/kernels/ds41/gemv.cpp)
  if constexpr (std::is_same_v<W, bf16> && std::is_same_v<T, bf16>)
    if (xenithium::ds41::gemv_fast::enabled()) return shared_gate_up_v2(q, s, rows, x, w1, w3, sact);
  const MoeShape sh = s;
  return q.parallel_for<Ds41SharedGateUp<W, T>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(s.nc / kColsPerGroup) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
        const int64_t row = static_cast<int64_t>(it.get_group(0));
        const int cg = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        const T *xr = x + row * sh.hidden;
        for (int c = 0; c < kColsPerGroup; ++c) {
          const int64_t col = sh.c0 + cg * kColsPerGroup + c;
          const float pg = dense_dot(w1 + col * sh.hidden, xr, 0, sh.hidden, lid, kItems);
          const float pu = dense_dot(w3 + col * sh.hidden, xr, 0, sh.hidden, lid, kItems);
          const float g = sycl::reduce_over_group(it.get_group(), pg, sycl::plus<float>());
          const float u = sycl::reduce_over_group(it.get_group(), pu, sycl::plus<float>());
          if (lid == 0) sact[row * sh.nc + cg * kColsPerGroup + c] = sh.ref_round ? swiglu_clamped_ref(g, u, sh.limit, 1.f) : swiglu_clamped(g, u, sh.limit, 1.f);
        }
      });
}

template <class W>
sycl::event shared_down(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const W *w2, float *y) {
  if constexpr (std::is_same_v<W, bf16>)
    if (xenithium::ds41::gemv_fast::enabled()) return shared_down_v2(q, s, rows, sact, w2, y);
  const MoeShape sh = s;
  return q.parallel_for<Ds41SharedDown<W>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(s.hidden / kColsPerGroup) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
        const int64_t row = static_cast<int64_t>(it.get_group(0));
        const int cg = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        for (int c = 0; c < kColsPerGroup; ++c) {
          const int64_t d = static_cast<int64_t>(cg) * kColsPerGroup + c;
          const float p = dense_dot(w2 + d * sh.inter, sact + row * sh.nc, sh.c0, sh.nc, lid, kItems);
          const float r = sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
          if (lid == 0) y[row * sh.hidden + d] += (sh.ref_round && sh.nc == sh.inter) ? bf16_round(r) : r;
        }
      });
}

#define DS41_MOE_INST_T(T) \
  template sycl::event moe_gate_up<T>(sycl::queue &, const MoeShape &, int, const T *, const int *, const float *, const ExpertTable &, float *, const int *);
DS41_MOE_INST_T(float)
DS41_MOE_INST_T(bf16)
#undef DS41_MOE_INST_T
#define DS41_MOE_INST_G(T)                                                                                                                         \
  template sycl::event moe_gate_up_grouped<T>(sycl::queue &, const MoeShape &, int, const T *, const int *, const float *, const ExpertTable &, float *, \
                                              const int *, int, const int *);
DS41_MOE_INST_G(float)
DS41_MOE_INST_G(bf16)
#undef DS41_MOE_INST_G
#define DS41_MOE_INST_W(W, T) template sycl::event shared_gate_up<W, T>(sycl::queue &, const MoeShape &, int, const T *, const W *, const W *, float *);
DS41_MOE_INST_W(bf16, bf16)
DS41_MOE_INST_W(bf16, float)
DS41_MOE_INST_W(float, float)
#undef DS41_MOE_INST_W
template sycl::event shared_down<bf16>(sycl::queue &, const MoeShape &, int, const float *, const bf16 *, float *);
template sycl::event shared_down<float>(sycl::queue &, const MoeShape &, int, const float *, const float *, float *);

}  // namespace xenithium::kernels::ds41
