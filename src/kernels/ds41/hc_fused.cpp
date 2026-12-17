// Xenithium · ds41 mHC fused launches (device side). The arithmetic is in hc_fused_body.hpp, shared with the host emulation test
// tests/ds41_hc_fused.cpp; this file is the launch plumbing (ranges, sub-group sizes, SLM exchange) and nothing else.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT). Compile-only on this branch.
#include "ds41/hc_fused.hpp"
#include "arch/ds41/launch_stats.hpp"

#include "ds41/id_range_guard.hpp"

#include <stdexcept>

namespace xenithium::kernels::ds41 {
namespace {
constexpr int kItems = 256;  // the as-coded partial's work-group width (hc.cpp kItems); the fused partial keeps it

// sycl math behind the shared bodies.
struct HcSyclMath {
  float exp(float v) const { return sycl::exp(v); }
  float sqrt(float v) const { return sycl::sqrt(v); }
  float recip(float d) const { return sycl::native::recip(d); }
  float fma(float a, float b, float c) const { return sycl::fma(a, b, c); }
};

// The cross-lane view of one Sinkhorn step: the lane's own register, shuffled from lane JJ (a compile-time index). All lanes
// execute the same instruction, so what lane JJ holds is the value committed by the previous step - what the host simulator reads.
struct HcSyclSel {
  sycl::sub_group sg;
  int k = 0;
  template <int JJ>
  float pick(float v) const {
    return sycl::select_from_group(sg, v, JJ);
  }
};

template <int RB, bool POST>
class HcPartialT;
class HcFinish4;
class HcPreFinish;

// The 16-lane xor butterfly of one accumulator (offsets 8, 4, 2, 1) = hc_xor_tree16 in the shared bodies, lane 0's value kept.
inline float hc_sg_sum(sycl::sub_group &sg, float a) {
  a += sycl::permute_group_by_xor(sg, a, 8);
  a += sycl::permute_group_by_xor(sg, a, 4);
  a += sycl::permute_group_by_xor(sg, a, 2);
  a += sycl::permute_group_by_xor(sg, a, 1);
  return a;
}
}  // namespace

template <int RB, bool POST>
sycl::event hc_partial_t(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *y, const hcbf16 *res, const float *coef,
                         hcbf16 *out, const float *fn, float *partial) {
  const int64_t K = s.flat(), D = s.hidden;
  const int nsplit = s.nsplit;
  const int64_t chunk = hc_chunk(K, nsplit);
  if (chunk > 4 * kItems) throw std::runtime_error("ds41 hc fused partial: split chunk beyond four 256-item tiles");
  if (POST && D % chunk != 0) throw std::runtime_error("ds41 hc fused post+partial: the split chunk straddles the streams");
  const int nrb = (rows + RB - 1) / RB;
  return q.parallel_for<HcPartialT<RB, POST>>(sycl::nd_range<2>({static_cast<size_t>(nrb), static_cast<size_t>(nsplit) * kItems},
                                                               {1, kItems}),
                                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                                               const int rb = static_cast<int>(it.get_group(0)), sp = static_cast<int>(it.get_group(1));
                                               const int lid = static_cast<int>(it.get_local_id(1));
                                               const int64_t k0 = static_cast<int64_t>(sp) * chunk;
                                               const int64_t k1 = k0 + chunk < K ? k0 + chunk : K;
                                               auto sg = it.get_sub_group();
                                               const int sgid = static_cast<int>(sg.get_group_id()[0]);
                                               auto slm_p = sycl::ext::oneapi::group_local_memory_for_overwrite<float[RB * 25 * 16]>(it.get_group());
                                               float *slm = *slm_p;
                                               const int64_t rem = k1 - k0 - lid;
                                               const int nt = rem > 0 ? static_cast<int>((rem + kItems - 1) / kItems) : 0;
                                               float v[RB][4], ss[RB];
#pragma unroll
                                               for (int r = 0; r < RB; ++r) {
                                                 const int row = rb * RB + r;
                                                 ss[r] = 0.f;
#pragma unroll
                                                 for (int t = 0; t < 4; ++t) {
                                                   v[r][t] = 0.f;
                                                   if (t < nt && row < rows) {
                                                     const int64_t i = k0 + lid + static_cast<int64_t>(t) * kItems;
                                                     hc_partial_tile<hcbf16, POST>(x, y, res, coef, out, k0, D, K, row, i, v[r][t]);
                                                     ss[r] += v[r][t] * v[r][t];
                                                   }
                                                 }
                                               }
#pragma unroll
                                               for (int r = 0; r < RB; ++r) {
                                                 const float t = hc_sg_sum(sg, ss[r]);
                                                 if (sg.get_local_id()[0] == 0) slm[(r * 25 + 24) * 16 + sgid] = t;
                                               }
#pragma unroll
                                               for (int c = 0; c < 3; ++c) {
                                                 float acc[RB][8];
#pragma unroll
                                                 for (int r = 0; r < RB; ++r)
#pragma unroll
                                                   for (int m = 0; m < 8; ++m) acc[r][m] = 0.f;
#pragma unroll
                                                 for (int t = 0; t < 4; ++t) {
                                                   if (t < nt) {
                                                     const int64_t i = k0 + lid + static_cast<int64_t>(t) * kItems;
#pragma unroll
                                                     for (int m = 0; m < 8; ++m) {
                                                       const float f = fn[static_cast<int64_t>(c * 8 + m) * K + i];
#pragma unroll
                                                       for (int r = 0; r < RB; ++r) acc[r][m] += f * v[r][t];
                                                     }
                                                   }
                                                 }
#pragma unroll
                                               for (int r = 0; r < RB; ++r)
#pragma unroll
                                                 for (int m = 0; m < 8; ++m) {
                                                   const float t = hc_sg_sum(sg, acc[r][m]);
                                                   if (sg.get_local_id()[0] == 0) slm[(r * 25 + c * 8 + m) * 16 + sgid] = t;
                                                 }
                                             }
                                             sycl::group_barrier(it.get_group());
                                             if (lid < RB * 25) {
                                               const int r = lid / 25, m = lid % 25, row = rb * RB + r;
                                               float t[16];
#pragma unroll
                                               for (int g = 0; g < 16; ++g) t[g] = slm[(r * 25 + m) * 16 + g];
                                               const float s0 = hc_halving_tree16(t);
                                               if (row < rows) partial[(static_cast<int64_t>(row) * nsplit + sp) * kHcPartial + m] = s0;
                                             }
                                           });
}

sycl::event hc_mix_partial_f(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *fn, float *partial, int rb) {
  ::xenithium::arch::ds41::note_launch();
  return rb == 4 ? hc_partial_t<4, false>(q, s, rows, x, nullptr, nullptr, nullptr, nullptr, fn, partial)
                 : hc_partial_t<1, false>(q, s, rows, x, nullptr, nullptr, nullptr, nullptr, fn, partial);
}

sycl::event hc_finish4(sycl::queue &q, const HcShape &s, int rows, const float *partial, const float *base, const HcParams &p, float *coef) {
  ::xenithium::arch::ds41::note_launch();
  const int64_t K = s.flat();
  const int nsplit = s.nsplit;
  return q.parallel_for<HcFinish4>(sycl::nd_range<1>(static_cast<size_t>(rows) * 16, 16),
                                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                                     const int row = static_cast<int>(it.get_group(0));
                                     HcSyclMath m;
                                     HcSyclSel sel{it.get_sub_group(), 0};
                                     hc_finish4_run(m, sel, static_cast<int>(it.get_local_id(0)),
                                                    partial + static_cast<int64_t>(row) * nsplit * kHcPartial, nsplit, K, base, p,
                                                    coef + static_cast<int64_t>(row) * kHcCoef);
                                   });
}

sycl::event hc_pre_finish(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *coef_carry, float *y,
                          const float *partial, const float *base, const HcParams &p, float *coef_out) {
  ::xenithium::arch::ds41::note_launch();
  const int64_t D = s.hidden, K = s.flat();
  const int nsplit = s.nsplit;
  const int nblk = static_cast<int>((D + kItems - 1) / kItems);
  return q.parallel_for<HcPreFinish>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nblk + 1) * kItems}, {1, kItems}),
                                     [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                                       const int row = static_cast<int>(it.get_group(0)), g = static_cast<int>(it.get_group(1));
                                       if (g == 0) {
                                         auto sg = it.get_sub_group();
                                         if (sg.get_group_id()[0] == 0) {
                                           HcSyclMath m;
                                           HcSyclSel sel{sg, 0};
                                           hc_finish4_run(m, sel, static_cast<int>(sg.get_local_id()[0]),
                                                          partial + static_cast<int64_t>(row) * nsplit * kHcPartial, nsplit, K, base, p,
                                                          coef_out + static_cast<int64_t>(row) * kHcCoef);
                                         }
                                         return;
                                       }
                                       const int64_t i = static_cast<int64_t>(g - 1) * kItems + static_cast<int64_t>(it.get_local_id(1));
                                       if (i < D)
                                         y[row * D + i] =
                                             hc_pre_elem(x + static_cast<int64_t>(row) * kHcS * D, D, coef_carry + static_cast<int64_t>(row) * kHcCoef, i);
                                     });
}

sycl::event hc_post_partial(sycl::queue &q, const HcShape &s, int rows, const float *y, const hcbf16 *res, const float *coef, hcbf16 *out,
                            const float *fn, float *partial, int rb) {
  ::xenithium::arch::ds41::note_launch();
  if (rb == 0) rb = rows >= 16 ? 4 : 1;  // 16-row tiling: 4 rows per work-group share the fn loads from 16 rows up
  return rb == 4 ? hc_partial_t<4, true>(q, s, rows, nullptr, y, res, coef, out, fn, partial)
                 : hc_partial_t<1, true>(q, s, rows, nullptr, y, res, coef, out, fn, partial);
}

#define DS41_HC_FUSED_INST(RB, POST)                                                                                            \
  template sycl::event hc_partial_t<RB, POST>(sycl::queue &, const HcShape &, int, const hcbf16 *, const float *, const hcbf16 *, \
                                              const float *, hcbf16 *, const float *, float *);
DS41_HC_FUSED_INST(1, false)
DS41_HC_FUSED_INST(4, false)
DS41_HC_FUSED_INST(1, true)
DS41_HC_FUSED_INST(4, true)
#undef DS41_HC_FUSED_INST

}  // namespace xenithium::kernels::ds41
