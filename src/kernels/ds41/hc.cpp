// Xenithium · ds41 hyper-connection (mHC) launches. See hc.hpp. Compile-only on this branch (no GPU use before M2).
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include "ds41/hc.hpp"
#include "arch/ds41/launch_stats.hpp"
#include "ds41/hc_fused_body.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
constexpr int kItems = 256;
template <class T>
class Ds41HcPartial;
class Ds41HcFinish;
template <class T>
class Ds41HcPartialRows;
class Ds41HcRowsFinish;
class Ds41HcFinishMixes;
template <class T>
class Ds41HcPre;
template <class T>
class Ds41HcPost;
}  // namespace

template <class T>
sycl::event hc_mix_partial(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *fn, float *partial) {
  const int64_t K = s.flat();
  const int nsplit = s.nsplit;
  const int64_t chunk = hc_chunk(K, nsplit);
  return q.parallel_for<Ds41HcPartial<T>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nsplit) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) {
        const int row = static_cast<int>(it.get_group(0)), sp = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const int64_t k0 = static_cast<int64_t>(sp) * chunk;
        const int64_t k1 = k0 + chunk < K ? k0 + chunk : K;
        float acc[kHcMix];
        for (int m = 0; m < kHcMix; ++m) acc[m] = 0.f;
        float ss = 0.f;
        hc_mix_accum(x + static_cast<int64_t>(row) * K, fn, K, k0, k1, lid, kItems, acc, ss);
        float *out = partial + (static_cast<int64_t>(row) * nsplit + sp) * kHcPartial;
        for (int m = 0; m < kHcMix; ++m) {
          const float r = sycl::reduce_over_group(it.get_group(), acc[m], sycl::plus<float>());
          if (lid == 0) out[m] = r;
        }
        const float rss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        if (lid == 0) out[kHcMix] = rss;
      });
}

sycl::event hc_mix_finish(sycl::queue &q, const HcShape &s, int rows, const float *partial, const float *base, const HcParams &p, float *coef) {
  const int64_t K = s.flat();
  const int nsplit = s.nsplit;
  return q.parallel_for<Ds41HcFinish>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) {
    const int row = static_cast<int>(id[0]);
    hc_finish_row(partial + static_cast<int64_t>(row) * nsplit * kHcPartial, nsplit, K, base, p, coef + static_cast<int64_t>(row) * kHcCoef);
  });
}

template <class T>
sycl::event hc_mix(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *fn, const float *base, const HcParams &p, float *partial, float *coef) {
  ::xenithium::arch::ds41::note_launch(2);
  hc_mix_partial<T>(q, s, rows, x, fn, partial);
  return hc_mix_finish(q, s, rows, partial, base, p, coef);
}

template <class T>
sycl::event hc_mix_partial_rows(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *fn_slice, int mcount, float *partial) {
  const int64_t K = s.flat();
  const int nsplit = s.nsplit;
  const int64_t chunk = hc_chunk(K, nsplit);
  // The reduction order is fixed here (16-lane sub-groups, xor tree within, halving tree over the 16 sub-group sums) instead of
  // sycl::reduce_over_group: this kernel holds only 7 accumulators and icpx gives it 32-lane sub-groups, while the 25-accumulator
  // hc_mix_partial gets 16 (c693: the two trees differ in the last bits). The explicit tree is the one hc_partial_t uses and the one
  // the as-coded hc_mix_partial's reduce_over_group resolves to on this target, so the row slice stays bit-identical to hc_mix.
  return q.parallel_for<Ds41HcPartialRows<T>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nsplit) * kItems}, {1, kItems}),
      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const int row = static_cast<int>(it.get_group(0)), sp = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const int64_t k0 = static_cast<int64_t>(sp) * chunk;
        const int64_t k1 = k0 + chunk < K ? k0 + chunk : K;
        auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_id()[0]);
        auto slm_p = sycl::ext::oneapi::group_local_memory_for_overwrite<float[(kHcMix + 1) * 16]>(it.get_group());
        float *slm = *slm_p;
        float acc[kHcMix];
        float ss = 0.f;
        hc_mix_accum_rows(x + static_cast<int64_t>(row) * K, fn_slice, mcount, K, k0, k1, lid, kItems, acc, ss);
        for (int m = 0; m < mcount; ++m) {
          float a = acc[m];
          a += sycl::permute_group_by_xor(sg, a, 8);
          a += sycl::permute_group_by_xor(sg, a, 4);
          a += sycl::permute_group_by_xor(sg, a, 2);
          a += sycl::permute_group_by_xor(sg, a, 1);
          if (sg.get_local_id()[0] == 0) slm[m * 16 + sgid] = a;
        }
        float a = ss;
        a += sycl::permute_group_by_xor(sg, a, 8);
        a += sycl::permute_group_by_xor(sg, a, 4);
        a += sycl::permute_group_by_xor(sg, a, 2);
        a += sycl::permute_group_by_xor(sg, a, 1);
        if (sg.get_local_id()[0] == 0) slm[mcount * 16 + sgid] = a;
        sycl::group_barrier(it.get_group());
        if (lid < mcount + 1) {
          float t[16];
#pragma unroll
          for (int g = 0; g < 16; ++g) t[g] = slm[lid * 16 + g];
          partial[(static_cast<int64_t>(row) * nsplit + sp) * (mcount + 1) + lid] = hc_halving_tree16(t);
        }
      });
}

sycl::event hc_mix_rows_finish(sycl::queue &q, const HcShape &s, int rows, const float *partial, int mcount, float *mixes, float *ss) {
  const int nsplit = s.nsplit;
  return q.parallel_for<Ds41HcRowsFinish>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) {
    const int row = static_cast<int>(id[0]);
    hc_mix_finish_rows(partial + static_cast<int64_t>(row) * nsplit * (mcount + 1), nsplit, mcount, mixes + static_cast<int64_t>(row) * mcount, ss[row]);
  });
}

sycl::event hc_finish_mixes(sycl::queue &q, const HcShape &s, int rows, const float *mixes, const float *ss, const float *base, const HcParams &p, float *coef) {
  const int64_t K = s.flat();
  return q.parallel_for<Ds41HcFinishMixes>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) {
    const int row = static_cast<int>(id[0]);
    hc_finish_mixes(mixes + static_cast<int64_t>(row) * kHcMix, ss[row], K, base, p, coef + static_cast<int64_t>(row) * kHcCoef);
  });
}

template <class T>
sycl::event hc_pre(sycl::queue &q, const HcShape &s, int rows, const T *x, const float *coef, float *y) {
  ::xenithium::arch::ds41::note_launch();
  const int64_t D = s.hidden;
  return q.parallel_for<Ds41HcPre<T>>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(D)), [=](sycl::id<2> id) {
    const int64_t row = static_cast<int64_t>(id[0]), i = static_cast<int64_t>(id[1]);
    y[row * D + i] = hc_pre_elem(x + row * kHcS * D, D, coef + row * kHcCoef, i);
  });
}

template <class T>
sycl::event hc_post(sycl::queue &q, const HcShape &s, int rows, const float *y, const T *residual, const float *coef, T *out) {
  ::xenithium::arch::ds41::note_launch();
  const int64_t D = s.hidden;
  return q.parallel_for<Ds41HcPost<T>>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(D)), [=](sycl::id<2> id) {
    const int64_t row = static_cast<int64_t>(id[0]), i = static_cast<int64_t>(id[1]);
    const T *res = residual + row * kHcS * D;
    float v[kHcS];
    for (int h = 0; h < kHcS; ++h) v[h] = hc_post_elem(y[row * D + i], res, D, coef + row * kHcCoef, h, i);
    T *o = out + row * kHcS * D;
    for (int h = 0; h < kHcS; ++h) o[h * D + i] = static_cast<T>(v[h]);
  });
}

// c542: hc_post of the FFN output with the bf16 round of y folded in (y itself is left unrounded): the same values as round_bf16_f32 + hc_post
namespace {
class Ds41HcPostRy;
inline float hc_bfround(float f) {  // = attn::bfround (round to nearest even, NaN stays NaN)
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return __builtin_bit_cast(float, 0x7fc00000u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return __builtin_bit_cast(float, u & 0xffff0000u);
}
}  // namespace
sycl::event hc_post_round_y(sycl::queue &q, const HcShape &s, int rows, const float *y, const sycl::ext::oneapi::bfloat16 *residual, const float *coef,
                            sycl::ext::oneapi::bfloat16 *out) {
  ::xenithium::arch::ds41::note_launch();
  using T = sycl::ext::oneapi::bfloat16;
  const int64_t D = s.hidden;
  return q.parallel_for<Ds41HcPostRy>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(D)), [=](sycl::id<2> id) {
    const int64_t row = static_cast<int64_t>(id[0]), i = static_cast<int64_t>(id[1]);
    const T *res = residual + row * kHcS * D;
    const float yr = hc_bfround(y[row * D + i]);
    float v[kHcS];
    for (int h = 0; h < kHcS; ++h) v[h] = hc_post_elem(yr, res, D, coef + row * kHcCoef, h, i);
    T *o = out + row * kHcS * D;
    for (int h = 0; h < kHcS; ++h) o[h * D + i] = static_cast<T>(v[h]);
  });
}

#define DS41_HC_INST(T)                                                                                                                          \
  template sycl::event hc_mix_partial<T>(sycl::queue &, const HcShape &, int, const T *, const float *, float *);                               \
  template sycl::event hc_mix_partial_rows<T>(sycl::queue &, const HcShape &, int, const T *, const float *, int, float *);                     \
  template sycl::event hc_mix<T>(sycl::queue &, const HcShape &, int, const T *, const float *, const float *, const HcParams &, float *, float *); \
  template sycl::event hc_pre<T>(sycl::queue &, const HcShape &, int, const T *, const float *, float *);                                       \
  template sycl::event hc_post<T>(sycl::queue &, const HcShape &, int, const float *, const T *, const float *, T *);
DS41_HC_INST(float)
DS41_HC_INST(bf16)
#undef DS41_HC_INST

}  // namespace xenithium::kernels::ds41
