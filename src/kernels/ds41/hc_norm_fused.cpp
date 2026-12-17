// Xenithium · ds41 mHC + norm + act-quant fused launches (job c732). See hc_norm_fused.hpp for the contract.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT). Compile-only on the PC, card-tested on octo.
#include "ds41/hc_norm_fused.hpp"

#include "../../arch/ds41/attn_core.hpp"
#include "ds41/id_range_guard.hpp"

#include <stdexcept>

namespace xenithium::kernels::ds41 {
namespace {
namespace A = xenithium::ds41::attn;
constexpr int kItems = 256;  // the as-coded partial tile width
// Work-group width: partial groups use the first 256 items, the norm group all of them. Runtime choice among 256 / 512 / 1024
// (XEN_DS41_HC_NORM_WG, default 512), one kernel instantiation each.
inline int hcn_wg_env() {
  const char *e = std::getenv("XEN_DS41_HC_NORM_WG");  // read per launch (host cost ~50 ns); the bench switches it between passes
  const int n = (e && *e) ? std::atoi(e) : 512;  // per launch: the one-card bench switches it between passes; the engine never sets it after start
  return (n == 256 || n == 512 || n == 1024) ? n : 512;
}
constexpr int kNormLanes = 128;  // forward_ops.cpp kWg: the as-coded rmsnorm reduces 128 strided lanes

template <bool POST, bool ROUND, int WG>
class HcNormFused;

struct HcSyclMathN {
  float exp(float v) const { return sycl::exp(v); }
  float sqrt(float v) const { return sycl::sqrt(v); }
  float recip(float d) const { return sycl::native::recip(d); }
  float fma(float a, float b, float c) const { return sycl::fma(a, b, c); }
};
struct HcSyclSelN {
  sycl::sub_group sg;
  int k = 0;
  template <int JJ>
  float pick(float v) const {
    return sycl::select_from_group(sg, v, JJ);
  }
};
inline float sg_sum16(sycl::sub_group &sg, float a) {
  a += sycl::permute_group_by_xor(sg, a, 8);
  a += sycl::permute_group_by_xor(sg, a, 4);
  a += sycl::permute_group_by_xor(sg, a, 2);
  a += sycl::permute_group_by_xor(sg, a, 1);
  return a;
}
inline float bfr(float f) { return A::bfround(f); }
}  // namespace

// The 128-lane reduction order of the as-coded rmsnorm (sycl::reduce_over_group over a 128-item group), found on the card by the c732
// probe (2048 rows, 0 differing; the 16-lane orders and the sequential order differ in 30-45 % of rows): 32-lane groups, each a halving
// tree (offsets 16, 8, 4, 2, 1), then the 4 group sums by a halving tree (offsets 2, 1). The 128 lane partials go through SLM.
inline float hcn_halving(float *u, int n) {
  for (int off = n / 2; off >= 1; off >>= 1)
    for (int g = 0; g < off; ++g) u[g] += u[g + off];
  return u[0];
}

template <bool POST, bool ROUND, int kWG>
static sycl::event hc_norm_fused_wg(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *y, const hcbf16 *res, const float *coef_in,
                                    hcbf16 *out, const float *fn, const float *base, const HcParams &p, float *partial, int *counter, float *coef_out,
                                    const float *norm_w, float eps, uint16_t *xn, uint16_t *xn_q) {
  const int64_t K = s.flat(), D = s.hidden;
  const int nsplit = s.nsplit;
  const int64_t chunk = hc_chunk(K, nsplit);
  if (!hc_norm_shape_ok(D, nsplit, rows)) throw std::runtime_error("ds41 hc_norm_fused: shape outside the fused kernel's limits");
  if (POST && D % chunk != 0) throw std::runtime_error("ds41 hc_norm_fused: the split chunk straddles the streams");
  // c738 (audit AUDIT-f1e9489 bug 1): the groups of ONE launch must not read what another group of the same launch writes. By construction the norm group reads only
  // x / y / res / coef_in / norm_w and writes only xn / xn_q; the partial groups write partial, out and coef_out (and the counter). So the ONLY way to create the race
  // the audit describes is aliasing of arguments; refuse it here (a cross-group wait would risk a deadlock when not all groups are resident).
  if (counter == nullptr || nsplit < 1 || rows < 1) throw std::invalid_argument("ds41 hc_norm_fused: counter, nsplit >= 1 and rows >= 1 are required");
  if (coef_out == coef_in || static_cast<const void *>(coef_out) == static_cast<const void *>(partial)) throw std::invalid_argument("ds41 hc_norm_fused: coef_out aliases coef_in / partial");
  if (POST && (static_cast<const void *>(out) == static_cast<const void *>(res) || static_cast<const void *>(out) == static_cast<const void *>(x)))
    throw std::invalid_argument("ds41 hc_norm_fused: out aliases res / x (the norm group reads res while the partial groups write out)");
  {
    auto same = [](const void *a, const void *b) { return a != nullptr && a == b; };
    const void *outs[] = {xn, xn_q, partial, coef_out};
    const void *ins[] = {x, y, res, coef_in, fn, base, norm_w};
    for (const void *o : outs)
      for (const void *i : ins)
        if (same(o, i)) throw std::invalid_argument("ds41 hc_norm_fused: an output (xn / xn_q / partial / coef_out) aliases an input");
    if (xn == xn_q || same(xn, partial) || same(xn, coef_out) || same(xn_q, partial) || same(xn_q, coef_out) || same(xn, out) || same(xn_q, out) || same(partial, coef_out))
      throw std::invalid_argument("ds41 hc_norm_fused: outputs alias each other");
  }
  const int nd = static_cast<int>(D);
  return q.parallel_for<HcNormFused<POST, ROUND, kWG>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nsplit + 1) * kWG}, {1, kWG}),
      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const int row = static_cast<int>(it.get_group(0)), g = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_id()[0]);
        auto slm_p = sycl::ext::oneapi::group_local_memory_for_overwrite<float[25 * 16]>(grp);
        auto vrow_p = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kHcNormMaxD]>(grp);
        auto pbuf_p = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kHcNormMaxSplit * 25]>(grp);
        auto flag_p = sycl::ext::oneapi::group_local_memory_for_overwrite<int[1]>(grp);
        float *slm = *slm_p, *vrow = *vrow_p, *pbuf = *pbuf_p;
        int *flag = *flag_p;
        const float *crow = coef_in + static_cast<int64_t>(row) * kHcCoef;

        if (g < nsplit) {
          // ---- partial group: (POST) this slice of the post, then the c510 split-K partial of the (rounded) values -------------------------
          const int64_t k0 = static_cast<int64_t>(g) * chunk;
          const int64_t k1 = k0 + chunk < K ? k0 + chunk : K;
          if (lid < kItems) {
            const int64_t rem = k1 - k0 - lid;
            const int nt = rem > 0 ? static_cast<int>((rem + kItems - 1) / kItems) : 0;
            float v[4], ss = 0.f;
            for (int t = 0; t < 4; ++t) {
              v[t] = 0.f;
              if (t < nt) {
                const int64_t i = k0 + lid + static_cast<int64_t>(t) * kItems;
                if (POST) {
                  const int h = static_cast<int>(k0 / D);
                  const int64_t col = i - static_cast<int64_t>(h) * D;
                  float yy = y[static_cast<int64_t>(row) * D + col];
                  if (ROUND) yy = bfr(yy);
                  const hcbf16 vb = static_cast<hcbf16>(hc_post_elem(yy, res + static_cast<int64_t>(row) * kHcS * D, D, crow, h, col));
                  out[static_cast<int64_t>(row) * kHcS * D + i] = vb;
                  v[t] = static_cast<float>(vb);
                } else {
                  v[t] = static_cast<float>(x[static_cast<int64_t>(row) * K + i]);
                }
                ss += v[t] * v[t];
              }
            }
            {
              const float t = sg_sum16(sg, ss);
              if (sg.get_local_id()[0] == 0) slm[24 * 16 + sgid] = t;
            }
            for (int c = 0; c < 3; ++c) {
              float acc[8];
              for (int m = 0; m < 8; ++m) acc[m] = 0.f;
              for (int t = 0; t < 4; ++t) {
                if (t < nt) {
                  const int64_t i = k0 + lid + static_cast<int64_t>(t) * kItems;
                  for (int m = 0; m < 8; ++m) acc[m] += fn[static_cast<int64_t>(c * 8 + m) * K + i] * v[t];
                }
              }
              for (int m = 0; m < 8; ++m) {
                const float t = sg_sum16(sg, acc[m]);
                if (sg.get_local_id()[0] == 0) slm[(c * 8 + m) * 16 + sgid] = t;
              }
            }
          }
          sycl::group_barrier(grp);
          if (lid < 25) {
            float t[16];
            for (int gg = 0; gg < 16; ++gg) t[gg] = slm[lid * 16 + gg];
            partial[(static_cast<int64_t>(row) * nsplit + g) * kHcPartial + lid] = hc_halving_tree16(t);
          }
          sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
          sycl::group_barrier(grp);
          // ---- the last group of this row to arrive finishes the mix (4-lane Sinkhorn, bit-identical to hc_finish4) --------------------------
          if (lid == 0) {
            sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space> a(counter[row]);
            flag[0] = (a.fetch_add(1) == nsplit - 1) ? 1 : 0;
          }
          sycl::group_barrier(grp);
          if (flag[0]) {
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
            const float *prow = partial + static_cast<int64_t>(row) * nsplit * kHcPartial;
            for (int e = lid; e < nsplit * kHcPartial; e += kWG) {
              sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> pr(
                  const_cast<float *>(prow)[e]);
              pbuf[e] = pr.load();
            }
            sycl::group_barrier(grp);
            if (sgid == 0) {
              HcSyclMathN m;
              HcSyclSelN sel{sg, 0};
              hc_finish4_run(m, sel, static_cast<int>(sg.get_local_id()[0]), pbuf, nsplit, K, base, p, coef_out + static_cast<int64_t>(row) * kHcCoef);
            }
            if (lid == 0) {
              sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a(counter[row]);
              a.store(0);
            }
          }
        } else {
          // c738 NOTE (audit): this group NEVER reads coef_out (nor partial / out): it reads only x / y / res / coef_in / norm_w and writes xn / xn_q. coef_out is
          // consumed by the NEXT launch (as its coef_in). POST=true here is the attention-output boundary: y = wo_b output, already bf16-rounded by its GEMM (round_out),
          // exactly what the unfused hc_post gets; the FFN output boundary keeps hc_post_round_y.
          // ---- norm group: pre-mix, bf16 round, RMS norm (as-coded 128-lane order), act fake quant -------------------------------------------
          for (int i = lid; i < nd; i += kWG) {
            float a = 0.f;
            if (POST) {
              float yy = y[static_cast<int64_t>(row) * D + i];
              if (ROUND) yy = bfr(yy);
              const hcbf16 *rr = res + static_cast<int64_t>(row) * kHcS * D;
              for (int h = 0; h < kHcS; ++h) {
                const hcbf16 vb = static_cast<hcbf16>(hc_post_elem(yy, rr, D, crow, h, i));
                a += crow[h] * static_cast<float>(vb);
              }
            } else {
              a = hc_pre_elem(x + static_cast<int64_t>(row) * kHcS * D, D, crow, i);
            }
            vrow[i] = bfr(a);
          }
          sycl::group_barrier(grp);
          float ss = 0.f;
          if (lid < kNormLanes)
            for (int i = lid; i < nd; i += kNormLanes) ss += vrow[i] * vrow[i];
          if (lid < kNormLanes) pbuf[lid] = ss;
          sycl::group_barrier(grp);
          if (lid < 4) {
            float u[32];
            for (int i = 0; i < 32; ++i) u[i] = pbuf[lid * 32 + i];
            slm[lid] = hcn_halving(u, 32);
          }
          sycl::group_barrier(grp);
          if (lid == 0) {
            float t4[4] = {slm[0], slm[1], slm[2], slm[3]};
            slm[16] = hcn_halving(t4, 4);
          }
          sycl::group_barrier(grp);
          const float rs = 1.0f / sycl::sqrt(slm[16] / static_cast<float>(nd) + eps);
          for (int i = lid; i < nd; i += kWG) {
            const uint16_t b = A::f2bf(norm_w[i] * (vrow[i] * rs));
            xn[static_cast<int64_t>(row) * D + i] = b;
            vrow[i] = A::bf16f(b);
          }
          sycl::group_barrier(grp);
          if (lid < nd / 32) {  // block scale: amax in the as-coded order, then the e8m0 round (fq_fp8_block)
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) amax = A::fmax_(amax, A::fabs_(vrow[lid * 32 + j]));
            amax = A::fmax_(amax, 1e-4f);
            pbuf[lid] = A::round_scale(amax, 1.0f / 448.0f);
          }
          sycl::group_barrier(grp);
          for (int i = lid; i < nd; i += kWG) {
            const float sc = pbuf[i / 32];
            float t = vrow[i] / sc;
            t = t > 448.f ? 448.f : (t < -448.f ? -448.f : t);
            xn_q[static_cast<int64_t>(row) * D + i] = A::f2bf(A::bfround(A::q_e4m3(t) * sc));
          }
        }
      });
}

template <bool POST, bool ROUND>
sycl::event hc_norm_fused(sycl::queue &q, const HcShape &s, int rows, const hcbf16 *x, const float *y, const hcbf16 *res, const float *coef_in,
                          hcbf16 *out, const float *fn, const float *base, const HcParams &p, float *partial, int *counter, float *coef_out,
                          const float *norm_w, float eps, uint16_t *xn, uint16_t *xn_q) {
  switch (hcn_wg_env()) {
    case 256: return hc_norm_fused_wg<POST, ROUND, 256>(q, s, rows, x, y, res, coef_in, out, fn, base, p, partial, counter, coef_out, norm_w, eps, xn, xn_q);
    case 1024: return hc_norm_fused_wg<POST, ROUND, 1024>(q, s, rows, x, y, res, coef_in, out, fn, base, p, partial, counter, coef_out, norm_w, eps, xn, xn_q);
    default: return hc_norm_fused_wg<POST, ROUND, 512>(q, s, rows, x, y, res, coef_in, out, fn, base, p, partial, counter, coef_out, norm_w, eps, xn, xn_q);
  }
}

#define DS41_HCN_INST(POST, ROUND)                                                                                                         \
  template sycl::event hc_norm_fused<POST, ROUND>(sycl::queue &, const HcShape &, int, const hcbf16 *, const float *, const hcbf16 *, \
                                                 const float *, hcbf16 *, const float *, const float *, const HcParams &, float *, int *, \
                                                 float *, const float *, float, uint16_t *, uint16_t *);
DS41_HCN_INST(false, false)
DS41_HCN_INST(true, false)
DS41_HCN_INST(true, true)
#undef DS41_HCN_INST

}  // namespace xenithium::kernels::ds41
