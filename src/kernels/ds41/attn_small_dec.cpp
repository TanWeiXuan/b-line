// Xenithium · ds41 decode-step small attention kernels (c733): the indexer q prep, the indexer key and the compressor with the SAME arithmetic as attn_idx_q /
// attn_idx_key / attn_compress (same phase functions) but
//  - the rope tail runs on 32 items (one rotation pair each) instead of item 0 doing 32 sincos in a row; every pair is independent, so the bits are the same;
//  - the indexer key projection reads wk with 16 B loads and fma (exact: bf16 x bf16 is exact in fp32, same d-ascending order).
// Switch XEN_DS41_ATTN_DEC (default off, arch/ds41/attn_core_dec.hpp). Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>

#include "attn.hpp"
#include "arch/ds41/attn_core_dec.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
class AttnIdxQDecK;
class AttnIdxKeyDecK;
class AttnCompressDecK;
class AttnNopDecK;
sycl::event nop(sycl::queue &q) { return q.submit([](sycl::handler &h) { h.single_task<AttnNopDecK>([] {}); }); }

// rope_tail<false> body for pair i of `tail` (64 floats): angle = float(pos) * inv[i], sincos, rotate; then the bf16 round of the two elements (the callers' loop)
inline void rope_pair(float *tail, const float *inv, int64_t pos, int i) {
  using namespace A;
  float c, s;
  fsincos(static_cast<float>(pos) * inv[i], s, c);
  const float a = tail[2 * i], b = tail[2 * i + 1];
  tail[2 * i] = bfround(a * c - b * s);
  tail[2 * i + 1] = bfround(a * s + b * c);
}
}  // namespace

sycl::event attn_idx_q_dec(sycl::queue &q, const A::IdxQArgs &args) {
  using namespace A;
  if (args.f64) throw std::invalid_argument("attn_idx_q_dec: f64 is host only");
  const IdxQArgs a = args;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<IdxQSlm, 0> slm(h);
    h.parallel_for<AttnIdxQDecK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * kIdxHeads * kIdxDim, kIdxDim), [=](sycl::nd_item<1> it) {
      IdxQSlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));
      const int t = static_cast<int>(g / kIdxHeads);
      uint16_t *qr = a.q + g * kIdxDim;
      idxq_load(S, li, qr);
      sycl::group_barrier(grp);
      if (li < kRope / 2) rope_pair(S.t + kIdxDim - kRope, a.inv, a.pos[t], li);
      sycl::group_barrier(grp);
      idxq_quant(S, li, a.fq_fp4);
      sycl::group_barrier(grp);
      qr[li] = f2bf(S.t[li]);
    });
  });
}

sycl::event attn_idx_key_dec(sycl::queue &q, const A::IdxKeyArgs &args) {
  using namespace A;
  if (args.f64) throw std::invalid_argument("attn_idx_key_dec: f64 is host only");
  if (args.groups <= 0) return nop(q);  // c738: nothing to do (as attn_compress_dec)
  if (reinterpret_cast<uintptr_t>(args.wk) % 16 != 0) throw std::invalid_argument("attn_idx_key_dec: wk must be 16 B aligned (uint4 loads)");  // c738: launch-time alignment check
  if (reinterpret_cast<uintptr_t>(args.latent) % 4 != 0) throw std::invalid_argument("attn_idx_key_dec: latent must be 4 B aligned");
  const IdxKeyArgs a = args;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<IdxKeySlm, 0> slm(h);
    h.parallel_for<AttnIdxKeyDecK>(sycl::nd_range<1>(static_cast<size_t>(a.groups) * kWG, kWG), [=](sycl::nd_item<1> it) {
      IdxKeySlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0)), g = static_cast<int>(it.get_group(0));
      const int64_t j = a.j0 + g;
      idxk_load(S, li, a.latent + static_cast<int64_t>(g) * kD);
      sycl::group_barrier(grp);
      {  // projection: item li = output channel li, d ascending, 16 B weight loads, fma (exact)
        float acc = 0.f;
        const sycl::uint4 *w = reinterpret_cast<const sycl::uint4 *>(a.wk + static_cast<int64_t>(li) * kD);
#pragma unroll 4
        for (int dc = 0; dc < kD / 8; ++dc) {
          const sycl::uint4 u = w[dc];
          const sycl::float4 l0 = *reinterpret_cast<const sycl::float4 *>(&S.lat[dc * 8]), l1 = *reinterpret_cast<const sycl::float4 *>(&S.lat[dc * 8 + 4]);
          acc = sycl::fma(dec_lo(u.x()), l0.x(), acc); acc = sycl::fma(dec_hi(u.x()), l0.y(), acc);
          acc = sycl::fma(dec_lo(u.y()), l0.z(), acc); acc = sycl::fma(dec_hi(u.y()), l0.w(), acc);
          acc = sycl::fma(dec_lo(u.z()), l1.x(), acc); acc = sycl::fma(dec_hi(u.z()), l1.y(), acc);
          acc = sycl::fma(dec_lo(u.w()), l1.z(), acc); acc = sycl::fma(dec_hi(u.w()), l1.w(), acc);
        }
        acc = bfround(acc);
        S.t[li] = acc;
        S.part[li] = acc * acc;
      }
      sycl::group_barrier(grp);
      idxk_norm(S, li, a.knorm, a.eps);
      sycl::group_barrier(grp);
      if (li < kRope / 2) rope_pair(S.t + kIdxDim - kRope, a.inv, j * a.ratio, li);
      sycl::group_barrier(grp);
      idxk_quant(S, li, a.fq_fp4);
      sycl::group_barrier(grp);
      a.index_k[j * kIdxDim + li] = f2bf(S.t[li]);
    });
  });
}

sycl::event attn_compress_dec(sycl::queue &q, const A::CompressArgs &args) {
  using namespace A;
  if (args.ratio != 1 && args.ratio != 2) throw std::invalid_argument("attn_compress_dec: ratio must be 1 or 2");
  if (args.f64) throw std::invalid_argument("attn_compress_dec: f64 is host only");
  const CompressArgs a = args;
  const int ng = comp_groups(a);
  if (ng <= 0) return nop(q);
  const int64_t j0 = comp_first_group(a);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<CompSlm, 0> slm(h);
    h.parallel_for<AttnCompressDecK>(sycl::nd_range<1>(static_cast<size_t>(ng) * kPrepWG, kPrepWG), [=](sycl::nd_item<1> it) {
      CompSlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0)), g = static_cast<int>(it.get_group(0));
      const int64_t j = j0 + g, gstart = j * a.ratio;
      const float *kvp[2], *scp[2];
      for (int m = 0; m < a.ratio; ++m) {
        const int64_t p = gstart + m;
        if (p >= a.pos0) {
          kvp[m] = a.kv + (p - a.pos0) * kD;
          scp[m] = a.score ? a.score + (p - a.pos0) * kD : nullptr;
        } else {
          kvp[m] = a.st_kv + (p % a.ratio) * kD;
          scp[m] = a.st_score + (p % a.ratio) * kD;
        }
      }
      comp_pool(S, li, a.ratio, kvp, scp);
      sycl::group_barrier(grp);
      comp_norm(S, li, a.norm_w, a.eps);
      comp_emit_latent(S, li, a.latent ? a.latent + static_cast<int64_t>(g) * kD : nullptr);
      sycl::group_barrier(grp);
      if (li < kRope / 2) rope_pair(S.row + kD - kRope, a.inv, gstart, li);
      sycl::group_barrier(grp);
      comp_quant(S, li, a.fq_fp4);
      sycl::group_barrier(grp);
      comp_store(S, li, a.pool + j * kD);
    });
  });
}

}  // namespace xenithium::kernels::ds41
