// Xenithium · ds41 DPAS split-K MLA decode attention (c754), built from B-Line's own Qwen decode attention (src/kernels/attention/gqa_seg.hpp: one K / V pass per row group on bf16 DPAS,
// 16-item work-groups, a context split with a partial (o, max, sum) per split; the DPAS operand helpers below are its seg_k_operand / seg_v_operand) for the DeepSeek-V4.1 shape:
// ONE shared K = V head of 512 dims, 16 q heads per card (TP4), keys = the 128-slot window + the selected pool rows, a sink, scale 512^-0.5.
//   * no gather / convert step and no fp16 copy: the kernel reads OUR bf16 ring / verify copies / pool rows through the same TokDesc as attn_core_dec (core_key_row), so the ring slot
//     order, the per-row verify copies (win_tok_stride), the drafter's win_n + block rows and the selected ids all keep their semantics, and pos is read from the device array;
//   * work-group = 16 items = (head group qg 0 / 1: heads 8 qg .. 8 qg + 7) x (dim slice ds 0 .. 7: dims 64 ds .. + 63), one 16-key tile at a time: the item loads its 16 keys x 64 dims (one 128 B
//     row load per key, empty rows zero), the q.k partial of its 8 heads is 4 DPAS (16 dims each), the 8 dim slices are summed through SLM in ds order by the item that owns the head
//     (head = item id), which runs the tile's online softmax (P rounded to bf16 as attn_core_dec's round_p, the sum l over the unrounded p); P.V is 4 DPAS on the SAME loaded rows (K = V), the
//     accumulator is [8 heads][64 dims] fp32 in registers (32 GRF). 2 barriers a tile. q is bf16 already, so a single bf16 DPAS operand is exact (no hi / lo pair).
//   * split s runs tiles [s T / ns, (s + 1) T / ns) of the T = window tiles + selected tiles; partials go to the core's part_o / part_m / part_l (m = -inf, l = 0 for an empty split);
//   * the merge (second kernel, one work-group of 256 per token, a sub-group per head with 16 lanes x float4 columns: contiguous 256 B runs) is merge_dec's arithmetic in merge_dec's order:
//     M over the splits, L = exp(sink - M) + sum w l, o = bf16(sum w o / L), inverse rope with OUR table, tail rounded to bf16, fp8 fake quant, bf16 out.
// Not bit-identical to attn_core_dec (DPAS accumulation order, 16-key tiles): the gate is the full-model KL / top-1 run. Switch XEN_DS41_EXT_ATTN (default off), see arch/ds41/attn_ext_switch.hpp.
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "arch/ds41/launch_stats.hpp"
#include "attn.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
namespace es = sycl::ext::intel::esimd;
namespace xmx = es::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
class AttnCoreMlaK;
class AttnCoreMlaMergeK;

constexpr int kKeys = 16;                 // keys per tile (one DPAS N)
constexpr int kMaxRows = 16;              // c798: decode 1, verify <= SeqState::kMaxVerify (16), the drafter's block rows; one work-group per (row, split), so R only scales the grid
constexpr uint32_t kSc = 0;               // partial scores [16 heads][8 dim slices][16 keys] f32
constexpr uint32_t kP = 16 * 8 * 16 * 4;  // P [16 heads][16 keys] bf16 (8192)
constexpr uint32_t kAl = kP + 16 * 16 * 2;  // alpha [16 heads] f32
constexpr uint32_t kSlm = kAl + 16 * 4;

// 16 keys x 16 dims bf16 (row-major [key][dim]) -> the q.k B operand (k = dims, n = keys): dword pairs transposed (gqa_seg.hpp seg_k_operand)
inline es::simd<bf16, 256> k_operand(es::simd<bf16, 256> v) SYCL_ESIMD_FUNCTION {
  es::simd<uint32_t, 128> kd = v.template bit_cast_view<uint32_t>();
  es::simd<uint32_t, 128> bd;
#pragma unroll
  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
  return bd.template bit_cast_view<bf16>();
}
// 16 keys x 16 dims -> the P.V B operand (k = keys, n = dims): key pairs interleaved (gqa_seg.hpp seg_v_operand)
inline es::simd<bf16, 256> v_operand(es::simd<bf16, 256> v) SYCL_ESIMD_FUNCTION {
  es::simd<bf16, 256> bv;
#pragma unroll
  for (int qq = 0; qq < 8; ++qq) {
    bv.template select<16, 2>(qq * 32) = v.template select<16, 1>(2 * qq * 16);
    bv.template select<16, 2>(qq * 32 + 1) = v.template select<16, 1>((2 * qq + 1) * 16);
  }
  return bv;
}
}  // namespace

bool attn_mla_supported(const A::CoreArgs &a) {
  if (a.tokens < 1 || a.tokens > kMaxRows || a.hgroups != 1 || a.nsplit < 1 || a.nsplit > A::kMaxSplit) return false;
  if (!a.round_p || !a.win_ring) return false;
  if (!a.q || !a.pos || !a.win || !a.part_o || !a.part_m || !a.part_l || !a.sink || !a.inv || !a.out) return false;
  if (a.cid && (!a.ncid || a.cid_w < 1 || !a.pool)) return false;
  return true;
}

sycl::event attn_core_mla(sycl::queue &q, const A::CoreArgs &a, unsigned stages) {
  using namespace A;
  ::xenithium::arch::ds41::note_launch(((stages & 1) ? 1 : 0) + ((stages & 2) ? 1 : 0));
  if (!attn_mla_supported(a)) throw std::invalid_argument("attn_core_mla: unsupported arguments (callers check attn_mla_supported)");
  const CoreArgs args = a;
  const int R = a.tokens, ns = a.nsplit;
  if (stages & 1) q.parallel_for<AttnCoreMlaK>(sycl::nd_range<1>(static_cast<size_t>(R) * ns * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<kSlm>();
    const int g = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
    const int sp = g % ns, t = g / ns;
    const int qg = tid >> 3, ds = tid & 7, h0 = qg * 8;  // heads h0 .. h0 + 7, dims 64 ds .. 64 ds + 63; this item owns head tid in the softmax
    const TokDesc d = core_desc(args, t);
    const int nwt = (d.win_valid + kKeys - 1) / kKeys, nct = (d.ncid + kKeys - 1) / kKeys, T = nwt + nct;
    const int t0 = sp * T / ns, t1 = (sp + 1) * T / ns;
    // q: this item's 8 heads x 64 dims as 4 DPAS A operands [8 heads][16 dims]
    es::simd<uint16_t, 128> qa[4];
    const uint16_t *qp = args.q + static_cast<size_t>(t) * 16 * kD;
#pragma unroll
    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
      for (int r = 0; r < 8; ++r) qa[dt].template select<16, 1>(r * 16) = es::block_load<uint16_t, 16>(qp + static_cast<size_t>(h0 + r) * kD + ds * 64 + dt * 16);
    es::simd<float, 128> acc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) acc[dt] = 0.f;
    float m_run = kNegInf, l_run = 0.f;
    // the rows of a tile: key index -> row pointer through the TokDesc (window slot j, then selected row c at 128 + c); empty rows read as zeros and are masked
    auto load_tile = [&](int tile, es::simd<uint16_t, kKeys * 64> &ktile, es::simd<int32_t, kKeys> &valid) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int k = 0; k < kKeys; ++k) {
        const int key = tile < nwt ? tile * kKeys + k : kWindow + (tile - nwt) * kKeys + k;
        const uint16_t *rp = core_key_row(d, key);
        valid[k] = rp != nullptr;
        if (rp) ktile.template select<64, 1>(k * 64) = es::block_load<uint16_t, 64>(rp + ds * 64);
        else ktile.template select<64, 1>(k * 64) = 0;
      }
    };
    es::simd<uint16_t, kKeys * 64> kt, ktn;
    es::simd<int32_t, kKeys> vm, vmn;
    if (t0 < t1) load_tile(t0, kt, vm);
#pragma unroll 1
    for (int tile = t0; tile < t1; ++tile) {
      if (tile + 1 < t1) load_tile(tile + 1, ktn, vmn);  // the next tile's rows are in flight while this tile computes
      // q.k: 4 DPAS over this item's 64 dims
      es::simd<uint16_t, 256> vch[4];
      es::simd<float, 128> sc(0.f);
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
        for (int k = 0; k < kKeys; ++k) vch[dt].template select<16, 1>(k * 16) = kt.template select<16, 1>(k * 64 + dt * 16);
        const es::simd<bf16, 256> kb = k_operand(vch[dt].template bit_cast_view<bf16>());
        const es::simd<bf16, 128> qb = qa[dt].template bit_cast_view<bf16>();
        sc = xmx::dpas<8, 8, float, float, bf16, bf16>(sc, kb, qb);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) es::slm_block_store<float, 16>(kSc + (((h0 + r) * 8 + ds) * 16) * 4, sc.template select<16, 1>(r * 16));
      es::barrier();
      // softmax of head tid for this tile: the 8 dim-slice partials summed in ds order, scale, mask, online max / sum, P rounded to bf16
      {
        es::simd<float, 16> s(0.f);
#pragma unroll
        for (int d2 = 0; d2 < 8; ++d2) s += es::slm_block_load<float, 16>(kSc + ((tid * 8 + d2) * 16) * 4);
        s *= args.scale;
        s.merge(kNegInf, vm == 0);
        const float bm = es::hmax<float>(s);
        const float mn = bm > m_run ? bm : m_run;
        es::simd<float, 16> p(0.f);
        float alpha = 1.f;
        if (mn != kNegInf) {
          p = es::exp(s - mn);
          p.merge(0.f, vm == 0);
          alpha = m_run == kNegInf ? 0.f : sycl::exp(m_run - mn);
          l_run = l_run * alpha + es::reduce<float>(p, std::plus<>());
          m_run = mn;
        }
        es::simd<bf16, 16> pb = p;
        es::slm_block_store<bf16, 16>(kP + tid * 32, pb);
        es::slm_scalar_store<float>(kAl + tid * 4, alpha);
      }
      es::barrier();
      // P.V on the rows already in registers (K = V)
      {
        const es::simd<float, 8> al = es::slm_block_load<float, 8>(kAl + h0 * 4);
        const es::simd<bf16, 128> pA = es::slm_block_load<bf16, 128>(kP + h0 * 32);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
          for (int r = 0; r < 8; ++r) acc[dt].template select<16, 1>(r * 16) *= al[r];
          const es::simd<bf16, 256> vb = v_operand(vch[dt].template bit_cast_view<bf16>());
          acc[dt] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[dt], vb, pA);
        }
      }
      kt = ktn;
      vm = vmn;
    }
    // partial (unnormalised o, running max, running sum) of this (token, split)
    float *po = args.part_o + static_cast<size_t>(g) * 16 * kD;
#pragma unroll
    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
      for (int r = 0; r < 8; ++r) es::block_store<float, 16>(po + static_cast<size_t>(h0 + r) * kD + ds * 64 + dt * 16, acc[dt].template select<16, 1>(r * 16));
    args.part_m[static_cast<size_t>(g) * 16 + tid] = m_run;
    args.part_l[static_cast<size_t>(g) * 16 + tid] = l_run;
  });

  if (!(stages & 2)) return q.ext_oneapi_submit_barrier();
  // ---- merge: work-groups of 256 items, 4 per token (4 heads each): 64 lanes a head (4 sub-groups), lane c owns the float4 columns c and 64 + c (contiguous 256 B runs per sub-group): two columns
  // a lane keep the load chain short (ns x 2 float4 loads). The fp8 block of 32 dims is 8 consecutive lanes of one column group (xor-1/2/4 exchanges inside a sub-group).
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<AttnCoreMlaMergeK>(sycl::nd_range<1>(static_cast<size_t>(R) * 4 * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto sg = it.get_sub_group();
      const int li = static_cast<int>(it.get_local_id(0)), grp = static_cast<int>(it.get_group(0));
      const int t = grp >> 2, hh = (grp & 3) * 4 + (li >> 6), l = li & 63;
      const size_t g0 = static_cast<size_t>(t) * ns;
      float M = kNegInf;
      for (int s = 0; s < ns; ++s) {
        const float ms = args.part_m[(g0 + s) * 16 + hh];
        if (ms > M) M = ms;
      }
      float w[A::kMaxSplit], Lsum = 0.f, il = 0.f;
      if (M != kNegInf) {
        Lsum = fexp(args.sink[hh] - M);
        for (int s = 0; s < ns; ++s) {
          const float ms = args.part_m[(g0 + s) * 16 + hh];
          w[s] = ms == kNegInf ? 0.f : fexp(ms - M);
          if (ms != kNegInf) Lsum += w[s] * args.part_l[(g0 + s) * 16 + hh];
        }
        il = 1.f / Lsum;
      }
      for (int j = 0; j < 2; ++j) {
        const int c4 = j * 64 + l, col = c4 * 4;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (M != kNegInf) {
          for (int s = 0; s < ns; ++s) {
            if (w[s] == 0.f) continue;
            const sycl::float4 x = *reinterpret_cast<const sycl::float4 *>(args.part_o + (g0 + s) * 16 * kD + static_cast<size_t>(hh) * kD + col);
            v[0] += w[s] * x.x(); v[1] += w[s] * x.y(); v[2] += w[s] * x.z(); v[3] += w[s] * x.w();
          }
          for (int e = 0; e < 4; ++e) v[e] *= il;
        }
        for (int e = 0; e < 4; ++e) v[e] = bfround(v[e]);  // D2: o is a bf16 tensor before the inverse rope
        if (c4 >= 112 && args.inv_rope) {  // dims 448 .. 511: rotation pairs 2 (c4 - 112) and + 1 of the 32
          for (int pr = 0; pr < 2; ++pr) {
            const int i2 = 2 * (c4 - 112) + pr;
            float sn, cn;
            fsincos(static_cast<float>(args.pos[t]) * args.inv[i2], sn, cn);
            const float c = cn, sneg = -sn, x = v[2 * pr], y = v[2 * pr + 1];
            v[2 * pr] = bfround(x * c - y * sneg);
            v[2 * pr + 1] = bfround(x * sneg + y * c);
          }
        }
        if (args.fq_o) {  // fq_fp8_block, block 32 = 8 lanes x 4 dims; max is exact in any order
          float amax = 0.f;
          for (int e = 0; e < 4; ++e) amax = fmax_(amax, fabs_(v[e]));
          amax = fmax_(amax, sycl::permute_group_by_xor(sg, amax, 1));
          amax = fmax_(amax, sycl::permute_group_by_xor(sg, amax, 2));
          amax = fmax_(amax, sycl::permute_group_by_xor(sg, amax, 4));
          amax = fmax_(amax, 1e-4f);
          const float sc = round_scale(amax, 1.0f / 448.0f);
          for (int e = 0; e < 4; ++e) {
            float tq = v[e] / sc;
            tq = tq > 448.f ? 448.f : (tq < -448.f ? -448.f : tq);
            v[e] = bfround(q_e4m3(tq) * sc);
          }
        }
        uint16_t *dst = args.out + static_cast<size_t>(t) * kHG * kD + static_cast<size_t>(hh) * kD + col;
        const uint32_t lo = static_cast<uint32_t>(f2bf(v[0])) | (static_cast<uint32_t>(f2bf(v[1])) << 16), hi = static_cast<uint32_t>(f2bf(v[2])) | (static_cast<uint32_t>(f2bf(v[3])) << 16);
        *reinterpret_cast<sycl::uint2 *>(dst) = sycl::uint2(lo, hi);
      }
    });
  });
}

}  // namespace xenithium::kernels::ds41
