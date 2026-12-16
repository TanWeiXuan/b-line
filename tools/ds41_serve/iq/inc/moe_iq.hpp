// c676 IQ preview: naive-but-correct SYCL routed-expert kernels for IQ1_XS / IQ2_XXS experts (all resident in VRAM).
// One sub-group (16 lanes) per output element (row of the weight matrix); lanes stride over the 32-weight units of the row; dequant in registers.
// Math = engine moe_gate_up / moe_down (ref_round, whole-inter): gate/up fp32 dots, bf16 round, clamped SwiGLU * route weight, bf16 round;
// down: fp32 dot of the (fp8-round-tripped) activation, bf16 round per pick, picks added in ascending expert id.
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include "iq_decode.hpp"
#include "ds41/moe_body.hpp"

namespace c676 {
struct IqTable {                       // device arrays [n_routed] of device pointers
  const uint8_t *const *gate = nullptr;  // [2304][920]  IQ1_XS rows
  const uint8_t *const *up = nullptr;    // [2304][920]
  const uint8_t *const *down = nullptr;  // [5120][594 | 414]
  const uint8_t *dfmt = nullptr;         // [n_routed]: iqd::kIq1xs / kIq2xxs of the down matrix
  // c794 (iq-v2 pack): gate/up format per expert (iqd::kIq1xs / kIq2xxs; gate and up of one expert always share it). nullptr = every expert IQ1_XS (the old pack, byte-identical behaviour).
  const uint8_t *gfmt = nullptr;
  inline int gate_fmt(int e) const { return gfmt ? static_cast<int>(gfmt[e]) : iqd::kIq1xs; }
};
inline float bf_bits_to_f(uint16_t u) { return std::bit_cast<float>(static_cast<uint32_t>(u) << 16); }

class IqGateUpK;
class IqDownK;
class IqCombineK;

// act[rj][inter] = clamped swiglu(gate x, up x) * w[rj]; idx < 0 -> zeros. x: bf16 bits [R][hidden].
inline sycl::event iq_gate_up(sycl::queue &q, int R, int topk, int hidden, int inter, float limit, const uint16_t *x, const int *idx, const float *w,
                              const IqTable &t, float *act) {
  const int nblk = hidden / 256;
  const size_t wgs = static_cast<size_t>(R) * topk * inter;
  return q.parallel_for<IqGateUpK>(sycl::nd_range<1>(wgs * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    const int lane = static_cast<int>(it.get_local_id(0));
    const int rj = static_cast<int>(wg / inter), col = static_cast<int>(wg % inter);
    const int e = idx[rj];
    float pg = 0.f, pu = 0.f;
    if (e >= 0) {
      const int gf = t.gate_fmt(e);  // c794: per-expert gate/up format
      const int bb = iqd::block_bytes(gf);
      const int64_t rowb = static_cast<int64_t>(nblk) * bb;
      const uint8_t *rg = t.gate[e] + static_cast<int64_t>(col) * rowb, *ru = t.up[e] + static_cast<int64_t>(col) * rowb;
      const uint16_t *xr = x + static_cast<int64_t>(rj / topk) * hidden;
      float wg32[32], wu32[32];
      for (int u = lane; u < nblk * 8; u += 16) {
        iqd::unit(gf, rg + static_cast<int64_t>(u >> 3) * bb, u & 7, wg32);
        iqd::unit(gf, ru + static_cast<int64_t>(u >> 3) * bb, u & 7, wu32);
        const uint16_t *xs = xr + u * 32;
        float a = 0.f, b = 0.f;
        for (int i = 0; i < 32; ++i) {
          const float xv = bf_bits_to_f(xs[i]);
          a += wg32[i] * xv;
          b += wu32[i] * xv;
        }
        pg += a;
        pu += b;
      }
    }
    auto sg = it.get_sub_group();
    const float g = sycl::reduce_over_group(sg, pg, sycl::plus<float>());
    const float u = sycl::reduce_over_group(sg, pu, sycl::plus<float>());
    if (lane == 0) {
      float v = 0.f;
      if (e >= 0) v = xenithium::kernels::ds41::swiglu_clamped_ref(g, u, limit, w[rj]);
      act[wg] = v;  // wg == rj * inter + col
    }
  });
}

// part[rj][hidden] = bf16 bits of bf16_round(down_e . act[rj]); zero for idx < 0. Then y[row][hidden] = picks added in ascending expert id.
inline sycl::event iq_down(sycl::queue &q, int R, int topk, int hidden, int inter, const int *idx, const IqTable &t, const float *act, uint16_t *part, float *y) {
  const int nblk = inter / 256;
  const size_t wgs = static_cast<size_t>(R) * topk * hidden;
  q.parallel_for<IqDownK>(sycl::nd_range<1>(wgs * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    const int lane = static_cast<int>(it.get_local_id(0));
    const int rj = static_cast<int>(wg / hidden), col = static_cast<int>(wg % hidden);
    const int e = idx[rj];
    float p = 0.f;
    if (e >= 0) {
      const int fmt = t.dfmt[e];
      const int64_t rowb = static_cast<int64_t>(nblk) * iqd::block_bytes(fmt);
      p = iqd::row_dot_part(fmt, t.down[e] + static_cast<int64_t>(col) * rowb, nblk, lane, 16, act + static_cast<int64_t>(rj) * inter);
    }
    const float r = sycl::reduce_over_group(it.get_sub_group(), p, sycl::plus<float>());
    if (lane == 0) part[wg] = static_cast<uint16_t>(std::bit_cast<uint32_t>(xenithium::kernels::ds41::bf16_round(r)) >> 16);
  });
  return q.parallel_for<IqCombineK>(sycl::range<1>(static_cast<size_t>(R) * hidden), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int row = static_cast<int>(i / hidden), col = static_cast<int>(i % hidden);
    int ord[8];
    const int n = xenithium::kernels::ds41::moe_pick_order(idx + static_cast<int64_t>(row) * topk, topk, ord);
    float a = 0.f;
    for (int k = 0; k < n; ++k) a += bf_bits_to_f(part[(static_cast<int64_t>(row) * topk + ord[k]) * hidden + col]);
    y[i] = a;
  });
}
}  // namespace c676
