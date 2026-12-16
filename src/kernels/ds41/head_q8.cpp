// Xenithium · ds41 (c735): see head_q8.hpp. Mapping as gemv.cpp: a work-group = 4 sub-groups of 16 lanes, a sub-group = TWO output columns (two weight
// rows, one x read shared), RP rows accumulate at once. Our port on Niluthon's Xenithium (Apache-2.0).
#include "ds41/head_q8.hpp"

#include <cstring>
#include <stdexcept>

#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
constexpr int kSg = 16, kSgPerWg = 4, kCols = 2;
constexpr int kUP = 2;  // 256-element records whose loads are issued before any is used (4 blocks, the same depth as gemv.cpp kU)
using u32x4 = sycl::vec<uint32_t, 4>;

inline float lo_f(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
inline float hi_f(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }

// bf16(q * d) as a float: fp32 product (exact), round to nearest even on bit 16, drop the low half. Finite inputs only (Q8_0 data).
inline float wdec(uint32_t word, int byte, float d) {
  const float p = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((word >> (8 * byte)) & 0xffu))) * d;
  uint32_t u = __builtin_bit_cast(uint32_t, p);
  u += 0x7fffu + ((u >> 16) & 1u);
  return __builtin_bit_cast(float, u & 0xffff0000u);
}
inline float half_f(uint32_t h16) { return static_cast<float>(__builtin_bit_cast(sycl::half, static_cast<uint16_t>(h16 & 0xffffu))); }

inline float butterfly(sycl::sub_group sg, float v) {
  v = v + sycl::permute_group_by_xor(sg, v, 8);
  v = v + sycl::permute_group_by_xor(sg, v, 4);
  v = v + sycl::permute_group_by_xor(sg, v, 2);
  v = v + sycl::permute_group_by_xor(sg, v, 1);
  return v;
}

template <int RP> class HeadQ8K;

template <int RP>
sycl::event launch_head(sycl::queue &q, const uint16_t *x, const uint8_t *wq, int rows, int n, int k, float *out) {
  const int slots = (n + kCols - 1) / kCols, ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const int npass = (rows + RP - 1) / RP;
  const size_t wgs = static_cast<size_t>(ncg) * static_cast<size_t>(npass);
  const int npair = k / 256;
  const size_t rowb = head_q8_row_bytes(k);
  return q.parallel_for<HeadQ8K<RP>>(sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int64_t g = static_cast<int64_t>(it.get_group(0));
    const int pass = static_cast<int>(g % npass), cgrp = static_cast<int>(g / npass);
    const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
    const int r0 = pass * RP, nr = (rows - r0 < RP) ? rows - r0 : RP;
    const int64_t j0 = slot * kCols < n ? slot * kCols : n - 1;  // a tail slot re-reads the last row and is not stored
    const uint8_t *wr[kCols];
    wr[0] = wq + static_cast<size_t>(j0) * rowb;
    wr[1] = wq + static_cast<size_t>(j0 + 1 < n ? j0 + 1 : j0) * rowb;
    const uint16_t *xb = x + static_cast<int64_t>(r0) * k;
    float acc[kCols][RP];
    for (int c = 0; c < kCols; ++c)
      for (int r = 0; r < RP; ++r) acc[c][r] = 0.f;
    for (int p0 = 0; p0 < npair; p0 += kUP) {
      u32x4 qv[kUP][kCols];
      uint32_t sc[kUP][kCols];
#pragma unroll
      for (int u = 0; u < kUP; ++u) {  // phase 1: every load of the group
        const int p = p0 + u < npair ? p0 + u : npair - 1;
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          const uint8_t *rec = wr[c] + static_cast<size_t>(p) * kHeadQ8Record;
          qv[u][c] = *reinterpret_cast<const u32x4 *>(rec + 16 * lane);
          sc[u][c] = *reinterpret_cast<const uint32_t *>(rec + 256 + 4 * (lane >> 2));
        }
      }
#pragma unroll
      for (int u = 0; u < kUP; ++u) {  // phase 2: decode and accumulate, block order b0 then b1
        if (p0 + u >= npair) continue;
        const int p = p0 + u;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
          const int base = 256 * p + 128 * bi + 8 * lane;
          float wf[kCols][8];
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            const float d = half_f(bi == 0 ? sc[u][c] : (sc[u][c] >> 16));
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
              for (int b = 0; b < 4; ++b) wf[c][4 * i + b] = wdec(qv[u][c][2 * bi + i], b, d);
          }
#pragma unroll
          for (int r = 0; r < RP; ++r) {
            if (r < nr) {
              float xf[8];
              const u32x4 xv = *reinterpret_cast<const u32x4 *>(xb + static_cast<int64_t>(r) * k + base);
#pragma unroll
              for (int i = 0; i < 4; ++i) { xf[2 * i] = lo_f(xv[i]); xf[2 * i + 1] = hi_f(xv[i]); }
#pragma unroll
              for (int e = 0; e < 8; ++e)
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                  const float pr = xf[e] * wf[c][e];
                  acc[c][r] = acc[c][r] + pr;
                }
            }
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      float v[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) v[c] = butterfly(sg, acc[c][r]);
      if (lane == 0 && r < nr)
        for (int c = 0; c < kCols; ++c) {
          const int64_t j = slot * kCols + c;
          if (j < n) out[static_cast<int64_t>(r0 + r) * n + j] = v[c];
        }
    }
  });
}

}  // namespace

sycl::event head_q8(sycl::queue &q, const uint16_t *x, const uint8_t *wq, int rows, int n, int k, float *out) {
  if (rows < 1 || n < 1 || k < 256 || k % 256) throw std::invalid_argument("head_q8: rows >= 1, n >= 1, k a multiple of 256");
  if ((reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(wq) & 15) || ((static_cast<size_t>(k) * 2) & 15))
    throw std::invalid_argument("head_q8: x and the repacked head must be 16 B aligned");
  if (rows <= 1) return launch_head<1>(q, x, wq, rows, n, k, out);
  return launch_head<4>(q, x, wq, rows, n, k, out);
}

}  // namespace xenithium::kernels::ds41
