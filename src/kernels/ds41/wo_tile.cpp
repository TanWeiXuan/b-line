// Xenithium · ds41 (c731): see wo_tile.hpp. Our port on Niluthon's Xenithium (Apache-2.0).
#include "ds41/wo_tile.hpp"
#include "ds41/fp8_decode.hpp"
#include "ds41/id_range_guard.hpp"

#include <type_traits>

namespace xenithium::kernels::ds41 {
namespace {
constexpr int kSg = 16, kSgPerWg = 4, U = kWoTileU;
using u32x4 = sycl::vec<uint32_t, 4>;
using u32x8 = sycl::vec<uint32_t, 8>;

inline float lo_f(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
inline float hi_f(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
inline float bf16_f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf_rne(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float butterfly(sycl::sub_group sg, float v) {
  v = v + sycl::permute_group_by_xor(sg, v, 8);
  v = v + sycl::permute_group_by_xor(sg, v, 4);
  v = v + sycl::permute_group_by_xor(sg, v, 2);
  v = v + sycl::permute_group_by_xor(sg, v, 1);
  return v;
}

// Tile order inside one row: group g (U blocks = U*128 elements) occupies bytes [g*U*128, (g+1)*U*128); lane l owns bytes [8*U*l, 8*U*(l+1)) of it,
// byte 8*u + e of the lane = element (g*U + u) * 128 + 8 * l + e of the row.
template <int NC, int RP, class O> class WoK;
class RepackWK;
class RepackSK;
}  // namespace

namespace {
// the launches take their kernel name as a template parameter (KName), like gemv.cpp: load-time / decode-only, ranges <= 2^23, so no launch_sizes.hpp entry
template <class KName>
sycl::event repack_w_t(sycl::queue &q, const uint8_t *w8, uint8_t *w8t, int64_t n, int k) {
  const int64_t per_row = k / 8;  // 8-byte chunks per row
  return q.parallel_for<KName>(sycl::range<1>(static_cast<size_t>(n * per_row)), [=](sycl::id<1> id) {
    const int64_t j = static_cast<int64_t>(id[0]) / per_row, c = static_cast<int64_t>(id[0]) % per_row;  // chunk c: block b = c / 16, lane l = c % 16
    const int64_t b = c >> 4, l = c & 15, g = b / U, u = b % U;
    const uint8_t *src = w8 + j * k + c * 8;
    uint8_t *dst = w8t + j * k + g * (U * 128) + l * (8 * U) + u * 8;
    for (int e = 0; e < 8; ++e) dst[e] = src[e];
  });
}
template <class KName>
sycl::event repack_s_t(sycl::queue &q, const uint8_t *s8, uint8_t *s8t, int64_t n, int k) {
  const int64_t sk = k / 32, ngrp = k / (128 * U), rb = (n + 31) / 32;
  return q.parallel_for<KName>(sycl::range<1>(static_cast<size_t>(rb * sk)), [=](sycl::id<1> id) {
    const int64_t r = static_cast<int64_t>(id[0]) / sk, i = static_cast<int64_t>(id[0]) % sk;  // original scale index i = 4 * block + quad
    const int64_t b = i >> 2, qd = i & 3, g = b / U, u = b % U;
    s8t[(r * ngrp + g) * (4 * U) + qd * U + u] = s8[r * sk + i];
  });
}
}  // namespace

class WoCopyK;
sycl::event wo_tile_copy(sycl::queue &q, const uint8_t *src, uint8_t *dst, int64_t n) {  // c738: device copy as a kernel (n <= 2^31)
  return q.parallel_for<WoCopyK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) { dst[id[0]] = src[id[0]]; });
}
sycl::event wo_tile_repack_w(sycl::queue &q, const uint8_t *w8, uint8_t *w8t, int64_t n, int k) { return repack_w_t<RepackWK>(q, w8, w8t, n, k); }
sycl::event wo_tile_repack_s(sycl::queue &q, const uint8_t *s8, uint8_t *s8t, int64_t n, int k) { return repack_s_t<RepackSK>(q, s8, s8t, n, k); }

namespace {
template <int NC, int RP, class O>
sycl::event launch_wo(sycl::queue &q, const uint16_t *x, const uint8_t *w8t, const uint8_t *s8t, int rows, int groups, int kg, int ng, O *out,
                      bool round_out) {
  const int64_t ncols = static_cast<int64_t>(groups) * ng;
  const int64_t nslots = (ncols + NC - 1) / NC, ncg = (nslots + kSgPerWg - 1) / kSgPerWg;
  const int npass = (rows + RP - 1) / RP;
  const int64_t xs = static_cast<int64_t>(groups) * kg;
  const int ngrp = kg / (128 * U);
  const size_t wgs = static_cast<size_t>(ncg) * static_cast<size_t>(npass);
  using KName = WoK<NC, RP, O>;
  return q.parallel_for<KName>(
      sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass), cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
        const int r0 = pass * RP, nr = (rows - r0 < RP) ? rows - r0 : RP;
        const uint8_t *wr[NC], *sr[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          const int64_t cc = slot * NC + c;
          const int64_t cj = cc < ncols ? cc : ncols - 1;  // tail slots re-read the last column and are not stored
          wr[c] = w8t + cj * kg + lane * (8 * U);
          sr[c] = s8t + (cj >> 5) * (static_cast<int64_t>(ngrp) * 4 * U) + (lane >> 2) * U;
        }
        const int64_t col0 = slot * NC < ncols ? slot * NC : ncols - 1;
        const uint16_t *xb = x + static_cast<int64_t>(r0) * xs + (col0 / ng) * kg + 8 * lane;  // the NC columns of a slot lie in one group
        float acc[NC][RP];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
          for (int r = 0; r < RP; ++r) acc[c][r] = 0.f;
        // software pipeline: the loads of group gi + 1 are issued before the arithmetic of group gi
        u32x8 wv[NC];
        uint32_t sv[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          wv[c] = *reinterpret_cast<const u32x8 *>(wr[c]);
          sv[c] = *reinterpret_cast<const uint32_t *>(sr[c]);
        }
        for (int gi = 0; gi < ngrp; ++gi) {
          u32x8 wn[NC];
          uint32_t sn[NC];
          const int gn = gi + 1 < ngrp ? gi + 1 : gi;  // the last iteration re-loads its own group (harmless, keeps control flow uniform)
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            wn[c] = *reinterpret_cast<const u32x8 *>(wr[c] + static_cast<int64_t>(gn) * (U * 128));
            sn[c] = *reinterpret_cast<const uint32_t *>(sr[c] + static_cast<int64_t>(gn) * (4 * U));
          }
#pragma unroll
          for (int u = 0; u < U; ++u) {
            float wf[NC][8];
#pragma unroll
            for (int c = 0; c < NC; ++c) fp8dec::decode8(wv[c][2 * u], wv[c][2 * u + 1], static_cast<uint8_t>((sv[c] >> (8 * u)) & 0xffu), wf[c]);
#pragma unroll
            for (int r = 0; r < RP; ++r) {
              if (r < nr) {
                const u32x4 xv = *reinterpret_cast<const u32x4 *>(xb + static_cast<int64_t>(r) * xs + (gi * U + u) * 128);
                float xf[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) { xf[2 * i] = lo_f(xv[i]); xf[2 * i + 1] = hi_f(xv[i]); }
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                  for (int c = 0; c < NC; ++c) {
                    const float p = xf[e] * wf[c][e];
                    acc[c][r] = acc[c][r] + p;
                  }
              }
            }
          }
#pragma unroll
          for (int c = 0; c < NC; ++c) { wv[c] = wn[c]; sv[c] = sn[c]; }
        }
#pragma unroll
        for (int r = 0; r < RP; ++r) {
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            const float v = butterfly(sg, acc[c][r]);
            const int64_t j = slot * NC + c;
            if (lane == 0 && r < nr && j < ncols) {
              O *p = out + static_cast<int64_t>(r0 + r) * ncols + j;
              if constexpr (std::is_same_v<O, uint16_t>) *p = f2bf_rne(v);
              else *p = round_out ? bf16_f(f2bf_rne(v)) : v;
            }
          }
        }
      });
}
}  // namespace

template <class O>
sycl::event wo_tile_gemv(sycl::queue &q, const uint16_t *x, const uint8_t *w8t, const uint8_t *s8t, int rows, int groups, int kg, int ng, O *out,
                         bool round_out, int cols_per_sg) {
  if (cols_per_sg == 1) {
    if (rows <= 1) return launch_wo<1, 1, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
    if (rows <= 4) return launch_wo<1, 4, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
    if (rows <= 8) return launch_wo<1, 8, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
    return launch_wo<1, 16, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
  }
  if (rows <= 1) return launch_wo<2, 1, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
  if (rows <= 4) return launch_wo<2, 4, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
  if (rows <= 8) return launch_wo<2, 8, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
  return launch_wo<2, 16, O>(q, x, w8t, s8t, rows, groups, kg, ng, out, round_out);
}

template sycl::event wo_tile_gemv<uint16_t>(sycl::queue &, const uint16_t *, const uint8_t *, const uint8_t *, int, int, int, int, uint16_t *, bool, int);
template sycl::event wo_tile_gemv<float>(sycl::queue &, const uint16_t *, const uint8_t *, const uint8_t *, int, int, int, int, float *, bool, int);

}  // namespace xenithium::kernels::ds41
