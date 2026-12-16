// Xenithium · ds41 (c730): attention-input fp8 GEMV, BIT IDENTICAL to gemv_fp8 (gemv.cpp), different memory mapping. Header-only body so the
// one-card microbenchmark (tests/ds41_qkv_bench.cpp) can instantiate every configuration; the production instances live in gemv_qkv.cpp.
//
// Arithmetic contract (unchanged from gemv.cpp / gemv_twin.hpp): 16 "virtual lanes" v = 0..15; virtual lane v owns the 8 elements 128 * b + 8 * v + e of
// every 128-block b of the K axis and sums them in (block ascending, element ascending) order with a separate multiply and add (no fma); the 16 partials
// are then reduced by v' = v + v[v ^ m] for m = 8, 4, 2, 1. Here a column is served by LPC physical lanes; physical lane q owns VL = 16 / LPC consecutive
// virtual lanes v = q * VL + j and keeps VL accumulators, so the weight load is 8 * VL contiguous bytes per lane (32 B at LPC = 4: one scale block,
// one 32 B message instead of four 8 B ones) and a sub-group serves NC = LPC-th-of-16 columns (4 at LPC = 4). The reduction masks >= VL are lane
// shuffles (xor m / VL), the masks < VL are adds between a lane's own accumulators; operand pairs are the same as the xor butterfly (own + partner,
// commutative), so every output bit equals gemv_fp8's. Requirements (the caller checks gemv_qkv_ok): k % 128 == 0, n % NC == 0, weights 4 * WW byte
// aligned, scales 4 byte aligned, x 16 * VL byte aligned. Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <sycl/ext/oneapi/experimental/prefetch.hpp>

#include "ds41/fp8_decode.hpp"

namespace xenithium::kernels::ds41::qkv {

using u32x4 = sycl::vec<uint32_t, 4>;

inline float lo_f(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
inline float hi_f(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
inline float bf16_f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf_rne(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float bfround_f(float f) { return bf16_f(f2bf_rne(f)); }

template <class X>
inline void load_x8(const X *p, float (&xf)[8]) {  // 8 aligned consecutive elements
  if constexpr (std::is_same_v<X, uint16_t>) {
    const u32x4 v = *reinterpret_cast<const u32x4 *>(p);
    for (int i = 0; i < 4; ++i) { xf[2 * i] = lo_f(v[i]); xf[2 * i + 1] = hi_f(v[i]); }
  } else {
    const u32x4 a = *reinterpret_cast<const u32x4 *>(p), b = *reinterpret_cast<const u32x4 *>(p + 4);
    for (int i = 0; i < 4; ++i) { xf[i] = __builtin_bit_cast(float, a[i]); xf[4 + i] = __builtin_bit_cast(float, b[i]); }
  }
}

// one butterfly step v' = v + v[v ^ M] over the 16 virtual lanes held as a[VL] per physical lane (lane = column * LPC + q, v = q * VL + j)
template <int VL, int M>
inline void red_step(sycl::sub_group sg, float (&a)[VL]) {
  if constexpr (M >= VL) {
#pragma unroll
    for (int j = 0; j < VL; ++j) a[j] = a[j] + sycl::permute_group_by_xor(sg, a[j], M / VL);
  } else {
    float t[VL];
#pragma unroll
    for (int j = 0; j < VL; ++j) t[j] = a[j] + a[j ^ M];
#pragma unroll
    for (int j = 0; j < VL; ++j) a[j] = t[j];
  }
}

// Launch configuration: LPC lanes per column (VL = 16 / LPC virtual lanes per lane), U blocks per load group, PF = 1 double-buffers the groups, PD = the
// weight / scale prefetch distance in blocks (0 off, >= the block count = the whole row is prefetched at the start), PL = prefetch cache level (1 / 2),
// SG = sub-groups per work-group.
// SV = 1: the 4 scale words of 4 consecutive blocks come in one 16 B load when the scale row pointer is 16 B aligned; XW = 1: the VL chunks of a lane's
// x elements (16 * VL contiguous bytes at bf16) come in one wide load (VL <= 4, x must be 16 * VL byte aligned).
template <int LPC_, int U_, int PF_, int PD_ = 0, int PL_ = 2, int SG_ = 4, int SV_ = 0, int XW_ = 0>
struct Cfg {
  static constexpr int LPC = LPC_, U = U_, PF = PF_, PD = PD_, PL = PL_, SG = SG_, SV = SV_, XW = XW_;
};

template <int PL>
inline void pf_line(const void *p, int bytes) {
  namespace E = sycl::ext::oneapi::experimental;
  if constexpr (PL == 1) E::prefetch(static_cast<const uint8_t *>(p), static_cast<size_t>(bytes), E::properties{E::prefetch_hint_L1});
  else E::prefetch(static_cast<const uint8_t *>(p), static_cast<size_t>(bytes), E::properties{E::prefetch_hint_L2});
}

// cols(j, wr, sr): weight row pointer and scale row pointer of (clamped) global column j; epi(j, row, value): lane q == 0 of the column, j < ntot only.
// ntot columns in total (n % NC == 0), k % 128 == 0. U = blocks per load group, PF = 1: the next group's loads are issued before this group is used.
template <class KName, class C, int RP, class X, class Cols, class Epi>
sycl::event launch(sycl::queue &q, int rows, int ntot, const X *x, int k, Cols cols, Epi epi) {
  constexpr int LPC = C::LPC, U = C::U, PF = C::PF, PD = C::PD, PL = C::PL, kSgPerWg = C::SG, SV = C::SV, XW = C::XW;
  constexpr int NC = 16 / LPC, VL = 16 / LPC, WW = 2 * VL, SGCOLS = NC;
  const int npass = (rows + RP - 1) / RP;
  const int nsg = (ntot + SGCOLS - 1) / SGCOLS, ncg = (nsg + kSgPerWg - 1) / kSgPerWg;
  const size_t wgs = static_cast<size_t>(ncg) * static_cast<size_t>(npass);
  return q.parallel_for<KName>(
      sycl::nd_range<1>(wgs * kSgPerWg * 16, kSgPerWg * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        using WV = sycl::vec<uint32_t, WW>;
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id()), ql = lane % LPC, cl = lane / LPC;
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass), cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
        const int64_t jr = slot * NC + cl, jc = jr < ntot ? jr : ntot - 1;  // clamped: a tail sub-group re-reads the last column and is not stored
        const int r0 = pass * RP, nr = (rows - r0 < RP) ? rows - r0 : RP;
        const uint8_t *wr, *sr;
        cols(jc, wr, sr);
        const X *xb = x + static_cast<int64_t>(r0) * k;
        const int nblk = k >> 7;
        float acc[RP][VL];
        for (int r = 0; r < RP; ++r)
          for (int j = 0; j < VL; ++j) acc[r][j] = 0.f;

        const bool sv16 = SV && (reinterpret_cast<uintptr_t>(sr) & 15) == 0;
        auto load = [&](int b0, WV (&w)[U], uint32_t (&s)[U]) {
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const int bb = b0 + u;
            if (bb < nblk) {
              w[u] = *reinterpret_cast<const WV *>(wr + 128 * bb + 4 * WW * ql);
              if constexpr (SV && U % 4 == 0) {
                if ((u & 3) == 0 && sv16 && bb + 3 < nblk) {
                  const u32x4 sv = *reinterpret_cast<const u32x4 *>(sr + 4 * bb);
                  s[u] = sv[0]; s[u + 1] = sv[1]; s[u + 2] = sv[2]; s[u + 3] = sv[3];
                } else if (!sv16 || bb + 3 >= nblk) {
                  s[u] = *reinterpret_cast<const uint32_t *>(sr + 4 * bb);
                }
              } else {
                s[u] = *reinterpret_cast<const uint32_t *>(sr + 4 * bb);
              }
              if constexpr (PD > 0) {
                if (bb + PD < nblk) pf_line<PL>(wr + 128 * (bb + PD) + 4 * WW * ql, 4 * WW);
              }
            }
          }
        };
        auto compute = [&](int b0, const WV (&w)[U], const uint32_t (&s)[U]) {
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const int bb = b0 + u;
            if (bb < nblk) {
              float xw[RP][XW ? 8 * VL : 1];
              if constexpr (XW && VL > 1 && VL <= 4 && std::is_same_v<X, uint16_t>) {
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                  if (r < nr) {
                    using XV = sycl::vec<uint32_t, 4 * VL>;
                    const XV xv = *reinterpret_cast<const XV *>(xb + static_cast<int64_t>(r) * k + 128 * bb + 8 * VL * ql);
#pragma unroll
                    for (int i = 0; i < 4 * VL; ++i) { xw[r][2 * i] = lo_f(xv[i]); xw[r][2 * i + 1] = hi_f(xv[i]); }
                  }
                }
              }
#pragma unroll
              for (int j = 0; j < VL; ++j) {
                const int v = ql * VL + j;  // virtual lane = this chunk's 8 elements 128 * bb + 8 * v
                const uint32_t sb = (s[u] >> (8 * (v >> 2))) & 0xffu;
                float wf[8];
                fp8dec::decode8(w[u][2 * j], w[u][2 * j + 1], static_cast<uint8_t>(sb), wf);
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                  if (r < nr) {
                    float xf[8];
                    if constexpr (XW && VL > 1 && VL <= 4 && std::is_same_v<X, uint16_t>) {
#pragma unroll
                      for (int e = 0; e < 8; ++e) xf[e] = xw[r][8 * j + e];
                    } else {
                      load_x8<X>(xb + static_cast<int64_t>(r) * k + 128 * bb + 8 * v, xf);
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                      const float p = xf[e] * wf[e];
                      acc[r][j] = acc[r][j] + p;
                    }
                  }
                }
              }
            }
          }
        };

        if constexpr (PD > 0) {  // the first PD blocks of the row (and every scale line of it) are requested before the first load is used
          for (int bb = 0; bb < PD && bb < nblk; ++bb) pf_line<PL>(wr + 128 * bb + 4 * WW * ql, 4 * WW);
          for (int o = 64 * lane; o < 4 * nblk; o += 64 * 16) pf_line<PL>(sr + o, 4);
        }
        WV wa[U], wb[U];
        uint32_t sa[U], sb_[U];
        if constexpr (PF) {
          load(0, wa, sa);
          for (int b0 = 0; b0 < nblk; b0 += 2 * U) {
            load(b0 + U, wb, sb_);
            compute(b0, wa, sa);
            load(b0 + 2 * U, wa, sa);
            compute(b0 + U, wb, sb_);
          }
        } else {
          for (int b0 = 0; b0 < nblk; b0 += U) {
            load(b0, wa, sa);
            compute(b0, wa, sa);
          }
        }

        // reduction: v' = v + v[v ^ m], m = 8, 4, 2, 1 (own + partner); masks >= VL cross lanes, masks < VL stay in the lane
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          if (r < nr) {
            float a[VL];
#pragma unroll
            for (int j = 0; j < VL; ++j) a[j] = acc[r][j];
            red_step<VL, 8>(sg, a);
            red_step<VL, 4>(sg, a);
            red_step<VL, 2>(sg, a);
            red_step<VL, 1>(sg, a);
            if (ql == 0 && jr < ntot) epi(jr, r0 + r, a[0]);
          }
        }
      });
}

}  // namespace xenithium::kernels::ds41::qkv
