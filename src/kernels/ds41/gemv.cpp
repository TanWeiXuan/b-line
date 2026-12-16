// Xenithium · ds41 (c542): bandwidth GEMV kernels. See gemv.hpp; the arithmetic order is specified in src/arch/ds41/gemv_twin.hpp.
// Mapping: a work-group = 4 sub-groups (64 items); a sub-group = 16 lanes = TWO output columns (two weight rows, one x read shared);
// lane l loads 8 consecutive bf16 (16 bytes) of each weight row per 128-element block, 4 blocks (8 loads) in flight before they are used;
// R_PASS rows (1, 4 or 8) accumulate at once, the passes of a larger `rows` are separate work-groups. No fma, no reduce_over_group.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "ds41/gemv.hpp"
#include "ds41/fp8_decode.hpp"
#include "ds41/id_range_guard.hpp"

#include <cstring>
#include <type_traits>

namespace xenithium::kernels::ds41 {
namespace {
constexpr int kSg = 16;        // lanes per sub-group
constexpr int kSgPerWg = 4;    // sub-groups per work-group
constexpr int kCols = 2;       // output columns per sub-group
constexpr int kColsPerWg = kSgPerWg * kCols;  // 8
constexpr int kU = 4;          // blocks whose weight loads are issued before any is used
constexpr int kU8 = 4;         // c542: blocks in flight of the fp8 kernels (8 was tried: SLOWER on the card, q/kv 9.6 -> 12.4 ms a token; register pressure)

using u32x4 = sycl::vec<uint32_t, 4>;

inline float lo_f(uint32_t w) { return __builtin_bit_cast(float, w << 16); }           // element 2i of a word (little endian)
inline float hi_f(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }   // element 2i + 1
inline float bf16_f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf_rne(float f) {  // round to nearest even, NaN stays NaN (same as attn::f2bf)
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float bfround_f(float f) { return bf16_f(f2bf_rne(f)); }

// 8 consecutive x elements starting at base (cnt valid ones) as fp32.
template <class X>
inline void load_x8(const X *p, bool vec, int base, int cnt, float (&xf)[8]) {
  if constexpr (std::is_same_v<X, uint16_t>) {
    if (vec && cnt == 8) {
      const u32x4 v = *reinterpret_cast<const u32x4 *>(p + base);
      for (int i = 0; i < 4; ++i) { xf[2 * i] = lo_f(v[i]); xf[2 * i + 1] = hi_f(v[i]); }
    } else {
      for (int e = 0; e < 8; ++e) xf[e] = e < cnt ? bf16_f(p[base + e]) : 0.f;
    }
  } else {
    if (vec && cnt == 8) {
      const u32x4 a = *reinterpret_cast<const u32x4 *>(p + base), b = *reinterpret_cast<const u32x4 *>(p + base + 4);
      for (int i = 0; i < 4; ++i) { xf[i] = __builtin_bit_cast(float, a[i]); xf[4 + i] = __builtin_bit_cast(float, b[i]); }
    } else {
      for (int e = 0; e < 8; ++e) xf[e] = e < cnt ? p[base + e] : 0.f;
    }
  }
}

// The whole inner loop. wr[c]: weight row of column c (k elements); x: row 0 of this pass (row rr is x + rr * xs); nr <= RP rows are live.
// acc[c][rr] = this lane's partial (blocks ascending, elements ascending, mul then add).
template <int RP, class X>
inline void gemv_acc(int lane, const uint16_t *const (&wr)[kCols], const X *x, int64_t xs, int nr, int k, bool vec, float (&acc)[kCols][RP]) {
  for (int c = 0; c < kCols; ++c)
    for (int r = 0; r < RP; ++r) acc[c][r] = 0.f;
  const int nblk = (k + 127) >> 7;
  for (int b0 = 0; b0 < nblk; b0 += kU) {
    u32x4 wv[kU][kCols];
#pragma unroll
    for (int u = 0; u < kU; ++u) {  // phase 1: issue every weight load of the group
      const int bb = b0 + u;
      const int base = 128 * bb + 8 * lane;
      const int cnt = bb < nblk ? (k - base >= 8 ? 8 : (k - base > 0 ? k - base : 0)) : 0;
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (vec && cnt == 8) {
          wv[u][c] = *reinterpret_cast<const u32x4 *>(wr[c] + base);
        } else {
          uint16_t t[8];
          for (int e = 0; e < 8; ++e) t[e] = e < cnt ? wr[c][base + e] : static_cast<uint16_t>(0);
          for (int i = 0; i < 4; ++i) wv[u][c][i] = static_cast<uint32_t>(t[2 * i]) | (static_cast<uint32_t>(t[2 * i + 1]) << 16);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kU; ++u) {  // phase 2: accumulate in block order
      const int bb = b0 + u;
      const int base = 128 * bb + 8 * lane;
      const int cnt = bb < nblk ? (k - base >= 8 ? 8 : (k - base > 0 ? k - base : 0)) : 0;
      if (cnt == 0) continue;
      float wf[kCols][8];
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        for (int i = 0; i < 4; ++i) { wf[c][2 * i] = lo_f(wv[u][c][i]); wf[c][2 * i + 1] = hi_f(wv[u][c][i]); }
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        if (r < nr) {
          float xf[8];
          load_x8<X>(x + r * xs, vec, base, cnt, xf);
          if (cnt == 8) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int c = 0; c < kCols; ++c) {
                const float p = xf[e] * wf[c][e];
                acc[c][r] = acc[c][r] + p;
              }
          } else {
            for (int e = 0; e < 8; ++e)
              if (e < cnt)
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                  const float p = xf[e] * wf[c][e];
                  acc[c][r] = acc[c][r] + p;
                }
          }
        }
      }
    }
  }
}

// the fixed reduction: v' = v + v[lane ^ mask] for masks 8, 4, 2, 1 (every lane ends with the same value)
inline float butterfly(sycl::sub_group sg, float v) {
  v = v + sycl::permute_group_by_xor(sg, v, 8);
  v = v + sycl::permute_group_by_xor(sg, v, 4);
  v = v + sycl::permute_group_by_xor(sg, v, 2);
  v = v + sycl::permute_group_by_xor(sg, v, 1);
  return v;
}

template <class X>
inline bool aligned16(const X *p, int64_t stride_elems) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0 && ((stride_elems * static_cast<int64_t>(sizeof(X))) & 15) == 0;
}

// One launch shape for all four kernels. cols(slot, wr, xb, x, xs, r0) fills the two weight-row pointers of a sub-group and the x pointer of
// its first row; epi(slot, row, v) is applied by lane 0 with the two reduced column values. RP rows per pass; work-group id g ->
// (column group g / npass, pass g % npass), so the passes of one column group are adjacent work-groups.
template <class KName, int RP, class X, class Cols, class Epi>
sycl::event launch(sycl::queue &q, int rows, int ncolgroups, const X *x, int64_t xs, int k, bool vec, Cols cols, Epi epi) {
  const int npass = (rows + RP - 1) / RP;
  const size_t wgs = static_cast<size_t>(ncolgroups) * static_cast<size_t>(npass);
  return q.parallel_for<KName>(
      sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass), cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());  // sub-group index
        const int r0 = pass * RP, nr = (rows - r0 < RP) ? rows - r0 : RP;
        const uint16_t *wr[kCols];
        const X *xb = nullptr;
        cols(slot, wr, xb, x, xs, r0);
        float acc[kCols][RP];
        gemv_acc<RP, X>(lane, wr, xb, xs, nr, k, vec, acc);
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          float v[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) v[c] = butterfly(sg, acc[c][r]);  // all lanes take part (uniform control flow)
          if (lane == 0 && r < nr) epi(slot, r0 + r, v);
        }
      });
}

template <class X, class O, int RP> class GemvK;
template <int RP> class GemvGK;
template <int RP> class SharedGUK;
template <int RP> class SharedDnK;
}  // namespace

template <class X, class O>
sycl::event gemv_bf16(sycl::queue &q, const X *x, const uint16_t *w, int rows, int n, int k, O *out, bool round_out) {
  const int slots = (n + kCols - 1) / kCols, ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const bool vec = (k & 7) == 0 && aligned16(x, k) && aligned16(w, k);
  auto cols = [=](int64_t slot, const uint16_t *(&wr)[kCols], const X *&xb, const X *x0, int64_t xs, int r0) {
    const int64_t j0 = slot * kCols < n ? slot * kCols : n - 1;  // clamped: a tail slot re-reads the last row and is not stored
    wr[0] = w + j0 * k;
    wr[1] = w + (j0 + 1 < n ? j0 + 1 : j0) * k;
    xb = x0 + static_cast<int64_t>(r0) * xs;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    for (int c = 0; c < kCols; ++c) {
      const int64_t j = slot * kCols + c;
      if (j >= n) continue;
      O *p = out + static_cast<int64_t>(r) * n + j;
      if constexpr (std::is_same_v<O, uint16_t>) *p = f2bf_rne(v[c]);
      else *p = round_out ? bfround_f(v[c]) : v[c];
    }
  };
  const int64_t xs = k;
  if (rows <= 1) return launch<GemvK<X, O, 1>, 1, X>(q, rows, ncg, x, xs, k, vec, cols, epi);
  if (rows <= 4) return launch<GemvK<X, O, 4>, 4, X>(q, rows, ncg, x, xs, k, vec, cols, epi);
  return launch<GemvK<X, O, 8>, 8, X>(q, rows, ncg, x, xs, k, vec, cols, epi);
}

sycl::event gemv_bf16_grouped(sycl::queue &q, const uint16_t *x, const uint16_t *w, int rows, int groups, int kg, int ng, uint16_t *out) {
  const int64_t ncols = static_cast<int64_t>(groups) * ng;
  const int slots = static_cast<int>((ncols + kCols - 1) / kCols), ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const int64_t xs = static_cast<int64_t>(groups) * kg;
  // the two columns of a sub-group share one x read, so they must lie in one group: ng must be even (wo_a: 1024); the caller checks
  const bool vec = (kg & 7) == 0 && aligned16(x, xs) && aligned16(w, kg);
  auto cols = [=](int64_t slot, const uint16_t *(&wr)[kCols], const uint16_t *&xb, const uint16_t *x0, int64_t xs_, int r0) {
    const int64_t c = slot * kCols < ncols ? slot * kCols : ncols - 1;
    wr[0] = w + c * kg;
    wr[1] = w + (c + 1 < ncols ? c + 1 : c) * kg;
    xb = x0 + static_cast<int64_t>(r0) * xs_ + (c / ng) * kg;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    for (int c = 0; c < kCols; ++c) {
      const int64_t j = slot * kCols + c;
      if (j < ncols) out[static_cast<int64_t>(r) * ncols + j] = f2bf_rne(v[c]);
    }
  };
  if (rows <= 1) return launch<GemvGK<1>, 1, uint16_t>(q, rows, ncg, x, xs, kg, vec, cols, epi);
  if (rows <= 4) return launch<GemvGK<4>, 4, uint16_t>(q, rows, ncg, x, xs, kg, vec, cols, epi);
  return launch<GemvGK<8>, 8, uint16_t>(q, rows, ncg, x, xs, kg, vec, cols, epi);
}

// shared expert gate/up: a sub-group = ONE output column j = c0 + slot, its two weight rows are w1[j] (gate) and w3[j] (up); then the old epilogue.
sycl::event shared_gate_up_v2(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const bf16 *w1, const bf16 *w3, float *sact) {
  const MoeShape sh = s;
  const uint16_t *xu = reinterpret_cast<const uint16_t *>(x), *w1u = reinterpret_cast<const uint16_t *>(w1), *w3u = reinterpret_cast<const uint16_t *>(w3);
  const int ncg = (sh.nc + kSgPerWg - 1) / kSgPerWg;
  const int64_t xs = sh.hidden;
  const bool vec = (sh.hidden & 7) == 0 && aligned16(xu, xs) && aligned16(w1u, xs) && aligned16(w3u, xs);
  auto cols = [=](int64_t slot, const uint16_t *(&wr)[kCols], const uint16_t *&xb, const uint16_t *x0, int64_t xs_, int r0) {
    const int64_t col = sh.c0 + (slot < sh.nc ? slot : sh.nc - 1);
    wr[0] = w1u + col * sh.hidden;
    wr[1] = w3u + col * sh.hidden;
    xb = x0 + static_cast<int64_t>(r0) * xs_;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    if (slot >= sh.nc) return;
    sact[static_cast<int64_t>(r) * sh.nc + slot] =
        sh.ref_round ? swiglu_clamped_ref(v[0], v[1], sh.limit, 1.f) : swiglu_clamped(v[0], v[1], sh.limit, 1.f);
  };
  if (rows <= 1) return launch<SharedGUK<1>, 1, uint16_t>(q, rows, ncg, xu, xs, sh.hidden, vec, cols, epi);
  if (rows <= 4) return launch<SharedGUK<4>, 4, uint16_t>(q, rows, ncg, xu, xs, sh.hidden, vec, cols, epi);
  return launch<SharedGUK<8>, 8, uint16_t>(q, rows, ncg, xu, xs, sh.hidden, vec, cols, epi);
}

// shared expert down: two columns d, d+1 of y per sub-group; k = the slice [c0, c0 + nc) of w2's rows against sact [rows][nc].
sycl::event shared_down_v2(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const bf16 *w2, float *y) {
  const MoeShape sh = s;
  const uint16_t *w2u = reinterpret_cast<const uint16_t *>(w2);
  const int slots = (sh.hidden + kCols - 1) / kCols, ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const int64_t xs = sh.nc;
  const bool vec = (sh.nc & 7) == 0 && (sh.c0 & 7) == 0 && (sh.inter & 7) == 0 && aligned16(sact, xs) && aligned16(w2u, sh.inter);
  auto cols = [=](int64_t slot, const uint16_t *(&wr)[kCols], const float *&xb, const float *x0, int64_t xs_, int r0) {
    const int64_t d = slot * kCols < sh.hidden ? slot * kCols : sh.hidden - 1;
    wr[0] = w2u + d * sh.inter + sh.c0;
    wr[1] = w2u + (d + 1 < sh.hidden ? d + 1 : d) * sh.inter + sh.c0;
    xb = x0 + static_cast<int64_t>(r0) * xs_;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    const bool whole = sh.ref_round && sh.nc == sh.inter;
    for (int c = 0; c < kCols; ++c) {
      const int64_t d = slot * kCols + c;
      if (d < sh.hidden) y[static_cast<int64_t>(r) * sh.hidden + d] += whole ? bf16_round(v[c]) : v[c];
    }
  };
  if (rows <= 1) return launch<SharedDnK<1>, 1, float>(q, rows, ncg, sact, xs, sh.nc, vec, cols, epi);
  if (rows <= 4) return launch<SharedDnK<4>, 4, float>(q, rows, ncg, sact, xs, sh.nc, vec, cols, epi);
  return launch<SharedDnK<8>, 8, float>(q, rows, ncg, sact, xs, sh.nc, vec, cols, epi);
}

// ---- c542 fp8 trunk: the same kernels with the weights left in the checkpoint's e4m3 codes + 32 x 32 e8m0 block scales ----------------------------
// Identical mapping and arithmetic order to the bf16 kernels above: a lane loads 8 consecutive codes (8 bytes) of each weight row per 128-element
// block, decodes each to the exact float e4m3(code) * e8m0(scale) (= the bf16 of the same weight, so every product x * w is the very product the
// bf16 kernel forms), and accumulates mul-then-add in element order, blocks ascending, then the xor butterfly 8, 4, 2, 1. The result is therefore
// BIT IDENTICAL to gemv_bf16 on the exact bf16 tensor. A lane's 8 elements lie in one 32-wide scale block, so a chunk costs one scale byte.
// Scale layout per Linear: s[ceil(n / 32)][ceil(k / 32)]; weight row j reads the scale row j / 32. koff = the element offset of the weight pointer
// inside its logical row (shared_down's c0), so the scale column of element i is (koff + i) / 32.
namespace {
using u32x2 = sycl::vec<uint32_t, 2>;

template <int RP, class X>
inline void gemv_acc8(int lane, const uint8_t *const (&wr)[kCols], const uint8_t *const (&sr)[kCols], int koff, const X *x, int64_t xs, int nr, int k,
                      bool vecx, bool vecw, float (&acc)[kCols][RP]) {
  for (int c = 0; c < kCols; ++c)
    for (int r = 0; r < RP; ++r) acc[c][r] = 0.f;
  const int nblk = (k + 127) >> 7;
  for (int b0 = 0; b0 < nblk; b0 += kU8) {
    u32x2 wv[kU8][kCols];
    uint8_t sb[kU8][kCols];
#pragma unroll
    for (int u = 0; u < kU8; ++u) {  // phase 1: issue every weight (and scale) load of the group
      const int bb = b0 + u;
      const int base = 128 * bb + 8 * lane;
      const int cnt = bb < nblk ? (k - base >= 8 ? 8 : (k - base > 0 ? k - base : 0)) : 0;
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (vecw && cnt == 8) {
          wv[u][c] = *reinterpret_cast<const u32x2 *>(wr[c] + base);
          sb[u][c] = sr[c][(koff + base) >> 5];
        } else {
          uint8_t t[8];
          for (int e = 0; e < 8; ++e) t[e] = e < cnt ? wr[c][base + e] : static_cast<uint8_t>(0);
          for (int i = 0; i < 2; ++i)
            wv[u][c][i] = static_cast<uint32_t>(t[4 * i]) | (static_cast<uint32_t>(t[4 * i + 1]) << 8) | (static_cast<uint32_t>(t[4 * i + 2]) << 16) |
                          (static_cast<uint32_t>(t[4 * i + 3]) << 24);
          sb[u][c] = 0;
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kU8; ++u) {  // phase 2: decode, accumulate in block order
      const int bb = b0 + u;
      const int base = 128 * bb + 8 * lane;
      const int cnt = bb < nblk ? (k - base >= 8 ? 8 : (k - base > 0 ? k - base : 0)) : 0;
      if (cnt == 0) continue;
      float wf[kCols][8];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (vecw && cnt == 8) {
          fp8dec::decode8(wv[u][c][0], wv[u][c][1], sb[u][c], wf[c]);  // exact e4m3(code) * e8m0(scale), fast path (fp8_decode.hpp)
        } else {
          for (int e = 0; e < 8; ++e) {
            wf[c][e] = 0.f;
            if (e < cnt) {
              const uint8_t code = static_cast<uint8_t>((wv[u][c][e >> 2] >> (8 * (e & 3))) & 0xffu);
              wf[c][e] = fp8dec::e4m3(code) * fp8dec::e8m0(sr[c][(koff + base + e) >> 5]);
            }
          }
        }
      }
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        if (r < nr) {
          float xf[8];
          load_x8<X>(x + r * xs, vecx, base, cnt, xf);
          if (cnt == 8) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int c = 0; c < kCols; ++c) {
                const float p = xf[e] * wf[c][e];
                acc[c][r] = acc[c][r] + p;
              }
          } else {
            for (int e = 0; e < 8; ++e)
              if (e < cnt)
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                  const float p = xf[e] * wf[c][e];
                  acc[c][r] = acc[c][r] + p;
                }
          }
        }
      }
    }
  }
}

inline bool aligned8(const void *p) { return (reinterpret_cast<uintptr_t>(p) & 7) == 0; }
inline int scale_cols(int k) { return (k + 31) >> 5; }

// launch() for the fp8 kernels: cols(slot, wr, sr, xb, x, xs, r0) also fills the two scale-row pointers.
template <class KName, int RP, class X, class Cols, class Epi>
sycl::event launch8(sycl::queue &q, int rows, int ncolgroups, const X *x, int64_t xs, int k, int koff, bool vecx, bool vecw, Cols cols, Epi epi) {
  const int npass = (rows + RP - 1) / RP;
  const size_t wgs = static_cast<size_t>(ncolgroups) * static_cast<size_t>(npass);
  return q.parallel_for<KName>(
      sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass), cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
        const int r0 = pass * RP, nr = (rows - r0 < RP) ? rows - r0 : RP;
        const uint8_t *wr[kCols], *sr[kCols];
        const X *xb = nullptr;
        cols(slot, wr, sr, xb, x, xs, r0);
        float acc[kCols][RP];
        gemv_acc8<RP, X>(lane, wr, sr, koff, xb, xs, nr, k, vecx, vecw, acc);
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          float v[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) v[c] = butterfly(sg, acc[c][r]);
          if (lane == 0 && r < nr) epi(slot, r0 + r, v);
        }
      });
}

template <class X, class O, int RP> class GemvF8K;
template <int RP> class GemvF8GK;
template <int RP> class SharedGUF8K;
template <int RP> class SharedDnF8K;
}  // namespace

template <class X, class O>
sycl::event gemv_fp8(sycl::queue &q, const X *x, const uint8_t *w, const uint8_t *s, int rows, int n, int k, O *out, bool round_out) {
  const int slots = (n + kCols - 1) / kCols, ncg = (slots + kSgPerWg - 1) / kSgPerWg, sk = scale_cols(k);
  const bool vecx = (k & 7) == 0 && aligned16(x, k), vecw = (k & 7) == 0 && aligned8(w);
  auto cols = [=](int64_t slot, const uint8_t *(&wr)[kCols], const uint8_t *(&sr)[kCols], const X *&xb, const X *x0, int64_t xs, int r0) {
    const int64_t j0 = slot * kCols < n ? slot * kCols : n - 1;  // clamped: a tail slot re-reads the last row and is not stored
    const int64_t j1 = j0 + 1 < n ? j0 + 1 : j0;
    wr[0] = w + j0 * k;
    wr[1] = w + j1 * k;
    sr[0] = s + (j0 >> 5) * sk;
    sr[1] = s + (j1 >> 5) * sk;
    xb = x0 + static_cast<int64_t>(r0) * xs;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    for (int c = 0; c < kCols; ++c) {
      const int64_t j = slot * kCols + c;
      if (j >= n) continue;
      O *p = out + static_cast<int64_t>(r) * n + j;
      if constexpr (std::is_same_v<O, uint16_t>) *p = f2bf_rne(v[c]);
      else *p = round_out ? bfround_f(v[c]) : v[c];
    }
  };
  const int64_t xs = k;
  if (rows <= 1) return launch8<GemvF8K<X, O, 1>, 1, X>(q, rows, ncg, x, xs, k, 0, vecx, vecw, cols, epi);
  if (rows <= 4) return launch8<GemvF8K<X, O, 4>, 4, X>(q, rows, ncg, x, xs, k, 0, vecx, vecw, cols, epi);
  return launch8<GemvF8K<X, O, 8>, 8, X>(q, rows, ncg, x, xs, k, 0, vecx, vecw, cols, epi);
}

sycl::event gemv_fp8_grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *s, int rows, int groups, int kg, int ng, uint16_t *out) {
  const int64_t ncols = static_cast<int64_t>(groups) * ng;
  const int slots = static_cast<int>((ncols + kCols - 1) / kCols), ncg = (slots + kSgPerWg - 1) / kSgPerWg, sk = scale_cols(kg);
  const int64_t xs = static_cast<int64_t>(groups) * kg;
  // the two columns of a sub-group share one x read, so they must lie in one group: ng must be even (wo_a: 1024); the caller checks
  const bool vecx = (kg & 7) == 0 && aligned16(x, xs), vecw = (kg & 7) == 0 && aligned8(w);
  auto cols = [=](int64_t slot, const uint8_t *(&wr)[kCols], const uint8_t *(&sr)[kCols], const uint16_t *&xb, const uint16_t *x0, int64_t xs_, int r0) {
    const int64_t c = slot * kCols < ncols ? slot * kCols : ncols - 1;
    const int64_t c1 = c + 1 < ncols ? c + 1 : c;
    wr[0] = w + c * kg;
    wr[1] = w + c1 * kg;
    sr[0] = s + (c >> 5) * sk;
    sr[1] = s + (c1 >> 5) * sk;
    xb = x0 + static_cast<int64_t>(r0) * xs_ + (c / ng) * kg;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    for (int c = 0; c < kCols; ++c) {
      const int64_t j = slot * kCols + c;
      if (j < ncols) out[static_cast<int64_t>(r) * ncols + j] = f2bf_rne(v[c]);
    }
  };
  if (rows <= 1) return launch8<GemvF8GK<1>, 1, uint16_t>(q, rows, ncg, x, xs, kg, 0, vecx, vecw, cols, epi);
  if (rows <= 4) return launch8<GemvF8GK<4>, 4, uint16_t>(q, rows, ncg, x, xs, kg, 0, vecx, vecw, cols, epi);
  return launch8<GemvF8GK<8>, 8, uint16_t>(q, rows, ncg, x, xs, kg, 0, vecx, vecw, cols, epi);
}

sycl::event shared_gate_up_fp8_v2(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const uint8_t *w1, const uint8_t *s1, const uint8_t *w3,
                                  const uint8_t *s3, float *sact) {
  const MoeShape sh = s;
  const uint16_t *xu = reinterpret_cast<const uint16_t *>(x);
  const int ncg = (sh.nc + kSgPerWg - 1) / kSgPerWg, sk = scale_cols(sh.hidden);
  const int64_t xs = sh.hidden;
  const bool vecx = (sh.hidden & 7) == 0 && aligned16(xu, xs), vecw = (sh.hidden & 7) == 0 && aligned8(w1) && aligned8(w3);
  auto cols = [=](int64_t slot, const uint8_t *(&wr)[kCols], const uint8_t *(&sr)[kCols], const uint16_t *&xb, const uint16_t *x0, int64_t xs_, int r0) {
    const int64_t col = sh.c0 + (slot < sh.nc ? slot : sh.nc - 1);
    wr[0] = w1 + col * sh.hidden;
    wr[1] = w3 + col * sh.hidden;
    sr[0] = s1 + (col >> 5) * sk;
    sr[1] = s3 + (col >> 5) * sk;
    xb = x0 + static_cast<int64_t>(r0) * xs_;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    if (slot >= sh.nc) return;
    sact[static_cast<int64_t>(r) * sh.nc + slot] =
        sh.ref_round ? swiglu_clamped_ref(v[0], v[1], sh.limit, 1.f) : swiglu_clamped(v[0], v[1], sh.limit, 1.f);
  };
  if (rows <= 1) return launch8<SharedGUF8K<1>, 1, uint16_t>(q, rows, ncg, xu, xs, sh.hidden, 0, vecx, vecw, cols, epi);
  if (rows <= 4) return launch8<SharedGUF8K<4>, 4, uint16_t>(q, rows, ncg, xu, xs, sh.hidden, 0, vecx, vecw, cols, epi);
  return launch8<SharedGUF8K<8>, 8, uint16_t>(q, rows, ncg, xu, xs, sh.hidden, 0, vecx, vecw, cols, epi);
}

sycl::event shared_down_fp8_v2(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const uint8_t *w2, const uint8_t *s2, float *y) {
  const MoeShape sh = s;
  const int slots = (sh.hidden + kCols - 1) / kCols, ncg = (slots + kSgPerWg - 1) / kSgPerWg, sk = scale_cols(sh.inter);
  const int64_t xs = sh.nc;
  const bool vecx = (sh.nc & 7) == 0 && aligned16(sact, xs);
  const bool vecw = (sh.nc & 7) == 0 && (sh.c0 & 7) == 0 && (sh.inter & 7) == 0 && aligned8(w2);
  auto cols = [=](int64_t slot, const uint8_t *(&wr)[kCols], const uint8_t *(&sr)[kCols], const float *&xb, const float *x0, int64_t xs_, int r0) {
    const int64_t d = slot * kCols < sh.hidden ? slot * kCols : sh.hidden - 1;
    const int64_t d1 = d + 1 < sh.hidden ? d + 1 : d;
    wr[0] = w2 + d * sh.inter + sh.c0;
    wr[1] = w2 + d1 * sh.inter + sh.c0;
    sr[0] = s2 + (d >> 5) * sk;
    sr[1] = s2 + (d1 >> 5) * sk;
    xb = x0 + static_cast<int64_t>(r0) * xs_;
  };
  auto epi = [=](int64_t slot, int r, const float (&v)[kCols]) {
    const bool whole = sh.ref_round && sh.nc == sh.inter;
    for (int c = 0; c < kCols; ++c) {
      const int64_t d = slot * kCols + c;
      if (d < sh.hidden) y[static_cast<int64_t>(r) * sh.hidden + d] += whole ? bf16_round(v[c]) : v[c];
    }
  };
  if (rows <= 1) return launch8<SharedDnF8K<1>, 1, float>(q, rows, ncg, sact, xs, sh.nc, sh.c0, vecx, vecw, cols, epi);
  if (rows <= 4) return launch8<SharedDnF8K<4>, 4, float>(q, rows, ncg, sact, xs, sh.nc, sh.c0, vecx, vecw, cols, epi);
  return launch8<SharedDnF8K<8>, 8, float>(q, rows, ncg, sact, xs, sh.nc, sh.c0, vecx, vecw, cols, epi);
}

#define DS41_GEMV8_INST(X, O) template sycl::event gemv_fp8<X, O>(sycl::queue &, const X *, const uint8_t *, const uint8_t *, int, int, int, O *, bool);
DS41_GEMV8_INST(uint16_t, uint16_t)
DS41_GEMV8_INST(uint16_t, float)
DS41_GEMV8_INST(float, float)
#undef DS41_GEMV8_INST


#define DS41_GEMV_INST(X, O) template sycl::event gemv_bf16<X, O>(sycl::queue &, const X *, const uint16_t *, int, int, int, O *, bool);
DS41_GEMV_INST(uint16_t, uint16_t)
DS41_GEMV_INST(uint16_t, float)
DS41_GEMV_INST(float, float)
#undef DS41_GEMV_INST

}  // namespace xenithium::kernels::ds41
