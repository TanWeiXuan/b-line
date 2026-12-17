// Xenithium · ds41 (c730): production instances of the attention-input fp8 GEMV v2. See gemv_qkv.hpp / gemv_qkv_body.hpp.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "ds41/gemv_qkv.hpp"

#include "ds41/gemv.hpp"
#include "ds41/gemv_qkv_body.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
// Configurations picked by the c730 card sweep (RESULT.md). Small matrices (wq_a, wkv, the fused pair: n <= kSmallN) are latency bound and want the
// most sub-groups; the big one (wq_b slice / full) wants wide per-lane messages.
using CfgSmall = qkv::Cfg<16, 4, 0, 3, 1>;      // 1 column per sub-group, 4 blocks per group, weights prefetched 3 blocks ahead into L1
using CfgBig = qkv::Cfg<8, 2, 0, 0, 2, 4, 0, 1>;  // 2 columns per sub-group, 16 B per lane per block, 2 blocks per group, one wide x load
constexpr int kSmallN = 2048;
constexpr int kMaxRows = 4;  // decode (1) and MTP verify (2..4); more rows = prefill, which keeps today's kernels

template <class X, class O, int RP, int BIG> class QkvK;
template <int RP, int BIG> class QkvPairK;

template <class C, int BIG, class X, class O, class Cols, class Epi>
sycl::event by_rows(sycl::queue &q, int rows, int ntot, const X *x, int k, Cols cols, Epi epi) {
  if (rows <= 1) return qkv::launch<QkvK<X, O, 1, BIG>, C, 1, X>(q, rows, ntot, x, k, cols, epi);
  if (rows == 2) return qkv::launch<QkvK<X, O, 2, BIG>, C, 2, X>(q, rows, ntot, x, k, cols, epi);
  if (rows == 3) return qkv::launch<QkvK<X, O, 3, BIG>, C, 3, X>(q, rows, ntot, x, k, cols, epi);
  return qkv::launch<QkvK<X, O, 4, BIG>, C, 4, X>(q, rows, ntot, x, k, cols, epi);
}
template <class C, int BIG, class Cols, class Epi>
sycl::event pair_by_rows(sycl::queue &q, int rows, int ntot, const uint16_t *x, int k, Cols cols, Epi epi) {
  if (rows <= 1) return qkv::launch<QkvPairK<1, BIG>, C, 1, uint16_t>(q, rows, ntot, x, k, cols, epi);
  if (rows == 2) return qkv::launch<QkvPairK<2, BIG>, C, 2, uint16_t>(q, rows, ntot, x, k, cols, epi);
  if (rows == 3) return qkv::launch<QkvPairK<3, BIG>, C, 3, uint16_t>(q, rows, ntot, x, k, cols, epi);
  return qkv::launch<QkvPairK<4, BIG>, C, 4, uint16_t>(q, rows, ntot, x, k, cols, epi);
}
}  // namespace

bool gemv_qkv_ok(const void *x, size_t x_elem_bytes, const uint8_t *w8, const uint8_t *s8, int n, int k) {
  return k > 0 && (k % 128) == 0 && n > 0 && (n % 2) == 0 && (reinterpret_cast<uintptr_t>(w8) & 63) == 0 && (reinterpret_cast<uintptr_t>(s8) & 3) == 0 &&
         (reinterpret_cast<uintptr_t>(x) & 31) == 0 && ((static_cast<size_t>(k) * x_elem_bytes) & 31) == 0;
}

template <class X, class O>
sycl::event gemv_fp8_v2(sycl::queue &q, const X *x, const uint8_t *w8, const uint8_t *s8, int rows, int n, int k, O *out, bool round_out) {
  if (rows > kMaxRows || !gemv_qkv_ok(x, sizeof(X), w8, s8, n, k)) return gemv_fp8<X, O>(q, x, w8, s8, rows, n, k, out, round_out);
  const int sk = k >> 5;
  auto cols = [=](int64_t j, const uint8_t *&wr, const uint8_t *&sr) {
    wr = w8 + j * k;
    sr = s8 + (j >> 5) * sk;
  };
  auto epi = [=](int64_t j, int r, float v) {
    O *p = out + static_cast<int64_t>(r) * n + j;
    if constexpr (std::is_same_v<O, uint16_t>) *p = qkv::f2bf_rne(v);
    else *p = round_out ? qkv::bfround_f(v) : v;
  };
  if (n <= kSmallN) return by_rows<CfgSmall, 0, X, O>(q, rows, n, x, k, cols, epi);
  return by_rows<CfgBig, 1, X, O>(q, rows, n, x, k, cols, epi);
}

sycl::event gemv_fp8_v2_pair(sycl::queue &q, const uint16_t *x, int rows, int k, const uint8_t *w0, const uint8_t *s0, int n0, uint16_t *out0,
                             const uint8_t *w1, const uint8_t *s1, int n1, uint16_t *out1) {
  if (rows > kMaxRows || !gemv_qkv_ok(x, 2, w0, s0, n0, k) || !gemv_qkv_ok(x, 2, w1, s1, n1, k) || (n0 % 32) != 0 || n0 + n1 > kSmallN) {
    gemv_fp8<uint16_t, uint16_t>(q, x, w0, s0, rows, n0, k, out0, false);
    return gemv_fp8<uint16_t, uint16_t>(q, x, w1, s1, rows, n1, k, out1, false);
  }
  const int sk = k >> 5;
  auto cols = [=](int64_t j, const uint8_t *&wr, const uint8_t *&sr) {
    if (j < n0) {
      wr = w0 + j * k;
      sr = s0 + (j >> 5) * sk;
    } else {
      const int64_t j1 = j - n0;
      wr = w1 + j1 * k;
      sr = s1 + (j1 >> 5) * sk;
    }
  };
  auto epi = [=](int64_t j, int r, float v) {
    if (j < n0) out0[static_cast<int64_t>(r) * n0 + j] = qkv::f2bf_rne(v);
    else out1[static_cast<int64_t>(r) * n1 + (j - n0)] = qkv::f2bf_rne(v);
  };
  return pair_by_rows<CfgSmall, 0>(q, rows, n0 + n1, x, k, cols, epi);
}

#define QKV_INST(X, O) template sycl::event gemv_fp8_v2<X, O>(sycl::queue &, const X *, const uint8_t *, const uint8_t *, int, int, int, O *, bool);
QKV_INST(uint16_t, uint16_t)
QKV_INST(uint16_t, float)
QKV_INST(float, float)
#undef QKV_INST

}  // namespace xenithium::kernels::ds41
