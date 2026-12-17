// Xenithium · ds41 (c747): production instances of the DPAS split-K trunk GEMVs. See trunk_dpas.hpp / trunk_dpas_body.hpp.
// The k split KS of a matrix depends on (n, k) only, never on the rows, so a row's bits do not depend on R. Configurations: first-round one-card bench (c747 bench-r2.txt, 4 layers, R 1..4) winners; re-checked by the fixed bench (R 1..8, 40 layers).
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "ds41/trunk_dpas.hpp"

#include <algorithm>

#include "ds41/id_range_guard.hpp"
#include "ds41/moe_body.hpp"
#include "ds41/trunk_dpas_body.hpp"

namespace xenithium::kernels::ds41 {
namespace {
namespace T = tdp;
constexpr int kMaxRows = 16;  // c757: RMAX 16 instances (the DPAS already computes 16 columns: B holds 16 live-row lanes, only the x loads and the instance names change); 4 / 8 / 16 live rows

template <class C, int V> class DK;

bool aligned(const void *p, uintptr_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }

// kernel names must be unique per (config, epilogue family): the families below pass a distinct tag type
template <class Tag, int NCH, int KS, int PD, class Epi, class X>
sycl::event run_tag(sycl::queue &q, const X *x, const T::Mat &m, int rows, Epi epi) {
  if (rows <= 4) return T::launch<DK<Tag, 400 + NCH * 100 + KS * 4 + PD>, T::Cfg<NCH, KS, PD, 4, 0>, X>(q, x, m, rows, epi);
  if (rows <= 8) return T::launch<DK<Tag, 800 + NCH * 100 + KS * 4 + PD>, T::Cfg<NCH, KS, PD, 8, 0>, X>(q, x, m, rows, epi);
  return T::launch<DK<Tag, 1600 + NCH * 100 + KS * 4 + PD>, T::Cfg<NCH, KS, PD, 16, 0>, X>(q, x, m, rows, epi);
}
struct TagBf; struct TagF; struct TagFr; struct TagGrp; struct TagDn;

// pick the split by shape (never by rows)
template <class Tag, class Epi>
sycl::event plain(sycl::queue &q, const uint16_t *x, const T::Mat &m, int rows, Epi epi) {
  if (m.k == 5120 && m.n <= 640) return run_tag<Tag, 1, 16, 2>(q, x, m, rows, epi);   // wq_a slice, wkv
  if (m.k == 5120) return run_tag<Tag, 1, 8, 1>(q, x, m, rows, epi);                   // wq_a full
  if (m.k == 1280) return run_tag<Tag, 1, 8, 4>(q, x, m, rows, epi);                   // wq_b
  return run_tag<Tag, 1, 4, 2>(q, x, m, rows, epi);                                    // wo_b (k 8192) and anything else
}
}  // namespace

bool dpas_gemv(sycl::queue &q, const uint16_t *x, const uint8_t *w8, const uint8_t *s8, int rows, int n, int k, uint16_t *out_bf16, float *out_f32, bool round_out, sycl::event *ev) {
  if ((out_bf16 == nullptr) == (out_f32 == nullptr)) return false;  // exactly one output must be given
  if (rows < 1 || rows > kMaxRows || (k % 64) != 0 || (n % 8) != 0 || !aligned(w8, 16) || !aligned(x, 4) || (k % 8) != 0) return false;
  T::Mat m;
  m.w = w8; m.s = s8; m.ld = k; m.sld = k >> 5; m.n = n; m.k = k; m.xs = k;
  sycl::event e;
  if (out_bf16) {
    uint16_t *o = out_bf16;
    e = plain<TagBf>(q, x, m, rows, [=](int j, int r, float v) [[intel::sycl_explicit_simd]] { o[static_cast<int64_t>(r) * n + j] = T::f2bf_rne(v); });
  } else if (round_out) {
    float *o = out_f32;
    e = plain<TagFr>(q, x, m, rows, [=](int j, int r, float v) [[intel::sycl_explicit_simd]] { o[static_cast<int64_t>(r) * n + j] = T::bf16_to_f(T::f2bf_rne(v)); });
  } else {
    float *o = out_f32;
    e = plain<TagF>(q, x, m, rows, [=](int j, int r, float v) [[intel::sycl_explicit_simd]] { o[static_cast<int64_t>(r) * n + j] = v; });
  }
  if (ev) *ev = e;
  return true;
}

bool dpas_gemv_grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w8, const uint8_t *s8, int rows, int groups, int kg, int ng, uint16_t *out, sycl::event *ev) {
  const int n = groups * ng;
  if (rows < 1 || rows > kMaxRows || (kg % 64) != 0 || (ng % 32) != 0 || !aligned(w8, 16) || !aligned(x, 4)) return false;
  T::Mat m;
  m.w = w8; m.s = s8; m.ld = kg; m.sld = kg >> 5; m.n = n; m.k = kg; m.xs = static_cast<int64_t>(groups) * kg; m.xg = kg; m.ng = ng;
  uint16_t *o = out;
  const sycl::event e = plain<TagGrp>(q, x, m, rows, [=](int j, int r, float v) [[intel::sycl_explicit_simd]] { o[static_cast<int64_t>(r) * n + j] = T::f2bf_rne(v); });
  if (ev) *ev = e;
  return true;
}

bool dpas_shared_gate_up(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const uint8_t *w1, const uint8_t *s1, const uint8_t *w3, const uint8_t *s3, float *sact, sycl::event *ev) {
  if (rows < 1 || rows > kMaxRows || (s.hidden % 64) != 0 || (s.nc % 8) != 0 || (s.c0 % 32) != 0 || !aligned(w1, 16) || !aligned(w3, 16) || !aligned(x, 4)) return false;
  const int sk = (s.hidden + 31) >> 5;
  T::Mat m;
  m.w = w1 + static_cast<int64_t>(s.c0) * s.hidden; m.s = s1 + static_cast<int64_t>(s.c0 >> 5) * sk;
  m.w2 = w3 + static_cast<int64_t>(s.c0) * s.hidden; m.s2 = s3 + static_cast<int64_t>(s.c0 >> 5) * sk;
  m.ld = s.hidden; m.sld = sk; m.n = s.nc; m.k = s.hidden; m.xs = s.hidden;
  const float lim = s.limit; const bool ref = s.ref_round; const int nc = s.nc;
  float *o = sact;
  const uint16_t *xu = reinterpret_cast<const uint16_t *>(x);
  auto epi = [=](int j, int r, float vg, float vu) [[intel::sycl_explicit_simd]] {
    o[static_cast<int64_t>(r) * nc + j] = ref ? swiglu_clamped_ref(vg, vu, lim, 1.f) : swiglu_clamped(vg, vu, lim, 1.f);
  };
  using C = T::Cfg<2, 16, 2, 4, 1>;
  using C8 = T::Cfg<2, 16, 2, 8, 1>;
  using C16 = T::Cfg<2, 16, 2, 16, 1>;  // c757: 9..16 rows
  const sycl::event e = rows <= 4 ? T::launch<DK<struct TagGu4, 0>, C, uint16_t>(q, xu, m, rows, epi) : rows <= 8 ? T::launch<DK<struct TagGu8, 0>, C8, uint16_t>(q, xu, m, rows, epi) : T::launch<DK<struct TagGu16, 0>, C16, uint16_t>(q, xu, m, rows, epi);
  if (ev) *ev = e;
  return true;
}

bool dpas_shared_down(sycl::queue &q, const MoeShape &s, int rows, const float *sact, const uint8_t *w2, const uint8_t *s2, float *y, sycl::event *ev) {
  if (rows < 1 || rows > kMaxRows || (s.nc % 64) != 0 || (s.c0 % 64) != 0 || (s.inter % 16) != 0 || (s.hidden % 16) != 0 || !aligned(w2, 16) || !aligned(sact, 4)) return false;
  // today's kernel rounds the down output to bf16 only when ref_round && nc == inter (no TP slice); that case stays on today's kernel. For a slice (TP4: nc 576)
  // today's epilogue is a plain fp32 `y += v`, which is exactly this epilogue, so ref_round does not matter here (equivalence by construction).
  // sact is fp32 but already an fp8 round trip (fq_fp8_rows_f32 runs between gate|up and down), i.e. exactly representable in bf16: the bf16 x operand loses nothing.
  if (s.ref_round && s.nc == s.inter) return false;
  T::Mat m;
  m.w = w2; m.s = s2; m.ld = s.inter; m.sld = (s.inter + 31) >> 5; m.wc0 = s.c0; m.sc0 = s.c0 >> 5; m.n = s.hidden; m.k = s.nc; m.xs = s.nc;
  const int hidden = s.hidden;
  float *o = y;
  auto epi = [=](int j, int r, float v) [[intel::sycl_explicit_simd]] { o[static_cast<int64_t>(r) * hidden + j] += v; };
  sycl::event e;
  if (s.nc % 192 == 0) {  // nc = 576: 9 units, KS 3
    e = rows <= 4 ? T::launch<DK<struct TagDn4, 0>, T::Cfg<2, 3, 2, 4, 0>, float>(q, sact, m, rows, epi) : rows <= 8 ? T::launch<DK<struct TagDn8, 0>, T::Cfg<2, 3, 2, 8, 0>, float>(q, sact, m, rows, epi) : T::launch<DK<struct TagDn16, 0>, T::Cfg<2, 3, 2, 16, 0>, float>(q, sact, m, rows, epi);
  } else {
    e = rows <= 4 ? T::launch<DK<struct TagDnA4, 0>, T::Cfg<2, 1, 2, 4, 0>, float>(q, sact, m, rows, epi) : rows <= 8 ? T::launch<DK<struct TagDnA8, 0>, T::Cfg<2, 1, 2, 8, 0>, float>(q, sact, m, rows, epi) : T::launch<DK<struct TagDnA16, 0>, T::Cfg<2, 1, 2, 16, 0>, float>(q, sact, m, rows, epi);
  }
  if (ev) *ev = e;
  return true;
}

}  // namespace xenithium::kernels::ds41
