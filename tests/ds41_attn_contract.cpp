// Xenithium · ds41 attention: contraction guard test (m7 attn). Host only, no device. Our port on Xenithium (Niluthon, Apache-2.0).
// The attention phase code must round every product and every sum separately (no fused multiply-add), because the host golden does and the card
// has to give the same bits. icpx builds the device code with `-ffp-contract=on` whatever `-ffp-contract=off` came first (see src/arch/ds41/attn_fp.hpp);
// attn_fp.hpp turns it off for the translation unit with a pragma. This test is built with -ffp-contract=on -fno-fast-math -march=native (the effective device
// flag; -ffp-contract=fast would also fuse in the x86 backend whatever the pragma says) and compares the real phase functions bit by bit with a reference whose
// products are forced through a volatile (cannot be fused):
//   core_scores (QK dot products), core_pv (P V accumulation), core_softmax (l * alpha + sum), rope_tail (both directions), merge_item (split merge).
// NOTE: a product of two bf16 values is exact in fp32, so QK^T and P V (p rounded to bf16, K bf16) give the same bits fused or not: those two checks are a
// control (they pass in the canary too). What contraction moves is every product with an fp32 factor: rope (a c - b s), softmax (l alpha + sum), merge (w l, w acc).
// Pass = 0 differing values. With -DXEN_DS41_ATTN_CONTRACT (contract fast inside the attention headers: what the card did before the fix) the same test
// MUST report differences: that shows the test can see the problem. tests/ds41_attn_contract_build.sh runs both.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "attn_core.hpp"

namespace A = xenithium::ds41::attn;

namespace {
uint64_t g_s = 0x9e3779b97f4a7c15ull;
uint32_t rnd() {
  g_s = g_s * 6364136223846793005ull + 1442695040888963407ull;
  return static_cast<uint32_t>(g_s >> 33);
}
float urand() { return static_cast<float>(rnd() & 0xffffff) / 16777216.0f; }
float nrand() {  // roughly normal (sum of 4 uniforms)
  return (urand() + urand() + urand() + urand() - 2.0f) * 1.7320508f;
}
inline float mulv(float a, float b) {  // a product that cannot be contracted into the following add
  volatile float p = a * b;
  return p;
}
inline bool same(float a, float b) { return __builtin_bit_cast(uint32_t, a) == __builtin_bit_cast(uint32_t, b); }
}  // namespace

int main() {
  int bad = 0;
  long checked = 0;
  static A::CoreSlm L;
  // ---- scores: 16 heads x 32 keys of one sub-tile
  long sc_bad = 0, sc_n = 0;
  for (int rep = 0; rep < 20; ++rep) {
    for (int i = 0; i < A::kHG * A::kD; ++i) L.q[i] = A::f2bf(nrand() * 0.8f);
    for (int i = 0; i < A::kSub * A::kD; ++i) L.k[i] = A::f2bf(nrand());
    for (int r = 0; r < A::kTile; ++r) L.kval[r] = 1;
    const float scale = 1.0f / 22.627417f;
    for (int li = 0; li < A::kWG; ++li) A::core_scores(L, li, scale, 0);
    for (int h = 0; h < A::kHG; ++h)
      for (int r = 0; r < A::kSub; ++r) {
        float a = 0.f;
        for (int d = 0; d < A::kD; ++d) a += mulv(A::bf16f(L.q[h * A::kD + d]), A::bf16f(L.k[r * A::kD + d]));
        ++sc_n;
        sc_bad += !same(a * scale, L.s[h * A::kTile + r]);
      }
  }
  std::printf("scores   %ld values, %ld differ (control: exact products)\n", sc_n, sc_bad);
  bad += sc_bad != 0;
  checked += sc_n;
  // ---- P V: one sub-tile of 32 keys, alpha in .5 .. .8, acc starts non-zero (the running state)
  long pv_bad = 0, pv_n = 0;
  static A::CoreReg R[A::kWG];
  for (int rep = 0; rep < 10; ++rep) {
    for (int i = 0; i < A::kSub * A::kD; ++i) L.k[i] = A::f2bf(nrand());
    for (int h = 0; h < A::kHG; ++h) {
      L.alpha[h] = 0.5f + 0.3f * urand();
      for (int r = 0; r < A::kTile; ++r) L.s[h * A::kTile + r] = urand() < 0.1f ? 0.f : urand();
    }
    std::vector<float> start(static_cast<size_t>(A::kWG) * A::kSlice);
    for (int li = 0; li < A::kWG; ++li)
      for (int d = 0; d < A::kSlice; ++d) R[li].acc[d] = start[static_cast<size_t>(li) * A::kSlice + d] = nrand();
    for (int li = 0; li < A::kWG; ++li) A::core_pv(L, R[li], li, true, 0);
    for (int li = 0; li < A::kWG; ++li) {
      const int h = li >> 3, d0 = (li & 7) * A::kSlice;
      float acc[A::kSlice];
      for (int d = 0; d < A::kSlice; ++d) acc[d] = mulv(start[static_cast<size_t>(li) * A::kSlice + d], L.alpha[h]);
      for (int r = 0; r < A::kSub; ++r) {
        float p = L.s[h * A::kTile + r];
        if (p == 0.f) continue;
        p = A::bfround(p);
        for (int d = 0; d < A::kSlice; ++d) acc[d] += mulv(p, A::bf16f(L.k[r * A::kD + d0 + d]));
      }
      for (int d = 0; d < A::kSlice; ++d) {
        ++pv_n;
        pv_bad += !same(acc[d], R[li].acc[d]);
      }
    }
  }
  std::printf("pv       %ld values, %ld differ (control: exact products, one fp32 factor alpha)\n", pv_n, pv_bad);
  bad += pv_bad != 0;
  checked += pv_n;
  // ---- online softmax: l = l * alpha + sum, 16 heads
  long sm_bad = 0, sm_n = 0;
  for (int rep = 0; rep < 200; ++rep) {
    float l0[A::kHG], m0[A::kHG], sref[A::kHG * A::kTile];
    for (int h = 0; h < A::kHG; ++h) {
      L.m[h] = m0[h] = nrand();
      L.l[h] = l0[h] = 1.f + 30.f * urand();
      for (int r = 0; r < A::kTile; ++r) L.s[h * A::kTile + r] = sref[h * A::kTile + r] = nrand() * 2.f;
    }
    for (int li = 0; li < A::kWG; ++li) A::core_softmax(L, li);
    for (int h = 0; h < A::kHG; ++h) {
      float mt = A::kNegInf;
      for (int r = 0; r < A::kTile; ++r) mt = A::fmax_(mt, sref[h * A::kTile + r]);
      const float mn = A::fmax_(m0[h], mt);
      const float al = A::fexp(m0[h] - mn);
      float sum = 0.f;
      for (int r = 0; r < A::kTile; ++r) sum += A::fexp(sref[h * A::kTile + r] - mn);
      ++sm_n;
      sm_bad += !same(mulv(l0[h], al) + sum, L.l[h]);
    }
  }
  std::printf("softmax  %ld values, %ld differ\n", sm_n, sm_bad);
  bad += sm_bad != 0;
  checked += sm_n;
  // ---- rope (q / kv / inverse rope of o): x' = a c - b s, y' = a s + b c, angle = float(pos) * inv in fp32
  long rp_bad = 0, rp_n = 0;
  for (int rep = 0; rep < 400; ++rep) {
    float inv[32];
    for (int i = 0; i < 32; ++i) inv[i] = std::exp(-0.28f * static_cast<float>(i)) * (0.5f + 0.5f * urand());
    const int64_t pos = static_cast<int64_t>(rnd() % 2048);
    for (int dir = 0; dir < 2; ++dir) {
      float x[A::kRope], ref[A::kRope];
      for (int i = 0; i < A::kRope; ++i) x[i] = ref[i] = A::bf16f(A::f2bf(nrand() * 3.f));
      if (dir) A::rope_tail<true>(x, inv, pos);
      else A::rope_tail<false>(x, inv, pos);
      for (int i = 0; i < A::kRope / 2; ++i) {
        float c, s;
        A::fsincos(static_cast<float>(pos) * inv[i], s, c);
        if (dir) s = -s;
        const float a = ref[2 * i], b = ref[2 * i + 1];
        ref[2 * i] = mulv(a, c) - mulv(b, s);
        ref[2 * i + 1] = mulv(a, s) + mulv(b, c);
      }
      for (int i = 0; i < A::kRope; ++i) {
        ++rp_n;
        rp_bad += !same(ref[i], x[i]);
      }
    }
  }
  std::printf("rope     %ld values, %ld differ\n", rp_n, rp_bad);
  bad += rp_bad != 0;
  checked += rp_n;
  // ---- merge: 3 splits, sink, 1 / L, bf16 out (no rope, no fp8 here)
  long mg_bad = 0, mg_n = 0;
  for (int rep = 0; rep < 100; ++rep) {
    const int ns = 3;
    std::vector<float> po(static_cast<size_t>(ns) * A::kHG * A::kD), pm(ns * A::kHG), pl(ns * A::kHG), sink(A::kHG);
    for (auto &v : po) v = nrand() * 3.f;
    for (int s = 0; s < ns; ++s)
      for (int h = 0; h < A::kHG; ++h) {
        pm[s * A::kHG + h] = nrand() * 2.f;
        pl[s * A::kHG + h] = 1.f + 20.f * urand();
      }
    for (auto &v : sink) v = nrand();
    A::MergeOpts mo;
    mo.inverse_rope = false;
    mo.fq_fp8 = false;
    float inv[32] = {};
    for (int li = 0; li < A::kWG; ++li) {
      static uint16_t out[A::kHG * A::kD];
      A::merge_item(li, ns, po.data(), pm.data(), pl.data(), A::kHG * A::kD, sink.data(), inv, 0, mo, out);
      const int h = li >> 3, d0 = (li & 7) * A::kSlice;
      float M = A::kNegInf;
      for (int s = 0; s < ns; ++s) M = A::fmax_(M, pm[s * A::kHG + h]);
      float v[A::kSlice];
      float Ls = A::fexp(sink[h] - M);
      for (int d = 0; d < A::kSlice; ++d) v[d] = 0.f;
      for (int s = 0; s < ns; ++s) {
        const float w = A::fexp(pm[s * A::kHG + h] - M);
        Ls += mulv(w, pl[s * A::kHG + h]);
        for (int d = 0; d < A::kSlice; ++d) v[d] += mulv(w, po[static_cast<size_t>(s) * A::kHG * A::kD + h * A::kD + d0 + d]);
      }
      const float il = 1.f / Ls;
      for (int d = 0; d < A::kSlice; ++d) {
        ++mg_n;
        mg_bad += A::f2bf(A::bfround(mulv(v[d], il))) != out[h * A::kD + d0 + d];
      }
    }
  }
  std::printf("merge    %ld values, %ld differ\n", mg_n, mg_bad);
  bad += mg_bad != 0;
  checked += mg_n;
  std::printf("ds41-attn-contract: %s (%ld values checked, %d groups with differences)\n", bad ? "DIFFERENCES" : "PASS", checked, bad);
  return bad ? 1 : 0;
}
