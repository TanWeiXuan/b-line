// Xenithium · ds41 attn core, SLM re-tile check (M4 attn-slm). Host only, no SYCL / device. The OLD 64-key tile phases (verbatim from 8234fbf, only renamed into
// namespace old_) against the NEW two-sub-tile phases in attn_core.hpp: partial results (acc, m, l) must match bit for bit on random shapes
// (window sizes incl. partial tiles, selected compressed rows incl. -1 holes, round_p both ways, splits). Our port on Xenithium (Niluthon, Apache-2.0).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "attn_core.hpp"

using namespace xenithium::ds41::attn;

namespace old_ {
struct Slm {
  uint16_t q[kHG * kD];
  uint16_t k[kTile * kD];
  float s[kHG * kTile];
  float m[kHG], l[kHG], alpha[kHG];
  int kval[kTile];
};
inline void init(Slm &L, CoreReg &R, int li, const uint16_t *q) {
  for (int i = li; i < kHG * kD; i += kWG) L.q[i] = q[i];
  if (li < kHG) { L.m[li] = kNegInf; L.l[li] = 0.f; L.alpha[li] = 1.f; }
  for (int d = 0; d < kSlice; ++d) R.acc[d] = 0.f;
}
inline void load(Slm &L, int li, const TokDesc &t, int key0) {
  const int r = li >> 1, half = li & 1;
  const uint16_t *src = core_key_row(t, key0 + r);
  uint16_t *dst = L.k + r * kD + half * (kD / 2);
  if (src) { src += half * (kD / 2); for (int i = 0; i < kD / 2; ++i) dst[i] = src[i]; }
  else { for (int i = 0; i < kD / 2; ++i) dst[i] = 0; }
  if (half == 0) L.kval[r] = core_key_row(t, key0 + r) != nullptr;
}
inline void scores(Slm &L, int li, float scale) {
  const int hp = li >> 4, kg = li & 15;
  const uint16_t *q0 = L.q + (2 * hp) * kD, *q1 = q0 + kD;
  const uint16_t *k0 = L.k + (4 * kg) * kD;
  float a[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  for (int d = 0; d < kD; ++d) {
    const float x0 = bf16f(q0[d]), x1 = bf16f(q1[d]);
    for (int j = 0; j < 4; ++j) { const float kv = bf16f(k0[j * kD + d]); a[0][j] += x0 * kv; a[1][j] += x1 * kv; }
  }
  for (int hh = 0; hh < 2; ++hh)
    for (int j = 0; j < 4; ++j) L.s[(2 * hp + hh) * kTile + 4 * kg + j] = L.kval[4 * kg + j] ? a[hh][j] * scale : kNegInf;
}
inline void softmax(Slm &L, int li) {
  if (li >= kHG) return;
  float *s = L.s + li * kTile;
  float mt = kNegInf;
  for (int r = 0; r < kTile; ++r) mt = fmax_(mt, s[r]);
  const float mn = fmax_(L.m[li], mt);
  if (mn == kNegInf) { L.alpha[li] = 1.f; for (int r = 0; r < kTile; ++r) s[r] = 0.f; return; }
  const float al = fexp(L.m[li] - mn);
  float sum = 0.f;
  for (int r = 0; r < kTile; ++r) { const float p = fexp(s[r] - mn); s[r] = p; sum += p; }
  L.alpha[li] = al; L.l[li] = L.l[li] * al + sum; L.m[li] = mn;
}
inline void pv(const Slm &L, CoreReg &R, int li, bool round_p) {
  const int h = li >> 3, d0 = (li & 7) * kSlice;
  const float al = L.alpha[h];
  for (int d = 0; d < kSlice; ++d) R.acc[d] *= al;
  for (int r = 0; r < kTile; ++r) {
    float p = L.s[h * kTile + r];
    if (p == 0.f) continue;
    if (round_p) p = bfround(p);
    const uint16_t *kr = L.k + r * kD + d0;
    for (int d = 0; d < kSlice; ++d) R.acc[d] += p * bf16f(kr[d]);
  }
}
}  // namespace old_

static int g_fail = 0;
int main() {
  std::printf("SLM bytes: new CoreSlm %zu (%.1f KiB), old %zu (%.1f KiB)\n", sizeof(CoreSlm), sizeof(CoreSlm) / 1024.0, sizeof(old_::Slm), sizeof(old_::Slm) / 1024.0);
  if (sizeof(CoreSlm) > 64 * 1024) { std::printf("FAIL: new CoreSlm over 64 KiB\n"); return 1; }
  std::mt19937 rng(12345);
  auto bf = [&](float scale) { std::normal_distribution<float> n(0.f, scale); return f2bf(n(rng)); };
  int cases = 0;
  for (int trial = 0; trial < 60; ++trial) {
    const int wv = trial < 10 ? (trial * 13) % 129 : static_cast<int>(rng() % 129);  // window valid 0..128
    const int pool_n = 300, ncid = static_cast<int>(rng() % 200);
    std::vector<uint16_t> win(static_cast<size_t>(kWindow) * kD), pool(static_cast<size_t>(pool_n) * kD), q(kHG * kD);
    const float sc = trial % 3 == 0 ? 3.f : 1.f;  // include large logits (many p == 0 / sharp softmax)
    for (auto &x : win) x = bf(sc);
    for (auto &x : pool) x = bf(sc);
    for (auto &x : q) x = bf(sc);
    std::vector<int32_t> cid(std::max(ncid, 1));
    for (int i = 0; i < ncid; ++i) cid[i] = (rng() % 7 == 0) ? -1 : static_cast<int32_t>(rng() % pool_n);
    TokDesc d;
    d.win = win.data(); d.win_first = 0; d.win_valid = wv; d.pool = pool.data(); d.cid = cid.data(); d.ncid = ncid;
    for (int rp = 0; rp < 2; ++rp) {
      const float scale = 0.044194174f;
      auto Ln = std::make_unique<CoreSlm>();
      auto Lo = std::make_unique<old_::Slm>();
      std::vector<CoreReg> Rn(kWG), Ro(kWG);
      for (int li = 0; li < kWG; ++li) { core_init(*Ln, Rn[li], li, q.data()); old_::init(*Lo, Ro[li], li, q.data()); }
      const int T = core_tiles(d);
      for (int lt = 0; lt < T; ++lt) {
        const int key0 = core_tile_key0(d, lt);
        for (int li = 0; li < kWG; ++li) old_::load(*Lo, li, d, key0);
        for (int li = 0; li < kWG; ++li) old_::scores(*Lo, li, scale);
        for (int li = 0; li < kWG; ++li) old_::softmax(*Lo, li);
        for (int li = 0; li < kWG; ++li) old_::pv(*Lo, Ro[li], li, rp);
        for (int li = 0; li < kWG; ++li) core_load(*Ln, li, d, key0, 1);
        for (int li = 0; li < kWG; ++li) core_scores(*Ln, li, scale, 1);
        for (int li = 0; li < kWG; ++li) core_load(*Ln, li, d, key0, 0);
        for (int li = 0; li < kWG; ++li) core_scores(*Ln, li, scale, 0);
        for (int li = 0; li < kWG; ++li) core_softmax(*Ln, li);
        for (int li = 0; li < kWG; ++li) core_pv(*Ln, Rn[li], li, rp, 0);
        for (int li = 0; li < kWG; ++li) core_load(*Ln, li, d, key0, 1);
        for (int li = 0; li < kWG; ++li) core_pv(*Ln, Rn[li], li, rp, 1);
      }
      bool ok = std::memcmp(Ln->m, Lo->m, sizeof(Ln->m)) == 0 && std::memcmp(Ln->l, Lo->l, sizeof(Ln->l)) == 0;
      for (int li = 0; li < kWG && ok; ++li) ok = std::memcmp(Rn[li].acc, Ro[li].acc, sizeof(Rn[li].acc)) == 0;
      ++cases;
      if (!ok) { ++g_fail; std::printf("MISMATCH trial %d round_p %d win_valid %d ncid %d\n", trial, rp, wv, ncid); }
    }
  }
  std::printf("ds41 attn SLM re-tile: %d cases, %d mismatches (bitwise on acc, m, l)\n", cases, g_fail);
  return g_fail ? 1 : 0;
}
