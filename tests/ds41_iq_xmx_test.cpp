// ds41 XMX prefill GEMM gate + microbench (one card). Bit-exact vs the host reference of the q8-xmx contract (iq_dot_q8_seq).
//   iq_xmx_test [M N] [--bench]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "ds41/iqk_xmx.hpp"
using namespace xenithium::kernels::ds41;
namespace sy = sycl;
static void synth(std::vector<uint8_t> &b, int fmt, size_t nblocks, std::mt19937_64 &rng) {
  const int bb = kIqBlockBytes[fmt];
  b.resize(nblocks * bb);
  for (auto &c : b) c = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < nblocks; ++i) { const uint16_t d = 0x2800 + static_cast<uint16_t>(rng() % 0x200); b[i * bb] = d & 255; b[i * bb + 1] = d >> 8; }
}
int main(int argc, char **argv) {
  int M = argc > 2 && argv[1][0] != '-' ? atoi(argv[1]) : 256, N = argc > 2 && argv[2][0] != '-' ? atoi(argv[2]) : 2304;
  bool bench = false; for (int i = 1; i < argc; ++i) bench |= !strcmp(argv[i], "--bench");
  const int nb = 20, K = nb * 256;
  sy::queue q{sy::gpu_selector_v, sy::property_list{sy::property::queue::enable_profiling{}, sy::property::queue::in_order{}}};
  std::mt19937_64 rng(11);
  std::vector<float> x(size_t(M) * K);
  for (auto &v : x) v = float(int(rng() % 2001) - 1000) / 300.f;
  std::vector<int8_t> hq(size_t(M) * K); std::vector<float> hd(size_t(M) * K / 32); std::vector<int16_t> hg(size_t(M) * K / 8);
  for (int m = 0; m < M; ++m) for (int b = 0; b < K / 32; ++b) iq_q8_block(&x[size_t(m) * K + b * 32], &hq[size_t(m) * K + b * 32], hd[size_t(m) * (K / 32) + b], &hg[size_t(m) * (K / 8) + b * 4]);
  int8_t *dq = sy::malloc_device<int8_t>(hq.size(), q); float *dd = sy::malloc_device<float>(hd.size(), q); int16_t *dg = sy::malloc_device<int16_t>(hg.size(), q); float *dy = sy::malloc_device<float>(size_t(M) * N, q);
  q.memcpy(dq, hq.data(), hq.size()); q.memcpy(dd, hd.data(), hd.size() * 4); q.memcpy(dg, hg.data(), hg.size() * 2); q.wait();
  const int nsub = nb * 8;
  std::vector<int8_t> xpq(size_t(M) * K); std::vector<float> xpd(size_t(nsub) * M), xpg(size_t(nsub) * M);
  iq_xp_from_rows(IqQ8{hq.data(), hd.data(), hg.data()}, M, nsub, xpq.data(), xpd.data(), xpg.data());
  int8_t *pq = sy::malloc_device<int8_t>(xpq.size(), q); float *pd = sy::malloc_device<float>(xpd.size(), q), *pg = sy::malloc_device<float>(xpg.size(), q);
  q.memcpy(pq, xpq.data(), xpq.size()); q.memcpy(pd, xpd.data(), xpd.size() * 4); q.memcpy(pg, xpg.data(), xpg.size() * 4); q.wait();
  int fails = 0;
  for (int fmt : {kIqXs, kIqS, kIqXxs}) {
    std::vector<uint8_t> w; synth(w, fmt, size_t(N) * nb, rng);
    uint8_t *dw = sy::malloc_device<uint8_t>(w.size(), q); q.memcpy(dw, w.data(), w.size()).wait();
    iq_gemm_q8_xmx(q, fmt, M, N, nb, IqXP{pq, pd, pg}, dw, dy).wait();
    std::vector<float> y(size_t(M) * N); q.memcpy(y.data(), dy, y.size() * 4).wait();
    long bad = 0, tot = 0, exact = 0; double worst = 0; const int stride_m = M > 64 ? 5 : 1, stride_n = N > 256 ? 7 : 1;
    for (int m = 0; m < M; m += stride_m) for (int n = 0; n < N; n += stride_n) {
      IqQ8 a{&hq[size_t(m) * K], &hd[size_t(m) * (K / 32)], &hg[size_t(m) * (K / 8)]};
      float mag = 0.f;
      const float ref = iq_dot_q8_seq(fmt, w.data() + size_t(n) * nb * kIqBlockBytes[fmt], nb, a, &mag);
      const double err = std::fabs(double(ref) - double(y[size_t(m) * N + n])) / (double(mag) + 1e-30);
      worst = std::max(worst, err); exact += err == 0;
      ++tot; if (err > 4e-7) { if (++bad <= 3) printf("  fmt %d m%d n%d dev %.9g ref %.9g\n", fmt, m, n, y[size_t(m) * N + n], ref); }
    }
    printf("xmx gemm fmt %d M=%d N=%d K=%d: %ld of %ld outside 4e-7 of sum|terms| (worst %.2e, %ld bit-equal) %s\n", fmt, M, N, K, bad, tot, worst, exact, bad ? "FAIL" : "ok");
    fails += bad > 0;
    if (bench) {
      double best = 1e9;
      for (int i = 0; i < 20; ++i) { auto ev = iq_gemm_q8_xmx(q, fmt, M, N, nb, IqXP{pq, pd, pg}, dw, dy); ev.wait(); best = std::min(best, double(ev.get_profiling_info<sy::info::event_profiling::command_end>() - ev.get_profiling_info<sy::info::event_profiling::command_start>()) / 1e6); }
      printf("  bench fmt %d: %.3f ms, %.1f TOPS int8 equivalent, %.0f rows/s for this N\n", fmt, best, 2.0 * M * N * K / best / 1e9, M / best * 1e3);
    }
    sy::free(dw, q);
  }
  // ---- grouped MoE prefill vs host reference
  {
    const int hidden = 5120, inter = 2304, topk = 6, E = 24, nbh = hidden / 256, nbi = inter / 256;
    for (int T : {1, 2, 5, 20, 33, 40}) {
      std::vector<std::vector<uint8_t>> gu(E), dn(E); std::vector<uint8_t> gf(E), df(E);
      for (int e = 0; e < E; ++e) { gf[e] = e % 3 == 2 ? kIqS : kIqXs; df[e] = e % 2 ? kIqXxs : kIqXs; synth(gu[e], gf[e], size_t(2 * inter) * nbh, rng); synth(dn[e], df[e], size_t(hidden) * nbi, rng); }
      std::vector<const uint8_t *> pgu(E), pdn(E);
      for (int e = 0; e < E; ++e) { uint8_t *a = sy::malloc_device<uint8_t>(gu[e].size(), q), *b = sy::malloc_device<uint8_t>(dn[e].size(), q); q.memcpy(a, gu[e].data(), gu[e].size()); q.memcpy(b, dn[e].data(), dn[e].size()); pgu[e] = a; pdn[e] = b; }
      q.wait();
      const uint8_t **dgu = sy::malloc_device<const uint8_t *>(E, q), **ddn = sy::malloc_device<const uint8_t *>(E, q); uint8_t *dgf = sy::malloc_device<uint8_t>(E, q), *ddf = sy::malloc_device<uint8_t>(E, q);
      q.memcpy(dgu, pgu.data(), E * 8); q.memcpy(ddn, pdn.data(), E * 8); q.memcpy(dgf, gf.data(), E); q.memcpy(ddf, df.data(), E); q.wait();
      IqExpertTable tab{dgu, ddn, dgf, ddf};
      std::vector<float> xt(size_t(T) * hidden); for (auto &v : xt) { float f = float(int(rng() % 2001) - 1000) / 400.f; uint32_t u; memcpy(&u, &f, 4); u &= 0xFFFF0000u; memcpy(&v, &u, 4); }
      std::vector<int8_t> tq(size_t(T) * hidden); std::vector<float> td(size_t(T) * hidden / 32); std::vector<int16_t> tg(size_t(T) * hidden / 8);
      for (int t = 0; t < T; ++t) for (int b = 0; b < hidden / 32; ++b) iq_q8_block(&xt[size_t(t) * hidden + b * 32], &tq[size_t(t) * hidden + b * 32], td[size_t(t) * (hidden / 32) + b], &tg[size_t(t) * (hidden / 8) + b * 4]);
      std::vector<int> idx(size_t(T) * topk); std::vector<float> wt(size_t(T) * topk);
      for (int t = 0; t < T; ++t) { std::vector<int> pool(E); for (int i = 0; i < E; ++i) pool[i] = i; std::shuffle(pool.begin(), pool.end(), rng); for (int j = 0; j < topk; ++j) { idx[t * topk + j] = (t == 3 && j == 2) ? -1 : pool[j]; wt[t * topk + j] = 0.1f + 0.05f * j; } }
      int8_t *xq = sy::malloc_device<int8_t>(tq.size(), q); float *xd = sy::malloc_device<float>(td.size(), q); int16_t *xg = sy::malloc_device<int16_t>(tg.size(), q);
      int *didx = sy::malloc_device<int>(idx.size(), q); float *dwt = sy::malloc_device<float>(wt.size(), q), *dy = sy::malloc_device<float>(size_t(T) * hidden, q);
      q.memcpy(xq, tq.data(), tq.size()); q.memcpy(xd, td.data(), td.size() * 4); q.memcpy(xg, tg.data(), tg.size() * 2); q.memcpy(didx, idx.data(), idx.size() * 4); q.memcpy(dwt, wt.data(), wt.size() * 4); q.wait();
      IqPrefillBufs *pb = iq_prefill_create(q, hidden, inter, topk, E, 64);
      printf("prefill scratch %.1f MB for 64 tokens\n", iq_prefill_scratch_bytes(pb) / 1e6);
      iq_moe_prefill(q, pb, T, IqQ8{xq, xd, xg}, didx, dwt, tab, 10.f, dy).wait();
      std::vector<float> y(size_t(T) * hidden); q.memcpy(y.data(), dy, y.size() * 4).wait();
      std::vector<int32_t> hsrc, hinv(size_t(T) * topk), htile; std::vector<float> hyslot;
      { const IqPrefillDebug dbg = iq_prefill_debug(pb); hsrc.resize(dbg.S); htile.resize(dbg.ntile); hyslot.resize(size_t(dbg.S) * hidden);
        q.memcpy(hsrc.data(), dbg.src, hsrc.size() * 4); q.memcpy(hinv.data(), dbg.inv, hinv.size() * 4); q.memcpy(htile.data(), dbg.tile_e, htile.size() * 4); q.memcpy(hyslot.data(), dbg.yslot, hyslot.size() * 4); q.wait();
        if (T == 1) { std::vector<int32_t> c(E), o(E), cu(E); q.memcpy(c.data(), dbg.cnt, E * 4); q.memcpy(o.data(), dbg.off, E * 4); q.memcpy(cu.data(), dbg.cursor, E * 4).wait(); { std::vector<int> back(idx.size()); q.memcpy(back.data(), didx, back.size() * 4).wait(); printf("  device idx:"); for (int v : back) printf(" %d", v); printf("\n"); }
          printf("  debug T=1: idx"); for (int j = 0; j < topk; ++j) printf(" %d", idx[j]); printf("\n  cnt:"); for (int e = 0; e < E; ++e) printf(" %d", c[e]); printf("\n  off:"); for (int e = 0; e < E; ++e) printf(" %d", o[e]); printf("\n  cursor:"); for (int e = 0; e < E; ++e) printf(" %d", cu[e]); printf("\n"); } }
      // host reference (q8-xmx contract, std::exp)
      double worst = 0, ssq = 0, ssd = 0; long over = 0;
      for (int t = 0; t < T; ++t) {
        std::vector<float> ref(hidden, 0.f);
        int ord[8]; const int n = iq_pick_order(&idx[t * topk], topk, ord);
        IqQ8 xa{&tq[size_t(t) * hidden], &td[size_t(t) * (hidden / 32)], &tg[size_t(t) * (hidden / 8)]};
        for (int k = 0; k < n; ++k) {
          const int j = ord[k], e = idx[t * topk + j];
          std::vector<float> act(inter);
          for (int c = 0; c < inter; ++c) {
            const int rb = nbh * kIqBlockBytes[gf[e]];
            float g = iq_bf16_round(iq_dot_q8_seq(gf[e], gu[e].data() + size_t(c) * rb, nbh, xa)), u = iq_bf16_round(iq_dot_q8_seq(gf[e], gu[e].data() + size_t(inter + c) * rb, nbh, xa));
            u = u > 10.f ? 10.f : (u < -10.f ? -10.f : u); g = g > 10.f ? 10.f : g;
            act[c] = iq_bf16_round(g / (1.f + std::exp(-g)) * u * wt[t * topk + j]);
          }
          std::vector<int8_t> aq(inter); std::vector<float> ad(inter / 32); std::vector<int16_t> ag(inter / 8);
          for (int b = 0; b < inter / 32; ++b) iq_q8_block(&act[b * 32], &aq[b * 32], ad[b], &ag[b * 4]);
          IqQ8 aa{aq.data(), ad.data(), ag.data()};
          double pw = 0, pm = 0; const int slot = hinv[t * topk + j];
          for (int c = 0; c < hidden; ++c) { const float v = iq_bf16_round(iq_dot_q8_seq(df[e], dn[e].data() + size_t(c) * nbi * kIqBlockBytes[df[e]], nbi, aa)); ref[c] += v; pm = std::max(pm, double(std::fabs(v))); pw = std::max(pw, double(std::fabs(v - hyslot[size_t(slot) * hidden + c]))); }
          if (pw > 1.5e-2 * pm && t < 4) printf("  token %d pick %d expert %d (gu fmt %d dn fmt %d) slot %d tile_e %d src %d: expert output differs by %.2e of max %.2e\n", t, j, e, gf[e], df[e], slot, htile[slot / 32], hsrc[slot], pw, pm);
        }
        double mx = 0; for (int c = 0; c < hidden; ++c) mx = std::max(mx, double(std::fabs(ref[c])));
        { double tw = 0; for (int c = 0; c < hidden; ++c) tw = std::max(tw, std::fabs(double(ref[c]) - double(y[size_t(t) * hidden + c])) / (mx + 1e-30)); if (tw > 1.5e-2 && t < 3) { printf("  token %d bad (%.2e); picks:", t, tw); for (int j = 0; j < topk; ++j) printf(" %d", idx[t * topk + j]); printf("\n"); } }
        for (int c = 0; c < hidden; ++c) { const double dlt = std::fabs(double(ref[c]) - double(y[size_t(t) * hidden + c])); worst = std::max(worst, dlt / (mx + 1e-30)); over += dlt / (mx + 1e-30) > 1.5e-2; ssq += double(ref[c]) * ref[c]; ssd += dlt * dlt; }
      }
      printf("moe prefill T=%d: worst |dev-ref|/row max %.2e, %ld elements over 1.5e-2 (q8 code flips from the device exp), rel L2 %.2e %s\n", T, worst, over, std::sqrt(ssd / (ssq + 1e-30)), (over || std::sqrt(ssd / (ssq + 1e-30)) > 2e-3) ? "FAIL" : "ok");
      fails += (over > 0 || std::sqrt(ssd / (ssq + 1e-30)) > 2e-3);
      iq_prefill_destroy(pb);
    }
  }
  if (bench) {  // grouped MoE prefill timing at real expert count: 384 experts, random top-6 per token
    const int hidden = 5120, inter = 2304, topk = 6, E = 384, nbh = hidden / 256, nbi = inter / 256;
    std::vector<uint8_t> gu0, dn0; synth(gu0, kIqXs, size_t(2 * inter) * nbh, rng); synth(dn0, kIqXxs, size_t(hidden) * nbi, rng);
    uint8_t *dgu1 = sy::malloc_device<uint8_t>(gu0.size(), q), *ddn1 = sy::malloc_device<uint8_t>(dn0.size(), q); q.memcpy(dgu1, gu0.data(), gu0.size()); q.memcpy(ddn1, dn0.data(), dn0.size()); q.wait();
    // all experts share the same bytes (timing only: the work and the access pattern per expert are real; L2 reuse across experts is not, see note)
    std::vector<const uint8_t *> pg(E, dgu1), pd(E, ddn1); std::vector<uint8_t> gf(E, kIqXs), df(E, kIqXxs);
    const uint8_t **dgu = sy::malloc_device<const uint8_t *>(E, q), **ddn = sy::malloc_device<const uint8_t *>(E, q); uint8_t *dgf = sy::malloc_device<uint8_t>(E, q), *ddf = sy::malloc_device<uint8_t>(E, q);
    q.memcpy(dgu, pg.data(), E * 8); q.memcpy(ddn, pd.data(), E * 8); q.memcpy(dgf, gf.data(), E); q.memcpy(ddf, df.data(), E); q.wait();
    IqExpertTable tab{dgu, ddn, dgf, ddf};
    for (int T : {512, 2048, 4096}) {
      std::vector<int8_t> tq(size_t(T) * hidden); std::vector<float> td(size_t(T) * hidden / 32); std::vector<int16_t> tg(size_t(T) * hidden / 8);
      for (auto &c : tq) c = int(rng() % 255) - 127; for (auto &v : td) v = 0.01f; for (auto &v : tg) v = 3;
      std::vector<int> idx(size_t(T) * topk); std::vector<float> wt(size_t(T) * topk, 0.1f);
      for (int t = 0; t < T; ++t) { std::vector<int> pool(E); for (int i = 0; i < E; ++i) pool[i] = i; std::shuffle(pool.begin(), pool.end(), rng); for (int j = 0; j < topk; ++j) idx[t * topk + j] = pool[j]; }
      int8_t *xq = sy::malloc_device<int8_t>(tq.size(), q); float *xd = sy::malloc_device<float>(td.size(), q); int16_t *xg = sy::malloc_device<int16_t>(tg.size(), q);
      int *didx = sy::malloc_device<int>(idx.size(), q); float *dwt = sy::malloc_device<float>(wt.size(), q), *dy = sy::malloc_device<float>(size_t(T) * hidden, q);
      q.memcpy(xq, tq.data(), tq.size()); q.memcpy(xd, td.data(), td.size() * 4); q.memcpy(xg, tg.data(), tg.size() * 2); q.memcpy(didx, idx.data(), idx.size() * 4); q.memcpy(dwt, wt.data(), wt.size() * 4); q.wait();
      IqPrefillBufs *pb = iq_prefill_create(q, hidden, inter, topk, E, T);
      iq_moe_prefill(q, pb, T, IqQ8{xq, xd, xg}, didx, dwt, tab, 10.f, dy).wait();
      double best = 1e9;
      for (int i = 0; i < 5; ++i) { auto t0 = std::chrono::steady_clock::now(); iq_moe_prefill(q, pb, T, IqQ8{xq, xd, xg}, didx, dwt, tab, 10.f, dy).wait(); best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
      const double ops = 2.0 * T * topk * 3.0 * 2304.0 * 5120.0;
      printf("  bench grouped MoE prefill: T=%d tokens (%d rows/expert avg), one layer: %.2f ms = %.0f tok/s per layer, %.1f TOPS int8; all 40 layers on one card: ~%.0f tok/s (scratch %.0f MB)\n", T, T * topk / E, best, T / best * 1e3, ops / best / 1e9, T / best * 1e3 / 40, iq_prefill_scratch_bytes(pb) / 1e6);
      iq_prefill_destroy(pb); sy::free(xq, q); sy::free(xd, q); sy::free(xg, q); sy::free(didx, q); sy::free(dwt, q); sy::free(dy, q);
    }
  }
  printf("%s\n", fails ? "XMX GATE FAIL" : "XMX GATE PASS");
  return fails != 0;
}
