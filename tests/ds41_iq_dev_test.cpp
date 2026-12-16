// ds41 IQ kernels device gate + microbenchmark (one card: set ZE_AFFINITY_MASK). Bit-exact vs the host reference (iqk_body.hpp).
//   iq_dev_test vectors.bin            gemv (plain + rows kernel) on the library vectors, all 4 formats; synthetic-expert MoE gate_up+down at R = 1,2,4,16
//   iq_dev_test vectors.bin --bench    adds timings (decode and verify windows, plain vs rows kernel)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include "ds41/iqk.hpp"
using namespace xenithium::kernels::ds41;
namespace sy = sycl;

static int g_fail = 0;
static void check(bool ok, const char *what) { if (!ok) { ++g_fail; printf("FAIL %s\n", what); } }

static void synth_blocks(std::vector<uint8_t> &b, int fmt, size_t nblocks, std::mt19937_64 &rng) {
  const int bb = kIqBlockBytes[fmt];
  b.resize(nblocks * bb);
  for (auto &c : b) c = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < nblocks; ++i) {
    uint8_t *p = &b[i * bb];
    const uint16_t d = 0x2800 + static_cast<uint16_t>(rng() % 0x200);  // fp16 ~ 0.03 .. 0.09
    if (fmt == kIqM) {  // d packed in the top nibbles of the four scale words (bytes 48..55)
      p[49] = (p[49] & 0x0f) | ((d & 0xf) << 4); p[51] = (p[51] & 0x0f) | (((d >> 4) & 0xf) << 4);
      p[53] = (p[53] & 0x0f) | (((d >> 8) & 0xf) << 4); p[55] = (p[55] & 0x0f) | (((d >> 12) & 0xf) << 4);
    } else { p[0] = d & 255; p[1] = d >> 8; }
  }
}

int main(int argc, char **argv) {
  const bool bench = argc > 2 && !strcmp(argv[2], "--bench");
  sy::queue q{sy::gpu_selector_v, sy::property_list{sy::property::queue::enable_profiling{}, sy::property::queue::in_order{}}};
  printf("device: %s\n", q.get_device().get_info<sy::info::device::name>().c_str());
  std::mt19937_64 rng(7);
  // ---- 1. gemv on library vectors
  if (argc > 1 && strcmp(argv[1], "-")) {
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    char mg[8]; uint32_t nf, N, K;
    if (fread(mg, 1, 8, f) != 8 || fread(&nf, 4, 1, f) != 1 || fread(&N, 4, 1, f) != 1 || fread(&K, 4, 1, f) != 1) return 2;
    const int nb = K / 256;
    std::vector<std::vector<uint8_t>> raw(nf);
    for (uint32_t i = 0; i < nf; ++i) {
      uint32_t id; if (fread(&id, 4, 1, f) != 1) return 2;
      raw[i].resize(size_t(N) * nb * kIqBlockBytes[i]); std::vector<float> rec(size_t(N) * K);
      if (fread(raw[i].data(), 1, raw[i].size(), f) != raw[i].size() || fread(rec.data(), 4, rec.size(), f) != rec.size()) return 2;
    }
    std::vector<float> x(16 * size_t(K));
    if (fread(x.data(), 4, x.size(), f) != x.size()) return 2;
    fclose(f);
    float *dx = sy::malloc_device<float>(x.size(), q), *dy = sy::malloc_device<float>(16 * size_t(N), q);
    q.memcpy(dx, x.data(), x.size() * 4).wait();
    for (uint32_t fm = 0; fm < nf; ++fm) {
      uint8_t *dw = sy::malloc_device<uint8_t>(raw[fm].size(), q);
      q.memcpy(dw, raw[fm].data(), raw[fm].size()).wait();
      for (int R : {1, 2, 3, 5, 16})
        for (int rowsk = 0; rowsk < 2; ++rowsk) {
          iq_gemv<float>(q, fm, N, nb, R, dx, dw, dy, rowsk).wait();
          std::vector<float> y(size_t(R) * N);
          q.memcpy(y.data(), dy, y.size() * 4).wait();
          long bad = 0;
          for (int r = 0; r < R; ++r)
            for (uint32_t n = 0; n < N; ++n) {
              const float ref = iq_row_dot_ref(fm, raw[fm].data() + size_t(n) * nb * kIqBlockBytes[fm], nb, &x[size_t(r) * K]);
              if (memcmp(&ref, &y[size_t(r) * N + n], 4)) ++bad;
            }
          char w[96]; snprintf(w, sizeof w, "gemv fmt %u R %d rows_kernel %d: %ld mismatches", fm, R, rowsk, bad);
          check(bad == 0, w);
        }
      {  // q8 path: quantise on the device, compare dot bits with the host q8 reference
        int8_t *dq = sy::malloc_device<int8_t>(16 * size_t(K), q); float *dd = sy::malloc_device<float>(16 * size_t(K / 32), q); int16_t *dg = sy::malloc_device<int16_t>(16 * size_t(K / 8), q);
        iq_quant_rows<float>(q, 16, K, dx, IqQ8Buf{dq, dd, dg}).wait();
        std::vector<int8_t> hq(16 * size_t(K)); std::vector<float> hd(16 * size_t(K / 32)); std::vector<int16_t> hg(16 * size_t(K / 8));
        q.memcpy(hq.data(), dq, hq.size()).wait(); q.memcpy(hd.data(), dd, hd.size() * 4).wait(); q.memcpy(hg.data(), dg, hg.size() * 2).wait();
        long badq = 0;
        for (int r = 0; r < 16; ++r) for (uint32_t b = 0; b < K / 32; ++b) {
          int8_t eq[32]; float ed; int16_t eg[4]; iq_q8_block(&x[size_t(r) * K + b * 32], eq, ed, eg);
          badq += memcmp(eq, &hq[size_t(r) * K + b * 32], 32) != 0 || memcmp(&ed, &hd[size_t(r) * (K / 32) + b], 4) != 0 || memcmp(eg, &hg[size_t(r) * (K / 8) + b * 4], 8) != 0;
        }
        check(badq == 0, "q8 quantiser device == host");
        IqQ8 dxq{dq, dd, dg};
        for (int R : {1, 2, 3, 5, 16})
          for (int rowsk = 0; rowsk < 2; ++rowsk) {
            iq_gemv_q8(q, fm, N, nb, R, dxq, dw, dy, rowsk).wait();
            std::vector<float> y(size_t(R) * N); q.memcpy(y.data(), dy, y.size() * 4).wait();
            long bad = 0;
            for (int r = 0; r < R; ++r) {
              IqQ8 hx{&hq[size_t(r) * K], &hd[size_t(r) * (K / 32)], &hg[size_t(r) * (K / 8)]};
              for (uint32_t n = 0; n < N; ++n) { const float ref = iq_row_dot_q8_ref(fm, raw[fm].data() + size_t(n) * nb * kIqBlockBytes[fm], nb, hx); if (memcmp(&ref, &y[size_t(r) * N + n], 4)) ++bad; }
            }
            char w2[96]; snprintf(w2, sizeof w2, "gemv_q8 fmt %u R %d rows_kernel %d: %ld mismatches", fm, R, rowsk, bad);
            check(bad == 0, w2);
          }
        sy::free(dq, q); sy::free(dd, q); sy::free(dg, q);
      }
      sy::free(dw, q);
    }
    printf("gemv on library vectors: %s\n", g_fail ? "FAIL" : "PASS (4 formats x R{1,2,3,5,16} x plain/rows, bit-exact)");
  }
  // ---- 2. synthetic-expert MoE (real shapes), gate_up + down vs host reference
  const int hidden = 5120, inter = 2304, topk = 6, E = 24, nbh = hidden / 256, nbi = inter / 256;
  struct Pair { int gfmt, dfmt; };
  std::vector<std::vector<uint8_t>> gu(E), dn(E);
  std::vector<uint8_t> gufmt(E), dnfmt(E);
  for (int e = 0; e < E; ++e) {
    gufmt[e] = e % 3 == 2 ? kIqS : kIqXs;  // gate/up share a format; mostly the recipe's IQ1_XS
    dnfmt[e] = e % 4 == 1 ? kIqM : (e % 2 ? kIqXxs : kIqXs);
    synth_blocks(gu[e], gufmt[e], size_t(2 * inter) * nbh, rng);
    synth_blocks(dn[e], dnfmt[e], size_t(hidden) * nbi, rng);
  }
  std::vector<const uint8_t *> hgu(E), hdn(E);
  for (int e = 0; e < E; ++e) {
    uint8_t *a = sy::malloc_device<uint8_t>(gu[e].size(), q), *b = sy::malloc_device<uint8_t>(dn[e].size(), q);
    q.memcpy(a, gu[e].data(), gu[e].size()); q.memcpy(b, dn[e].data(), dn[e].size()); hgu[e] = a; hdn[e] = b;
  }
  q.wait();
  const uint8_t **dgu = sy::malloc_device<const uint8_t *>(E, q), **ddn = sy::malloc_device<const uint8_t *>(E, q);
  uint8_t *dgf = sy::malloc_device<uint8_t>(E, q), *ddf = sy::malloc_device<uint8_t>(E, q);
  q.memcpy(dgu, hgu.data(), E * 8); q.memcpy(ddn, hdn.data(), E * 8); q.memcpy(dgf, gufmt.data(), E); q.memcpy(ddf, dnfmt.data(), E); q.wait();
  IqExpertTable tab{dgu, ddn, dgf, ddf};
  IqMoeShape shape;
  for (int R : {1, 2, 4, 16}) {
    std::vector<float> hx(size_t(R) * hidden), hw(size_t(R) * topk);
    std::vector<int> hidx(size_t(R) * topk);
    for (auto &v : hx) { float f = float(int(rng() % 2001) - 1000) / 400.f; uint32_t u; memcpy(&u, &f, 4); u &= 0xFFFF0000u; memcpy(&v, &u, 4); }
    for (int r = 0; r < R; ++r) {
      std::vector<int> pool(E); for (int i = 0; i < E; ++i) pool[i] = i;
      std::shuffle(pool.begin(), pool.end(), rng);
      for (int j = 0; j < topk; ++j) { hidx[r * topk + j] = (r == 1 && j == 5) ? -1 : pool[j]; hw[r * topk + j] = 0.1f + 0.05f * j; }
    }
    float *dx = sy::malloc_device<float>(hx.size(), q), *dw = sy::malloc_device<float>(hw.size(), q), *dact = sy::malloc_device<float>(size_t(R) * topk * inter, q), *dy = sy::malloc_device<float>(size_t(R) * hidden, q);
    int *didx = sy::malloc_device<int>(hidx.size(), q);
    q.memcpy(dx, hx.data(), hx.size() * 4); q.memcpy(dw, hw.data(), hw.size() * 4); q.memcpy(didx, hidx.data(), hidx.size() * 4); q.wait();
    iq_moe_gate_up<float>(q, shape, R, dx, didx, dw, tab, dact);
    iq_moe_down(q, shape, R, didx, tab, dact, dy).wait();
    std::vector<float> act(size_t(R) * topk * inter), y(size_t(R) * hidden);
    q.memcpy(act.data(), dact, act.size() * 4); q.memcpy(y.data(), dy, y.size() * 4); q.wait();
    long bad_act = 0, bad_y = 0;
    std::vector<float> ract(size_t(R) * topk * inter, 0.f);
    for (int rj = 0; rj < R * topk; ++rj) {
      const int e = hidx[rj], r = rj / topk;
      if (e < 0) continue;
      const int bbg = nbh * kIqBlockBytes[gufmt[e]];
      for (int c = 0; c < inter; ++c) {
        const float g = iq_row_dot_ref(gufmt[e], gu[e].data() + size_t(c) * bbg, nbh, &hx[size_t(r) * hidden]);
        const float u = iq_row_dot_ref(gufmt[e], gu[e].data() + size_t(inter + c) * bbg, nbh, &hx[size_t(r) * hidden]);
        float gg = iq_bf16_round(g), uu = iq_bf16_round(u);
        uu = uu > shape.limit ? shape.limit : (uu < -shape.limit ? -shape.limit : uu); gg = gg > shape.limit ? shape.limit : gg;
        const float v = gg / (1.f + std::exp(-gg)) * uu * hw[rj];
        ract[size_t(rj) * inter + c] = iq_bf16_round(v);
      }
    }
    for (size_t i = 0; i < act.size(); ++i) if (memcmp(&act[i], &ract[i], 4)) ++bad_act;
    for (int r = 0; r < R; ++r) {
      int ord[8]; const int n = iq_pick_order(&hidx[r * topk], topk, ord);
      for (int c = 0; c < hidden; c += (R > 2 ? 37 : 1)) {  // full columns for small R, strided for large
        float a = 0.f;
        for (int i = 0; i < n; ++i) {
          const int j = ord[i], e = hidx[r * topk + j];
          a += iq_bf16_round(iq_row_dot_ref(dnfmt[e], dn[e].data() + size_t(c) * nbi * kIqBlockBytes[dnfmt[e]], nbi, &ract[(size_t(r) * topk + j) * inter]));
        }
        if (memcmp(&a, &y[size_t(r) * hidden + c], 4)) {
          if (++bad_y <= 4) {
            printf("  mismatch r%d c%d dev %.9g ref %.9g picks:", r, c, y[size_t(r) * hidden + c], a);
            for (int j = 0; j < topk; ++j) printf(" e%d/f%d", hidx[r * topk + j], hidx[r * topk + j] >= 0 ? int(dnfmt[hidx[r * topk + j]]) : -1);
            printf("\n");
          }
        }
      }
    }
    char w[96]; snprintf(w, sizeof w, "moe R %d: gate_up %ld act mismatches, down %ld y mismatches", R, bad_act, bad_y);
    printf("%s%s\n", w, bad_act + bad_y ? "  FAIL" : "  ok"); check(bad_act + bad_y == 0, w);
    {  // q8 MoE vs host q8 reference
      int8_t *xq = sy::malloc_device<int8_t>(size_t(R) * hidden, q); float *xd = sy::malloc_device<float>(size_t(R) * hidden / 32, q); int16_t *xg = sy::malloc_device<int16_t>(size_t(R) * hidden / 8, q);
      const size_t arows = size_t(R) * topk;
      int8_t *aq = sy::malloc_device<int8_t>(arows * inter, q); float *ad = sy::malloc_device<float>(arows * inter / 32, q); int16_t *ag = sy::malloc_device<int16_t>(arows * inter / 8, q);
      iq_quant_rows<float>(q, R, hidden, dx, IqQ8Buf{xq, xd, xg});
      iq_moe_gate_up_q8(q, shape, R, IqQ8{xq, xd, xg}, didx, dw, tab, IqQ8Buf{aq, ad, ag});
      iq_moe_down_q8(q, shape, R, didx, tab, IqQ8{aq, ad, ag}, dy).wait();
      std::vector<int8_t> haq(arows * inter); std::vector<float> had(arows * inter / 32); std::vector<int16_t> hag(arows * inter / 8), hxg(size_t(R) * hidden / 8);
      std::vector<float> yq(size_t(R) * hidden);
      q.memcpy(haq.data(), aq, haq.size()); q.memcpy(had.data(), ad, had.size() * 4); q.memcpy(hag.data(), ag, hag.size() * 2); q.memcpy(yq.data(), dy, yq.size() * 4); q.wait();
      std::vector<int8_t> hxq(size_t(R) * hidden); std::vector<float> hxd(size_t(R) * hidden / 32);
      for (int r = 0; r < R; ++r) for (int b = 0; b < hidden / 32; ++b) iq_q8_block(&hx[size_t(r) * hidden + b * 32], &hxq[size_t(r) * hidden + b * 32], hxd[size_t(r) * (hidden / 32) + b], &hxg[size_t(r) * (hidden / 8) + b * 4]);
      long bad_a = 0, bad_o = 0;
      std::vector<int8_t> raq(arows * inter); std::vector<float> rad(arows * inter / 32); std::vector<int16_t> rag(arows * inter / 8);
      for (size_t rj = 0; rj < arows; ++rj) {
        const int e = hidx[rj], r = int(rj) / topk;
        float actv[2304];
        for (int c = 0; c < inter; ++c) {
          actv[c] = 0.f;
          if (e < 0) continue;
          const int bbg = nbh * kIqBlockBytes[gufmt[e]];
          IqQ8 a{&hxq[size_t(r) * hidden], &hxd[size_t(r) * (hidden / 32)], &hxg[size_t(r) * (hidden / 8)]};
          const float g = iq_row_dot_q8_ref(gufmt[e], gu[e].data() + size_t(c) * bbg, nbh, a), u = iq_row_dot_q8_ref(gufmt[e], gu[e].data() + size_t(inter + c) * bbg, nbh, a);
          float gg = iq_bf16_round(g), uu = iq_bf16_round(u);
          uu = uu > shape.limit ? shape.limit : (uu < -shape.limit ? -shape.limit : uu); gg = gg > shape.limit ? shape.limit : gg;
          actv[c] = iq_bf16_round(gg / (1.f + std::exp(-gg)) * uu * hw[rj]);
        }
        for (int b = 0; b < inter / 32; ++b) iq_q8_block(&actv[b * 32], &raq[rj * inter + b * 32], rad[rj * (inter / 32) + b], &rag[rj * (inter / 8) + b * 4]);
      }
      bad_a = memcmp(raq.data(), haq.data(), raq.size()) != 0;
      for (size_t i = 0; i < rad.size(); ++i) bad_a += memcmp(&rad[i], &had[i], 4) != 0;
      for (int r = 0; r < R; ++r) {
        int ord[8]; const int n = iq_pick_order(&hidx[r * topk], topk, ord);
        for (int c = 0; c < hidden; c += (R > 2 ? 37 : 1)) {
          float a = 0.f;
          for (int i = 0; i < n; ++i) {
            const int j = ord[i], e = hidx[r * topk + j]; const size_t rj = size_t(r) * topk + j;
            IqQ8 aa{&raq[rj * inter], &rad[rj * (inter / 32)], &rag[rj * (inter / 8)]};
            a += iq_bf16_round(iq_row_dot_q8_ref(dnfmt[e], dn[e].data() + size_t(c) * nbi * kIqBlockBytes[dnfmt[e]], nbi, aa));
          }
          bad_o += memcmp(&a, &yq[size_t(r) * hidden + c], 4) != 0;
        }
      }
      char w[110]; snprintf(w, sizeof w, "moe_q8 R %d: act blocks %s, down %ld y mismatches", R, bad_a ? "MISMATCH" : "equal", bad_o);
      printf("%s%s\n", w, bad_a + bad_o ? "  FAIL" : "  ok"); check(bad_a + bad_o == 0, w);
      if (bench) {
        auto tm = [&](auto fn) { fn().wait(); double best = 1e9; for (int it = 0; it < 20; ++it) { auto ev = fn(); ev.wait(); best = std::min(best, double(ev.template get_profiling_info<sy::info::event_profiling::command_end>() - ev.template get_profiling_info<sy::info::event_profiling::command_start>()) / 1e6); } return best; };
        const double g = tm([&] { return iq_moe_gate_up_q8(q, shape, R, IqQ8{xq, xd, xg}, didx, dw, tab, IqQ8Buf{aq, ad, ag}); });
        const double d = tm([&] { return iq_moe_down_q8(q, shape, R, didx, tab, IqQ8{aq, ad, ag}, dy); });
        printf("  bench moe_q8 R=%d: gate_up %.3f ms, down %.3f ms, per layer %.3f ms\n", R, g, d, g + d);
      }
      sy::free(xq, q); sy::free(xd, q); sy::free(xg, q); sy::free(aq, q); sy::free(ad, q); sy::free(ag, q);
    }
    if (bench) {
      auto tm = [&](auto fn) {
        fn().wait();
        double best = 1e9;
        for (int it = 0; it < 20; ++it) { auto ev = fn(); ev.wait(); best = std::min(best, double(ev.template get_profiling_info<sy::info::event_profiling::command_end>() - ev.template get_profiling_info<sy::info::event_profiling::command_start>()) / 1e6); }
        return best;
      };
      const double g = tm([&] { return iq_moe_gate_up<float>(q, shape, R, dx, didx, dw, tab, dact); });
      const double d = tm([&] { return iq_moe_down(q, shape, R, didx, tab, dact, dy); });
      printf("  bench moe R=%d: gate_up %.3f ms, down %.3f ms, per layer %.3f ms\n", R, g, d, g + d);
    }
    sy::free(dx, q); sy::free(dw, q); sy::free(dact, q); sy::free(dy, q); sy::free(didx, q);
  }
  if (bench) {  // gemv: plain (R launches) vs rows kernel, real gate matrix shape, per format
    const int N = 4608, nb = nbh, K = nb * 256;
    std::vector<float> hx(16 * size_t(K), 0.5f);
    float *dx = sy::malloc_device<float>(hx.size(), q), *dy = sy::malloc_device<float>(16 * size_t(N), q);
    q.memcpy(dx, hx.data(), hx.size() * 4).wait();
    for (int fm = 0; fm < 4; ++fm) {
      std::vector<uint8_t> w; synth_blocks(w, fm, size_t(N) * nb, rng);
      uint8_t *dw = sy::malloc_device<uint8_t>(w.size(), q); q.memcpy(dw, w.data(), w.size()).wait();
      for (int R : {1, 2, 4, 8, 16})
        for (int rowsk = 0; rowsk < 2; ++rowsk) {
          if (R == 1 && rowsk) continue;
          iq_gemv<float>(q, fm, N, nb, R, dx, dw, dy, rowsk).wait();
          auto t0 = std::chrono::steady_clock::now();
          for (int it = 0; it < 30; ++it) iq_gemv<float>(q, fm, N, nb, R, dx, dw, dy, rowsk);
          q.wait();
          const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 30;
          printf("  gemv fmt %d N=%d K=%d R=%2d %-5s %.3f ms  (weights %.1f MB -> %.0f GB/s per pass)\n", fm, N, K, R, rowsk ? "rows" : "plain", ms, w.size() / 1e6, w.size() / 1e6 / ms * (rowsk ? 1 : 1) );
        }
      {  // q8 gemv timings
        int8_t *dq = sy::malloc_device<int8_t>(16 * size_t(K), q); float *dd = sy::malloc_device<float>(16 * size_t(K / 32), q); int16_t *dg = sy::malloc_device<int16_t>(16 * size_t(K / 8), q);
        iq_quant_rows<float>(q, 16, K, dx, IqQ8Buf{dq, dd, dg}).wait();
        for (int R : {1, 2, 4, 8, 16})
          for (int rowsk = 0; rowsk < 2; ++rowsk) {
            if (R == 1 && rowsk) continue;
            iq_gemv_q8(q, fm, N, nb, R, IqQ8{dq, dd, dg}, dw, dy, rowsk).wait();
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 30; ++it) iq_gemv_q8(q, fm, N, nb, R, IqQ8{dq, dd, dg}, dw, dy, rowsk);
            q.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 30;
            printf("  gemv_q8 fmt %d N=%d K=%d R=%2d %-5s %.3f ms  (weights %.1f MB, %.0f GB/s of weight bytes read once)\n", fm, N, K, R, rowsk ? "rows" : "plain", ms, w.size() / 1e6, w.size() / 1e6 / ms);
          }
        sy::free(dq, q); sy::free(dd, q); sy::free(dg, q);
      }
      sy::free(dw, q);
    }
  }
  printf("%s\n", g_fail ? "DEVICE GATE FAIL" : "DEVICE GATE PASS");
  return g_fail != 0;
}
