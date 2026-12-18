// Xenithium · ds41 c840: ONE-CARD microbenchmark + bit-identity gate for the dense trunk XMX GEMMs at the TP4 prompt-chunk shapes.
// The five families the trunk phases call on XMX (src/arch/ds41/forward.cpp): wq_a, wq_b, wkv (plain fp8), wo_a (grouped fp8, wo_tile layout), wo_b (fp8,
// wo_tile layout, f32 rounded output). Real per-card TP4 slice shapes; synthetic e4m3 weights with the checkpoint's real e8m0 scale range (113..121) and
// synthetic bf16 activations (the c691 / c727 card gates' method: the timing is the same for any values of the same shape and layout).
// Every candidate tile (row tile 32 / 64 / 96, column tile 1 / 2 / 4, k batch 16 / 32) must produce the output of the c691 baseline kernel (32 rows x 16
// columns, k batch 16) BIT FOR BIT: every output row keeps its own DPAS chain and the k order is unchanged, so a mismatch is a kernel bug.
// usage: ds41_trunk_xmx_bench [--rows 512,1024] [--reps 8] [--bursts 3]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "ds41/trunk_xmx.hpp"
#include "ds41/trunk_xmx_layout.hpp"

using namespace xenithium::kernels::ds41;

namespace {
std::mt19937_64 rng(0xc840);
void synth_w(std::vector<uint8_t> &w, std::vector<uint8_t> &s, int n, int k) {
  w.resize(static_cast<size_t>(n) * k);
  s.resize(static_cast<size_t>(n) * k / 1024 + 64);
  for (auto &b : w) {
    uint8_t c = static_cast<uint8_t>(rng() & 0xff);
    if (c == 0x7f || c == 0xff) c = 0x7e;  // not NaN codes
    b = c;
  }
  for (auto &b : s) b = static_cast<uint8_t>(113 + (rng() % 9));
}
void synth_x(std::vector<uint16_t> &x, size_t n) {
  x.resize(n);
  std::normal_distribution<float> d(0.f, 1.0f);
  for (size_t i = 0; i < n; ++i) {
    float f = d(rng);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    x[i] = static_cast<uint16_t>(u >> 16);
  }
}

struct Variant {
  const char *name;
  int mb, nc, ku;  // 0 / 0 / 0 = auto (the production default)
};
// the c840 candidate set: baseline c691 (32 x 16, k batch 16), k batch 32, row tiles 64 / 96, column tile 2 / 4, and the auto default
const Variant kVar[] = {{"base32x16k16", 32, 1, 1}, {"32x16k32", 32, 1, 2}, {"64x16k32", 64, 1, 2}, {"96x16k32", 96, 1, 2},
                        {"32x32k32", 32, 2, 2},   {"16x64k16", 16, 4, 1}, {"auto", 0, 0, 0}, {"base_again", 32, 1, 1}};

struct Case {
  const char *name;
  int groups, ng, kg;  // out [rows][groups*ng], w [groups*ng][kg], x [rows][groups*kg]
  int kind;            // 0 = bf16 bits out, 2 = f32 out rounded to bf16 (wo_b)
  bool tiled;
};
// the TP4 per-card prompt shapes (rank 0 slice; q_lora_slice 320, q_dim_slice 8192, wkv_slice 128, o_group_slice 2 x o_lora 1024, wo_b_slice 1280)
const Case kCase[] = {{"wq_a 320x5120", 1, 320, 5120, 0, false}, {"wq_b 8192x1280", 1, 8192, 1280, 0, false},
                      {"wkv 128x5120", 1, 128, 5120, 0, false}, {"wo_a 2x1024x4096", 2, 1024, 4096, 0, true},
                      {"wo_b 1280x8192", 1, 1280, 8192, 2, true}};
}  // namespace

int main(int argc, char **argv) {
  std::vector<int> rows{512, 1024};
  int reps = 8, bursts = 3;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--rows") {
      rows.clear();
      std::string s = argv[i + 1];
      size_t p = 0;
      while (p < s.size()) {
        size_t c = s.find(',', p);
        if (c == std::string::npos) c = s.size();
        rows.push_back(std::atoi(s.substr(p, c - p).c_str()));
        p = c + 1;
      }
    } else if (a == "--reps") reps = std::atoi(argv[i + 1]);
    else if (a == "--bursts") bursts = std::atoi(argv[i + 1]);
  }
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  int fails = 0;
  for (const Case &cs : kCase) {
    const int n = cs.groups * cs.ng, k = cs.kg;
    std::vector<uint8_t> w, ws;
    synth_w(w, ws, n, k);
    uint8_t *dw = sycl::malloc_device<uint8_t>(w.size(), q), *ds = sycl::malloc_device<uint8_t>(ws.size(), q);
    q.memcpy(dw, w.data(), w.size());
    q.memcpy(ds, ws.data(), ws.size());
    for (const int R : rows) {
      std::vector<uint16_t> x;
      synth_x(x, static_cast<size_t>(R) * cs.groups * k);
      uint16_t *dx = sycl::malloc_device<uint16_t>(x.size(), q);
      q.memcpy(dx, x.data(), x.size() * 2);
      const size_t outn = static_cast<size_t>(R) * n;
      const size_t outb = outn * (cs.kind == 0 ? 2 : 4);
      std::vector<uint8_t> h0(outb), h1(outb);
      void *d0 = sycl::malloc_device(outb, q), *d1 = sycl::malloc_device(outb, q);
      auto call = [&](const Variant &v, void *out) {
        trunk_xmx_set_tile(v.mb, v.nc, v.ku);
        if (cs.groups == 1 && cs.kind == 0 && !cs.tiled) return fp8_gemm_xmx_u16(q, dx, dw, ds, R, n, k, static_cast<uint16_t *>(out));
        if (cs.groups == 1 && cs.kind == 2 && cs.tiled) return fp8_gemm_xmx_f32_tiled(q, dx, dw, ds, R, n, k, static_cast<float *>(out), true);
        if (cs.groups == 1 && cs.kind == 0 && cs.tiled) return fp8_gemm_xmx_u16(q, dx, dw, ds, R, n, k, static_cast<uint16_t *>(out));
        if (cs.groups > 1 && cs.kind == 0 && cs.tiled) return fp8_gemm_grouped_xmx_tiled(q, dx, dw, ds, R, cs.groups, k, cs.ng, static_cast<uint16_t *>(out));
        if (cs.groups > 1 && cs.kind == 0) return fp8_gemm_grouped_xmx(q, dx, dw, ds, R, cs.groups, k, cs.ng, static_cast<uint16_t *>(out));
        if (cs.groups == 1 && cs.kind == 2 && !cs.tiled) return fp8_gemm_xmx_f32(q, dx, dw, ds, R, n, k, static_cast<float *>(out), true);
        return fp8_gemm_xmx_u16(q, dx, dw, ds, R, n, k, static_cast<uint16_t *>(out));
      };
      // baseline: the c691 kernel; every candidate must equal it bit for bit
      call(kVar[0], d0);
      q.wait();
      q.memcpy(h0.data(), d0, outb).wait();
      const double flops = 2.0 * R * cs.groups * cs.ng * cs.kg;
      // warm-up so the clocks are up before any time is taken (the baseline runs first in the list and is timed again at the end as base_again)
      for (int i = 0; i < 30; ++i) call(kVar[0], d0);
      q.wait();
      // the tail cases: 513 rows (64/96-row tiles leave a partial last tile) and 65 rows, identity only
      for (const int Rt : {R, 513, 65}) {
        if (Rt != R) {
          std::vector<uint16_t> xt;
          synth_x(xt, static_cast<size_t>(Rt) * cs.groups * k);
          uint16_t *dxt = sycl::malloc_device<uint16_t>(xt.size(), q);
          q.memcpy(dxt, xt.data(), xt.size() * 2).wait();
          const size_t otb = static_cast<size_t>(Rt) * n * (cs.kind == 0 ? 2 : 4);
          void *t0 = sycl::malloc_device(otb, q), *t1 = sycl::malloc_device(otb, q);
          std::vector<uint8_t> a(otb), b(otb);
          auto callt = [&](const Variant &v, void *out) {
            trunk_xmx_set_tile(v.mb, v.nc, v.ku);
            if (cs.groups == 1 && cs.kind == 0 && !cs.tiled) return fp8_gemm_xmx_u16(q, dxt, dw, ds, Rt, n, k, static_cast<uint16_t *>(out));
            if (cs.groups == 1 && cs.kind == 2 && cs.tiled) return fp8_gemm_xmx_f32_tiled(q, dxt, dw, ds, Rt, n, k, static_cast<float *>(out), true);
            if (cs.groups > 1 && cs.kind == 0 && cs.tiled) return fp8_gemm_grouped_xmx_tiled(q, dxt, dw, ds, Rt, cs.groups, k, cs.ng, static_cast<uint16_t *>(out));
            if (cs.groups > 1 && cs.kind == 0) return fp8_gemm_grouped_xmx(q, dxt, dw, ds, Rt, cs.groups, k, cs.ng, static_cast<uint16_t *>(out));
            return fp8_gemm_xmx_u16(q, dxt, dw, ds, Rt, n, k, static_cast<uint16_t *>(out));
          };
          callt(kVar[0], t0);
          q.wait();
          q.memcpy(a.data(), t0, otb).wait();
          for (const Variant &v : kVar) {
            if (v.mb == 0) continue;
            callt(v, t1);
            q.wait();
            q.memcpy(b.data(), t1, otb).wait();
            const bool same = std::memcmp(a.data(), b.data(), otb) == 0;
            if (!same) {
              size_t first = otb;
              for (size_t i = 0; i < otb; ++i)
                if (a[i] != b[i]) {
                  first = i;
                  break;
                }
              std::printf("IDENT rows=%d %-16s %-14s MISMATCH first byte %zu of %zu\n", Rt, cs.name, v.name, first, otb);
              ++fails;
            }
          }
          sycl::free(dxt, q);
          sycl::free(t0, q);
          sycl::free(t1, q);
          continue;
        }
        for (const Variant &v : kVar) {
          call(v, d1);
          q.wait();
          q.memcpy(h1.data(), d1, outb).wait();
          const bool same = std::memcmp(h0.data(), h1.data(), outb) == 0;
          if (!same) {
            size_t first = outb;
            for (size_t i = 0; i < outb; ++i)
              if (h0[i] != h1[i]) {
                first = i;
                break;
              }
            std::printf("IDENT rows=%d %-16s %-14s MISMATCH first byte %zu of %zu\n", Rt, cs.name, v.name, first, outb);
            ++fails;
          }
          // time: `bursts` bursts of `reps` back-to-back launches; report the best burst (warm cache, steady state)
          double best = 1e30;
          for (int bu = 0; bu < bursts; ++bu) {
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) call(v, d1);
            q.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            best = std::min(best, ms);
          }
          std::printf("TIME rows=%d %-16s %-14s %.3f ms/layer/card  %.2f TFLOPS  ident=%s\n", R, cs.name, v.name, best, flops / (best * 1e9), same ? "yes" : "NO");
        }
      }
      trunk_xmx_set_tile(0, 0, 0);
      sycl::free(dx, q);
      sycl::free(d0, q);
      sycl::free(d1, q);
    }
    sycl::free(dw, q);
    sycl::free(ds, q);
  }
  std::printf("DONE failures=%d\n", fails);
  return fails ? 1 : 0;
}
