// c770 host emulation (no card): the routed-expert MoE of one real DeepSeek-1214 IQ layer on real layer inputs (c693 taps), computed on the CPU
// (a) exactly as the exact card path does it (weights dl*(grid+delta), fp32 dots, bf16 rounds, fq_fp8 of the act, ascending-expert combine) and
// (b) with the activations of the dots represented the way each XMX variant represents them (int8 + scale per group, integer dot, scales after),
// so the int8 representation error is measured on its own, kernel-free. The exact emulation is checked against the server's own routed sum (tap).
// Variants: 0 = int8 per 32, scale amax/127 (c722 quant32); 1 = two int8 planes per 32 (c746 x11); 2 = int8 per 128 (c746 x?2);
//           3 = int8 per 32 with a power-of-two scale 2^(e(amax)-6) (exact for the fp8 values of the top 4 binades); 4 = 3 + a second plane (2^-7 of it).
// usage: c770_host_emul <layer.safetensors> <taps dir> <layer> [rows, default all] [threads]
// build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -fopenmp -I src/kernels -I tools/ds41_serve/iq/inc c770_host_emul.cpp
#include <omp.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ds41/moe_body.hpp"
#include "iq_decode.hpp"

namespace {
namespace kd = xenithium::kernels::ds41;
constexpr int H = 5120, I = 2304, TOPK = 6, NV = 5;
constexpr float LIMIT = 10.f;

template <class T>
std::vector<T> read_file(const std::string &p) {
  FILE *f = std::fopen(p.c_str(), "rb");
  if (!f) { std::printf("cannot open %s\n", p.c_str()); std::exit(2); }
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<T> v(static_cast<size_t>(n) / sizeof(T));
  if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) std::exit(2);
  std::fclose(f);
  return v;
}
float bf2f(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
// ---- act_quant(block 32, ue8m0) of attn_core.hpp, host copy (same arithmetic: pow2 scale, e4m3 RNE, bf16 round) ----
float pow2i(int e) { return std::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23); }
float round_scale(float amax, float inv_max) {
  const uint32_t b = std::bit_cast<uint32_t>(amax * inv_max);
  const int e = static_cast<int>((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFFu) != 0 ? 1 : 0);
  return pow2i(e);
}
float q_e4m3(float x) {
  const float ax = std::fabs(x);
  if (ax == 0.f) return 0.f;
  const int be = static_cast<int>((std::bit_cast<uint32_t>(ax) >> 23) & 0xFF) - 127;
  const int ex = be < -6 ? -6 : be;
  float q = std::nearbyint(ax * pow2i(3 - ex)) * pow2i(ex - 3);
  if (q > 448.f) q = 448.f;
  return x < 0 ? -q : q;
}
void fq_fp8_block(float *x, int n) {
  for (int b = 0; b < n; b += 32) {
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b + j]));
    amax = std::fmax(amax, 1e-4f);
    const float s = round_scale(amax, 1.0f / 448.0f);
    for (int j = 0; j < 32; ++j) {
      float t = x[b + j] / s;
      t = t > 448.f ? 448.f : (t < -448.f ? -448.f : t);
      x[b + j] = kd::bf16_round(q_e4m3(t) * s);
    }
  }
}
// ---- activation representations: per 32-value unit, one or two int8 planes (q, scale d, integer sum) ----
struct QU { int8_t q[2][32]; double d[2]; double s[2]; };
#ifdef C770_TRUNC
int rne(float v) { return static_cast<int>(v); }  // what the card does if (v + 1.5*2^23) - 1.5*2^23 is folded to v: truncation
#else
int rne(float v) { return static_cast<int>(std::nearbyint(v)); }
#endif
void quant_unit(int var, const float *x, const float *grp128_amax, QU &u) {
  std::memset(&u, 0, sizeof u);
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
  if (var == 2) amax = *grp128_amax;
  if (amax == 0.f) return;
  float d1;
  if (var == 3 || var == 4) {
    const int ea = static_cast<int>((std::bit_cast<uint32_t>(amax) >> 23) & 0xFF) - 127;
    d1 = pow2i(ea - 6);
  } else {
    d1 = amax / 127.f;
  }
  const float inv = (var == 3 || var == 4) ? 1.f / d1 : 127.f / amax;
  int s = 0;
  for (int i = 0; i < 32; ++i) { int q = std::clamp(rne(x[i] * inv), -127, 127); u.q[0][i] = static_cast<int8_t>(q); s += q; }
  u.d[0] = d1; u.s[0] = s;
  if (var == 1 || var == 4) {
    const float d2 = var == 1 ? d1 / 254.f : d1 / 128.f, inv2 = 1.f / d2;
    int s2 = 0;
    for (int i = 0; i < 32; ++i) {
      const float r = x[i] - static_cast<float>(u.q[0][i]) * d1;
      const int q = std::clamp(rne(r * inv2), -127, 127);
      u.q[1][i] = static_cast<int8_t>(q);
      s2 += q;
    }
    u.d[1] = d2; u.s[1] = s2;
  }
}
struct Unit { int8_t g[32]; float dl, delta; };
void unit_dec(int fmt, const uint8_t *b, int ib, Unit &u) {
  const float d = iqd::half_to_f(iqd::ld16(b));
  if (fmt == 0) {
    const uint8_t *qs = b + 2, *qh = b + 34, *sc = b + 42;
    const int nib = (sc[ib >> 1] >> (4 * (ib & 1))) & 0xf;
    u.dl = d * static_cast<float>(2 * (nib & 7) + 1);
    u.delta = (nib & 8) ? -0.125f : 0.125f;
    for (int l = 0; l < 4; ++l) {
      const uint64_t g = iqtab::iq1_xs_grid[qs[4 * ib + l] | (((qh[ib] >> (2 * l)) & 3) << 8)];
      for (int j = 0; j < 8; ++j) u.g[8 * l + j] = static_cast<int8_t>((g >> (8 * j)) & 0xff);
    }
  } else {
    const uint8_t *q = b + 2 + 8 * ib;
    const uint32_t a0 = iqd::ld32(q), a1 = iqd::ld32(q + 4);
    u.dl = (d * (static_cast<float>(a1 >> 28) + 0.5f)) * 0.25f;
    u.delta = 0.f;
    for (int l = 0; l < 4; ++l) {
      const uint64_t g = iqtab::iq2xxs_grid[(a0 >> (8 * l)) & 0xff];
      const uint8_t sg = iqtab::ksigns[(a1 >> (7 * l)) & 127];
      for (int j = 0; j < 8; ++j) { const int v = static_cast<int>((g >> (8 * j)) & 0xff); u.g[8 * l + j] = static_cast<int8_t>((sg & iqtab::kmask[j]) ? -v : v); }
    }
  }
}
// one weight row against one activation row: exact (fp32 per unit in k order like c676, units summed in fp32 in unit order) and nq int8
// representations of the activation (double), the weight decode shared
void dots_all(int fmt, const uint8_t *row, int nblk, const float *x, const QU *const *qs, int nq, float &ex, double *out) {
  const int bb = fmt == 0 ? 46 : 66;
  float acc = 0.f;
  for (int k = 0; k < nq; ++k) out[k] = 0;
  for (int u = 0; u < nblk * 8; ++u) {
    Unit un;
    unit_dec(fmt, row + static_cast<int64_t>(u >> 3) * bb, u & 7, un);
    const float *xs = x + u * 32;
    float p = 0.f;
    for (int i = 0; i < 32; ++i) p += (un.dl * (static_cast<float>(un.g[i]) + un.delta)) * xs[i];
    acc += p;
    for (int k = 0; k < nq; ++k) {
      const QU &q = qs[k][u];
      for (int pl = 0; pl < 2; ++pl) {
        if (q.d[pl] == 0) continue;
        long is = 0;
        for (int i = 0; i < 32; ++i) is += static_cast<long>(un.g[i]) * q.q[pl][i];
        out[k] += static_cast<double>(un.dl) * q.d[pl] * (static_cast<double>(is) + static_cast<double>(un.delta) * q.s[pl]);
      }
    }
  }
  ex = acc;
}
std::vector<QU> quant_row(int var, const float *x, int K) {
  std::vector<QU> out(static_cast<size_t>(K / 32));
  for (int u = 0; u < K / 32; ++u) {
    float a128 = 0.f;
    for (int i = 0; i < 128; ++i) a128 = std::max(a128, std::fabs(x[(u / 4) * 128 + i]));
    quant_unit(var, x + u * 32, &a128, out[static_cast<size_t>(u)]);
  }
  return out;
}
struct Acc {
  double se = 0, sr = 0;
  void add(double a, double b) { se += (a - b) * (a - b); sr += b * b; }
  double rel() const { return sr > 0 ? std::sqrt(se / sr) : 0; }
};
}  // namespace

int main(int argc, char **argv) {
  if (argc < 4) { std::printf("usage: %s <layer.safetensors> <taps dir> <layer> [rows] [threads]\n", argv[0]); return 2; }
  const int L = std::atoi(argv[3]);
  if (argc > 5) omp_set_num_threads(std::atoi(argv[5]));
  // tensors
  auto blob = read_file<uint8_t>(argv[1]);
  uint64_t hl = 0;
  std::memcpy(&hl, blob.data(), 8);
  const std::string hdr(reinterpret_cast<const char *>(blob.data() + 8), hl);
  const uint8_t *data = blob.data() + 8 + hl;
  auto find = [&](int e, const char *nm, int &bpr) -> const uint8_t * {
    const std::string key = ".experts." + std::to_string(e) + "." + nm + "_proj.iq_blocks\"";
    const size_t p = hdr.find(key);
    if (p == std::string::npos) { std::printf("missing %s %d\n", nm, e); std::exit(2); }
    const size_t sp = hdr.find("\"shape\":[", p), op = hdr.find("\"data_offsets\":[", p);
    int r = 0, c = 0;
    std::sscanf(hdr.c_str() + sp, "\"shape\":[%d,%d]", &r, &c);
    unsigned long long a = 0, b = 0;
    std::sscanf(hdr.c_str() + op, "\"data_offsets\":[%llu,%llu]", &a, &b);
    bpr = c;
    return data + a;
  };
  const std::string pre = std::string(argv[2]) + "/layers." + std::to_string(L);
  auto xn_h = read_file<uint16_t>(pre + ".ffn_norm.bin");
  auto idx_h = read_file<int32_t>(pre + ".ffn.gate_out.1.bin");
  auto w_h = read_file<float>(pre + ".ffn.gate_out.0.bin");
  auto rs_h = read_file<float>(pre + ".ffn_routed_sum.bin");
  const int T = static_cast<int>(xn_h.size() / H);
  const int R = argc > 4 ? std::min(T, std::atoi(argv[4])) : T;
  std::printf("c770 host emulation: layer %d, %d of %d tap rows, %d threads\n", L, R, T, omp_get_max_threads());

  // per row: x after fq, act per slot (exact + variants), y (exact + variants)
  std::vector<float> y_ex(static_cast<size_t>(R) * H), y_v[NV];
  for (auto &v : y_v) v.assign(static_cast<size_t>(R) * H, 0.f);
  Acc act_acc[NV], ydn_acc[NV], y_acc[NV], x_acc[NV], tap_acc;
  long tap_bits = 0, tap_n = 0;
  for (int row = 0; row < R; ++row) {
    std::vector<float> x(H);
    for (int i = 0; i < H; ++i) x[i] = bf2f(xn_h[static_cast<size_t>(row) * H + i]);
    fq_fp8_block(x.data(), H);  // = fq_fp8_rows_bf16_to (its output is bf16; fq_fp8_block already rounds to bf16)
    std::vector<QU> qx[NV];
    for (int k = 0; k < NV; ++k) {
      qx[k] = quant_row(k, x.data(), H);
      for (int u = 0; u < H / 32; ++u)
        for (int i = 0; i < 32; ++i) {
          const QU &q = qx[k][static_cast<size_t>(u)];
          x_acc[k].add(q.d[0] * q.q[0][i] + q.d[1] * q.q[1][i], x[static_cast<size_t>(u * 32 + i)]);
        }
    }
    // gate / up per slot
    std::vector<float> act_e(static_cast<size_t>(TOPK) * I), act_v[NV];
    for (auto &a : act_v) a.assign(static_cast<size_t>(TOPK) * I, 0.f);
    for (int p = 0; p < TOPK; ++p) {
      const int e = idx_h[static_cast<size_t>(row) * TOPK + p];
      const float wt = w_h[static_cast<size_t>(row) * TOPK + p];
      int bg = 0, bu = 0;
      const uint8_t *G = find(e, "gate", bg), *U = find(e, "up", bu);
#pragma omp parallel for schedule(static)
      for (int c = 0; c < I; ++c) {
        float ge, ue;
        double gv[NV], uv[NV];
        const QU *qs[NV];
        for (int k = 0; k < NV; ++k) qs[k] = qx[k].data();
        dots_all(0, G + static_cast<int64_t>(c) * bg, H / 256, x.data(), qs, NV, ge, gv);
        dots_all(0, U + static_cast<int64_t>(c) * bu, H / 256, x.data(), qs, NV, ue, uv);
        act_e[static_cast<size_t>(p) * I + c] = kd::swiglu_clamped_ref(ge, ue, LIMIT, wt);
        for (int k = 0; k < NV; ++k) act_v[k][static_cast<size_t>(p) * I + c] = kd::swiglu_clamped_ref(static_cast<float>(gv[k]), static_cast<float>(uv[k]), LIMIT, wt);
      }
    }
    for (int k = 0; k < NV; ++k)
      for (size_t i = 0; i < act_e.size(); ++i) act_acc[k].add(act_v[k][i], act_e[i]);
    // fq of the act (fq_fp8_rows_f32_2: bf16 round then act_quant), then down: exact act -> exact; variant act -> variant (whole path);
    // and exact act -> variant representation (down only)
    auto fq_act = [](std::vector<float> &a) {
      for (auto &v : a) v = kd::bf16_round(v);
      for (int p = 0; p < TOPK; ++p) fq_fp8_block(a.data() + static_cast<size_t>(p) * I, I);
    };
    fq_act(act_e);
    for (auto &a : act_v) fq_act(a);
    std::vector<uint16_t> part_e(static_cast<size_t>(TOPK) * H), part_v[NV], part_d[NV];
    for (int k = 0; k < NV; ++k) { part_v[k].assign(part_e.size(), 0); part_d[k].assign(part_e.size(), 0); }
    auto bfbits = [](float f) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(kd::bf16_round(f)) >> 16); };
    for (int p = 0; p < TOPK; ++p) {
      const int e = idx_h[static_cast<size_t>(row) * TOPK + p];
      int bd = 0;
      const uint8_t *D = find(e, "down", bd);
      const int fmt = bd == (I / 256) * 66 ? 1 : 0;
      std::vector<QU> qa_e[NV], qa_v[NV];
      for (int k = 0; k < NV; ++k) { qa_e[k] = quant_row(k, act_e.data() + static_cast<size_t>(p) * I, I); qa_v[k] = quant_row(k, act_v[k].data() + static_cast<size_t>(p) * I, I); }
      const QU *qs[2 * NV];
      for (int k = 0; k < NV; ++k) { qs[k] = qa_e[k].data(); qs[NV + k] = qa_v[k].data(); }
#pragma omp parallel for schedule(static)
      for (int c = 0; c < H; ++c) {
        float de;
        double dv[2 * NV];
        dots_all(fmt, D + static_cast<int64_t>(c) * bd, I / 256, act_e.data() + static_cast<size_t>(p) * I, qs, 2 * NV, de, dv);
        part_e[static_cast<size_t>(p) * H + c] = bfbits(de);
        for (int k = 0; k < NV; ++k) {
          part_d[k][static_cast<size_t>(p) * H + c] = bfbits(static_cast<float>(dv[k]));       // exact act, variant k's representation (down only)
          part_v[k][static_cast<size_t>(p) * H + c] = bfbits(static_cast<float>(dv[NV + k]));  // variant k's own act (whole path)
        }
      }
    }
    int ord[8];
    const int n = kd::moe_pick_order(idx_h.data() + static_cast<size_t>(row) * TOPK, TOPK, ord);
    for (int c = 0; c < H; ++c) {
      float a = 0.f, av[NV] = {0, 0, 0, 0, 0}, ad[NV] = {0, 0, 0, 0, 0};
      for (int k2 = 0; k2 < n; ++k2) {
        const size_t o = static_cast<size_t>(ord[k2]) * H + c;
        a += bf2f(part_e[o]);
        for (int k = 0; k < NV; ++k) { av[k] += bf2f(part_v[k][o]); ad[k] += bf2f(part_d[k][o]); }
      }
      y_ex[static_cast<size_t>(row) * H + c] = a;
      const float t = rs_h[static_cast<size_t>(row) * H + c];
      tap_acc.add(a, t);
      tap_bits += std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(t);
      ++tap_n;
      for (int k = 0; k < NV; ++k) { y_acc[k].add(av[k], a); ydn_acc[k].add(ad[k], a); }
    }
    if (row % 8 == 7 || row == R - 1)
      std::printf("rows %3d: exact emul vs tap routed_sum relL2 %.3e (%ld of %ld bits differ) | relL2 vs exact emul [x / act / y down-only / y whole] v0 %.2e %.2e %.2e %.2e | v1 %.2e %.2e %.2e %.2e | v2 %.2e %.2e %.2e %.2e | v3 %.2e %.2e %.2e %.2e | v4 %.2e %.2e %.2e %.2e\n",
                  row + 1, tap_acc.rel(), tap_bits, tap_n, x_acc[0].rel(), act_acc[0].rel(), ydn_acc[0].rel(), y_acc[0].rel(), x_acc[1].rel(), act_acc[1].rel(), ydn_acc[1].rel(), y_acc[1].rel(),
                  x_acc[2].rel(), act_acc[2].rel(), ydn_acc[2].rel(), y_acc[2].rel(), x_acc[3].rel(), act_acc[3].rel(), ydn_acc[3].rel(), y_acc[3].rel(), x_acc[4].rel(), act_acc[4].rel(),
                  ydn_acc[4].rel(), y_acc[4].rel());
  }
  std::printf("C770_EMUL_DONE\n");
  return 0;
}
