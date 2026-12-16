// Xenithium · ds41 c542 fp8 trunk: host test of the fp8-weight GEMV arithmetic (src/kernels/ds41/fp8_decode.hpp + the twins in
// src/arch/ds41/gemv_twin.hpp). THE GATE is bit identity: for every fp8 trunk Linear the exact bf16 tensor equals e4m3(code) * e8m0(scale), so the
// fp8 kernels' output must equal the bf16 kernels' output on that tensor bit for bit (not within a tolerance).
//   (a) decode exhaustiveness: all 256 e4m3 codes and all 256 e8m0 bytes against an independent copy of forward_ops.cpp's e4m3f / e8m0f;
//   (b) the bf16 tensor built from codes + scales is exact (bf16 round trip loses nothing);
//   (c) fp8 twin == bf16 twin, bitwise, for every real shape of the trunk at rows 1, 3, 8, 17 (X = bf16 / float, O = bf16 / float);
//   (d) the grouped wo_a twin and the shared expert (gate/up, down incl. a TP slice c0 != 0) against their bf16 twins;
//   (e) a device-shaped emulation of gemv_acc8 (block-major loops, 8-byte chunks, ONE scale byte per chunk, koff) == the twin, bitwise,
//       including the tails (k % 128, k % 32, n % 32 != 0) and the slice offset.
// Plain g++, no SYCL, no device. Our port on Niluthon's Xenithium (Apache-2.0).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "gemv_twin.hpp"

namespace T = xenithium::ds41::gemv_twin;
namespace D = xenithium::kernels::ds41::fp8dec;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- an independent copy of forward_ops.cpp's decoders (A::pow2i written with ldexp-free bit maths exactly as attn_core.hpp does) ----
static float pow2i(int e) { uint32_t u = static_cast<uint32_t>(e + 127) << 23; float f; std::memcpy(&f, &u, 4); return f; }
static float ref_e4m3f(uint8_t b) {
  const int e = static_cast<int>((b >> 3) & 15), m = static_cast<int>(b & 7);
  if (e == 15 && m == 7) return __builtin_nanf("");
  const float v = (e == 0) ? static_cast<float>(m) * 0.125f * pow2i(-6) : (1.0f + static_cast<float>(m) * 0.125f) * pow2i(e - 7);
  return (b & 0x80) ? -v : v;
}
static float ref_e8m0f(uint8_t b) {
  if (b == 255) return __builtin_nanf("");
  const int e = static_cast<int>(b) - 127;
  if (e >= -126) return pow2i(e);
  uint32_t u = 1u << (e + 149); float f; std::memcpy(&f, &u, 4); return f;
}

struct Fp8 {
  int n, k;
  std::vector<uint8_t> w, s;   // codes [n][k], scales [ceil(n/32)][ceil(k/32)]
  std::vector<uint16_t> bf;    // the exact bf16 tensor
  bool exact = true;
};

static Fp8 make_fp8(std::mt19937 &g, int n, int k) {
  Fp8 m;
  m.n = n; m.k = k;
  const int sr = (n + 31) / 32, sc = (k + 31) / 32;
  m.w.resize(size_t(n) * k);
  m.s.resize(size_t(sr) * sc);
  std::uniform_int_distribution<int> byte(0, 255), ex(127 - 12, 127 - 3);  // realistic scales 2^-12 .. 2^-3
  for (auto &c : m.w) { uint8_t b; do b = uint8_t(byte(g)); while ((b & 0x7f) == 0x7f); c = b; }  // no NaN codes
  for (auto &c : m.s) c = uint8_t(ex(g));
  m.bf.resize(m.w.size());
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < k; ++i) {
      const float p = D::e4m3(m.w[size_t(j) * k + i]) * D::e8m0(m.s[size_t(j / 32) * sc + i / 32]);
      const uint16_t b = T::f2bf(p);
      if (bits(T::bf2f(b)) != bits(p)) m.exact = false;
      m.bf[size_t(j) * k + i] = b;
    }
  return m;
}

static std::vector<uint16_t> rnd_bf(std::mt19937 &g, size_t n, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<uint16_t> v(n);
  for (auto &e : v) e = T::f2bf(d(g));
  return v;
}
static std::vector<float> rnd_f(std::mt19937 &g, size_t n, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<float> v(n);
  for (auto &e : v) e = d(g);
  return v;
}

// device-shaped emulation of gemv_acc8 + butterfly for ONE output: block-major, 8-code chunks per lane, one scale byte per chunk when the chunk is aligned
// (koff % 8 == 0), per-element scale otherwise; w points at the row start (already + koff), sr = the scale row.
template <class XF>
static float device_shaped8(int k, XF xf, const uint8_t *w, const uint8_t *sr, int koff, bool vecw) {
  float acc[16] = {};
  const int nblk = (k + 127) / 128;
  for (int b = 0; b < nblk; ++b)
    for (int l = 0; l < 16; ++l) {
      const int base = 128 * b + 8 * l;
      const int cnt = k - base >= 8 ? 8 : (k - base > 0 ? k - base : 0);
      if (cnt == 0) continue;
      float wf[8] = {};
      if (vecw && cnt == 8) {
        uint32_t lo = 0, hi = 0;
        for (int e = 0; e < 4; ++e) { lo |= uint32_t(w[base + e]) << (8 * e); hi |= uint32_t(w[base + 4 + e]) << (8 * e); }
        D::decode8(lo, hi, sr[(koff + base) >> 5], wf);  // the new device decode (fp8_decode.hpp)
      } else {
        for (int e = 0; e < cnt; ++e) wf[e] = D::e4m3(w[base + e]) * D::e8m0(sr[(koff + base + e) >> 5]);
      }
      for (int e = 0; e < cnt; ++e) { const float p = xf(base + e) * wf[e]; acc[l] = acc[l] + p; }
    }
  float v[16];
  std::memcpy(v, acc, sizeof v);
  for (int mask : {8, 4, 2, 1}) { float nv[16]; for (int l = 0; l < 16; ++l) nv[l] = v[l] + v[l ^ mask]; std::memcpy(v, nv, sizeof v); }
  for (int l = 1; l < 16; ++l) if (bits(v[l]) != bits(v[0])) return NAN;
  return v[0];
}

struct Shape { int n, k; const char *name; };

static bool same_or_nan(float a, float b) { return (std::isnan(a) && std::isnan(b)) || bits(a) == bits(b); }

int main() {
  {  // (f) fast decode == e4m3(code) * e8m0(scale), all 256 x 256 pairs, in every one of the 8 lanes, plus mixed chunks
    int bad = 0;
    for (int s = 0; s < 256; ++s)
      for (int c = 0; c < 256; ++c) {
        const uint32_t rep = uint32_t(c) * 0x01010101u;
        float w[8];
        D::decode8(rep, rep, uint8_t(s), w);
        const float ref = D::e4m3(uint8_t(c)) * D::e8m0(uint8_t(s));
        for (int i = 0; i < 8; ++i) if (!same_or_nan(w[i], ref)) ++bad;
      }
    CHECK(bad == 0, "(f) decode8 uniform chunks: %d lane mismatches of 524288", bad);
    std::mt19937_64 g(77);
    bad = 0;
    for (int it = 0; it < 4000000; ++it) {
      uint32_t lo = uint32_t(g()), hi = uint32_t(g());
      if (it & 1) { lo &= 0x7f7f7f7fu | (it & 2 ? 0 : 0x80808080u); hi |= 0x7f7f7f7fu & uint32_t(g()) & uint32_t(g()); }  // bias toward 0x7f neighbours
      const uint8_t s = (it % 5 == 0) ? uint8_t(g()) : uint8_t(100 + g() % 40);  // dense around the fast / fallback boundary (134 / 135)
      float w[8];
      D::decode8(lo, hi, s, w);
      for (int i = 0; i < 8; ++i) {
        const uint8_t cd = uint8_t(((i < 4 ? lo : hi) >> (8 * (i & 3))) & 0xffu);
        if (!same_or_nan(w[i], D::e4m3(cd) * D::e8m0(s))) ++bad;
      }
    }
    CHECK(bad == 0, "(f) decode8 random mixed chunks: %d lane mismatches", bad);
  }
  std::mt19937 g(4242);

  // ---- (a) decode exhaustiveness ------------------------------------------------------------------------------------------------------
  {
    int bad = 0;
    for (int b = 0; b < 256; ++b) if (bits(D::e4m3(uint8_t(b))) != bits(ref_e4m3f(uint8_t(b)))) ++bad;
    CHECK(bad == 0, "(a) e4m3: %d of 256 codes differ from forward_ops e4m3f", bad);
    bad = 0;
    for (int b = 0; b < 256; ++b) if (bits(D::e8m0(uint8_t(b))) != bits(ref_e8m0f(uint8_t(b)))) ++bad;
    CHECK(bad == 0, "(a) e8m0: %d of 256 bytes differ from forward_ops e8m0f", bad);
    // spot facts: 0x7f / 0xff NaN, 0x38 = 1.0, 0x7e = 448, 0x01 = 2^-9, 0x80 = -0; e8m0 127 = 1, 0 = 2^-127, 255 NaN
    CHECK(std::isnan(D::e4m3(0x7f)) && std::isnan(D::e4m3(0xff)) && D::e4m3(0x38) == 1.f && D::e4m3(0x7e) == 448.f && D::e4m3(0x01) == std::ldexp(1.f, -9) &&
          bits(D::e4m3(0x80)) == 0x80000000u && D::e4m3(0xb8) == -1.f, "(a) e4m3 spot values");
    CHECK(D::e8m0(127) == 1.f && D::e8m0(0) == std::ldexp(1.f, -127) && D::e8m0(1) == std::ldexp(1.f, -126) && D::e8m0(254) == std::ldexp(1.f, 127) && std::isnan(D::e8m0(255)),
          "(a) e8m0 spot values");
  }

  // ---- (b)+(c) every real shape: bf16 tensor exact, fp8 twin == bf16 twin, bitwise ------------------------------------------------------
  const Shape shapes[] = {{1280, 5120, "wq_a 1280 x 5120"}, {32768, 1280, "wq_b q_dim x q_lora"},
                          {512, 5120, "wkv 512 x 5120"}, {5120, 8192, "wo_b 5120 x 8192"}, {2304, 5120, "shared w1/w3 2304 x 5120"},
                          {5120, 2304, "shared w2 5120 x 2304"}, {4096, 1280, "indexer wq_b 4096 x 1280"},
                          {45, 100, "tail n=45 k=100"}, {37, 129, "tail k=129"}, {19, 7, "k<8"}, {70, 1000, "k=1000 (k % 32 != 0)"}};
  const int rowsets[] = {1, 3, 8, 17};
  for (const Shape &s : shapes) {
    const Fp8 m = make_fp8(g, s.n, s.k);
    CHECK(m.exact, "(b) %s: the bf16 tensor is not the exact product", s.name);
    const bool big = size_t(s.n) * s.k > (size_t(1) << 22);
    for (int rows : rowsets) {
      auto xb = rnd_bf(g, size_t(rows) * s.k, 1.f);
      std::vector<uint16_t> o8(size_t(rows) * s.n), ob(size_t(rows) * s.n);
      T::gemv_fp8<uint16_t, uint16_t>(xb.data(), m.w.data(), m.s.data(), rows, s.n, s.k, o8.data(), false);
      T::gemv_bf16<uint16_t, uint16_t>(xb.data(), m.bf.data(), rows, s.n, s.k, ob.data(), false);
      CHECK(o8 == ob, "(c) %s rows=%d: bf16 in/out differs", s.name, rows);
      if (big && rows != 3) continue;  // the other (X, O) combinations on the big tensors at one rows value (time)
      std::vector<float> f8(size_t(rows) * s.n), fb(size_t(rows) * s.n);
      T::gemv_fp8<uint16_t, float>(xb.data(), m.w.data(), m.s.data(), rows, s.n, s.k, f8.data(), true);
      T::gemv_bf16<uint16_t, float>(xb.data(), m.bf.data(), rows, s.n, s.k, fb.data(), true);
      bool same = true;
      for (size_t i = 0; i < f8.size(); ++i) if (bits(f8[i]) != bits(fb[i])) same = false;
      CHECK(same, "(c) %s rows=%d: bf16 in, float out (round_out) differs", s.name, rows);
      auto xf = rnd_f(g, size_t(rows) * s.k, 1.f);
      T::gemv_fp8<float, float>(xf.data(), m.w.data(), m.s.data(), rows, s.n, s.k, f8.data(), false);
      T::gemv_bf16<float, float>(xf.data(), m.bf.data(), rows, s.n, s.k, fb.data(), false);
      same = true;
      for (size_t i = 0; i < f8.size(); ++i) if (bits(f8[i]) != bits(fb[i])) same = false;
      CHECK(same, "(c) %s rows=%d: float in/out differs", s.name, rows);
    }
    std::printf("(c) %s done\n", s.name);
  }

  // ---- (d) grouped wo_a: 8 groups x kg 4096 -> ng 1024 (8192 columns), scales of the whole [8192][4096] matrix -----------------------------
  {
    const int groups = 8, kg = 4096, ng = 1024;
    const Fp8 m = make_fp8(g, groups * ng, kg);
    CHECK(m.exact, "(d) wo_a: bf16 tensor not exact");
    for (int rows : rowsets) {
      auto x = rnd_bf(g, size_t(rows) * groups * kg, 1.f);
      std::vector<uint16_t> o8(size_t(rows) * groups * ng), ob(o8.size());
      T::gemv_fp8_grouped(x.data(), m.w.data(), m.s.data(), rows, groups, kg, ng, o8.data());
      T::gemv_bf16_grouped(x.data(), m.bf.data(), rows, groups, kg, ng, ob.data());
      CHECK(o8 == ob, "(d) wo_a grouped rows=%d differs", rows);
    }
    std::printf("(d) wo_a grouped done\n");
  }
  // shared expert: gate/up = two fp8 matrices [2304][5120] with their own scales; the pre-activation sums are what must match (swiglu then sees
  // the same bits); down = w2 [5120][2304]
  {
    const int hidden = 5120, inter = 2304;
    const Fp8 w1 = make_fp8(g, inter, hidden), w3 = make_fp8(g, inter, hidden), w2 = make_fp8(g, hidden, inter);
    CHECK(w1.exact && w3.exact && w2.exact, "(d) shared: bf16 tensors not exact");
    for (int rows : rowsets) {
      auto x = rnd_bf(g, size_t(rows) * hidden, 1.f);
      std::vector<float> g8(size_t(rows) * inter), gb(g8.size()), u8(g8.size()), ub(g8.size());
      T::gemv_fp8<uint16_t, float>(x.data(), w1.w.data(), w1.s.data(), rows, inter, hidden, g8.data(), false);
      T::gemv_bf16<uint16_t, float>(x.data(), w1.bf.data(), rows, inter, hidden, gb.data(), false);
      T::gemv_fp8<uint16_t, float>(x.data(), w3.w.data(), w3.s.data(), rows, inter, hidden, u8.data(), false);
      T::gemv_bf16<uint16_t, float>(x.data(), w3.bf.data(), rows, inter, hidden, ub.data(), false);
      bool same = true;
      for (size_t i = 0; i < g8.size(); ++i) if (bits(g8[i]) != bits(gb[i]) || bits(u8[i]) != bits(ub[i])) same = false;
      CHECK(same, "(d) shared gate/up rows=%d differs", rows);
      // down over the whole inter (the TP slice, c0 != 0, is covered by (e))
      auto sact = rnd_f(g, size_t(rows) * inter, 1.f);
      std::vector<float> d8(size_t(rows) * hidden), db(d8.size());
      T::gemv_fp8<float, float>(sact.data(), w2.w.data(), w2.s.data(), rows, hidden, inter, d8.data(), false);
      T::gemv_bf16<float, float>(sact.data(), w2.bf.data(), rows, hidden, inter, db.data(), false);
      same = true;
      for (size_t i = 0; i < d8.size(); ++i) if (bits(d8[i]) != bits(db[i])) same = false;
      CHECK(same, "(d) shared down rows=%d differs", rows);
    }
    std::printf("(d) shared expert done\n");
  }

  // ---- (e) device-shaped emulation (chunk scale, koff slices) == the twin == the bf16 twin ---------------------------------------------------
  {
    struct E { int n, k, koff, kk; const char *name; };  // weight row length k, the slice [koff, koff + kk) of it is reduced
    const E es[] = {{64, 5120, 0, 5120, "k=5120"}, {64, 2304, 0, 2304, "inter=2304"}, {64, 2304, 768, 1024, "slice c0=768 nc=1024"}, {64, 2304, 256, 2048, "slice c0=256"},
                    {45, 100, 0, 100, "tail k=100"}, {37, 129, 0, 129, "tail k=129"}, {19, 7, 0, 7, "k<8"}, {70, 1000, 0, 1000, "k=1000"},
                    {40, 1000, 3, 900, "unaligned koff=3 (scalar path)"}, {40, 1000, 8, 904, "koff=8 tail"}};
    for (const E &e : es) {
      const Fp8 m = make_fp8(g, e.n, e.k);
      const int sc = (e.k + 31) / 32;
      const bool vecw = (e.koff & 7) == 0 && (e.kk & 7) == 0 && (e.k & 7) == 0;
      auto x = rnd_f(g, size_t(e.kk), 1.f);
      bool same = true;
      for (int j = 0; j < e.n; ++j) {
        const float v = device_shaped8(e.kk, [&](int i) { return x[i]; }, m.w.data() + size_t(j) * e.k + e.koff, m.s.data() + size_t(j / 32) * sc, e.koff, vecw);
        const float t = T::dot(e.kk, [&](int i) { return x[i]; }, [&](int i) { return T::fp8_w(m.w.data(), m.s.data(), j, e.koff + i, e.k); });
        const float b = T::dot(e.kk, [&](int i) { return x[i]; }, [&](int i) { return T::bf2f(m.bf[size_t(j) * e.k + e.koff + i]); });
        if (bits(v) != bits(t) || bits(t) != bits(b)) same = false;
      }
      CHECK(same, "(e) %s: device-shaped emulation / twin / bf16 differ", e.name);
    }
  }

  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
