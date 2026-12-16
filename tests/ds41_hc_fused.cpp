// Xenithium · ds41 mHC fused launches (job ds-23 sub-2): host bit-identity gate. Plain g++, no SYCL, never opens a device.
// Runs the SAME bodies the device runs (src/kernels/ds41/hc_fused_body.hpp) in the fused kernels' own work decomposition and
// compares, word for word, with the as-coded kernels of src/kernels/ds41/hc.cpp + hc_body.hpp on the shapes c510 used
// (D = 5120, 4 streams, K = 20480, nsplit = 20, 20 Sinkhorn iterations, bf16 stream, rows 1 / 4 / 16).
// A pass here proves the decomposition and the op order, not the card: the device exp / sqrt / division are not libm's.
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ds41/hc_body.hpp"
#include "ds41/hc_fused_body.hpp"

namespace k = xenithium::kernels::ds41;
using k::kHcMix;
using k::kHcS;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...)                                          \
  do {                                                         \
    if (c) {                                                   \
      ++g_pass;                                                \
    } else {                                                   \
      ++g_fail;                                                \
      std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); \
      std::printf(__VA_ARGS__);                                \
      std::printf("\n");                                       \
    }                                                          \
  } while (0)

// ---- the stream dtype on the host: round-to-nearest-even float -> bf16, the rounding sycl::ext::oneapi::bfloat16 does -----------
struct hb16 {
  uint16_t u;
  hb16() : u(0) {}
  hb16(float v) : u(rne(v)) {}
  operator float() const { return up(u); }
  static uint16_t rne(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t lsb = (b >> 16) & 1u;
    return static_cast<uint16_t>((b + 0x7FFFu + lsb) >> 16);
  }
  static float up(uint16_t v) {
    const uint32_t b = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
  }
};

static size_t bitdiff32(const std::vector<float> &a, const std::vector<float> &b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    if (std::memcmp(&a[i], &b[i], 4)) ++d;
  return d;
}
// Two words are the same when their bits are, or when both are NaN (the fused and the as-coded path can differ in the SIGN of a
// NaN produced by 0 * inf in a degenerate row; a NaN is not a value, but a NaN where the other path has a finite word is a failure).
// Returns {differing words, NaN words compared leniently}.
struct WDiff {
  size_t diff, nan;
};
static WDiff cmp16(const std::vector<hb16> &a, const std::vector<hb16> &b) {
  WDiff r{0, 0};
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    if (!std::memcmp(&a[i], &b[i], 2)) continue;
    const float x = a[i], y = b[i];
    if (std::isnan(x) && std::isnan(y)) ++r.nan;
    else ++r.diff;
  }
  return r;
}
static WDiff cmp32(const std::vector<float> &a, const std::vector<float> &b) {
  WDiff r{0, 0};
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    if (!std::memcmp(&a[i], &b[i], 4)) continue;
    if (std::isnan(a[i]) && std::isnan(b[i])) ++r.nan;
    else ++r.diff;
  }
  return r;
}

static size_t bitdiff16(const std::vector<hb16> &a, const std::vector<hb16> &b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    if (std::memcmp(&a[i], &b[i], 2)) ++d;
  return d;
}

// ---- finish4 on the host: the 16 lanes in lockstep, one step at a time (the device runs the same steps on one sub-group) --------
struct HcHostSel {
  const float (*snap)[4];
  int k = 0;  // the matrix element the lane is working on (the shared col step sets it)
  template <int JJ>
  float pick(float) const {
    return snap[JJ][k];
  }
};

static void emu_finish4(const float *partial, int nsplit, int64_t K, const float *base, const k::HcParams &p, float *coef) {
  k::HcHostMath m;
  std::vector<float> apre(16, 0.f), apost(16, 0.f), cur(16 * 4, 0.f), nxt(16 * 4, 0.f);
  for (int l = 0; l < 16; ++l) {  // step 0: the row's partial sums, the flat RMS scale, the softmax init of row j
    const int j = l & 3;
    float cm[4] = {0.f, 0.f, 0.f, 0.f}, c[4] = {0.f, 0.f, 0.f, 0.f}, a1 = 0.f, a2 = 0.f;
    k::hc_finish4_init(m, j, partial, nsplit, K, base, p, cm, a1, a2, c);
    for (int q = 0; q < 4; ++q) {
      cur[l * 4 + q] = c[q];
      nxt[l * 4 + q] = c[q];
    }
    apre[l] = a1;
    apost[l] = a2;
  }
  const auto col = [&] {  // one cross-lane step: every lane reads the committed snapshot, writes its own row
    HcHostSel sel{reinterpret_cast<const float (*)[4]>(cur.data())};
    for (int l = 0; l < 16; ++l) {
      float c[4];
      for (int q = 0; q < 4; ++q) c[q] = cur[l * 4 + q];
      k::hc_finish4_col(m, sel, c, p);
      for (int q = 0; q < 4; ++q) nxt[l * 4 + q] = c[q];
    }
    cur.swap(nxt);
  };
  const auto row = [&] {  // one lane-local step: lane j is row j
    for (int l = 0; l < 16; ++l) {
      float c[4];
      for (int q = 0; q < 4; ++q) c[q] = cur[l * 4 + q];
      k::hc_finish4_row(m, c, p);
      for (int q = 0; q < 4; ++q) nxt[l * 4 + q] = c[q];
    }
    cur.swap(nxt);
  };
  col();
  for (int it = 0; it < p.iters - 1; ++it) {
    row();
    col();
  }
  for (int l = 0; l < 4; ++l) {  // lanes 0..3 write the row's coefficients
    coef[l] = 1.f / (1.f + m.exp(-(apre[l] * p.scale[0] + base[l]))) + p.eps;
    coef[k::kHcS + l] = 2.f / (1.f + m.exp(-(apost[l] * p.scale[1] + base[k::kHcS + l])));
    for (int q = 0; q < 4; ++q) coef[8 + 4 * l + q] = cur[l * 4 + q];
  }
}

// ---- the as-coded partial: hc_mix_accum per item, then the order reduce_over_group actually uses --------------------------------
// (c510's host search over reduction orders: 16-lane sub-groups reduced by a halving tree, then the 16 sub-group sums by one)
static void emu_partial_old(const hb16 *x, int D, int nsplit, int rows, const float *fn, std::vector<float> &partial,
                            bool inter_seq = false) {
  const int64_t K = int64_t(k::kHcS) * D, chunk = k::hc_chunk(K, nsplit);
  partial.assign(size_t(rows) * nsplit * k::kHcPartial, 0.f);
  std::vector<float> acc(size_t(256) * k::kHcPartial, 0.f);  // [lid][m], m = kHcMix is the sum of squares
  for (int r = 0; r < rows; ++r) {
    const hb16 *xr = x + size_t(r) * K;  // hc.cpp passes the row's own slice to hc_mix_accum
    for (int sp = 0; sp < nsplit; ++sp) {
      const int64_t k0 = int64_t(sp) * chunk, k1 = std::min<int64_t>(k0 + chunk, K);
      for (int lid = 0; lid < 256; ++lid) {
        float a[k::kHcMix] = {}, ss = 0.f;
        k::hc_mix_accum(xr, fn, K, k0, k1, lid, 256, a, ss);
        for (int m = 0; m < k::kHcMix; ++m) acc[size_t(lid) * k::kHcPartial + m] = a[m];
        acc[size_t(lid) * k::kHcPartial + k::kHcMix] = ss;
      }
      for (int m = 0; m <= k::kHcMix; ++m) {
          float *out = &partial[(size_t(r) * nsplit + sp) * k::kHcPartial + m];
          if (inter_seq) {  // the naive order: every item added in lid order, no sub-group structure at all
            float s = 0.f;
            for (int lid = 0; lid < 256; ++lid) s += acc[size_t(lid) * k::kHcPartial + m];
            *out = s;
            continue;
          }
          float sub[16];
          for (int g = 0; g < 16; ++g) {
            float t[16];
            for (int l = 0; l < 16; ++l) t[l] = acc[size_t(g * 16 + l) * k::kHcPartial + m];
            sub[g] = k::hc_halving_tree16(t);
          }
          *out = k::hc_halving_tree16(sub);
      }
    }
  }
}

// ---- the fused partial: RB rows per work-group, four 256-item tiles, xor butterfly inside the sub-group, halving tree after -----
// Mirrors hc_partial_t in src/kernels/ds41/hc_fused.cpp: pass 1 = the tile values and the sum of squares, then the 25 sub-group
// sums per row (24 mixes in three passes of eight, plus ss), then one work-item per (row, mix) reduces the 16 sub-group sums.
template <int RB, bool POST>
static void emu_partial_new(const hb16 *x, const float *y, const hb16 *res, const float *coef, hb16 *out, int D, int nsplit, int rows,
                            const float *fn, std::vector<float> &partial) {
  const int64_t K = int64_t(k::kHcS) * D, chunk = k::hc_chunk(K, nsplit);
  partial.assign(size_t(rows) * nsplit * k::kHcPartial, 0.f);
  const int nrb = (rows + RB - 1) / RB;
  for (int rb = 0; rb < nrb; ++rb)
    for (int sp = 0; sp < nsplit; ++sp) {
      const int64_t k0 = int64_t(sp) * chunk, k1 = std::min<int64_t>(k0 + chunk, K);
      std::vector<std::array<float, 4>> v(RB * 256);
      std::vector<float> ss(RB * 256, 0.f), itacc(RB * 256 * 25, 0.f), sgss(RB * 25 * 16, 0.f);
      for (int lid = 0; lid < 256; ++lid) {
        const int64_t rem = k1 - k0 - lid;
        const int nt = rem > 0 ? static_cast<int>((rem + 255) / 256) : 0;
        for (int r = 0; r < RB; ++r) {
          const int row = rb * RB + r;
          if (row >= rows) continue;
          for (int t = 0; t < nt && t < 4; ++t) {
            const int64_t i = k0 + lid + int64_t(t) * 256;
            float vf = 0.f;
            k::hc_partial_tile<hb16, POST>(x, y, res, coef, out, k0, D, K, row, i, vf);
            v[size_t(r * 256 + lid)][t] = vf;
            ss[size_t(r * 256 + lid)] += vf * vf;
          }
        }
      }
      for (int c = 0; c < 3; ++c)
        for (int t = 0; t < 4; ++t)
          for (int m = 0; m < 8; ++m) {  // eight mixes at a time, tile order: the as-coded element order per (row, mix)
            const int mix = c * 8 + m;
            for (int r = 0; r < RB; ++r) {
              const int row = rb * RB + r;
              if (row >= rows) continue;
              for (int lid = 0; lid < 256; ++lid) {
                const int64_t i = k0 + lid + int64_t(t) * 256;
                if (i >= k1) continue;
                itacc[(size_t(r * 256 + lid) * 25) + mix] += fn[int64_t(mix) * K + i] * v[size_t(r * 256 + lid)][t];
              }
            }
          }
      for (int r = 0; r < RB; ++r) {
        const int row = rb * RB + r;
        if (row >= rows) continue;
        for (int g = 0; g < 16; ++g) {  // the sum of squares: xor butterfly over the sub-group's 16 items
          float a[16];
          for (int l = 0; l < 16; ++l) a[l] = ss[size_t(r * 256 + g * 16 + l)];
          k::hc_xor_tree16(a);
          sgss[size_t((r * 25 + 24) * 16 + g)] = a[0];
        }
        for (int mix = 0; mix < 24; ++mix) {
          for (int g = 0; g < 16; ++g) {
            float a[16];
            for (int l = 0; l < 16; ++l) a[l] = itacc[(size_t(r * 256 + g * 16 + l) * 25) + mix];
            k::hc_xor_tree16(a);
            sgss[size_t((r * 25 + mix) * 16 + g)] = a[0];
          }
          partial[(size_t(row) * nsplit + sp) * k::kHcPartial + mix] =
              k::hc_halving_tree16(&sgss[size_t((r * 25 + mix) * 16)]);
        }
        partial[(size_t(row) * nsplit + sp) * k::kHcPartial + k::kHcMix] =
            k::hc_halving_tree16(&sgss[size_t((r * 25 + 24) * 16)]);
      }
    }
}

// ---- the per-row pre / post of hc.cpp, on the host ------------------------------------------------------------------------------
static void pre_rows(const hb16 *x, int D, int rows, const float *coef, float *y) {
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < D; ++i) y[size_t(r) * D + i] = k::hc_pre_elem(x + size_t(r) * kHcS * D, D, coef + size_t(r) * kHcMix, i);
}
static void post_rows(const float *y, const hb16 *res, int D, int rows, const float *coef, hb16 *out) {
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < D; ++i) {
      float v[kHcS];  // the kernel reads all four streams of the column before it writes them, so out == res is safe
      for (int h = 0; h < kHcS; ++h) v[h] = k::hc_post_elem(y[size_t(r) * D + i], res + size_t(r) * kHcS * D, D, coef + size_t(r) * kHcMix, h, i);
      for (int h = 0; h < kHcS; ++h) out[size_t(r) * kHcS * D + h * D + i] = hb16(v[h]);
    }
}

// ---- the two chains: as coded (hc.cpp) vs the fused launches as forward.cpp wires them -----------------------------------------
struct Fix {
  std::vector<hb16> x;
  std::vector<float> fn_a, fn_f, base_a, base_f;
  k::HcParams pa, pf;
};
struct ChainRec {
  std::vector<hb16> stream;  // the stream snapshot after each layer
  std::vector<float> ca, cf;
};

static void run_chain(const Fix &f, int D, int rows, int layers, bool fused, ChainRec &rec) {
  const int64_t K = int64_t(kHcS) * D;
  const int nsplit = 20;
  const int rb = rows >= 16 ? 4 : 1;  // hc_post_partial / hc_mix_partial_f: 4 rows per work-group from 16 rows up
  std::vector<hb16> cur(size_t(rows) * K), stream2(size_t(rows) * K);
  std::vector<float> partial(size_t(rows) * nsplit * k::kHcPartial), carry(size_t(rows) * kHcMix), ca(kHcMix),
      cf(size_t(rows) * kHcMix), y1(rows * D), y2(rows * D);
  for (size_t i = 0; i < cur.size(); ++i) cur[i] = f.x[i];
  // layer 0's pre-mix, one row's coefficients per row (the engine's coef_carry is R x 24), the same for both chains
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < kHcMix; ++i) carry[size_t(r) * kHcMix + i] = 0.25f + 0.01f * float(i);
  rec.stream.assign(size_t(layers) * rows * K, hb16());
  rec.ca.assign(size_t(layers) * rows * kHcMix, 0.f);
  rec.cf.assign(size_t(layers) * rows * kHcMix, 0.f);
  const auto mx = [](const std::vector<hb16> &v) { double m = 0; for (auto &q : v) m = std::max(m, double(std::fabs(float(q)))); return m; };
  const auto mxf = [](const float *v, size_t n) { double m = 0; for (size_t i = 0; i < n; ++i) m = std::max(m, double(std::fabs(v[i]))); return m; };
  for (int L = 0; L < layers; ++L) {
    float *CA = rec.ca.data() + size_t(L) * rows * kHcMix, *CF = rec.cf.data() + size_t(L) * rows * kHcMix;
    // ---- attention block: the partial, then the finish
    if (fused) {
      if (rb == 4) emu_partial_new<4, false>(cur.data(), nullptr, nullptr, nullptr, nullptr, D, nsplit, rows, f.fn_a.data(), partial);
      else emu_partial_new<1, false>(cur.data(), nullptr, nullptr, nullptr, nullptr, D, nsplit, rows, f.fn_a.data(), partial);
    } else {
      emu_partial_old(cur.data(), D, nsplit, rows, f.fn_a.data(), partial);
    }
    for (int r = 0; r < rows; ++r) {  // the finish is per row, as hc.cpp's per-row launch does it
      const float *pp = partial.data() + size_t(r) * nsplit * k::kHcPartial;
      if (fused) emu_finish4(pp, nsplit, K, f.base_a.data(), f.pa, CA + size_t(r) * kHcMix);  // pre+finish: this block's finish
      else k::hc_finish_row(pp, nsplit, K, f.base_a.data(), f.pa, CA + size_t(r) * kHcMix);
    }
    pre_rows(cur.data(), D, rows, carry.data(), y1.data());  // the pre-mix the fused kernel runs with the finish
    if (!fused) post_rows(y1.data(), cur.data(), D, rows, CA, cur.data());
    // ---- FFN block: post of the attention output fused with the FFN partial, then its finish and pre
    if (fused) {
      if (rb == 4) emu_partial_new<4, true>(cur.data(), y1.data(), cur.data(), CA, stream2.data(), D, nsplit, rows, f.fn_f.data(), partial);
      else emu_partial_new<1, true>(cur.data(), y1.data(), cur.data(), CA, stream2.data(), D, nsplit, rows, f.fn_f.data(), partial);
      for (int r = 0; r < rows; ++r)
        emu_finish4(partial.data() + size_t(r) * nsplit * k::kHcPartial, nsplit, K, f.base_f.data(), f.pf, CF + size_t(r) * kHcMix);
    pre_rows(stream2.data(), D, rows, CA, y2.data());
      post_rows(y2.data(), stream2.data(), D, rows, CF, cur.data());  // out of place: the fused post needs a second stream buffer
    } else {
      emu_partial_old(cur.data(), D, nsplit, rows, f.fn_f.data(), partial);
      for (int r = 0; r < rows; ++r)
        k::hc_finish_row(partial.data() + size_t(r) * nsplit * k::kHcPartial, nsplit, K, f.base_f.data(), f.pf, CF + size_t(r) * kHcMix);
      pre_rows(cur.data(), D, rows, CA, y2.data());
      post_rows(y2.data(), cur.data(), D, rows, CF, cur.data());
    }

    std::swap(carry, cf);
    std::copy(cur.begin(), cur.end(), rec.stream.begin() + size_t(L) * rows * K);
  }
}

int main() {
  std::printf("ds41 mHC fused launches: host bit-identity gate (plain g++, no SYCL, no device)\n");
  const int D = 5120, K = 4 * D, nsplit = 20;

  // ---- the switch and the shape guard --------------------------------------------------------------------------------------------
  {
    unsetenv("XEN_DS41_HC_FAST");
    CHECK(k::hc_fast_enabled(), "switch: unset = ON (the default)");
    setenv("XEN_DS41_HC_FAST", "", 1);
    CHECK(k::hc_fast_enabled(), "switch: empty = ON");
    setenv("XEN_DS41_HC_FAST", "1", 1);
    CHECK(k::hc_fast_enabled(), "switch: '1' = ON");
    setenv("XEN_DS41_HC_FAST", "0", 1);
    CHECK(!k::hc_fast_enabled(), "switch: '0' = the as-coded path");
    unsetenv("XEN_DS41_HC_FAST");
    CHECK(k::hc_fused_shape_ok(D, nsplit), "shape guard: D 5120, nsplit 20 (chunk 1024) is fused");
    CHECK(!k::hc_fused_shape_ok(D, 3), "shape guard: chunk beyond four 256-item tiles is refused");
    CHECK(!k::hc_fused_shape_ok(5119, nsplit), "shape guard: a chunk that straddles the streams is refused");
  }

  // ---- the reduction primitives: the xor butterfly and the halving tree agree on lane 0 (c510's REDSEARCH finding) ---------------
  {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    int agree = 0;
    for (int t = 0; t < 200; ++t) {
      float a[16];
      for (auto &v : a) v = nd(rng);
      float x[16];
      std::copy(a, a + 16, x);
      k::hc_xor_tree16(x);
      const float r1 = x[0], r2 = k::hc_halving_tree16(a);
      agree += (std::memcmp(&r1, &r2, 4) == 0);
    }
    CHECK(agree == 200, "reduction: xor butterfly lane 0 == halving tree in %d/200 trials", agree);
  }

  // ---- the shapes c510 used ------------------------------------------------------------------------------------------
  std::mt19937 rng(41);
  std::normal_distribution<float> nd(0.f, 1.f);
  size_t tot_partial = 0, tot_finish = 0, tot_chain16 = 0, tot_words = 0, tot_nan = 0;
  for (int rows : {1, 4, 16})
    for (int trial = 0; trial < 2; ++trial) {
      Fix f;
      const float xs = trial == 0 ? 1.f : 30.f;  // large activations too
      f.x.assign(size_t(rows) * K, hb16());
      for (auto &v : f.x) v = hb16(float(static_cast<int32_t>(rng() % 2000001) - 1000000) * 2e-6f * xs);
      f.fn_a.assign(size_t(24) * K, 0.f);
      f.fn_f.assign(size_t(24) * K, 0.f);
      for (auto &v : f.fn_a) v = nd(rng) * 0.01f;
      for (auto &v : f.fn_f) v = nd(rng) * 0.01f;
      f.base_a.assign(24, 0.f);
      f.base_f.assign(24, 0.f);
      for (auto &v : f.base_a) v = nd(rng) * 0.1f;
      for (auto &v : f.base_f) v = nd(rng) * 0.1f;
      f.pa.scale[0] = 0.4f + 0.1f * trial;
      f.pa.scale[1] = 0.3f;
      f.pa.scale[2] = 0.5f;
      f.pa.iters = 20;
      f.pa.eps = 1e-6f;
      f.pa.norm_eps = 1e-6f;
      f.pf = f.pa;
      f.pf.scale[2] = 0.5f + 0.1f * trial;

      // 1. the partial: as-coded order vs the fused kernel's order, RB = 1 and RB = 4 (the 16-row tiling)
      std::vector<float> p_old, p1, p4;
      emu_partial_old(f.x.data(), D, nsplit, rows, f.fn_a.data(), p_old);
      emu_partial_new<1, false>(f.x.data(), nullptr, nullptr, nullptr, nullptr, D, nsplit, rows, f.fn_a.data(), p1);
      emu_partial_new<4, false>(f.x.data(), nullptr, nullptr, nullptr, nullptr, D, nsplit, rows, f.fn_a.data(), p4);
      const size_t d1 = bitdiff32(p_old, p1), d4 = bitdiff32(p_old, p4);
      tot_partial += d1 + d4;
      tot_words += p_old.size() * 2;
      CHECK(d1 == 0, "rows=%d trial=%d partial RB1 vs as coded: %zu of %zu words differ", rows, trial, d1, p_old.size());
      CHECK(d4 == 0, "rows=%d trial=%d partial RB4 (16-row tiling) vs as coded: %zu of %zu words differ", rows, trial, d4, p_old.size());

      // 2. the finish, every row: hc_finish_row (one work-item, IEEE division) vs finish4 (4 lanes, fdiv)
      std::vector<float> c_old(size_t(rows) * kHcMix), c_new(size_t(rows) * kHcMix);
      for (int r = 0; r < rows; ++r) {
        const float *pp = p_old.data() + size_t(r) * nsplit * k::kHcPartial;
        k::hc_finish_row(pp, nsplit, K, f.base_a.data(), f.pa, c_old.data() + size_t(r) * kHcMix);
        emu_finish4(pp, nsplit, K, f.base_a.data(), f.pa, c_new.data() + size_t(r) * kHcMix);
      }
      const size_t df = bitdiff32(c_old, c_new);
      tot_finish += df;
      tot_words += c_old.size();
      CHECK(df == 0, "rows=%d trial=%d finish4 vs hc_finish_row: %zu of %zu words differ", rows, trial, df, c_old.size());
      // the same finish on the partial of the stream after the post (the FFN block's coefficients)
      std::vector<float> p_ffn, c2(size_t(rows) * kHcMix), c3(size_t(rows) * kHcMix);
      emu_partial_old(f.x.data(), D, nsplit, rows, f.fn_f.data(), p_ffn);
      for (int r = 0; r < rows; ++r) {
        const float *pp = p_ffn.data() + size_t(r) * nsplit * k::kHcPartial;
        k::hc_finish_row(pp, nsplit, K, f.base_f.data(), f.pf, c2.data() + size_t(r) * kHcMix);
        emu_finish4(pp, nsplit, K, f.base_f.data(), f.pf, c3.data() + size_t(r) * kHcMix);
      }
      CHECK(bitdiff32(c2, c3) == 0, "rows=%d trial=%d finish4 on the FFN partial: %zu of %zu words differ", rows, trial,
            bitdiff32(c2, c3), c2.size());

      // 3. the fused post+partial: out and the partial it computes, vs hc_post then the as-coded partial of that out
      std::vector<float> y1(size_t(rows) * D), p_post_old, p_post_new, p_post_new4;
      std::vector<float> coef3(size_t(rows) * kHcMix);  // any coefficients, one row's worth per row: the same for both paths
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < kHcMix; ++c) coef3[size_t(r) * kHcMix + c] = 0.1f + 0.01f * float(c) + 0.001f * float(r);
      pre_rows(f.x.data(), D, rows, coef3.data(), y1.data());
      std::vector<hb16> out_a(size_t(rows) * K), out_b(size_t(rows) * K);
      post_rows(y1.data(), f.x.data(), D, rows, coef3.data(), out_a.data());
      emu_partial_new<1, true>(f.x.data(), y1.data(), f.x.data(), coef3.data(), out_b.data(), D, nsplit, rows, f.fn_f.data(), p_post_new);
      emu_partial_new<4, true>(f.x.data(), y1.data(), f.x.data(), coef3.data(), out_b.data(), D, nsplit, rows, f.fn_f.data(), p_post_new4);
      emu_partial_old(out_a.data(), D, nsplit, rows, f.fn_f.data(), p_post_old);
      const size_t do16 = bitdiff16(out_a, out_b), dp1 = bitdiff32(p_post_old, p_post_new), dp4 = bitdiff32(p_post_old, p_post_new4);
      tot_partial += do16 + dp1 + dp4;
      tot_words += out_a.size() + p_post_old.size() * 2;
      CHECK(do16 == 0, "rows=%d trial=%d fused post+partial out vs hc_post (bf16): %zu of %zu words differ", rows, trial, do16, out_a.size());
      CHECK(dp1 == 0, "rows=%d trial=%d fused post+partial RB1 vs as coded: %zu of %zu words differ", rows, trial, dp1, p_post_old.size());
      CHECK(dp4 == 0, "rows=%d trial=%d fused post+partial RB4 vs as coded: %zu of %zu words differ", rows, trial, dp4, p_post_old.size());

      // 4. the whole 8-layer chain, as coded vs the fused launches forward.cpp wires (6 launches per layer). The chain runs on a
      // scaled-down copy of the same stream: eight layers of a post coefficient up to 2 compound, and the point here is the words,
      // not the magnitude (c510 kept the same property by picking the base).
      Fix fc = f;
      for (auto &v : fc.x) v = hb16(float(v) * 0.02f);
      if (0) { double m = 0, m2 = 0; for (auto &v : f.x) m = std::max(m, double(std::fabs(float(v)))); for (auto &v : fc.x) m2 = std::max(m2, double(std::fabs(float(v)))); std::printf("DBG main rows=%d trial=%d f.x %g fc.x %g\n", rows, trial, m, m2); }
      ChainRec ro, rn;
      run_chain(fc, D, rows, 8, false, ro);
      run_chain(fc, D, rows, 8, true, rn);
      const WDiff ds = cmp16(ro.stream, rn.stream), dca = cmp32(ro.ca, rn.ca), dcf = cmp32(ro.cf, rn.cf);
      const size_t dsn = ds.diff, dcan = dca.diff, dcfan = dcf.diff;
      tot_nan += ds.nan + dca.nan + dcf.nan;
      if (ds.diff || dca.diff || dcf.diff) {
        for (size_t i = 0; i < ro.stream.size(); ++i)
          if (std::memcmp(&ro.stream[i], &rn.stream[i], 2)) { std::printf("DBG first stream diff at %zu (L=%zu row=%zu col=%zu)\n", i, i / (size_t(rows) * K), (i / (size_t)K) % rows, i % (size_t)K); break; }
        for (size_t i = 0; i < ro.ca.size(); ++i)
          if (std::memcmp(&ro.ca[i], &rn.ca[i], 4)) { std::printf("DBG first ca diff at %zu (L=%zu row=%zu c=%d)\n", i, i / (size_t(rows) * kHcMix), (i / (size_t)kHcMix) % rows, (int)(i % kHcMix)); break; }
        for (size_t i = 0; i < ro.cf.size(); ++i)
          if (std::memcmp(&ro.cf[i], &rn.cf[i], 4)) { std::printf("DBG first cf diff at %zu (L=%zu row=%zu c=%d)\n", i, i / (size_t(rows) * kHcMix), (i / (size_t)kHcMix) % rows, (int)(i % kHcMix)); break; }
      }
      tot_chain16 += dsn + dcan + dcfan;
      tot_words += ro.stream.size() + ro.ca.size() + ro.cf.size();
      CHECK(dsn == 0, "rows=%d trial=%d 8-layer chain stream: %zu of %zu words differ", rows, trial, dsn, ro.stream.size());
      CHECK(dcan == 0, "rows=%d trial=%d 8-layer chain attention coefficients: %zu of %zu words differ", rows, trial, dcan, ro.ca.size());
      CHECK(dcfan == 0, "rows=%d trial=%d 8-layer chain FFN coefficients: %zu of %zu words differ", rows, trial, dcfan, ro.cf.size());
      double mx = 0;
      for (size_t i = 0; i < ro.stream.size(); ++i) mx = std::max(mx, double(std::fabs(float(ro.stream[i]))));
      std::printf("  rows=%d trial=%d: 8-layer chain, |stream| max %g, %zu words compared NaN-lenient\n", rows, trial, mx, ds.nan + dca.nan + dcf.nan);
    }

  // ---- sensitivity: the comparisons above are only meaningful if a wrong order is caught -----------------------------------------
  {
    Fix f;
    const int rows = 4;
    f.x.assign(size_t(rows) * K, hb16());
    for (auto &v : f.x) v = hb16(float(static_cast<int32_t>(rng() % 2000001) - 1000000) * 2e-6f);
    f.fn_a.assign(size_t(24) * K, 0.f);
    for (auto &v : f.fn_a) v = nd(rng) * 0.02f;
    f.base_a.assign(24, 0.f);
    for (auto &v : f.base_a) v = nd(rng) * 0.5f;
    f.pa = k::HcParams{};
    f.pa.iters = 20;
    std::vector<float> a, b;
    emu_partial_old(f.x.data(), D, nsplit, 1, f.fn_a.data(), a);
    emu_partial_old(f.x.data(), D, nsplit, 1, f.fn_a.data(), b, true);  // the naive lid-order reduction
    const size_t dn = bitdiff32(a, b);
    CHECK(dn > 0, "sensitivity: the naive lid-order reduction differs in %zu of %zu words (the order is load-bearing)", dn, a.size());
    k::HcParams p19 = f.pa;
    p19.iters = 19;
    std::vector<float> c0(kHcMix), c1(kHcMix);
    k::hc_finish_row(a.data(), nsplit, K, f.base_a.data(), f.pa, c0.data());
    k::hc_finish_row(a.data(), nsplit, K, f.base_a.data(), p19, c1.data());
    CHECK(bitdiff32(c0, c1) > 0, "sensitivity: 19 instead of 20 Sinkhorn iterations changes the coefficients");
    // a division without the Markstein correction is not IEEE
    k::HcHostMath m;
    size_t bad = 0;
    for (int t = 0; t < 200000; ++t) {
      const float x = 1e-7f + float(t % 1000) * 1e-3f, d = 1e-6f + float((t * 7) % 1000) * 1e-3f;
      float y = m.recip(d), q = x * y;
      const float crude = q;  // no refinement at all
      const float exact = k::hc_fdiv(m, x, d);
      bad += (std::memcmp(&crude, &exact, 4) != 0);
    }
    CHECK(bad > 0, "sensitivity: the crude reciprocal differs from the corrected division in %zu of 200000 pairs", bad);
  }

  std::printf("compared %zu words in total; differing words: partial+post %zu, finish %zu, chain %zu; NaN words compared leniently %zu\n",
              tot_words, tot_partial, tot_finish, tot_chain16, tot_nan);
  std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
