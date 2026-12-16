// Host reference ops, part 1: number formats, small linear algebra, hyper-connections (mHC + Sinkhorn), rope.
// Formulas from the DeepSeek-V4.1 reference (model.py, kernel.py; DeepSeek, MIT licence). Our port on Xenithium (Niluthon, Apache-2.0).
#include <algorithm>
#include <cmath>
#include <limits>

#include "xenithium/arch/deepseek41/ref.hpp"

namespace xenithium::arch::deepseek41::ref {

float decode_e4m3fn(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
  const double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
  return static_cast<float>(s ? -v : v);
}

float decode_e8m0(uint8_t b) {
  if (b == 255) return std::numeric_limits<float>::quiet_NaN();
  return static_cast<float>(std::ldexp(1.0, static_cast<int>(b) - 127));
}

float decode_e2m1(uint8_t nib) {
  static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = mag[nib & 7];
  return (nib & 8) ? -v : v;
}

void dequant_fp4_row(const uint8_t *packed, const uint8_t *scales, int64_t k, float *out) {
  for (int64_t i = 0; i < k; ++i) {
    const uint8_t byte = packed[i / 2];
    const uint8_t nib = (i % 2 == 0) ? (byte & 15) : (byte >> 4);
    out[i] = decode_e2m1(nib) * decode_e8m0(scales[i / 32]);
  }
}

void dequant_fp8_row(const uint8_t *w, const uint8_t *scale_row, int64_t k, float *out) {
  for (int64_t i = 0; i < k; ++i) out[i] = decode_e4m3fn(w[i]) * decode_e8m0(scale_row[i / 32]);
}

void linear(const float *w, int64_t n, int64_t k, const float *x, float *out) {
  for (int64_t r = 0; r < n; ++r) {
    double a = 0;
    const float *row = w + r * k;
    for (int64_t i = 0; i < k; ++i) a += static_cast<double>(row[i]) * x[i];
    out[r] = static_cast<float>(a);
  }
}

void rmsnorm(const float *x, const float *w, int n, double eps, float *out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const double r = 1.0 / std::sqrt(ss / n + eps);
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(w[i] * (x[i] * r));
}

float softplus(float x) { return x > 20.f ? x : static_cast<float>(std::log1p(std::exp(static_cast<double>(x)))); }
float sigmoid(float x) { return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x)))); }
float silu(float x) { return x * sigmoid(x); }

void hc_split_sinkhorn(const float *mixes, const float scale[3], const float *base, int hc, int iters, float eps, float *pre, float *post, float *comb) {
  for (int j = 0; j < hc; ++j) pre[j] = sigmoid(mixes[j] * scale[0] + base[j]) + eps;
  for (int j = 0; j < hc; ++j) post[j] = 2.f * sigmoid(mixes[j + hc] * scale[1] + base[j + hc]);
  std::vector<double> c(static_cast<size_t>(hc) * hc);
  for (int j = 0; j < hc; ++j)
    for (int k = 0; k < hc; ++k) c[j * hc + k] = static_cast<double>(mixes[j * hc + k + hc * 2]) * scale[2] + base[j * hc + k + hc * 2];
  // comb = softmax(-1) + eps
  for (int j = 0; j < hc; ++j) {
    double mx = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < hc; ++k) mx = std::max(mx, c[j * hc + k]);
    double sum = 0;
    for (int k = 0; k < hc; ++k) sum += (c[j * hc + k] = std::exp(c[j * hc + k] - mx));
    for (int k = 0; k < hc; ++k) c[j * hc + k] = c[j * hc + k] / sum + eps;
  }
  auto col_norm = [&] {  // comb / (comb.sum(-2) + eps)
    for (int k = 0; k < hc; ++k) {
      double s = 0;
      for (int j = 0; j < hc; ++j) s += c[j * hc + k];
      for (int j = 0; j < hc; ++j) c[j * hc + k] /= (s + eps);
    }
  };
  auto row_norm = [&] {  // comb / (comb.sum(-1) + eps)
    for (int j = 0; j < hc; ++j) {
      double s = 0;
      for (int k = 0; k < hc; ++k) s += c[j * hc + k];
      for (int k = 0; k < hc; ++k) c[j * hc + k] /= (s + eps);
    }
  };
  col_norm();
  for (int it = 0; it < iters - 1; ++it) {
    row_norm();
    col_norm();
  }
  for (size_t i = 0; i < c.size(); ++i) comb[i] = static_cast<float>(c[i]);
}

void hc_mixes(const float *x, int hc, int d, const float *fn, const float scale[3], const float *base, int iters, double norm_eps, float hc_eps, float *pre, float *post,
              float *comb) {
  const int64_t flat = static_cast<int64_t>(hc) * d, mix = static_cast<int64_t>(2 + hc) * hc;
  double ss = 0;
  for (int64_t i = 0; i < flat; ++i) ss += static_cast<double>(x[i]) * x[i];
  const double rs = 1.0 / std::sqrt(ss / flat + norm_eps);
  std::vector<float> m(static_cast<size_t>(mix));
  linear(fn, mix, flat, x, m.data());
  for (auto &v : m) v = static_cast<float>(v * rs);
  hc_split_sinkhorn(m.data(), scale, base, hc, iters, hc_eps, pre, post, comb);
}

void hc_pre(const float *x, int hc, int d, const float *pre, float *y) {
  for (int i = 0; i < d; ++i) {
    double a = 0;
    for (int h = 0; h < hc; ++h) a += static_cast<double>(pre[h]) * x[static_cast<int64_t>(h) * d + i];
    y[i] = static_cast<float>(a);
  }
}

void hc_post(const float *y, const float *residual, int hc, int d, const float *post, const float *comb, float *out) {
  for (int h = 0; h < hc; ++h)
    for (int i = 0; i < d; ++i) {
      double a = static_cast<double>(post[h]) * y[i];
      for (int j = 0; j < hc; ++j) a += static_cast<double>(comb[j * hc + h]) * residual[static_cast<int64_t>(j) * d + i];
      out[static_cast<int64_t>(h) * d + i] = static_cast<float>(a);
    }
}

// Rope, float32 exactly like ref/model.py precompute_freqs_cis + apply_rotary_emb (torch float32 tensors, no double anywhere):
//   freqs = 1 / (base ** (arange(0, dim, 2, f32) / dim)); YaRN ramp in f32; angle = f32(pos) * freq (torch.outer, f32);
//   cos / sin of the f32 angle; the complex multiply in f32. Every f32 op is rounded on its own (no contraction, no reassociation:
//   the compiler's fast-math default would change the bits). A double path was measured against torch and is NOT kept: see
//   docs/ds41/M2-FIXES.md (at 1M positions the f32 angle differs from true math by up to ~0.06 rad, and that is what the reference computes).
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
std::vector<float> rope_inv_freqs(int rope_dim, double base, int64_t original_len, double factor, double beta_fast, double beta_slow) {
  const int n = rope_dim / 2;
  const float basef = static_cast<float>(base), dimf = static_cast<float>(rope_dim);
  std::vector<float> f(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const float e = static_cast<float>(2 * i) / dimf;  // arange(0, dim, 2, float32) / dim
    f[i] = 1.0f / std::pow(basef, e);                  // float pow, then 1.0 / tensor in f32
  }
  if (original_len > 0) {
    // python double math on python numbers, exactly as the reference does (corrected_dim, floor, ceil)
    auto corrected_dim = [&](double rot) { return rope_dim * std::log(static_cast<double>(original_len) / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    const double low = std::max(std::floor(corrected_dim(beta_fast)), 0.0);
    const double high = std::min(std::ceil(corrected_dim(beta_slow)), static_cast<double>(rope_dim - 1));
    const float lowf = static_cast<float>(low), span = static_cast<float>(std::max(high - low, 1e-3)), factorf = static_cast<float>(factor);
    for (int i = 0; i < n; ++i) {
      float ramp = (static_cast<float>(i) - lowf) / span;  // ((arange - low) / max(high - low, 1e-3))
      ramp = ramp < 0.0f ? 0.0f : (ramp > 1.0f ? 1.0f : ramp);  // .clamp(0, 1)
      const float smooth = 1.0f - ramp;
      const float a = f[i] / factorf * (1.0f - smooth);
      const float b = f[i] * smooth;
      f[i] = a + b;
    }
  }
  return f;
}

void rope_apply(float *x, int rope_dim, const float *inv_freq, int64_t pos, bool inverse) {
  const float posf = static_cast<float>(pos);  // torch.outer(arange(seqlen) int64, f32 freqs) promotes the positions to f32
  for (int i = 0; i < rope_dim / 2; ++i) {
    const float ang = posf * inv_freq[i];
    const float cs = static_cast<float>(std::cos(static_cast<double>(ang))), sn0 = static_cast<float>(std::sin(static_cast<double>(ang)));
    const float sn = inverse ? -sn0 : sn0;  // conj
    const float a = x[2 * i], b = x[2 * i + 1];
    const float re = a * cs - b * sn, im = a * sn + b * cs;
    x[2 * i] = re;
    x[2 * i + 1] = im;
  }
}

}  // namespace xenithium::arch::deepseek41::ref
