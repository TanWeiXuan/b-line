// Xenithium · ds41 loader: exact host dequant of the checkpoint's number formats. These are the references the device kernels are tested against.
// Conventions: OCP e4m3fn / e8m0 / e2m1 as in the DeepSeek-V4.1 release (MIT); our port on Xenithium (Niluthon, Apache-2.0).
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "xenithium/arch/ds41/loader.hpp"

namespace xenithium::arch::ds41 {

float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float f16_to_f32(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = std::ldexp(static_cast<float>(m), -24);  // subnormal and zero
  else if (e == 31) v = m ? std::nanf("") : INFINITY;
  else v = std::ldexp(static_cast<float>(1024 + m), static_cast<int>(e) - 25);
  return s ? -v : v;
}

float e4m3_to_f32(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return std::nanf("");
  const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(static_cast<float>(8 + m), e - 10);
  return s ? -v : v;
}

float e8m0_to_f32(uint8_t b) { return b == 255 ? std::nanf("") : std::ldexp(1.0f, static_cast<int>(b) - 127); }

float e2m1_to_f32(uint8_t nib) {
  static const float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = mag[nib & 7];
  return (nib & 8) ? -v : v;
}

void dequant_bf16(const uint16_t *src, float *dst, int64_t n) {
  for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

void dequant_w4(const W4View &w, float *out) {
  if (w.k % 128 || w.n % 8 || w.n <= 0 || w.k <= 0) throw std::runtime_error("dequant_w4: n must be a multiple of 8 and k of 128");
  for (int64_t k = 0; k < w.k; ++k) {
    const int64_t g = k / 128, kw = k / 8, sh = 4 * (k % 8);
    for (int64_t n = 0; n < w.n; ++n) {
      const int stored = static_cast<int>((w.qweight[kw * w.n + n] >> sh) & 15);
      const int zero = static_cast<int>((w.qzeros[g * (w.n / 8) + n / 8] >> (4 * (n % 8))) & 15) + 1;
      out[n * w.k + k] = static_cast<float>(stored - zero) * f16_to_f32(w.scales[g * w.n + n]);
    }
  }
}

void dequant_fp8_block(const uint8_t *w, const uint8_t *s, int64_t n, int64_t k, int block, float *out) {
  const int64_t sk = (k + block - 1) / block;
  float lut[256];
  for (int i = 0; i < 256; ++i) lut[i] = e4m3_to_f32(static_cast<uint8_t>(i));
  for (int64_t r = 0; r < n; ++r)
    for (int64_t c = 0; c < k; ++c) out[r * k + c] = lut[w[r * k + c]] * e8m0_to_f32(s[(r / block) * sk + c / block]);
}

void dequant_mxfp4(const uint8_t *w, const uint8_t *s, int64_t n, int64_t k, float *out) {
  if (k % 32) throw std::runtime_error("dequant_mxfp4: k must be a multiple of 32");
  for (int64_t r = 0; r < n; ++r)
    for (int64_t c = 0; c < k; ++c) {
      const uint8_t byte = w[r * (k / 2) + c / 2];
      out[r * k + c] = e2m1_to_f32((c & 1) ? byte >> 4 : byte & 15) * e8m0_to_f32(s[r * (k / 32) + c / 32]);
    }
}

}  // namespace xenithium::arch::ds41
