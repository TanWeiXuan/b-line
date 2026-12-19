// One compact group: FP16 scale + 64 adjacent two's complement nibble pairs.
// GGML MXFP4 uses a different permutation than the original SafeTensors.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
using namespace std;
extern "C" int quantize128(const uint8_t *mx, uint8_t *dst, int groups, double *stat) {
  constexpr float lut[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0.f, -.5, -1, -1.5, -2, -3, -4, -6};
  double energy = 0, sse = 0;
  int bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : energy, sse, bad)
  for (int i = 0; i < groups; i++) {
    alignas(64) float row[128];
    float a = 0;
    for (int j = 0; j < 4; j++) {
      auto p = mx + 68 * i + 17 * j;
      if (p[0] == 255) {
        bad++;
      }
      float scale = ldexpf(1.f, int(p[0]) - 127);
      for (int k = 0; k < 16; k++) {
        row[32 * j + k] = lut[p[1 + k] & 15] * scale;
        row[32 * j + k + 16] = lut[p[1 + k] >> 4] * scale;
      }
    }
    double z = 0;
#pragma omp simd reduction(max : a) reduction(+ : z)
    for (int j = 0; j < 128; j++) {
      a = max(a, fabsf(row[j]));
      z += double(row[j]) * row[j];
    }
    energy += z;
    auto out = dst + 66 * i;
    if (a == 0) {
      memset(out, 0, 66);
      continue;
    }
    if (a / 7 > 65504 || !isfinite(a)) {
      bad++;
      continue;
    }
    float scale = 0;
    double best = 1e300;
    for (int t = 0; t <= 20; t++) {
      float s = float((_Float16)max(0x1p-24f, a * ((40 - t) / 280.f)));
      double err = 0;
#pragma omp simd reduction(+ : err)
      for (int j = 0; j < 128; j++) {
        double delta = row[j] - s * clamp(nearbyintf(row[j] / s), -7.f, 7.f);
        err += delta * delta;
      }
      if (err < best) {
        best = err;
        scale = s;
      }
    }
    sse += best;
    _Float16 stored = static_cast<_Float16>(scale);
    memcpy(out, &stored, 2);
#pragma omp simd
    for (int j = 0; j < 64; j++) {
      int lo = int(clamp(nearbyintf(row[2 * j] / scale), -7.f, 7.f));
      int hi = int(clamp(nearbyintf(row[2 * j + 1] / scale), -7.f, 7.f));
      out[j + 2] = (lo & 15) | ((hi & 15) << 4);
    }
  }
  stat[0] = energy;
  stat[1] = sse;
  return bad;
}
