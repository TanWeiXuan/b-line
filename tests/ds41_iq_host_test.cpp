// ds41 IQ kernels host gate: (1) dequantisation of every format equals the ggml library bit for bit (vectors from tools/ds41/iq_gen_vectors.py),
// (2) the row dot reference equals an independent fp32 recomputation from the library's weights in the documented order.
// usage: iq_host_test vectors.bin
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include "ds41/iqk_body.hpp"
using namespace xenithium::kernels::ds41;
int main(int argc, char **argv) {
  // c681: as a ctest / PC gate it runs without arguments: it makes the vectors with tools/ds41/iq_gen_vectors.py (needs the ggml fork's
  // libggml-base, ~/llamacpp-unsloth-b12631) and SKIPs (exit 0, says so) when that library or numpy is not on the machine.
  std::string vec = argc >= 2 ? argv[1] : "";
  if (vec.empty()) {
#ifdef XENITHIUM_SOURCE_DIR
    const char *home = std::getenv("HOME");
    const std::string lib = std::string(home ? home : "") + "/llamacpp-unsloth-b12631/libggml-base.so.1.0.0";
    vec = "/tmp/ds41_iq_vectors_" + std::to_string(static_cast<long>(getpid())) + ".bin";
    if (access(lib.c_str(), R_OK) != 0 ||
        std::system(("python3 -I " XENITHIUM_SOURCE_DIR "/tools/ds41/iq_gen_vectors.py " + vec + " >/dev/null 2>&1").c_str()) != 0) {
      std::printf("ds41-iq-host: SKIP (no ggml fork library or numpy here; pass vectors.bin)\n");
      return 0;
    }
#else
    return 2;
#endif
  }
  FILE *f = fopen(vec.c_str(), "rb");
  if (!f) return 2;
  char mg[8]; uint32_t nf, N, K;
  if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "DS41IQV1", 8) || fread(&nf, 4, 1, f) != 1 || fread(&N, 4, 1, f) != 1 || fread(&K, 4, 1, f) != 1) return 2;
  struct V { std::vector<uint8_t> raw; std::vector<float> rec; };
  std::vector<V> v(nf);
  for (uint32_t i = 0; i < nf; ++i) {
    uint32_t id; if (fread(&id, 4, 1, f) != 1 || id != i) return 2;
    v[i].raw.resize(size_t(N) * K / 256 * kIqBlockBytes[i]); v[i].rec.resize(size_t(N) * K);
    if (fread(v[i].raw.data(), 1, v[i].raw.size(), f) != v[i].raw.size() || fread(v[i].rec.data(), 4, v[i].rec.size(), f) != v[i].rec.size()) return 2;
  }
  std::vector<float> x(16 * size_t(K));
  if (fread(x.data(), 4, x.size(), f) != x.size()) return 2;
  fclose(f);
  int fails = 0, checks = 0;
  const int nb = K / 256;
  for (uint32_t fm = 0; fm < nf; ++fm) {
    const int rb = nb * kIqBlockBytes[fm];
    long bad_w = 0, bad_d = 0;
    for (uint32_t n = 0; n < N; ++n) {
      const uint8_t *row = v[fm].raw.data() + size_t(n) * rb;
      std::vector<float> w(K);
      for (int b = 0; b < nb; ++b)
        for (int ib = 0; ib < 8; ++ib) iq_sub_dequant(fm, row + size_t(b) * kIqBlockBytes[fm], ib, &w[b * 256 + ib * 32]);
      for (uint32_t k = 0; k < K; ++k) { ++checks; if (memcmp(&w[k], &v[fm].rec[size_t(n) * K + k], 4)) ++bad_w; }
      for (int r = 0; r < 16; ++r) {  // independent dot: same documented order from the library's weights
        const float *xr = &x[size_t(r) * K];
        float lane[16];
        for (int l = 0; l < 16; ++l) {
          float a = 0.f;
          for (int s = l; s < nb * 8; s += 16) {
            float g[4];
            for (int q = 0; q < 4; ++q) { float t = 0.f; for (int j = 0; j < 8; ++j) t += v[fm].rec[size_t(n) * K + s * 32 + q * 8 + j] * xr[s * 32 + q * 8 + j]; g[q] = t; }
            a += (g[0] + g[1]) + (g[2] + g[3]);
          }
          lane[l] = a;
        }
        const float ref = iq_butterfly16(lane), got = iq_row_dot_ref(fm, row, nb, xr);
        ++checks; if (memcmp(&ref, &got, 4)) ++bad_d;
      }
    }
    // q8 path: (a) equals the library weights times the dequantised int8 activations up to fp32 rounding (checks the integer decode of every format),
    // (b) its distance to the exact path is the activation-rounding noise only.
    {
      long bad_q = 0; double worst_noise = 0, worst_int = 0;
      for (int r = 0; r < 16; ++r) {
        std::vector<int8_t> xq(K); std::vector<float> xd(K / 32); std::vector<int16_t> gs(K / 8);
        for (uint32_t b = 0; b < K / 32; ++b) iq_q8_block(&x[size_t(r) * K + b * 32], &xq[b * 32], xd[b], &gs[b * 4]);
        IqQ8 a{xq.data(), xd.data(), gs.data()};
        for (uint32_t n = 0; n < N; ++n) {
          const uint8_t *row = v[fm].raw.data() + size_t(n) * rb;
          double ref = 0, mag = 0, exact = 0;
          for (uint32_t k = 0; k < K; ++k) {
            const double wx = double(v[fm].rec[size_t(n) * K + k]) * double(xq[k]) * double(xd[k / 32]);
            ref += wx; mag += std::fabs(wx); exact += double(v[fm].rec[size_t(n) * K + k]) * double(x[size_t(r) * K + k]);
          }
          const double got = iq_row_dot_q8_ref(fm, row, nb, a);
          const double e1 = std::fabs(got - ref) / (mag + 1e-30), e2 = std::fabs(got - exact) / (mag + 1e-30);
          worst_int = std::max(worst_int, e1); worst_noise = std::max(worst_noise, e2);
          if (e1 > 2e-5) ++bad_q;
          ++checks;
        }
      }
      printf("  q8 path: integer-decode mismatches %ld of %u (worst rel %.2e), worst distance to exact path %.2e of sum|wx|\n", bad_q, N * 16, worst_int, worst_noise);
      fails += bad_q > 0;
    }
    printf("format %u (%d B/block): dequant mismatches %ld of %u, dot mismatches %ld of %u\n", fm, kIqBlockBytes[fm], bad_w, N * K, bad_d, N * 16);
    fails += bad_w + bad_d > 0;
  }
  printf("%s (%d checks)\n", fails ? "FAIL" : "PASS", checks);
  return fails != 0;
}
