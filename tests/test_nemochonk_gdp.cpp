// Independent sequential FP64 reference for the four-token FP32 chunk solve.
#include "../src/arch/nemochonk/gdp.hpp"
#include "../src/arch/nemochonk/layer.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace xenithium::nemochonk;

static void check(sycl::queue &q, int n) {
  constexpr int heads = 24, key = 128, value = 64, qw = heads * key, vw = heads * value;
  Layer l(q, 0, n);
  std::mt19937 seed(42 + n);
  auto random = [&](int size) {
    std::vector<float> x(size);
    for (auto &v : x)
      v = (int(seed() % 2049) - 1024) / 1024.f;
    return x;
  };
  auto qkv = random(n * (4 * qw + 3 * vw)), gate = random(n * vw), initial = random(vw * key);
  for (int i = 0; i < 4 * n * qw; i += key) {
    double ss = 1e-6;
    for (int j = 0; j < key; ++j)
      ss += qkv[i + j] * qkv[i + j];
    for (int j = 0; j < key; ++j)
      qkv[i + j] /= std::sqrt(ss);
  }
  auto decay = random(n * heads), beta = random(n * 3 * heads);
  for (size_t i = 0; i < decay.size(); ++i)
    decay[i] = i % 79 == 0 ? 0.f : i % 5 == 0 ? 1.f : .95f + .05f * decay[i];
  for (auto &v : beta)
    v = .5f + .5f * v;
  auto send = [&](const std::vector<float> &v) {
    auto *dst = l.alloc<float>(v.size());
    q.memcpy(dst, v.data(), v.size() * sizeof(float));
    return dst;
  };
  auto *s = send(initial), *y = l.alloc<float>(n * vw);
  chunk_gdp(l, n, send(qkv), send(decay), send(beta), send(gate), s, y, l.alloc<float>(gram_floats(n)));
  std::vector<double> state(initial.begin(), initial.end()), output(n * vw);
  for (int t = 0; t < n; ++t) {
    for (int r = 0; r < vw; ++r) {
      const int h = r / value;
      auto *a = state.data() + r * key;
      for (int k = 0; k < key; ++k)
        a[k] *= decay[t * heads + h];
      auto dot = [&](const float *x) {
        double sum = 0;
        for (int k = 0; k < key; ++k)
          sum += a[k] * x[k];
        return sum;
      };
      for (int u = t * 3; u < t * 3 + 3; ++u) {
        const auto *b = qkv.data() + (n + u) * qw + h * key;
        const double d = beta[u * heads + h] * (qkv[n * 4 * qw + u * vw + r] - dot(b));
        for (int k = 0; k < key; ++k)
          a[k] += d * b[k];
      }
      const double z = gate[t * vw + r];
      output[t * vw + r] = dot(qkv.data() + t * qw + h * key) / std::sqrt(key) * z / (1 + std::exp(-z));
    }
  }
  auto compare = [&](const char *name, float *ptr, const std::vector<double> &ref) {
    std::vector<float> got(ref.size());
    q.memcpy(got.data(), ptr, got.size() * sizeof(float)).wait_and_throw();
    double err = 0, norm = 0, peak = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      double d = got[i] - ref[i];
      err += d * d;
      norm += ref[i] * ref[i];
      peak = std::max(peak, std::abs(d));
    }
    std::cout << n << " rows " << name << " relative L2 " << std::sqrt(err / norm) << " max " << peak << '\n';
    if (!(err < norm * 1e-10 && peak < 1e-5))
      throw std::runtime_error("GDP chunk error");
  };
  compare("output", y, output);
  compare("state", s, state);
}

// Exercise the actual Layer dispatch for TP GDP-sized inputs. The CPU
// reference starts with unpacked signed weights and rounds the BF16 inputs
// independently. Include zero rows and a partial final row tile.
static void check_dense(sycl::queue &q) {
  constexpr int rows = 1024, k = 3072, n = 64;
  StageScratch pool(q, rows);
  Layer l(q, 0, rows, &pool);
  std::vector<int8_t> w(n * k), packed(n * k);
  std::vector<float> scales(n), got(rows * n);
  std::vector<Layer::bf> input(rows * k);
  std::mt19937 rng(45);
  for (auto &code : w)
    code = int(rng() % 255) - 127;
  for (auto &s : scales)
    s = (1 + rng() % 7) / 1024.f;
  for (int i = k; i < rows * k; ++i)
    input[i] = Layer::bf((int(rng() % 193) - 96) / 32.f);
  xenithium::kernels::pack_dense_i8(w.data(), n, k, packed.data());
  auto *a = l.alloc<Layer::bf>(rows * k);
  auto *b = l.alloc<int8_t>(n * k);
  auto *scale = l.alloc<float>(n);
  auto *out = l.alloc<float>(rows * n);
  q.memcpy(a, input.data(), input.size() * sizeof(Layer::bf));
  q.memcpy(b, packed.data(), packed.size());
  q.memcpy(scale, scales.data(), n * sizeof(float));
  // Check a full physical grid and tails against the step primitive.
  // Poison the destination to catch missing stores past the first 64 rows.
  auto *ref = l.alloc<float>(rows * n);
  std::vector<float> expected(rows * n);
  for (int first = 0; first < rows; first += 64)
    l.gemm(64, a + first * k, b, scale, n, k, ref + first * n);
  q.memcpy(expected.data(), ref, rows * n * sizeof(float)).wait_and_throw();
  for (int m : {129, 511, 1023, 1024}) {
    q.memset(out, 0xff, rows * n * sizeof(float));
    l.gemm(m, a, b, scale, n, k, out);
    q.memcpy(got.data(), out, rows * n * sizeof(float)).wait_and_throw();
    if (!std::equal(got.begin(), got.begin() + m * n, expected.begin()) ||
        (m < rows && !std::isnan(got[m * n])))
      throw std::runtime_error("wide dense grid or tail mismatch");
  }
  // Repack each N half independently. Include a partial final tile and
  // check every output column against the original unsplit projection.
  {
    using namespace xenithium::kernels;
    std::vector<int8_t> halves(n * k);
    const int plane = n * k / 2;
    for (int h = 0; h < 2; ++h)
      pack_dense_i8(w.data() + h * plane, n / 2, k, halves.data() + h * plane);
    auto *half = l.alloc<int8_t>(n * k);
    q.memcpy(half, halves.data(), halves.size());
    DenseWeights lo{half, scale, DenseKind::i8, n / 2, k};
    DenseWeights hi{half + plane, scale + n / 2, DenseKind::i8, n / 2, k};
    for (int m : {129, 1023, 1024}) {
      q.memset(out, 0xff, rows * n * sizeof(float));
      dense_prompt_pair(q, m, a, lo, hi, out, dense_auto_ksplit(n, k));
      q.memcpy(got.data(), out, rows * n * sizeof(float)).wait_and_throw();
      if (!std::equal(got.begin(), got.begin() + m * n, expected.begin()) ||
          (m < rows && !std::isnan(got[m * n])))
        throw std::runtime_error("paired dense projection mismatch");
    }
  }
  for (int m : {4, 37, 128}) {
    l.prefill = true;
    l.gemm(m, a, b, scale, n, k, out);
    q.memcpy(got.data(), out, m * n * sizeof(float)).wait_and_throw();
    std::vector<int8_t> codes(m * k);
    if (m > 4)
      q.memcpy(codes.data(), l.quantized, codes.size()).wait_and_throw();
    double err = 0, norm = 0;
    for (int r = 0; r < m; ++r) {
      std::vector<double> ref(n);
      for (int g = 0; g < k; g += 128) {
        const auto *x = input.data() + r * k + g;
        float peak = 0;
        for (int j = 0; j < 128; ++j)
          peak = std::max(peak, std::abs(float(x[j])));
        if (!peak)
          continue;
        for (int j = 0; j < 128; ++j) {
          float v = float(x[j]);
          if (m > 4) {
            const float code = std::nearbyint(v * (127.f / peak));
            if (code != codes[r * k + g + j])
              throw std::runtime_error("dense A8 code mismatch at " + std::to_string(r * k + g + j) +
                                       " cpu=" + std::to_string(code) +
                                       " device=" + std::to_string(codes[r * k + g + j]));
            v = code * (peak / 127.f);
          }
          for (int c = 0; c < n; ++c)
            ref[c] += v * w[c * k + g + j];
        }
      }
      for (int c = 0; c < n; ++c) {
        const double target = ref[c] * scales[c], delta = got[r * n + c] - target;
        err += delta * delta;
        norm += target * target;
      }
    }
    std::cout << m << " rows dense relative L2 " << std::sqrt(err / norm) << '\n';
    if (!(err < 1e-10 * norm))
      throw std::runtime_error("dense prompt kernel mismatch");
  }
}

int main() try {
  if (setenv("XEN_NEMO_DENSE_A8", "1", 1))
    throw std::runtime_error("cannot enable dense A8");
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  for (int n : {4, 5, 6, 7, 33, 128})
    check(q, n);
  check_dense(q);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
