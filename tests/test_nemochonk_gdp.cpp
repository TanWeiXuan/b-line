// Independent sequential FP64 reference for the four-token FP32 chunk solve.
#include "../src/arch/nemochonk/gdp.hpp"
#include "../src/arch/nemochonk/layer.hpp"
#include <algorithm>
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

int main() try {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  for (int n : {4, 5, 6, 7, 33, 128})
    check(q, n);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
