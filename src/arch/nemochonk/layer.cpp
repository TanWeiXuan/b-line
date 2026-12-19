#include "layer.hpp"
#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::nemochonk {
using bf = sycl::ext::oneapi::bfloat16;
void Layer::mv(const std::string &key, const float *x, float *y, int rows) {
  const auto &t = tensors.at(key);
  const int n = t.n, k = t.k;
  if (t.bf16 && n % 16 == 0) {
    if (!converted)
      converted = alloc<bf>((id == 40 ? 4 : kRows) * 12288);
    auto a = converted;
    auto cast = q.parallel_for(sycl::range<1>(rows * k), [=](sycl::id<1> i) { a[i] = bf(x[i]); });
    record(cast, "cast");
    auto gemm = kernels::dense_gemm(
        q, rows, a, {t.data, t.row_scale, t.row_scale ? kernels::DenseKind::i8 : kernels::DenseKind::bf16, n, k}, y);
    if (events)
      events->add(gemm, key);
    return;
  }
  // Route scores and the small projections with <16 or unaligned outputs.
  const float *w = static_cast<const float *>(t.data);
  const bf *h = static_cast<const bf *>(t.data);
  const bool half = t.bf16;
  auto gemm = q.parallel_for(sycl::nd_range<1>(size_t(n) * rows * 128, 128), [=](sycl::nd_item<1> it) {
    const int index = it.get_group(0), row = index % n, input = index / n;
    float v = 0;
    for (int j = it.get_local_id(0); j < k; j += 128) {
      const float wij = half ? float(h[row * k + j]) : w[row * k + j];
      v = sycl::fma(x[input * k + j], wij, v);
    }
    v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
    if (it.get_local_id(0) == 0)
      y[index] = v;
  });
  if (events)
    events->add(gemm, key);
}
void Layer::rms(const float *x, const float *scale, float *out, int n, float eps, int rows) {
  auto rms_event = q.parallel_for(sycl::nd_range<1>(rows * 256, 256), [=](sycl::nd_item<1> it) {
    const int base = it.get_group(0) * n;
    float v = 0;
    for (int i = it.get_local_id(0); i < n; i += 256)
      v += x[base + i] * x[base + i];
    float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / n + eps);
    for (int i = it.get_local_id(0); i < n; i += 256)
      out[base + i] = (x[base + i] * inv) * scale[i];
  });
  record(rms_event, "rms");
}
} // namespace xenithium::nemochonk
