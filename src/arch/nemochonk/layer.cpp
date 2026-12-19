#include "layer.hpp"
#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::nemochonk {
using bf = sycl::ext::oneapi::bfloat16;
bf *Layer::cast_input(const float *x, int rows, int k) {
  if (!converted)
    converted = alloc<bf>((id == 40 ? 4 : kRows) * 12288);
  auto a = converted;
  record(q.parallel_for(sycl::range<1>(rows * k), [=](sycl::id<1> i) { a[i] = bf(x[i]); }), "cast");
  return a;
}
void Layer::project(const std::string &key, const bf *a, float *y, int rows) {
  const auto &t = tensors.at(key);
  auto gemm = kernels::dense_gemm(
      q, rows, a, {t.data, t.row_scale, t.row_scale ? kernels::DenseKind::i8 : kernels::DenseKind::bf16, t.n, t.k}, y);
  if (events)
    events->add(gemm, key);
}
void Layer::mv(const std::string &key, const float *x, float *y, int rows) {
  const auto &t = tensors.at(key);
  const int n = t.n, k = t.k;
  if (t.bf16 && n % 16 == 0) {
    project(key, cast_input(x, rows, k), y, rows);
    return;
  }
  // Route scores and the small projections with <16 or unaligned outputs.
  const float *w = static_cast<const float *>(t.data);
  const bf *h = static_cast<const bf *>(t.data);
  const bool half = t.bf16;
  if (tile_router && !half && rows > 1 && key == "ffn_gate_inp.weight") {
    // Keep the scalar kernel's 128 lanes and FMA order for each score.
    // Only the weight load is shared across input rows. Zero padding
    // belongs in registers, never past the last input row.
    auto project = [&]<int M>() {
      const size_t groups = size_t(n) * ((rows + M - 1) / M);
      return q.parallel_for(sycl::nd_range<1>(groups * 128, 128), [=](sycl::nd_item<1> it) {
        const int index = it.get_group(0), row = index % n, base = index / n * M;
        float sum[M] = {};
        for (int j = it.get_local_id(0); j < k; j += 128) {
          const float wij = w[row * k + j];
#pragma unroll
          for (int r = 0; r < M; ++r)
            if (base + r < rows)
              sum[r] = sycl::fma(x[(base + r) * k + j], wij, sum[r]);
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
          float v = sycl::reduce_over_group(it.get_group(), sum[r], sycl::plus<float>());
          if (it.get_local_id(0) == 0 && base + r < rows)
            y[(base + r) * n + row] = v;
        }
      });
    };
    auto ev = rows == 2 ? project.template operator()<2>()
              : rows == 3 ? project.template operator()<3>()
              : rows <= 4 ? project.template operator()<4>()
                          : project.template operator()<8>();
    if (events)
      events->add(ev, key);
    return;
  }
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
