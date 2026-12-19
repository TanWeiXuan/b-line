#include "gdp.hpp"
#include "layer.hpp"

#include <stdexcept>

namespace xenithium::nemochonk {
namespace {
// NemoChonk Nano 95B A7B Preview. The GGUF converter stores the K, V,
// beta and corresponding convolution weights in update-major order.
constexpr int heads = 24, key = 128, value = 64, updates = 3;
constexpr int q_width = heads * key, v_width = heads * value;
constexpr int v_offset = (1 + updates) * q_width;
constexpr int channels = v_offset + updates * v_width;
constexpr int history_size = 3 * channels;
constexpr int state_size = v_width * key;

void check_dims(const Layer &l, const char *name, int k, int n) {
  const auto &t = l.tensors.at(name);
  if (t.k != k || t.n != n || t.experts != 1)
    throw std::runtime_error(std::string("NemoChonk GDP matrix dimensions: ") + name);
}

const float *vector_param(const Layer &l, const char *name, size_t count) {
  const float *p = l.param(name);
  if (l.tensors.at(name).bytes != count * sizeof(float))
    throw std::runtime_error(std::string("NemoChonk GDP parameter length: ") + name);
  return p;
}

inline float sigmoid(float x) {
  return 1.0f / (1.0f + sycl::exp(-x));
}
} // namespace

Gdp::Gdp(Layer &l) : owner_(&l) {
  if (!l.q.is_in_order())
    throw std::invalid_argument("GDP requires an in-order queue");
  check_dims(l, "attn_q.weight", 3072, q_width);
  check_dims(l, "attn_k.weight", 3072, updates * q_width);
  check_dims(l, "attn_v.weight", 3072, updates * v_width);
  check_dims(l, "attn_gate.weight", 3072, v_width);
  check_dims(l, "ssm_alpha.weight", 3072, heads);
  check_dims(l, "ssm_beta.weight", 3072, heads * updates);
  check_dims(l, "attn_output.weight", v_width, 3072);
  conv_ = vector_param(l, "ssm_conv1d.weight", 4 * channels);
  a_ = vector_param(l, "ssm_a.weight", heads);
  dt_ = vector_param(l, "ssm_dt.bias", heads);
  norm_ = vector_param(l, "ssm_norm.weight", v_width);

  history_ = l.alloc<float>(history_size);
  state_ = l.alloc<float>(state_size);
  qkv_ = l.alloc<float>(kRows * channels);
  decay_ = l.alloc<float>(kRows * heads);
  beta_ = l.alloc<float>(kRows * heads * updates);
  gate_ = l.alloc<float>(kRows * v_width);
  result_ = l.alloc<float>(kRows * v_width);
  reset(l);
}

void Gdp::reset(Layer &l) {
  if (&l != owner_)
    throw std::logic_error("GDP state belongs to another layer");
  l.q.memset(history_, 0, history_size * sizeof(float));
  l.q.memset(state_, 0, state_size * sizeof(float));
  next_ = 0;
}

static_assert(Gdp::snapshot_floats == state_size + history_size);
void Gdp::save(float *dst) const {
  owner_->q.memcpy(dst, history_, history_size * sizeof(float));
  owner_->q.memcpy(dst + history_size, state_, state_size * sizeof(float));
}
void Gdp::restore(const float *src, int pos) {
  owner_->q.memcpy(history_, src, history_size * sizeof(float));
  owner_->q.memcpy(state_, src + history_size, state_size * sizeof(float));
  next_ = pos;
}

void Gdp::cancel_recording(int pos) {
  if (next_ != pos && next_ != pos + 1)
    throw std::logic_error("GDP recording position");
  next_ = pos;
}

void Gdp::replay(int pos) {
  if (pos != next_ || pos >= owner_->ctx)
    throw std::logic_error("invalid GDP graph position");
  ++next_;
}

// The last row is already live. Keep only the three possible earlier
// prefixes, including the rolling convolution, on the owning card.
void Gdp::commit_prefix(int count, int end) {
  if (!tape_ || count < 1 || count > 3 || end >= next_ || next_ - end + count > 4)
    throw std::logic_error("invalid GDP partial commit");
  restore(tape_ + (count - 1) * snapshot_floats, end);
}
void Gdp::step(Layer &l, const float *x, float *out, int pos, int rows, bool verify) {
  if (verify && rows > 4)
    throw std::logic_error("verify width");
  if (verify && rows > 1 && !tape_)
    tape_ = l.alloc<float>(3 * snapshot_floats);
  auto *tape = verify ? tape_ : nullptr;
  if (&l != owner_ || pos != next_ || rows < 1 || rows > kRows || pos > l.ctx - rows)
    throw std::logic_error("GDP expects consecutive positions after reset");
  float *qkv = qkv_, *history = history_, *state = state_, *decay = decay_;
  float *beta = beta_, *gate = gate_, *result = result_;
  const float *conv = conv_, *a = a_, *dt = dt_, *norm = norm_;

  l.mv("attn_q.weight", x, qkv, rows);
  l.mv("attn_k.weight", x, qkv + rows * q_width, rows);
  l.mv("attn_v.weight", x, qkv + rows * v_offset, rows);
  l.mv("ssm_alpha.weight", x, decay, rows);
  l.mv("ssm_beta.weight", x, beta, rows);
  l.mv("attn_gate.weight", x, gate, rows);

  // Three raw samples per channel. The newest sample uses tap 3. Each
  // Q/K group spans one head, so the normalization is entirely local.
  auto conv_event = l.q.parallel_for(sycl::nd_range<1>(channels, key), [=](sycl::nd_item<1> it) {
    const int i = it.get_global_linear_id();
    const float *w = conv + 4 * i;
    // Three projection planes, each row-major. Keep this channel's rolling
    // history local until the last position, with no inter-position races.
    float x0 = history[i], x1 = history[channels + i], x2 = history[2 * channels + i];
    const int start = i < q_width ? 0 : i < v_offset ? q_width : v_offset;
    const int stride = i < q_width ? q_width : i < v_offset ? updates * q_width : updates * v_width;
    for (int r = 0; r < rows; ++r) {
      const int off = start * rows + r * stride + i - start;
      const float x3 = qkv[off];
      const float z = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
      float y = z * sigmoid(z);
      if (i < v_offset) {
        const float ss = sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>());
        y *= sycl::rsqrt(ss + 1e-6f);
      }
      qkv[off] = y;
      x0 = x1;
      x1 = x2;
      x2 = x3;
      if (tape && r + 1 < rows) {
        auto *p = tape + r * snapshot_floats + i;
        p[0] = x0;
        p[channels] = x1;
        p[2 * channels] = x2;
      }
      if (i < heads * updates)
        beta[r * heads * updates + i] = sigmoid(beta[r * heads * updates + i]);
      if (i < heads) {
        // The source GGUF has already converted A_log to -exp(A_log).
        const float u = decay[r * heads + i] + dt[i];
        const float softplus = sycl::fmax(u, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
        decay[r * heads + i] = sycl::exp(a[i] * softplus);
      }
    }
    history[i] = x0;
    history[channels + i] = x1;
    history[2 * channels + i] = x2;
  });
  l.record(conv_event, "gdp_conv");

  // Each subgroup owns one [head, value] row. Keep the 128 coefficients
  // in registers across all three updates. Padding V to a square state
  // would add 64 independent, permanently zero rows per head.
  constexpr int lanes = 16, span = key / lanes;
  auto state_event = l.q.parallel_for(sycl::nd_range<1>(v_width * lanes, 128),
                                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int row = it.get_group_linear_id() * (128 / lanes) + sg.get_group_linear_id();
    const int h = row / value;
    float *s = state + row * key + lane;
    float acc[span];
    for (int i = 0; i < span; ++i)
      acc[i] = s[i * lanes];
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < span; ++i)
        acc[i] *= decay[r * heads + h];
      for (int t = 0; t < updates; ++t) {
        const float *k = qkv + (rows + r * updates + t) * q_width + h * key + lane;
        float dot = 0;
        for (int i = 0; i < span; ++i)
          dot += acc[i] * k[i * lanes];
        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
        const float delta =
            beta[(r * updates + t) * heads + h] * (qkv[rows * v_offset + (r * updates + t) * v_width + row] - dot);
        for (int i = 0; i < span; ++i)
          acc[i] += delta * k[i * lanes];
      }
      float dot = 0;
      for (int i = 0; i < span; ++i) {
        dot += acc[i] * qkv[r * q_width + h * key + i * lanes + lane];
      }
      dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
      if (tape && r + 1 < rows)
        for (int i = 0; i < span; ++i)
          tape[r * snapshot_floats + history_size + row * key + lane + i * lanes] = acc[i];
      if (lane == 0)
        result[r * v_width + row] =
            (dot * 0.08838834764831845f) * (gate[r * v_width + row] * sigmoid(gate[r * v_width + row]));
    }
    for (int i = 0; i < span; ++i)
      s[i * lanes] = acc[i];
  });
  l.record(state_event, "gdp_state");

  // Apply the output gate before per-head RMS normalization.
  auto norm_event = l.q.parallel_for(sycl::nd_range<1>(rows * v_width, value), [=](sycl::nd_item<1> it) {
    const int i = it.get_global_linear_id();
    const float y = result[i];
    const float ss = sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>());
    result[i] = y * sycl::rsqrt(ss / value + 1e-5f) * norm[i % v_width];
  });
  l.record(norm_event, "gdp_norm");
  l.mv("attn_output.weight", result, out, rows);
  next_ += rows;
}
} // namespace xenithium::nemochonk
