#pragma once

namespace xenithium::nemochonk {
struct Layer;

// One stream of Gated Delta Product state for one recurrent layer.
// Layer owns all allocations. Calls enqueue work on its in-order queue.
struct Gdp {
  explicit Gdp(Layer &l);
  void reset(Layer &l);
  void replay(int pos);
  void cancel_recording(int pos);
  static constexpr int snapshot_floats = 3 * 16896 + 24 * 128 * 64;
  void save(float *dst) const;
  void restore(const float *src, int pos);
  void step(Layer &l, const float *x, float *out, int pos, int rows = 1);

private:
  const Layer *owner_;
  int next_ = 0;
  float *history_, *state_, *qkv_, *decay_, *beta_, *gate_, *result_;
  const float *conv_, *a_, *dt_, *norm_;
};
} // namespace xenithium::nemochonk
