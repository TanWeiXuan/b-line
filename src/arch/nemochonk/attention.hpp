#pragma once

#include "layer.hpp"
#include <cstdint>

namespace xenithium::nemochonk {

// NemoChonk Nano Preview, one causal sequence. The owning Layer supplies the
// in-order queue and owns all allocations. No KV is shared between layers.
struct Attention {
  explicit Attention(Layer &l);
  void reset(Layer &l);
  // The engine invalidates snapshots on writes below their prefix.
  void rewind(int pos) {
    if (pos < 0 || pos > next_)
      throw std::logic_error("attention rewind outside live prefix");
    next_ = pos;
  }
  // Prime the draft cache from known target pairs without computing queries.
  void append(Layer &l, const float *x, int pos, int rows);
  void step(Layer &l, const float *x, float *out, int pos, int rows = 1);

private:
  Layer *owner_;
  int next_ = 0;
  sycl::half *keys_, *values_, *index_keys_;
  float *query_, *key_, *value_, *result_, *partials_;
  float *index_key_, *normal_, *index_query_, *head_weights_;
  uint32_t *ranks_;
  int32_t *selected_;
};

} // namespace xenithium::nemochonk
