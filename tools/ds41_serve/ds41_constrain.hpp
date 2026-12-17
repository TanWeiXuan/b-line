// c762: constrained picks in the DeepSeek-1214 engine process (structured output and tool_choice "required" / a named function,
// sent by B-Line's server as a constraint's wire form, compiled here by text::WireConstraints against this process's tokenizer).
// Mirrors the Qwen engine (core/batch_engine.cpp sample_rows + core::Sampler::prepare): the tokens the constraint does not allow
// are -inf before the pick, an allowed set with no finite logit is ignored, the picked token is fed to the constraint.
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "ds41_1214_core.hpp"
#include "xenithium/core/engine.hpp"

namespace c762 {

// The logits row is changed in place (masked); the non-finite count reported is the raw row's.
inline c673::SampleResult pick(std::vector<float> &logits, xenithium::core::TokenConstraint *tc, double temperature, double top_p, std::mt19937_64 &rng, int top_k = 0) {
  if (!tc) return c673::sample_next_token(logits, temperature, top_p, rng, top_k);
  const uint64_t *m = tc->allowed();
  int raw_nf = -1;
  if (m) {
    const size_t V = logits.size();
    bool any = false;
    for (size_t i = 0; i < V && !any; ++i) any = ((m[i >> 6] >> (i & 63)) & 1) && std::isfinite(logits[i]);
    if (any) {
      raw_nf = 0;
      for (size_t i = 0; i < V; ++i) {
        if (!std::isfinite(logits[i])) ++raw_nf;
        if (!((m[i >> 6] >> (i & 63)) & 1)) logits[i] = -INFINITY;
      }
    } else {  // the pick below is free; the constraint then sees a token it did not allow and stays off for the rest of the request
      std::fprintf(stderr, "c762: constraint mask has no allowed token with a finite logit: this pick is unconstrained, the constraint ends here\n");
    }
  }
  c673::SampleResult sr = c673::sample_next_token(logits, temperature, top_p, rng, top_k);
  if (raw_nf >= 0) sr.nonfinite = raw_nf;
  tc->accept(sr.token);
  return sr;
}

}  // namespace c762
