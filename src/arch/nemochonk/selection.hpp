#pragma once
#include <algorithm>

namespace xenithium::nemochonk {
struct Layer;
// Return one FP32 winner per row, retaining the smallest token ID on ties.
// A non-finite score anywhere in a row invalidates the entire reduction.
struct Winner {
  int id;
  float score, second;
};
void pick_rows(Layer &l, const float *logits, int rows, int cols, int *scratch, Winner *winners,
               bool runner_up = false);
inline Winner merge_winners(Winner lo, Winner hi, int width) {
  if (unsigned(lo.id) >= unsigned(width) || unsigned(hi.id) >= unsigned(width))
    return {-1, 0.f, 0.f};
  if (hi.score > lo.score)
    return {hi.id + width, hi.score, std::max(lo.score, hi.second)};
  return {lo.id, lo.score, std::max(hi.score, lo.second)};
}
} // namespace xenithium::nemochonk
