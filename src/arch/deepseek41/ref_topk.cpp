// Host reference ops, part 5: top-k with torch's CPU tie order. See topk.hpp.
#include "xenithium/arch/deepseek41/topk.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace xenithium::arch::deepseek41::ref {

void topk_torch_cpu(const float *v, int n, int k, bool sorted, int *out) {
  if (k <= 0) return;
  if (k > n) k = n;
  std::vector<std::pair<float, int64_t>> queue(static_cast<size_t>(n));
  for (int j = 0; j < n; ++j) queue[j] = {v[j], j};
  // same comparator as torch (largest = true): NaN first, then greater
  auto comp = [](const std::pair<float, int64_t> &x, const std::pair<float, int64_t> &y) { return (std::isnan(x.first) && !std::isnan(y.first)) || (x.first > y.first); };
  if (static_cast<int64_t>(k) * 64 <= n) {
    std::partial_sort(queue.begin(), queue.begin() + k, queue.end(), comp);
  } else {
    std::nth_element(queue.begin(), queue.begin() + k - 1, queue.end(), comp);
    if (sorted) std::sort(queue.begin(), queue.begin() + k - 1, comp);
  }
  for (int j = 0; j < k; ++j) out[j] = static_cast<int>(queue[j].second);
}

}  // namespace xenithium::arch::deepseek41::ref
