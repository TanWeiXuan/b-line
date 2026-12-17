// deepseek41 host reference: top-k with the exact tie order of torch.topk(largest=True) on a CPU float32 row.
// Our port on Xenithium (Niluthon, Apache-2.0); the selection algorithm mirrors PyTorch's CPU kernel (BSD-3-Clause, aten/native/cpu/SortingKernel.cpp
// topk_impl_loop), which the DeepSeek reference (MIT) calls in Gate.forward, Indexer and the candidate-block pick.
#pragma once

#include <cstdint>
#include <vector>

namespace xenithium::arch::deepseek41::ref {

// Writes the ids of the k largest values of v[0..n) into out[0..k). Equal values are broken the way torch CPU breaks them (libstdc++
// std::partial_sort when k * 64 <= n, else std::nth_element and, when `sorted`, std::sort of the first k - 1). NaN counts as largest.
// sorted = true: best first (torch default). sorted = false: the k ids in torch's unspecified-but-deterministic order.
// The result depends on the exact algorithm, so tests compare it with real torch output (tests/data/ds41/golden_torch.txt).
void topk_torch_cpu(const float *v, int n, int k, bool sorted, int *out);

}  // namespace xenithium::arch::deepseek41::ref
