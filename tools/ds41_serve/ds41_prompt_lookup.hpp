// c749: prompt-lookup drafting (idea: mw00/project-maya, no licence, no code used; own implementation). Host-only.
// History = prompt + emitted ids; the last emitted id is the token being fed. A trigram index over the history is built once (the prompt) and extended by the new
// ids of each call; of the (<= 16) latest earlier occurrences of the current last trigram the one with the longest backward match (<= 8) wins (ties: the latest);
// the draft is the span after it, cut at the start of the current suffix, at most `cap` ids. Every draft is verified by the trunk, so greedy output is unchanged.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace c673 {

class PromptLookup {
 public:
  explicit PromptLookup(const std::vector<int32_t> &prompt) : P_(prompt.size()), hist_(prompt) { hist_.reserve(prompt.size() + 4096); }
  // emitted: every id emitted so far (first token included); returns the number of draft ids written to o (0 = no match)
  int draft(const std::vector<int32_t> &emitted, int cap, int32_t *o) {
    hist_.resize(P_);
    hist_.insert(hist_.end(), emitted.begin(), emitted.end());
    const int64_t Ln = static_cast<int64_t>(hist_.size());
    // index every trigram that starts at <= Ln - 4: the current suffix (start Ln - 3) is never its own match
    for (; indexed_ + 4 <= static_cast<size_t>(Ln); ++indexed_) idx_[key(indexed_)].push_back(static_cast<int32_t>(indexed_));
    if (Ln < 4 || cap < 1) return 0;
    const auto it = idx_.find(key(static_cast<size_t>(Ln - 3)));
    if (it == idx_.end()) return 0;
    int best_len = 0, tried = 0;
    int64_t best_st = -1;
    for (auto r = it->second.rbegin(); r != it->second.rend() && tried < 16; ++r, ++tried) {
      int m = 0;
      while (m < 8 && *r + 2 - m >= 0 && hist_[static_cast<size_t>(*r + 2 - m)] == hist_[static_cast<size_t>(Ln - 1 - m)]) ++m;
      if (m > best_len) best_len = m, best_st = *r;
    }
    if (best_st < 0) return 0;
    int got = 0;
    for (int64_t q = best_st + 3; q < Ln - best_len && got < cap; ++q) o[got++] = hist_[static_cast<size_t>(q)];
    return got;
  }

 private:
  uint64_t key(size_t i) const { return (static_cast<uint64_t>(static_cast<uint32_t>(hist_[i])) << 42) ^ (static_cast<uint64_t>(static_cast<uint32_t>(hist_[i + 1])) << 21) ^ static_cast<uint64_t>(static_cast<uint32_t>(hist_[i + 2])); }
  size_t P_;
  std::vector<int32_t> hist_;
  std::unordered_map<uint64_t, std::vector<int32_t>> idx_;
  size_t indexed_ = 0;
};

}  // namespace c673
