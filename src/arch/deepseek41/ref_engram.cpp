// Host reference ops, part 4: the Engram n-gram hash and its gate.
// Formulas from the DeepSeek-V4.1 reference (engram.py, model.py Engram; DeepSeek, MIT licence). Our port on Xenithium (Niluthon, Apache-2.0).
#include <algorithm>
#include <cmath>
#include <set>
#include <string>

#include "xenithium/arch/deepseek41/ref.hpp"

namespace xenithium::arch::deepseek41::ref {

namespace {
uint64_t mulmod(uint64_t a, uint64_t b, uint64_t m) { return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m); }
uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) {
  uint64_t r = 1;
  a %= m;
  while (e) {
    if (e & 1) r = mulmod(r, a, m);
    a = mulmod(a, a, m);
    e >>= 1;
  }
  return r;
}
}  // namespace

bool is_prime(uint64_t n) {
  if (n < 2) return false;
  static const uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (uint64_t p : small) {
    if (n % p == 0) return n == p;
  }
  uint64_t d = n - 1;
  int s = 0;
  while (d % 2 == 0) {
    d /= 2;
    ++s;
  }
  for (uint64_t a : small) {  // these 12 bases are deterministic for every n < 3.3e24
    uint64_t x = powmod(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool comp = true;
    for (int i = 0; i < s - 1; ++i) {
      x = mulmod(x, x, n);
      if (x == n - 1) {
        comp = false;
        break;
      }
    }
    if (comp) return false;
  }
  return true;
}

std::vector<std::vector<std::vector<int64_t>>> engram_primes(int n_layers, int max_ngram, int heads, int64_t start) {
  std::vector<std::vector<std::vector<int64_t>>> out;
  std::set<int64_t> seen;
  for (int l = 0; l < n_layers; ++l) {
    std::vector<std::vector<int64_t>> per_ngram;
    for (int g = 0; g < max_ngram - 1; ++g) {
      std::vector<int64_t> sizes;
      int64_t cur = start - 1;
      for (int h = 0; h < heads; ++h) {
        int64_t cand = cur + 1;
        while (!is_prime(static_cast<uint64_t>(cand)) || seen.count(cand)) ++cand;
        cur = cand;
        seen.insert(cand);
        sizes.push_back(cand);
      }
      per_ngram.push_back(std::move(sizes));
    }
    out.push_back(std::move(per_ngram));
  }
  return out;
}

std::vector<std::vector<int64_t>> engram_offsets(const std::vector<std::vector<std::vector<int64_t>>> &primes) {
  std::vector<std::vector<int64_t>> out;
  for (const auto &layer : primes) {
    std::vector<int64_t> off;
    int64_t run = 0;
    for (const auto &per_ngram : layer)
      for (int64_t p : per_ngram) {
        off.push_back(run);
        run += p;
      }
    out.push_back(std::move(off));
  }
  return out;
}

void engram_hash_ids(const int64_t *compressed, int64_t pos, int max_ngram, int heads, const int64_t *mult, const std::vector<std::vector<int64_t>> &layer_primes,
                     const std::vector<int64_t> &layer_offsets, int64_t pad, int64_t *out) {
  constexpr int64_t kDead = -1;
  std::vector<int64_t> tok(static_cast<size_t>(max_ngram));
  bool blocked = false;
  for (int s = 0; s < max_ngram; ++s) {
    const int64_t src = compressed[std::max<int64_t>(pos - s, 0)];
    blocked = blocked || pos < s || src == kDead;
    tok[s] = blocked ? pad : src;
  }
  // int64 products wrap (two's complement) like the reference's torch / numpy tensors; done unsigned so overflow is defined behaviour
  auto mul = [](int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b)); };
  int64_t rolling = mul(tok[0], mult[0]);
  for (int i = 1; i < max_ngram; ++i) {
    rolling ^= mul(tok[i], mult[i]);
    for (int h = 0; h < heads; ++h) {
      const int64_t p = layer_primes[i - 1][h];
      int64_t m = rolling % p;
      if (m < 0) m += p;  // python / torch `%` with a positive divisor is never negative
      out[(i - 1) * heads + h] = m + layer_offsets[(i - 1) * heads + h];
    }
  }
}

std::string engram_check_multipliers(const int64_t *mult, int n, int64_t max_token_id) {
  for (int i = 0; i < n; ++i) {
    if (mult[i] <= 0) return "multiplier " + std::to_string(i) + " is not positive";
    if ((mult[i] & 1) == 0) return "multiplier " + std::to_string(i) + " is even (the reference keeps them odd)";
    int64_t prod;
    if (__builtin_mul_overflow(max_token_id, mult[i], &prod)) return "multiplier " + std::to_string(i) + " times the largest token id overflows int64 (the reference bounds it)";
  }
  return "";
}

void engram_gate(float *h, int hc, int d, const float *key, const float *value, const float *q_weight, const float *k_weight, double eps, bool open) {
  for (int c = 0; c < hc; ++c) {
    float *hc_row = h + static_cast<int64_t>(c) * d;
    const float *k = key + static_cast<int64_t>(c) * d;
    double hh = 0, kk = 0, dot = 0;
    for (int i = 0; i < d; ++i) {
      hh += static_cast<double>(hc_row[i]) * hc_row[i];
      kk += static_cast<double>(k[i]) * k[i];
      const double w = static_cast<double>(q_weight[static_cast<int64_t>(c) * d + i]) * k_weight[static_cast<int64_t>(c) * d + i];
      dot += static_cast<double>(hc_row[i]) * w * k[i];
    }
    const double rstd = (1.0 / std::sqrt(hh / d + eps)) * (1.0 / std::sqrt(kk / d + eps));
    dot = dot * rstd / std::sqrt(static_cast<double>(d));
    const double sq = std::sqrt(std::max(std::fabs(dot), 1e-6));
    const double gate = open ? 1.0 / (1.0 + std::exp(-std::copysign(sq, dot))) : 0.0;
    for (int i = 0; i < d; ++i) hc_row[i] = static_cast<float>(hc_row[i] + gate * value[i]);
  }
}

}  // namespace xenithium::arch::deepseek41::ref
