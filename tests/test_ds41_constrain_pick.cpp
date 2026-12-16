// c762: the DeepSeek-1214 engine process's constrained pick (tools/ds41_serve/ds41_constrain.hpp, c762::pick), host only: without a constraint it is
// c673::sample_next_token; with one the disallowed tokens never win (greedy and sampled), the allowed token with the best logit is picked, the
// non-finite count is the raw row's, the picked token is fed to the constraint; a mask with no bit, or with no finite allowed logit, is ignored
// (core::Sampler::prepare's rule) and the free pick is still fed (the constraint then fails open, as on the Qwen path); a null mask (a constraint
// still waiting for </think>) changes nothing.
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../tools/ds41_serve/ds41_constrain.hpp"

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

constexpr size_t kV = 300;  // a vocabulary that is not a multiple of 64

// A scripted constraint: allowed() returns the mask of `allow` (or null when `wait`), accept() records the tokens.
struct FakeConstraint final : xenithium::core::TokenConstraint {
  std::set<int32_t> allow;
  bool wait = false, empty_words = false;
  std::vector<uint64_t> words;
  std::vector<int32_t> fed;
  const uint64_t *allowed() override {
    if (wait) return nullptr;
    words.assign((kV + 63) / 64, 0);
    if (!empty_words)
      for (int32_t t : allow) words[static_cast<size_t>(t) >> 6] |= 1ull << (t & 63);
    return words.data();
  }
  void accept(int32_t token) override { fed.push_back(token); }
};

std::vector<float> row(uint64_t seed) {
  std::mt19937_64 r(seed);
  std::normal_distribution<float> n(0.0f, 2.0f);
  std::vector<float> v(kV);
  for (auto &x : v) x = n(r);
  return v;
}
int32_t argmax(const std::vector<float> &v, const std::set<int32_t> *only = nullptr) {
  int32_t b = -1;
  for (size_t i = 0; i < v.size(); ++i)
    if (std::isfinite(v[i]) && (!only || only->count(static_cast<int32_t>(i))) && (b < 0 || v[i] > v[static_cast<size_t>(b)])) b = static_cast<int32_t>(i);
  return b;
}
}  // namespace

int main() {
  std::mt19937_64 rng(1);
  // 1. no constraint: exactly c673::sample_next_token
  {
    std::vector<float> a = row(7), b = a;
    std::mt19937_64 r1(5), r2(5);
    const auto x = c762::pick(a, nullptr, 0.0, 1.0, r1);
    const auto y = c673::sample_next_token(b, 0.0, 1.0, r2);
    check(x.token == y.token && x.token == argmax(b), "no constraint: the plain greedy pick");
    std::vector<float> c = row(8), d = c;
    std::mt19937_64 r3(9), r4(9);
    check(c762::pick(c, nullptr, 0.8, 0.9, r3).token == c673::sample_next_token(d, 0.8, 0.9, r4).token, "no constraint: the plain sampled pick (same rng)");
  }
  // 2. greedy under a mask: the best allowed token, fed to the constraint; the raw row's non-finite count
  {
    std::vector<float> v = row(11);
    v[3] = NAN;
    v[200] = INFINITY;  // non-finite: never picked, counted
    const int32_t best = argmax(v);
    FakeConstraint fc;
    fc.allow = {5, 77, 150, 299, 3};
    fc.allow.erase(best);
    const std::set<int32_t> fin = {5, 77, 150, 299};
    const int32_t want = argmax(v, &fin);
    const auto r = c762::pick(v, &fc, 0.0, 1.0, rng);
    check(r.token == want, "mask, greedy: the best allowed token (" + std::to_string(r.token) + " vs " + std::to_string(want) + ")");
    check(fc.fed.size() == 1 && fc.fed[0] == r.token, "mask, greedy: the picked token is fed to the constraint");
    check(r.nonfinite == 2, "mask: the non-finite count is the raw row's (2), not the masked tokens (" + std::to_string(r.nonfinite) + ")");
  }
  // 3. sampled under a mask: 2000 picks at temperature 1, top_p 1: only allowed tokens, and more than one of them
  {
    FakeConstraint fc;
    fc.allow = {0, 63, 64, 128, 299};
    std::set<int32_t> seen;
    bool only = true;
    for (int i = 0; i < 2000; ++i) {
      std::vector<float> v(kV, 0.0f);
      for (int32_t t : fc.allow) v[static_cast<size_t>(t)] = -1.0f;  // the allowed ones are not the best of the raw row
      const auto r = c762::pick(v, &fc, 1.0, 1.0, rng);
      only &= fc.allow.count(r.token) == 1;
      seen.insert(r.token);
    }
    check(only, "mask, sampled: 2000 picks, every one allowed");
    check(seen.size() == fc.allow.size(), "mask, sampled: every allowed token comes up (" + std::to_string(seen.size()) + " of 5)");
    check(fc.fed.size() == 2000, "mask, sampled: every pick fed");
  }
  // 4. masks that are ignored: no bit set, or no allowed token with a finite logit; a null mask (waiting for </think>)
  {
    std::vector<float> v = row(21), w = v;
    FakeConstraint fc;
    fc.empty_words = true;
    const auto r = c762::pick(v, &fc, 0.0, 1.0, rng);
    check(r.token == argmax(w) && fc.fed.size() == 1 && fc.fed[0] == r.token, "empty mask: ignored (the plain pick), still fed");
    std::vector<float> u = row(22), u2 = u;
    u[10] = NAN;
    u[20] = -INFINITY;
    FakeConstraint fd;
    fd.allow = {10, 20};
    const auto r2 = c762::pick(u, &fd, 0.0, 1.0, rng);
    u2[10] = NAN;
    u2[20] = -INFINITY;
    check(r2.token == argmax(u2), "no finite allowed logit: ignored (the plain pick)");
    std::vector<float> z = row(23), z2 = z;
    FakeConstraint fw;
    fw.wait = true;
    const auto r3 = c762::pick(z, &fw, 0.0, 1.0, rng);
    check(r3.token == argmax(z2) && fw.fed.size() == 1, "null mask (the constraint waits for </think>): the plain pick, fed");
  }
  std::printf("ds41-constrain-pick: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
