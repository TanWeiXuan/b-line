// c171 (qwen4-parity): the n-gram repetition stop production vLLM ran for Qwen3.8 (patch B70-0010,
// B70_DEFAULT_REPETITION_DETECTION="max=1,min=1,count=128"), which the vLLM -> Xenithium switch (switch-1203) left out.
// Header-only so the host gate drives the very code the server runs. Semantics, copied from vLLM's
// RepetitionDetectionParams and the B70-0010 patch:
//   * a choice stops with finish_reason "repetition" once its generated tokens END with one pattern of L tokens
//     (min_pattern_size <= L <= max_pattern_size) repeated min_count times back to back (reasoning tokens count too);
//   * the server default comes from --repetition-detection SPEC (XEN_REPETITION_DETECTION when the flag is not given):
//     "max=1,min=1,count=128" (each key optional: max 1, min 1, count 128); empty = off;
//   * a request's own repetition_detection wins: an object {max_pattern_size, min_pattern_size, min_count} (missing keys:
//     vLLM's defaults) or null (= off for this request); absent = the server default.
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::server {

struct RepetitionSpec {
  bool on = false;
  int max_pattern = 1;  // longest pattern (tokens)
  int min_pattern = 1;  // shortest pattern (tokens)
  int min_count = 128;  // repeats of the pattern that end the choice
};

inline constexpr int kRepetitionMaxPattern = 64;     // bounds that keep the per-token work and the window small
inline constexpr int kRepetitionMaxCount = 100000;

inline std::string repetition_trim(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  std::string o = s.substr(a, b - a);
  for (char &c : o) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return o;
}

inline bool repetition_valid(const RepetitionSpec &s, std::string &err) {
  if (s.min_pattern < 1 || s.max_pattern < s.min_pattern || s.max_pattern > kRepetitionMaxPattern) {
    err = "repetition detection: pattern sizes need 1 <= min <= max <= " + std::to_string(kRepetitionMaxPattern);
    return false;
  }
  if (s.min_count < 2 || s.min_count > kRepetitionMaxCount) {
    err = "repetition detection: count needs 2.." + std::to_string(kRepetitionMaxCount);
    return false;
  }
  return true;
}

// "max=1,min=1,count=128" (vLLM's env spelling; the long names max_pattern_size / min_pattern_size / min_count work too).
// Empty = off. false + err on a malformed entry.
inline bool parse_repetition_spec(const std::string &spec, RepetitionSpec &s, std::string &err) {
  s = RepetitionSpec{};
  if (repetition_trim(spec).empty() || repetition_trim(spec) == "off") return true;
  size_t a = 0;
  while (a <= spec.size()) {
    size_t b = spec.find(',', a);
    if (b == std::string::npos) b = spec.size();
    const std::string kv = spec.substr(a, b - a);
    a = b + 1;
    if (repetition_trim(kv).empty()) continue;
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) { err = "repetition detection: '" + kv + "' is not key=value"; return false; }
    const std::string k = repetition_trim(kv.substr(0, eq)), v = repetition_trim(kv.substr(eq + 1));
    char *end = nullptr;
    const long x = std::strtol(v.c_str(), &end, 10);
    if (v.empty() || *end != '\0') { err = "repetition detection: '" + kv + "' needs an integer"; return false; }
    if (k == "max" || k == "max_pattern_size") s.max_pattern = static_cast<int>(std::clamp<long>(x, -1L, kRepetitionMaxPattern + 1L));
    else if (k == "min" || k == "min_pattern_size") s.min_pattern = static_cast<int>(std::clamp<long>(x, -1L, kRepetitionMaxPattern + 1L));
    else if (k == "count" || k == "min_count") s.min_count = static_cast<int>(std::clamp<long>(x, -1L, kRepetitionMaxCount + 1L));
    else { err = "repetition detection: unknown key '" + k + "' (max, min, count)"; return false; }
  }
  if (!repetition_valid(s, err)) return false;
  s.on = true;
  return true;
}

// The request's effective spec: its own repetition_detection (object or null) wins over the server default.
// false + err on a malformed field (the caller answers 400).
inline bool repetition_for(const RepetitionSpec &server_default, const json::Value &r, RepetitionSpec &out, std::string &err) {
  out = server_default;
  const json::Value *v = r.get("repetition_detection");
  if (!v) return true;
  if (v->is_null()) {
    out = RepetitionSpec{};
    return true;
  }
  if (!v->is_object()) {
    err = "repetition_detection must be an object {max_pattern_size, min_pattern_size, min_count} or null";
    return false;
  }
  RepetitionSpec s;
  auto rd = [&](const char *k, int &dst) {
    const json::Value *x = v->get(k);
    if (!x || x->is_null()) return true;
    if (!x->is_int()) {
      err = std::string("repetition_detection.") + k + " must be an integer";
      return false;
    }
    dst = static_cast<int>(std::clamp<double>(x->num, -1, kRepetitionMaxCount + 1.0));
    return true;
  };
  if (!rd("max_pattern_size", s.max_pattern) || !rd("min_pattern_size", s.min_pattern) || !rd("min_count", s.min_count)) return false;
  if (!repetition_valid(s, err)) return false;
  s.on = true;
  out = s;
  return true;
}

// Feeds a choice's generated tokens one by one; true once they end with a pattern repeated min_count times.
// Per pattern size L it keeps the run of positions i with t[i] == t[i - L]: a pattern of L tokens repeated C times back
// to back is exactly a run of (C - 1) * L such positions. O(max_pattern) per token, a window of max_pattern tokens.
class RepetitionDetector {
 public:
  RepetitionDetector() = default;
  explicit RepetitionDetector(const RepetitionSpec &s) : spec_(s) {
    if (spec_.on) run_.assign(static_cast<size_t>(spec_.max_pattern) + 1, 0);
  }
  bool on() const { return spec_.on; }
  bool hit() const { return hit_; }
  // true when this token completes a repetition (and every later call keeps answering true)
  bool feed(int32_t t) {
    if (!spec_.on || hit_) return hit_;
    const int64_t n = static_cast<int64_t>(seen_);
    for (int L = spec_.min_pattern; L <= spec_.max_pattern; ++L) {
      int64_t &run = run_[static_cast<size_t>(L)];
      if (n >= L && back(L) == t) ++run;
      else run = 0;
      if (run >= static_cast<int64_t>(spec_.min_count - 1) * L) hit_ = true;
    }
    hist_.push_back(t);
    if (hist_.size() > static_cast<size_t>(spec_.max_pattern)) hist_.erase(hist_.begin());
    ++seen_;
    return hit_;
  }

 private:
  int32_t back(int L) const { return hist_[hist_.size() - static_cast<size_t>(L)]; }  // the token L positions back
  RepetitionSpec spec_;
  std::vector<int64_t> run_;
  std::vector<int32_t> hist_;
  uint64_t seen_ = 0;
  bool hit_ = false;
};

}  // namespace xenithium::server
