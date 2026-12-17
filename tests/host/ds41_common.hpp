// Shared helpers of the deepseek41 host tests: a pass / fail tally and the golden-file reader.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds41test {

struct Tally {
  int pass = 0, fail = 0;
  void check(bool ok, const std::string &what) {
    if (ok) {
      ++pass;
    } else {
      ++fail;
      std::printf("FAIL  %s\n", what.c_str());
    }
  }
  int finish(const char *name) {
    std::printf("%s: %d passed, %d failed\n", name, pass, fail);
    return fail ? 1 : 0;
  }
};

struct Golden {
  std::map<std::string, std::vector<double>> a;
  explicit Golden(const std::string &path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open golden file " + path);
    std::string name;
    size_t n;
    while (f >> name >> n) {
      auto &v = a[name];
      v.resize(n);
      for (size_t i = 0; i < n; ++i) {
        std::string tok;
        f >> tok;
        v[i] = tok == "nan" ? std::nan("") : tok == "inf" ? INFINITY : tok == "-inf" ? -INFINITY : std::strtod(tok.c_str(), nullptr);
      }
    }
  }
  const std::vector<double> &d(const std::string &k) const {
    auto it = a.find(k);
    if (it == a.end()) throw std::runtime_error("golden: no array " + k);
    return it->second;
  }
  std::vector<float> f(const std::string &k) const {
    const auto &v = d(k);
    return std::vector<float>(v.begin(), v.end());
  }
  std::vector<int> i(const std::string &k) const {
    const auto &v = d(k);
    std::vector<int> o(v.size());
    for (size_t j = 0; j < v.size(); ++j) o[j] = static_cast<int>(v[j]);
    return o;
  }
  std::vector<int64_t> l(const std::string &k) const {
    const auto &v = d(k);
    std::vector<int64_t> o(v.size());
    for (size_t j = 0; j < v.size(); ++j) o[j] = static_cast<int64_t>(v[j]);
    return o;
  }
};

struct Cmp {
  double cosine = 1, rel = 0, maxabs = 0;
  bool size_ok = true;
};

// cosine of the two vectors, the relative L2 error, the largest absolute difference
template <class A, class B>
Cmp compare(const A &got, const B &want) {
  Cmp c;
  if (got.size() != want.size()) {
    c.size_ok = false;
    return c;
  }
  double dot = 0, gg = 0, ww = 0, dd = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double x = got[i], y = want[i];
    dot += x * y;
    gg += x * x;
    ww += y * y;
    dd += (x - y) * (x - y);
    c.maxabs = std::max(c.maxabs, std::fabs(x - y));
  }
  c.cosine = (gg > 0 && ww > 0) ? dot / std::sqrt(gg * ww) : (gg == ww ? 1.0 : 0.0);
  c.rel = ww > 0 ? std::sqrt(dd / ww) : std::sqrt(dd);
  return c;
}

// the M1 bar for float outputs: cosine > 0.99999 and relative error < 1e-3
template <class A, class B>
void close(Tally &t, const std::string &what, const A &got, const B &want, double rel_limit = 1e-3) {
  const Cmp c = compare(got, want);
  const bool ok = c.size_ok && c.cosine > 0.99999 && c.rel < rel_limit;
  std::printf("  %-34s n=%-6zu cos=%.9f rel=%.2e maxabs=%.2e %s\n", what.c_str(), got.size(), c.cosine, c.rel, c.maxabs, ok ? "ok" : "FAIL");
  t.check(ok, what + " (cosine / relative error)");
}

template <class A, class B>
void exact(Tally &t, const std::string &what, const A &got, const B &want) {
  bool ok = got.size() == want.size();
  size_t bad = 0;
  if (ok)
    for (size_t i = 0; i < got.size(); ++i)
      if (static_cast<double>(got[i]) != static_cast<double>(want[i])) ++bad;
  std::printf("  %-34s n=%-6zu mismatches=%zu %s\n", what.c_str(), got.size(), bad, (ok && !bad) ? "ok" : "FAIL");
  t.check(ok && !bad, what + " (exact)");
}

}  // namespace ds41test
