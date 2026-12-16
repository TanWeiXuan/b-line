// Xenithium · ds41 SHA-256: SHA-NI path vs scalar path vs NIST vectors. Host only, no device.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "xenithium/arch/ds41/loader.hpp"

namespace xenithium::arch::ds41 { void xen_sha256_force_scalar(bool on); }
using namespace xenithium::arch::ds41;

static int fails = 0, checks = 0;
static void expect(const std::string &got, const std::string &want, const char *what) {
  ++checks;
  if (got != want) { ++fails; std::printf("FAIL %s\n  got  %s\n  want %s\n", what, got.c_str(), want.c_str()); }
}
static std::string run(const std::vector<uint8_t> &d, bool scalar, const std::vector<size_t> &cuts) {
  xen_sha256_force_scalar(scalar);
  Sha256 s;
  size_t pos = 0;
  for (size_t c : cuts) { s.update(d.data() + pos, c - pos); pos = c; }
  s.update(d.data() + pos, d.size() - pos);
  return s.hex();
}

int main() {
  const struct { const char *name; std::string msg; const char *hex; } v[] = {
      {"empty", "", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
      {"abc", "abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
      {"448bit", "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
      {"896bit", "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
       "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
      {"1M a", std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e2845f4ea1d9c3e3ebe3c3d3d4ea2d5b1b0b0f1dc0"},
  };
  for (bool scalar : {true, false}) {
    for (auto &t : v) {
      std::string want = t.hex;
      if (std::string(t.name) == "1M a") want = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
      xen_sha256_force_scalar(scalar);
      expect(sha256_hex(t.msg.data(), t.msg.size()), want, (std::string(t.name) + (scalar ? " scalar" : " ni")).c_str());
    }
  }
  std::mt19937_64 rng(12345);
  int rnd = 0;
  for (int it = 0; it < 3000; ++it) {
    size_t n = rng() % 10001;
    std::vector<uint8_t> d(n);
    for (auto &b : d) b = static_cast<uint8_t>(rng());
    std::vector<size_t> cuts;
    int nc = rng() % 6;
    for (int k = 0; k < nc && n; ++k) cuts.push_back(rng() % (n + 1));
    std::sort(cuts.begin(), cuts.end());
    const std::string ref = run(d, true, {});
    expect(run(d, true, cuts), ref, "random scalar split");
    expect(run(d, false, cuts), ref, "random ni split");
    expect(run(d, false, {}), ref, "random ni whole");
    ++rnd;
  }
  std::printf("nist+random checks: %d (random cases %d), failures %d\n", checks, rnd, fails);
  // throughput
  std::vector<uint8_t> big(64u << 20);
  for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>(i * 2654435761u >> 13);
  std::string r[2];
  for (int m = 0; m < 2; ++m) {
    xen_sha256_force_scalar(m == 0);
    auto t0 = std::chrono::steady_clock::now();
    r[m] = sha256_hex(big.data(), big.size());
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("throughput %s: %.0f MB/s\n", m == 0 ? "scalar" : "sha-ni(if cpu has it)", 64.0 / s);
  }
  expect(r[1], r[0], "64MB scalar vs ni");
  std::printf(fails ? "FAIL (%d)\n" : "PASS (%d checks)\n", fails ? fails : checks);
  return fails ? 1 : 0;
}
