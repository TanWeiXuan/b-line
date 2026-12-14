// Check the server's decode stamp format without a SYCL device or a checkpoint.
#include <cstdio>
#include <string>

#include "xenithium/arch/qwen38/decode_profile.hpp"

int main() {
  // Window totals, with distinct columns even for inactive cards. Two representative modules and QSA stages suffice.
  struct {
    int steps = 512;
    double ms[4][2] = {};
    double span[4] = {};
    double moe[4][4] = {};
    double qsa[4][2] = {};
  } d;
  for (int c = 0; c < 4; ++c) {
    d.ms[c][0] = 64 + 512 * c;
    d.ms[c][1] = 640 + 512 * c;
    d.span[c] = d.ms[c][0] + d.ms[c][1];
    d.moe[c][0] = 64;
    d.moe[c][1] = 128;
    d.moe[c][2] = 256 + 512 * c;
    d.moe[c][3] = 192;
    d.qsa[c][0] = 40 + 512 * c;
    d.qsa[c][1] = 24;
  }
  const auto part = [](int i) { return i == 0 ? "QSA attention" : "MoE"; };
  const auto stage = [](int i) { return i == 0 ? "score" : "select"; };
  int failures = 0;
  const auto check = [&](int cards, const char *expected) {
    const std::string got = xenithium::arch::qwen38::format_decode_stamps(d, cards, part, stage);
    if (got != expected) {
      std::fprintf(stderr, "[FAIL] TP%d decode stamps\nexpected:\n%sreceived:\n%s", cards, expected, got.c_str());
      ++failures;
    }
  };
  check(1, "decode stamps (512 replayed steps, ms per step, card 0): QSA attention 0.125; MoE 1.250; span 1.375\n"
           "decode stamps, MoE stages (ms per step, card 0): router 0.125; route 0.250; experts 0.500; combine + all-reduce 0.375;\n"
           "decode stamps, QSA stages (ms per step, card 0): score 0.078; select 0.047;\n");
  check(2, "decode stamps (512 replayed steps, ms per step, card 0 / 1): QSA attention 0.125 / 1.125; MoE 1.250 / 2.250; span 1.375 / 3.375\n"
           "decode stamps, MoE stages (ms per step, card 0 / 1): router 0.125 / 0.125; route 0.250 / 0.250; experts 0.500 / 1.500; "
           "combine + all-reduce 0.375 / 0.375;\n"
           "decode stamps, QSA stages (ms per step, card 0 / 1): score 0.078 / 1.078; select 0.047 / 0.047;\n");
  check(4, "decode stamps (512 replayed steps, ms per step, card 0 / 1 / 2 / 3): QSA attention 0.125 / 1.125 / 2.125 / 3.125; "
           "MoE 1.250 / 2.250 / 3.250 / 4.250; span 1.375 / 3.375 / 5.375 / 7.375\n"
           "decode stamps, MoE stages (ms per step, card 0 / 1 / 2 / 3): router 0.125 / 0.125 / 0.125 / 0.125; "
           "route 0.250 / 0.250 / 0.250 / 0.250; experts 0.500 / 1.500 / 2.500 / 3.500; combine + all-reduce 0.375 / 0.375 / 0.375 / 0.375;\n"
           "decode stamps, QSA stages (ms per step, card 0 / 1 / 2 / 3): score 0.078 / 1.078 / 2.078 / 3.078; select 0.047 / 0.047 / 0.047 / 0.047;\n");
  return failures ? 1 : 0;
}
