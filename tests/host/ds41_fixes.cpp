// deepseek41 host gate for the M2-prep fixes, against REAL torch output (tests/data/ds41/golden_torch.txt, made by gen_torch_golden.py with
// torch 2.15 CPU on the reference's own functions): rope in float32 (frequencies, cos / sin, forward and inverse, up to position 1M),
// torch.topk tie order (router, indexer, candidate blocks share one helper), the Engram hash with int64 wrap-around and its load-time guard.
// No device code, no GPU.
#include <algorithm>
#include <cstring>

#include "ds41_common.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"
#include "xenithium/arch/deepseek41/topk.hpp"

namespace r = xenithium::arch::deepseek41::ref;
using ds41test::Golden;
using ds41test::Tally;

static int64_t ulps(float a, float b) {
  int32_t x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  if (x < 0) x = INT32_MIN - x;
  if (y < 0) y = INT32_MIN - y;
  return std::llabs(static_cast<int64_t>(x) - y);
}

static void rope_tests(Tally &t, const Golden &g) {
  std::printf("[rope float32 vs torch]\n");
  struct V { const char *tag; int64_t orig; double base; };
  for (V v : {V{"plain", 0, 10000.0}, V{"yarn", 65536, 160000.0}}) {
    const std::string p = std::string("rope.") + v.tag;
    const auto f = r::rope_inv_freqs(64, v.base, v.orig, 16, 32, 1);
    const auto want = g.f(p + ".inv");
    int64_t worst = 0;
    int exact = 0;
    for (size_t i = 0; i < f.size(); ++i) {
      worst = std::max(worst, ulps(f[i], want[i]));
      exact += f[i] == want[i];
    }
    std::printf("  %-6s inverse frequencies: %d of %zu bit-identical to torch, worst %lld ulp\n", v.tag, exact, f.size(), static_cast<long long>(worst));
    t.check(worst <= 1, p + " inverse frequencies within 1 ulp of torch float32");
    // forward / inverse rotation at 15 positions, up to 1,048,575, compared with the reference's own apply_rotary_emb
    const auto pos = g.l(p + ".pos");
    const auto x = g.f(p + ".x"), wf = g.f(p + ".fwd"), wi = g.f(p + ".invout");
    std::vector<float> cs(pos.size() * 32), sn(pos.size() * 32);
    const auto wc = g.f(p + ".cos"), ws = g.f(p + ".sin");
    double max_f = 0, max_i = 0, max_cs = 0, max_exact_angle = 0;
    int angle_total = 0;
    for (size_t k = 0; k < pos.size(); ++k) {
      std::vector<float> a(x.begin() + k * 64, x.begin() + (k + 1) * 64), b = a;
      r::rope_apply(a.data(), 64, f.data(), pos[k], false);
      r::rope_apply(b.data(), 64, f.data(), pos[k], true);
      for (int i = 0; i < 64; ++i) {
        max_f = std::max(max_f, std::fabs(static_cast<double>(a[i]) - wf[k * 64 + i]));
        max_i = std::max(max_i, std::fabs(static_cast<double>(b[i]) - wi[k * 64 + i]));
      }
      // what the table itself holds: our f32 angle -> cos / sin vs torch's table, and f32 angle vs the true (double) angle
      for (int i = 0; i < 32; ++i) {
        const float ang = static_cast<float>(pos[k]) * f[i];
        max_cs = std::max({max_cs, std::fabs(std::cos(static_cast<double>(ang)) - wc[k * 32 + i]), std::fabs(std::sin(static_cast<double>(ang)) - ws[k * 32 + i])});
        const double exact_ang = static_cast<double>(pos[k]) * static_cast<double>(f[i]);
        max_exact_angle = std::max(max_exact_angle, std::fabs(exact_ang - static_cast<double>(ang)));
        ++angle_total;
      }
    }
    std::printf("  %-6s vs torch at 15 positions (max 1048575): cos/sin of table max|d|=%.2e, rotated x forward max|d|=%.2e inverse max|d|=%.2e\n", v.tag, max_cs, max_f, max_i);
    std::printf("  %-6s float32 angle vs double angle (same frequencies): worst %.3e rad over %d angles\n", v.tag, max_exact_angle, angle_total);
    t.check(max_cs < 3e-7, p + " cos / sin match torch's table (libm vs torch vector sin/cos, < 3e-7)");
    t.check(max_f < 2e-6 && max_i < 2e-6, p + " rotated values match the reference apply_rotary_emb (forward and inverse, < 2e-6)");
    // the double path would NOT match torch: prove the float path is the one that reproduces the reference at 1M
    if (std::string(v.tag) == "plain") {
      const size_t k = pos.size() - 1;  // position 1048575
      double worst_double = 0, worst_float = 0;
      for (int i = 0; i < 32; ++i) {
        const double a_d = static_cast<double>(pos[k]) * static_cast<double>(f[i]);
        worst_double = std::max(worst_double, std::fabs(std::cos(a_d) - wc[k * 32 + i]));
        const float a_f = static_cast<float>(pos[k]) * f[i];
        worst_float = std::max(worst_float, std::fabs(std::cos(static_cast<double>(a_f)) - wc[k * 32 + i]));
      }
      std::printf("  position 1048575 cos error vs torch: float32 angle %.2e, exact double angle %.2e\n", worst_float, worst_double);
      t.check(worst_float < 3e-7 && worst_double > 1e-3, "at 1M the double angle differs from the reference by > 1e-3, the float32 angle by < 3e-7: float32 path kept, no double path");
    }
  }
}

static void topk_tests(Tally &t, const Golden &g) {
  std::printf("[top-k tie order vs torch.topk]\n");
  const int n_cases = static_cast<int>(g.d("topk.count")[0]);
  int ok = 0, set_ok = 0;
  for (int c = 0; c < n_cases; ++c) {
    const std::string p = "topk." + std::to_string(c);
    const auto meta = g.i(p + ".meta");
    const auto v = g.f(p + ".v");
    const auto want = g.i(p + ".ids");
    std::vector<int> got(static_cast<size_t>(meta[1]));
    r::topk_torch_cpu(v.data(), meta[0], meta[1], meta[2] != 0, got.data());
    const bool same = got == want;
    ok += same;
    std::vector<int> a = got, b = want;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    set_ok += a == b;
    if (!same) std::printf("  FAIL case %d n=%d k=%d sorted=%d (same set: %d)\n", c, meta[0], meta[1], meta[2], a == b);
  }
  std::printf("  %d of %d cases give torch's exact index list (%d the same set); n up to 40000, k up to 512, both algorithm paths, -inf masks, all-equal rows\n", ok, n_cases, set_ok);
  t.check(ok == n_cases, "topk_torch_cpu equals torch.topk on every tied case (sorted and unsorted)");
  // router rows
  const auto vv = g.f("topk.router.v");
  const auto want = g.i("topk.router.ids");
  int rows_ok = 0;
  for (int row = 0; row < 64; ++row) {
    int got[6];
    r::topk_torch_cpu(vv.data() + row * 256, 256, 6, true, got);
    rows_ok += std::equal(got, got + 6, want.begin() + row * 6);
  }
  t.check(rows_ok == 64, "256 experts, top 6, heavily tied scores: 64 of 64 rows equal torch");
  // route() end to end, all scores equal
  for (int n : {4, 8, 16, 32, 64, 256}) {
    const int d = 4;
    std::vector<float> x(d, 0.5f), gate(static_cast<size_t>(n) * d, 0.f), bias(static_cast<size_t>(n), 0.f), w(4);
    std::vector<int> idx(4);
    r::route(x.data(), d, gate.data(), bias.data(), n, 4, true, 1.f, idx.data(), w.data());
    t.check(idx == g.i("topk.const." + std::to_string(n) + ".ids"), "route(), all scores equal, n_experts " + std::to_string(n) + ": ids equal torch.topk");
  }
  // candidate blocks and the indexer use the same helper; check them on a tie-heavy row
  std::vector<float> score(64, 1.0f);
  std::vector<uint8_t> mask(64);
  r::select_candidate_blocks(score.data(), 64, 64, 3, 8, mask.data());
  int kept_blocks = 0;
  for (int b = 0; b < 8; ++b) kept_blocks += mask[b * 8];
  t.check(kept_blocks == 3 && mask[63] == 1, "candidate blocks: 3 kept out of 8 tied, newest block pinned");
  std::vector<int> out(4);
  r::indexer_topk(score.data(), 64, 64, nullptr, 4, 100, out.data());
  t.check(std::is_sorted(out.begin(), out.end()) && out[0] >= 100 && out[3] < 164, "indexer top-k: ids ascending after the tie pick, offset applied");
}

static void engram_tests(Tally &t, const Golden &g) {
  std::printf("[engram hash: int64 wrap-around + load guard]\n");
  const int L = 2, NG = 4, H = 3, N = 40;
  const auto pr = g.l("eng.primes"), off = g.l("eng.offsets");
  std::vector<std::vector<std::vector<int64_t>>> primes(L, std::vector<std::vector<int64_t>>(NG - 1, std::vector<int64_t>(H)));
  std::vector<std::vector<int64_t>> offsets(L);
  for (int l = 0; l < L; ++l) {
    for (int gi = 0; gi < NG - 1; ++gi)
      for (int h = 0; h < H; ++h) primes[l][gi][h] = pr[(l * (NG - 1) + gi) * H + h];
    offsets[l].assign(off.begin() + l * (NG - 1) * H, off.begin() + (l + 1) * (NG - 1) * H);
  }
  for (const char *tag : {"small", "big"}) {
    const std::string p = std::string("eng.") + tag;
    const auto mhi = g.l(p + ".mult_hi"), mlo = g.l(p + ".mult_lo");
    std::vector<int64_t> mult(mhi.size());
    for (size_t i = 0; i < mult.size(); ++i) mult[i] = (mhi[i] << 32) | mlo[i];
    const auto toks = g.l(p + ".toks"), want = g.l(p + ".ids");
    std::vector<int64_t> ids;
    for (int pos = 0; pos < N; ++pos)
      for (int l = 0; l < L; ++l) {
        std::vector<int64_t> o((NG - 1) * H);
        r::engram_hash_ids(toks.data(), pos, NG, H, mult.data() + l * NG, primes[l], offsets[l], 2, o.data());
        ids.insert(ids.end(), o.begin(), o.end());
      }
    ds41test::exact(t, std::string(tag) + " multipliers: 40 positions x 2 layers x 9 ids equal torch", ids, want);
    const std::string why = r::engram_check_multipliers(mult.data(), L * NG, 99091);
    std::printf("  guard on the %s multipliers: %s\n", tag, why.empty() ? "accepted" : why.c_str());
    t.check(std::string(tag) == "small" ? why.empty() : !why.empty(), std::string("guard ") + (std::string(tag) == "small" ? "accepts" : "refuses") + " the " + tag + " multipliers");
  }
  const int64_t bad_even[1] = {10}, bad_neg[1] = {-3}, ok_one[1] = {12345678901};
  t.check(!r::engram_check_multipliers(bad_even, 1, 10).empty() && !r::engram_check_multipliers(bad_neg, 1, 10).empty() && r::engram_check_multipliers(ok_one, 1, 99091).empty(), "guard: even and negative multipliers refused, a sane one accepted");
  // the reference's own bound: odd, < (int64 max / vocab) / 2 * 2 + 1, passes for the largest token
  const int64_t vocab = 99092, bound = ((INT64_MAX / vocab) / 2) * 2 + 1;
  t.check(r::engram_check_multipliers(&bound, 1, vocab - 1).empty() || !r::engram_check_multipliers(&bound, 1, vocab).empty(), "guard edge: the reference bound (+ its max token) is consistent");
}

int main() {
  const char *src =
#ifdef XENITHIUM_SOURCE_DIR
      XENITHIUM_SOURCE_DIR "/";
#else
      "";
#endif
  Tally t;
  try {
    Golden g(std::string(src) + "tests/data/ds41/golden_torch.txt");
    rope_tests(t, g);
    topk_tests(t, g);
    engram_tests(t, g);
  } catch (const std::exception &e) {
    std::printf("EXCEPTION %s\n", e.what());
    t.check(false, e.what());
  }
  return t.finish("ds41-fixes");
}
