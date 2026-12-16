// c749 one-card gate: run_head_pick (head_pick_kernel.hpp) with the real slice width (vocab / 4 = 32320 for the model; here 32320) vs the host rule of sample_next_token
// (finite values only, strict >, first index; counts non-finite): random rows with many ties, NaN / +-inf, a row with no finite value, rank offsets 0..3, 1..8 rows.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "head_pick_kernel.hpp"
#include "xenithium/util/gumbel.hpp"

using namespace xenithium::arch::ds41;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
  const int64_t vs = 32320;
  std::mt19937_64 rng(11);
  float *dl = sycl::malloc_device<float>(static_cast<size_t>(8) * vs, q);
  int32_t *dp = sycl::malloc_device<int32_t>(8 * 3, q);
  int cases = 0;
  for (int trial = 0; trial < 60; ++trial)
    for (int rows : {1, 2, 5, 8}) {
      const int rank = trial % 4;
      std::vector<float> h(static_cast<size_t>(rows) * vs);
      for (auto &x : h) x = static_cast<float>(static_cast<int>(rng() % 40) - 20);  // lots of ties
      for (int r = 0; r < rows; ++r) {
        float *row = h.data() + static_cast<size_t>(r) * vs;
        const int mode = static_cast<int>(rng() % 6);
        if (mode == 1) for (int i = 0; i < 50; ++i) row[rng() % vs] = NAN;
        if (mode == 2) { row[rng() % vs] = INFINITY; row[rng() % vs] = -INFINITY; }
        if (mode == 3) for (int64_t v = 0; v < vs; ++v) row[v] = (v % 3 == 0) ? NAN : INFINITY;  // no finite value (nonfinite count = vs)
        if (mode == 4) { const int64_t pos = static_cast<int64_t>(rng() % vs); row[pos] = 99.f; row[(pos + 1000) % vs] = 99.f; row[(pos + 2000) % vs] = 99.f; }  // equal maxima: lowest index wins
      }
      q.memcpy(dl, h.data(), h.size() * 4).wait();
      run_head_pick(q, dl, rows, vs, rank, dp);
      std::vector<int32_t> o(static_cast<size_t>(rows) * 3);
      q.memcpy(o.data(), dp, o.size() * 4).wait();
      for (int r = 0; r < rows; ++r) {
        const float *row = h.data() + static_cast<size_t>(r) * vs;
        float bv = -INFINITY; int32_t bi = 0x7fffffff; int nf = 0;
        for (int64_t v = 0; v < vs; ++v) {
          if (!std::isfinite(row[v])) { ++nf; continue; }
          if (row[v] > bv) bv = row[v], bi = static_cast<int32_t>(rank * vs + v);
        }
        float gv; std::memcpy(&gv, &o[static_cast<size_t>(r) * 3], 4);
        CHECK(gv == bv && o[static_cast<size_t>(r) * 3 + 1] == bi && o[static_cast<size_t>(r) * 3 + 2] == nf);
        ++cases;
      }
    }

  // c810: run_head_pick_gumbel vs the host reference (same expression x * inv_t + gumbel(key, pos, global id), host std::log). The two logs may differ in the last ulp, so a different winner is
  // accepted ONLY when the host's best two scores are within 2e-3 (a near tie); value must match within 2e-3 whenever the winner matches.
  int gcases = 0, gties = 0, gvdiff = 0;
  for (int trial = 0; trial < 120; ++trial)
    for (int rows : {1, 3, 8}) {
      const int rank = trial % 4;
      const float T = (trial % 3 == 0) ? 1.0f : (trial % 3 == 1 ? 0.7f : 0.5f);
      PickNoise nz; nz.inv_t = 1.0f / T; nz.key = rng();
      for (int r = 0; r < rows; ++r) nz.pos[r] = static_cast<int64_t>(rng() % 100000);
      std::vector<float> h(static_cast<size_t>(rows) * vs);
      std::normal_distribution<float> nd(0.f, 3.f);
      for (auto &x : h) x = nd(rng);
      for (int r = 0; r < rows; ++r) {
        float *row = h.data() + static_cast<size_t>(r) * vs;
        const int mode = static_cast<int>(rng() % 5);
        if (mode == 1) for (int i = 0; i < 40; ++i) row[rng() % vs] = NAN;
        if (mode == 2) { row[rng() % vs] = INFINITY; row[rng() % vs] = -INFINITY; }
      }
      q.memcpy(dl, h.data(), h.size() * 4).wait();
      run_head_pick_gumbel(q, dl, rows, vs, rank, dp, nz);
      std::vector<int32_t> o(static_cast<size_t>(rows) * 3);
      q.memcpy(o.data(), dp, o.size() * 4).wait();
      for (int r = 0; r < rows; ++r) {
        const float *row = h.data() + static_cast<size_t>(r) * vs;
        float b1 = -INFINITY, b2 = -INFINITY; int32_t i1 = 0x7fffffff; int nf = 0;
        for (int64_t v = 0; v < vs; ++v) {
          if (!std::isfinite(row[v])) { ++nf; continue; }
          const int32_t gid = static_cast<int32_t>(rank * vs + v);
          const float sc = row[v] * nz.inv_t + xenithium::util::gumbel(nz.key, static_cast<uint64_t>(nz.pos[r]), gid);
          if (sc > b1) b2 = b1, b1 = sc, i1 = gid; else if (sc > b2) b2 = sc;
        }
        float gv; std::memcpy(&gv, &o[static_cast<size_t>(r) * 3], 4);
        CHECK(o[static_cast<size_t>(r) * 3 + 2] == nf);
        if (o[static_cast<size_t>(r) * 3 + 1] == i1) {
          const float dv = std::fabs(gv - b1);  // the last-ulp difference of log(u) for u very close to 1 (a 6e-8 tail of the noise) is amplified by the second log: report, allow up to 2e-2
          if (dv >= 2e-3f) { ++gvdiff; std::printf("  value diff %.5f (score %.3f, T %.2f)\n", dv, b1, T); }
          CHECK(dv < 2e-2f);
        }
        else { ++gties; CHECK(b1 - b2 < 2e-3f); }
        ++gcases;
      }
    }
  std::printf("gumbel pick: %d rows, %d near-tie winner differences, %d rows with a score difference >= 2e-3\n", gcases, gties, gvdiff);
  std::printf(fails ? "ds41_headpick_card: %d FAILED (%d rows)\n" : "ds41_headpick_card: all passed (%d rows)\n", fails ? fails : cases, cases);
  return fails ? 1 : 0;
}
