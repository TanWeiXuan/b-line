// Xenithium · ds41 numerics test D2: the attention merge in the reference's order. Host only, never opens a device.
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference MIT.
// merge_item (attn_core.hpp) with the default MergeOpts must equal an independent step-by-step model of the reference: o = bf16(acc / L),
// inverse rope on that bf16 row, bf16 round of the rotated tail, fp8 round trip (block 32). The first-draft order (everything on the fp32 value)
// must differ on a few percent of values by one fp8 step (that is the bug D2 fixes), so the test also proves the check can see it.
#include <cstdio>
#include <random>
#include <vector>

#include "attn_core.hpp"

namespace A = xenithium::ds41::attn;

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  std::vector<float> inv(32);
  for (int i = 0; i < 32; ++i) inv[i] = std::pow(10000.f, -static_cast<float>(i) / 32.f);
  int64_t total = 0, bad_ref = 0, bad_legacy = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const int nsplit = 1 + trial % 4;
    const int64_t pos = (trial * 37) % 2048;
    std::vector<float> po(static_cast<size_t>(nsplit) * A::kHG * A::kD), pm(static_cast<size_t>(nsplit) * A::kHG), pl(static_cast<size_t>(nsplit) * A::kHG), sink(A::kHG);
    for (auto &v : po) v = nd(rng) * 3.f;
    for (auto &v : pm) v = nd(rng);
    for (auto &v : pl) v = 0.5f + 8.f * ud(rng);
    for (auto &v : sink) v = nd(rng);
    for (int mode = 0; mode < 2; ++mode) {
      A::MergeOpts mo;  // default = reference order
      mo.fq_fp8 = true;
      if (mode == 1) mo.round_pre = mo.round_post = false;  // first draft
      std::vector<uint16_t> out(static_cast<size_t>(A::kHG) * A::kD), mine(out.size());
      for (int li = 0; li < A::kWG; ++li) A::merge_item(li, nsplit, po.data(), pm.data(), pl.data(), A::kHG * A::kD, sink.data(), inv.data(), pos, mo, out.data());
      // independent model of the reference
      for (int h = 0; h < A::kHG; ++h) {
        float M = A::kNegInf;
        for (int s = 0; s < nsplit; ++s) M = std::max(M, pm[s * A::kHG + h]);
        float L = std::exp(sink[h] - M);
        std::vector<float> v(A::kD, 0.f);
        for (int s = 0; s < nsplit; ++s) {
          const float w = std::exp(pm[s * A::kHG + h] - M);
          L += w * pl[s * A::kHG + h];
          for (int d = 0; d < A::kD; ++d) v[d] += w * po[static_cast<size_t>(s) * A::kHG * A::kD + h * A::kD + d];
        }
        const float il = 1.f / L;
        for (int d = 0; d < A::kD; ++d) v[d] = A::bfround(v[d] * il);
        A::rope_tail<true>(v.data() + A::kD - A::kRope, inv.data(), pos);
        for (int d = A::kD - A::kRope; d < A::kD; ++d) v[d] = A::bfround(v[d]);
        A::fq_fp8_block(v.data(), A::kD, 32);
        for (int d = 0; d < A::kD; ++d) {
          ++total;
          if (A::f2bf(v[d]) != out[static_cast<size_t>(h) * A::kD + d]) (mode == 0 ? bad_ref : bad_legacy)++;
        }
      }
    }
  }
  total /= 2;
  std::printf("values %lld  default order vs reference model: %lld differ;  first-draft order: %lld differ (%.2f%%)\n", (long long)total, (long long)bad_ref, (long long)bad_legacy,
              100.0 * (double)bad_legacy / (double)total);
  const bool ok = bad_ref == 0 && bad_legacy > 0;
  std::printf("ds41_numerics_d2: %s\n", ok ? "PASSED" : "FAILED");
  return ok ? 0 : 1;
}
