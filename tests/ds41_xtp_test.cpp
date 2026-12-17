// Xenithium · ds41 exact-TP expert slices (c554, expert_pool.hpp xtp_slot / xtp_slice_expert_slot): host only, no device.
// Claim: gate/up on each rank's columns + down on each rank's OUTPUT columns, gathered, equals the one-card MoE bit for bit
// (host emulation of moe.cpp's moe_gate_up / moe_down: 8 k-splits summed in order, bf16-rounded expert outputs added in ascending id).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41/moe_body.hpp"
#include "expert_pool.hpp"

namespace kd = xenithium::kernels::ds41;
namespace ld = xenithium::arch::ds41;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char *what) {
  (ok ? g_pass : g_fail)++;
  if (!ok) std::printf("FAIL %s\n", what);
}

// act[j][c] for columns `cols` of an expert slot laid out as width I_s (gate | up), x float (bf16-valued)
static float gate_up_col(int mode, const uint8_t *slot, const ld::ExpertSlot &S, int H, int I_s, int col, const float *x, float w) {
  float g = 0.f, u = 0.f;
  for (int ks = 0; ks < 8; ++ks) {
    g += kd::moe_col_dot(true, mode, slot + S.gu_codes, nullptr, slot + S.gu_s8, 2 * I_s, col, ks, 8, H / 128, x, 0);
    u += kd::moe_col_dot(true, mode, slot + S.gu_codes, nullptr, slot + S.gu_s8, 2 * I_s, I_s + col, ks, 8, H / 128, x, 0);
  }
  return kd::swiglu_clamped_ref(g, u, 10.f, w);
}
static float down_part(int mode, const uint8_t *slot, const ld::ExpertSlot &S, int N, int I, int col, const float *act) {
  return kd::bf16_round(kd::moe_col_dot(true, mode, slot + S.dn_codes, nullptr, slot + S.dn_s8, N, col, 0, 1, I / 128, act, 0));
}

int main() {
  const int H = 5120, I = 2304, K = 6;
  const ld::ExpertFmt F = ld::ExpertFmt::xf4;
  // sizes
  {
    const ld::ExpertSlot a = ld::xtp_slot(H, I, 1, F), b = ld::ExpertSlot::make(H, I, F);
    check(a.gu_codes == b.gu_codes && a.gu_s8 == b.gu_s8 && a.dn_codes == b.dn_codes && a.dn_s8 == b.dn_s8 && a.bytes == b.bytes, "xtp tp1 == full slot");
    bool threw = false;
    try { (void)ld::xtp_slot(H, I, 5, F); } catch (...) { threw = true; }
    check(threw, "tp 5 rejected");
    std::printf("xtp_slot tp4 bytes %lld (full %lld)\n", (long long)ld::xtp_slot(H, I, 4, F).bytes, (long long)b.bytes);
  }
  std::mt19937 rng(554);
  const ld::ExpertSlot FS = ld::ExpertSlot::make(H, I, F);
  const int ids[K] = {17, 3, 250, 99, 4, 201};
  std::vector<std::vector<uint8_t>> full(K, std::vector<uint8_t>(static_cast<size_t>(FS.bytes)));
  for (auto &f : full) {
    for (int64_t i = 0; i < FS.gu_s8; ++i) f[i] = static_cast<uint8_t>(rng());
    for (int64_t i = FS.dn_codes; i < FS.dn_s8; ++i) f[i] = static_cast<uint8_t>(rng());
    for (int64_t i = FS.gu_s8; i < FS.dn_codes; ++i) f[i] = static_cast<uint8_t>(110 + rng() % 25);
    for (int64_t i = FS.dn_s8; i < FS.bytes; ++i) f[i] = static_cast<uint8_t>(110 + rng() % 25);
  }
  std::vector<float> x(H);
  for (auto &v : x) v = kd::bf16_round(std::uniform_real_distribution<float>(-3.f, 3.f)(rng));
  x[7] = 0.f;
  float w[K];
  for (float &v : w) v = std::uniform_real_distribution<float>(0.05f, 0.5f)(rng);
  int ord[8];
  const int n = kd::moe_pick_order(ids, K, ord);
  for (int tp : {2, 4})
    for (int v8 = 0; v8 <= 1; ++v8)
      for (int mode : {kd::kMoeColPlain, kd::kMoeColFast, kd::kMoeColV8}) {
        if ((mode == kd::kMoeColV8) != (v8 == 1)) continue;
        const int nc = I / tp, hc = H / tp;
        const ld::ExpertSlot XS = ld::xtp_slot(H, I, tp, F);
        std::vector<std::vector<std::vector<uint8_t>>> sl(static_cast<size_t>(tp), std::vector<std::vector<uint8_t>>(K, std::vector<uint8_t>(static_cast<size_t>(XS.bytes))));
        for (int r = 0; r < tp; ++r)
          for (int j = 0; j < K; ++j) ld::xtp_slice_expert_slot(full[j].data(), H, I, tp, r, F, sl[r][j].data(), v8);
        // act: full vs gathered (every 3rd column)
        std::vector<float> act(static_cast<size_t>(K) * I, 0.f);
        int64_t bad = 0, cmp = 0;
        for (int j = 0; j < K; ++j)
          for (int col = 0; col < I; ++col) {
            act[static_cast<size_t>(j) * I + col] = gate_up_col(mode, full[j].data(), FS, H, I, col, x.data(), w[j]);  // the full act feeds down
            if (col % 3) continue;
            const int r = col / nc;
            const float a = gate_up_col(mode, sl[r][j].data(), XS, H, nc, col - r * nc, x.data(), w[j]);
            ++cmp;
            bad += std::memcmp(&a, &act[static_cast<size_t>(j) * I + col], 4) != 0;
          }
        for (auto &v : act) v = kd::bf16_round(v);  // stand-in for the fp8 act quant (same on every card)
        // y: full vs gathered (every 5th output column)
        int64_t ybad = 0, ycmp = 0;
        for (int col = 0; col < H; col += 5) {
          const int r = col / hc;
          float yf = 0.f, yx = 0.f;
          for (int i = 0; i < n; ++i) {
            const int j = ord[i];
            yf += down_part(mode, full[j].data(), FS, H, I, col, act.data() + static_cast<size_t>(j) * I);
            yx += down_part(mode, sl[r][j].data(), XS, hc, I, col - r * hc, act.data() + static_cast<size_t>(j) * I);
          }
          ++ycmp;
          ybad += std::memcmp(&yf, &yx, 4) != 0;
        }
        std::printf("tp %d v8 %d mode %d: act %lld/%lld differ, y %lld/%lld differ\n", tp, v8, mode, (long long)bad, (long long)cmp, (long long)ybad, (long long)ycmp);
        check(bad == 0 && cmp > 0, "act gathered == full");
        check(ybad == 0 && ycmp > 0, "y gathered == full");
        if (tp == 4 && mode == kd::kMoeColPlain) {  // mutation: rank 2's first down tile row (a single byte can vanish in the bf16 round)
          for (int b = 0; b < 1024; ++b) sl[2][0][static_cast<size_t>(XS.dn_codes) + b] ^= 0x77;
          int64_t m = 0;
          for (int col = 2 * hc; col < 3 * hc; ++col) {
            const float a = down_part(mode, sl[2][0].data(), XS, hc, I, col - 2 * hc, act.data());
            const float b = down_part(mode, full[0].data(), FS, H, I, col, act.data());
            m += std::memcmp(&a, &b, 4) != 0;
          }
          check(m > 0, "mutation caught");
        }
      }
  std::printf("ds41-xtp: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
