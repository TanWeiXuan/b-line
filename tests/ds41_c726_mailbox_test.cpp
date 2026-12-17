// c726 host gate (no SYCL): the rules of the Qwen mailbox protocol the DeepSeek TP4 exchange uses (data word = flag), modelled on the host, plus the Qwen-layout slices.
//  (1) int32 broadcast payloads: value + 1 round-trips every id / count we send (-1 included) and never produces the empty word;
//  (2) a model of one mailbox slot with two parity regions and four ranks: send (NaN remap of an empty-valued word), take (spin until no word is empty, empty again, also on the failure path);
//  (3) the all-reduce order (p0 + p1) + (p2 + p3) is the same on every card and differs from the one-card K-sum (why the mode is "not bit-identical");
//  (4) K column slices of wo_b: bf16 and fp8 codes / scale blocks of the four ranks reassemble the whole matrix, scale blocks stay on 32-column boundaries.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "tp4_dense.hpp"
#include "ds41/hc_body.hpp"

namespace tp4 = xenithium::tp4;
static int g_fail = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
  } while (0)

constexpr uint32_t kEmpty = 0xFFFFFFFFu, kNan = 0x7fc00000u;
struct Slot {  // one 32-word chunk
  uint32_t w[32];
  Slot() { for (auto &x : w) x = kEmpty; }
  void send(const uint32_t *v) { for (int i = 0; i < 32; ++i) w[i] = v[i] == kEmpty ? kNan : v[i]; }
  bool full() const { for (auto x : w) if (x == kEmpty) return false; return true; }
  // take: returns false (and NaN words) when not full (the device spin timed out); the slot is emptied either way
  bool take(uint32_t *out) {
    const bool ok = full();
    for (int i = 0; i < 32; ++i) out[i] = ok ? w[i] : kNan;
    for (auto &x : w) x = kEmpty;
    return ok;
  }
};

int main() {
  // (1)
  for (int32_t v : {-1, 0, 1, 511, 512, 129279, 2147483646}) CHECK(tp4::mail_decode_i32(tp4::mail_encode_i32(v)) == v && tp4::mail_encode_i32(v) != kEmpty);
  // c757: the GATHER words travel with the same +1 bias: a payload 0xFFFFFFFF (int32 -1 entries of id lists, an all-ones NaN) must round-trip bit-exact, never be remapped to the canonical NaN
  for (uint32_t w : {0xFFFFFFFFu, 0u, 1u, 0x7fc00000u, 0x7fffffffu, 0x80000000u, 0xFFFFFFFDu}) CHECK(static_cast<uint32_t>(tp4::mail_decode_i32(tp4::mail_encode_i32(static_cast<int32_t>(w)))) == w && tp4::mail_encode_i32(static_cast<int32_t>(w)) != kEmpty);
  CHECK(tp4::mail_encode_i32(-1) == 0u);
  {  // c777 audit a1a3c8e (2): the full-fn hc path computes all 24 mixes (= the old mcount 24 / 4 per card x 4 gathered)
    CHECK(tp4::kHcMixAll == 24 && tp4::kHcMixAll % 4 == 0 && tp4::kHcMixAll / 4 * 4 == tp4::kHcMixAll);
  }
  {  // c777 audit 1fc1b7d: the startup budget at the largest verify window (maxr 16, topk 6, hidden 4096, moe_inter 2048, 4 cards)
    const size_t gfull = 16u * 4096 * 4;
    tp4::PeerBudget b0 = tp4::peer_budget(16, 6, 4096, 2048, 4, gfull, 0);
    CHECK(b0.peer_rows == 96 && b0.region_bytes == gfull);
    tp4::PeerBudget b16 = tp4::peer_budget(16, 6, 4096, 2048, 4, gfull, 16);
    CHECK(b16.peer_rows == 112 && b16.region_bytes >= 112u * 512 * 4 && b16.region_bytes >= gfull);  // the merged gather sets BOTH the row bound and the region
    tp4::PeerBudget b48 = tp4::peer_budget(16, 6, 4096, 2048, 4, 1000, 16 | 32);
    CHECK(b48.region_bytes >= 16u * 4096 * 4);  // the all-reduce rows fit
    CHECK(tp4::peer_budget(20, 6, 4096, 2048, 4, gfull, 16).peer_rows == 140);  // 20 * 7 = 140 is the proven limit, allowed
    bool refused = false;
    try { tp4::peer_budget(21, 6, 4096, 2048, 4, gfull, 16); } catch (const std::runtime_error &) { refused = true; }
    CHECK(refused);
    refused = false;
    try { tp4::peer_budget(24, 6, 4096, 2048, 4, gfull, 0); } catch (const std::runtime_error &) { refused = true; }
    CHECK(refused);  // plain: 24 * 6 = 144 > 140
  }
  {  // (3) compressor projections: producer and consumer share one predicate
    CHECK(!tp4::comp_proj_here(0, true) && !tp4::comp_proj_here(0, false) && !tp4::comp_proj_here(4, false) && tp4::comp_proj_here(4, true) && tp4::comp_proj_here(128, true));
  }
  {  // (4) dump step numbering: prefill writes step 0, the first decode is 1 and appends, a repeat / skip / second 0 mid-way is refused
    tp4::DumpSeq q;
    CHECK(!q.accept(1));  // no prefill yet
    CHECK(q.accept(0) && q.accept(1) && q.accept(2));
    CHECK(!q.accept(2) && !q.accept(4) && q.accept(3));
    CHECK(!q.accept(0));  // step 0 after any later step is refused (never reopens / overwrites)
    tp4::DumpSeq q2;
    CHECK(q2.accept(0) && !q2.accept(0) && q2.accept(1));
  }
  {  // c777 audit 7888709: the merged act gather at the largest verify window (16 rows, topk 6, moe_inter 2048 / 4 cards)
    const int topk = 6, slice = 2048 / 4;
    CHECK(tp4::merged_act_rows(16, topk) == 112 && tp4::merged_act_rows(16, topk) <= tp4::kPeerRowsProven);
    CHECK(tp4::merged_act_region_bytes(16, topk, slice) == 112 * 512 * 4);
    CHECK(tp4::merged_act_rows(20, topk) == 140 && tp4::merged_act_rows(21, topk) > tp4::kPeerRowsProven);  // 21 rows must be refused by the server
    CHECK(tp4::merged_act_region_bytes(16, topk, 100) == 112 * 128 * 4);                                   // slice padded to a 32-word chunk
  }
  CHECK(tp4::mail_encode_i32(-2) == kEmpty);  // the one colliding value; ids are >= -1 and counts >= 0
  CHECK(tp4::mail_encode_i32(0x7fffffff) != kEmpty);
  // (2) two parity regions, four senders, sequence of collectives: nothing ever reads a stale full slot
  {
    Slot region[2][4];
    std::mt19937 rng(7);
    for (int seq = 1; seq <= 200; ++seq) {
      const int par = seq & 1;
      uint32_t v[32], out[32];
      for (int s = 0; s < 4; ++s) {
        for (auto &x : v) x = (rng() % 17 == 0) ? kEmpty : static_cast<uint32_t>(rng());
        CHECK(!region[par][s].full());  // the slot was emptied by the take two collectives ago
        region[par][s].send(v);
        CHECK(region[par][s].full());
        CHECK(region[par][s].take(out));
        for (int i = 0; i < 32; ++i) CHECK(out[i] == (v[i] == kEmpty ? kNan : v[i]));
        CHECK(!region[par][s].full());
      }
    }
    Slot f;  // failure path: partial slot -> take reports failure, returns NaN, leaves an empty slot
    uint32_t part[32], out[32];
    for (int i = 0; i < 32; ++i) part[i] = i;
    f.send(part);
    f.w[5] = kEmpty;
    CHECK(!f.take(out));
    CHECK(out[0] == kNan && !f.full() && f.w[0] == kEmpty);
  }
  // (3) reduce order: same bits for any card (operands by card index), differs from the one-card sum in rounding
  {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    int differ = 0;
    for (int t = 0; t < 2000; ++t) {
      float p[4];
      for (auto &x : p) x = d(rng) * 1000.f;
      volatile float a = tp4::reduce4(p[0], p[1], p[2], p[3]), b = tp4::reduce4(p[0], p[1], p[2], p[3]);
      CHECK(a == b);
      volatile float seq = ((p[0] + p[1]) + p[2]) + p[3];
      differ += (seq != a);
    }
    CHECK(differ > 0);  // the K-split sum order is not the one-card order
  }
  // (4) K column slices
  {
    const int64_t n = 8, k = 256;  // 4 ranks x 64 columns = two 32-wide scale blocks per rank
    std::vector<uint16_t> m(n * k);
    for (size_t i = 0; i < m.size(); ++i) m[i] = static_cast<uint16_t>(i * 2654435761u >> 8);
    std::vector<uint16_t> back(n * k), cut(n * k / 4);
    for (int r = 0; r < 4; ++r) {
      tp4::col_slice<uint16_t>(m.data(), n, k, r, 4, cut.data());
      for (int64_t i = 0; i < n; ++i) for (int64_t j = 0; j < k / 4; ++j) back[i * k + r * (k / 4) + j] = cut[i * (k / 4) + j];
    }
    CHECK(back == m);
    const int64_t sc = k / 32;  // fp8 scale columns: 8 -> 2 per rank
    std::vector<uint8_t> sm(n / 32 + 1 > 0 ? 1 * sc : 0), scut(sc / 4);
    for (size_t i = 0; i < sm.size(); ++i) sm[i] = static_cast<uint8_t>(i + 1);
    std::vector<uint8_t> sback(sm.size());
    for (int r = 0; r < 4; ++r) {
      tp4::col_slice<uint8_t>(sm.data(), 1, sc, r, 4, scut.data());
      for (size_t j = 0; j < scut.size(); ++j) sback[r * scut.size() + j] = scut[j];
    }
    CHECK(sback == sm);
    bool threw = false;
    try { tp4::col_slice<uint16_t>(m.data(), n, 250, 0, 4, cut.data()); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw);
  }
  // (5) hc mix rows with mcount = 24 (Qwen layout: full fn on every card) give, per mix, the same bits as the four 6-row slices of the exchange layout
  {
    namespace kd = xenithium::kernels::ds41;
    const int64_t K = 4096;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    std::vector<float> x(K), fn(24 * K);
    for (auto &v : x) v = d(rng);
    for (auto &v : fn) v = d(rng);
    float full[24], ssf = 0.f;
    kd::hc_mix_accum_rows(x.data(), fn.data(), 24, K, 0, K, 0, 1, full, ssf);
    for (int r = 0; r < 4; ++r) {
      float part[6], ss = 0.f;
      kd::hc_mix_accum_rows(x.data(), fn.data() + static_cast<int64_t>(r) * 6 * K, 6, K, 0, K, 0, 1, part, ss);
      for (int m = 0; m < 6; ++m) CHECK(std::memcmp(&part[m], &full[r * 6 + m], 4) == 0);
      CHECK(std::memcmp(&ss, &ssf, 4) == 0);
    }
  }
  std::printf(g_fail ? "ds41-c726-mailbox: %d FAILED\n" : "ds41-c726-mailbox: all passed\n", g_fail);
  return g_fail ? 1 : 0;
}
