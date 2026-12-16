// c706 EP4 device-side exchange host gate (no SYCL): the flag protocol and the daemon of tools/ds41_m3/ep4_devx.hpp against simulated
// cards (one thread per (home, card), doing what the spin / publish kernels do). Checks that (1) the input reaches every card
// byte for byte, (2) the gathered act is the concatenation of the slices on every card, (3) the gathered output is the concatenation
// on the home, (4) four homes running at once and many calls in a row (the sequence numbers) stay exact, (5) rows < max_rows works.
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "ep4_devx.hpp"

namespace ep4 = xenithium::ep4;
static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char *what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  ok ? ++g_pass : ++g_fail;
}
static bool spin(const uint8_t *p, uint32_t want) {
  for (long n = 0; n < 200000000L; ++n)
    if (ep4::devx_reached(ep4::devx_ld(p), want)) return true;
  return false;
}
static float actv(int call, int r, int j, int c) { return static_cast<float>(call * 1000003 + r * 10007 + j * 101 + c) * 0.5f; }
static float yv(int call, int r, int i, int c) { return static_cast<float>(call * 999983 + r * 7919 + i * 131 + c) * 0.25f; }

int main() {
  const ep4::Geom g(64, 128, 2, 4);  // hidden 64, inter 128 -> nc 32, hc 16, topk 2, 4 cards
  const int max_rows = 4, calls = 40;
  const int64_t bytes = ep4::devx_host_bytes(g, max_rows), off = ep4::devx_flags_off(g, max_rows);
  std::vector<std::vector<std::unique_ptr<uint8_t[]>>> store(4);
  std::vector<std::vector<uint8_t *>> blocks(4);
  for (int h = 0; h < 4; ++h)
    for (int r = 0; r < 4; ++r) {
      store[h].emplace_back(new uint8_t[static_cast<size_t>(bytes) + 256]());
      blocks[h].push_back(store[h].back().get());
    }
  const ep4::ExchangeLayout lay(max_rows, g.np(max_rows), g.nc(), g.inter, g.hc(), g.hidden);
  const ep4::InputLayout in(max_rows, g.np(max_rows), g.hidden);
  ep4::DevxDaemon d(g, max_rows, blocks);
  d.start();
  std::atomic<int> bad{0};
  std::vector<std::thread> ts;
  for (int h = 0; h < 4; ++h)
    for (int r = 0; r < 4; ++r)
      ts.emplace_back([&, h, r] {
        uint8_t *B = blocks[h][r], *F = B + off;
        uint32_t dseq = 0;  // the card's device counter of this home: a call's kernels all wait for dseq + 1, the last one stores it (donor: the y publish, home: the output wait)
        for (int call = 1; call <= calls; ++call) {
          const uint32_t want = dseq + 1;
          if (want != static_cast<uint32_t>(call)) { ++bad; return; }  // every card advances once per call
          // sequence: a flag is at most one call ahead of this card (the daemon of call n+1 cannot run before this card finished call n), and a stale
          // value (call n-1) never satisfies want, so a replayed graph cannot pass on last call's flag
          for (int64_t k : {ep4::DevxFlag::kIn, ep4::DevxFlag::kActFull, ep4::DevxFlag::kYFull})
            if (ep4::devx_reached(ep4::devx_ld(F + k), want + 1)) ++bad;
          const int rows = 1 + (call + h) % max_rows, np = rows * g.topk;
          if (r == h) {  // the home publishes x | idx | w
            uint8_t *st = B + lay.bytes;
            for (int i = 0; i < rows * g.hidden * 2; ++i) st[in.x + i] = static_cast<uint8_t>(call * 7 + h + i);
            for (int i = 0; i < np; ++i) reinterpret_cast<int32_t *>(st + in.idx)[i] = call * 100 + i;
            for (int i = 0; i < np; ++i) reinterpret_cast<float *>(st + in.w)[i] = 0.5f * (call + i);
            ep4::devx_st(F + ep4::DevxFlag::kRows, static_cast<uint32_t>(rows));
            ep4::devx_st(F + ep4::DevxFlag::kX, want);
          } else {
            if (!spin(F + ep4::DevxFlag::kIn, want)) { ++bad; return; }
            const uint8_t *st = B + lay.bytes;
            for (int i = 0; i < rows * g.hidden * 2; ++i)
              if (st[in.x + i] != static_cast<uint8_t>(call * 7 + h + i)) { ++bad; break; }
            for (int i = 0; i < np; ++i)
              if (reinterpret_cast<const int32_t *>(st + in.idx)[i] != call * 100 + i || reinterpret_cast<const float *>(st + in.w)[i] != 0.5f * (call + i)) { ++bad; break; }
          }
          for (int j = 0; j < np; ++j)
            for (int c = 0; c < g.nc(); ++c) reinterpret_cast<float *>(B + lay.act)[static_cast<int64_t>(j) * g.nc() + c] = actv(call, r, j, c);
          ep4::devx_st(F + ep4::DevxFlag::kAct, want);
          if (!spin(F + ep4::DevxFlag::kActFull, want)) { ++bad; return; }
          for (int j = 0; j < np; ++j)
            for (int rr = 0; rr < 4; ++rr)
              for (int c = 0; c < g.nc(); ++c)
                if (reinterpret_cast<const float *>(B + lay.actfull)[static_cast<int64_t>(j) * g.inter + rr * g.nc() + c] != actv(call, rr, j, c)) ++bad;
          for (int i = 0; i < rows; ++i)
            for (int c = 0; c < g.hc(); ++c) reinterpret_cast<float *>(B + lay.y)[static_cast<int64_t>(i) * g.hc() + c] = yv(call, r, i, c);
          ep4::devx_st(F + ep4::DevxFlag::kY, want);
          if (r != h) dseq = want;
          if (r == h) {
            if (!spin(F + ep4::DevxFlag::kYFull, want)) { ++bad; return; }
            for (int i = 0; i < rows; ++i)
              for (int rr = 0; rr < 4; ++rr)
                for (int c = 0; c < g.hc(); ++c)
                  if (reinterpret_cast<const float *>(B + lay.yfull)[static_cast<int64_t>(i) * g.hidden + rr * g.hc() + c] != yv(call, rr, i, c)) ++bad;
            dseq = want;
          }
        }
      });
  for (auto &t : ts) t.join();
  d.stop();
  check(bad.load() == 0, "4 homes x 4 cards x 40 calls: input, act all-gather and output gather are byte exact (rows 1..4)");
  check(d.calls() == 4u * calls, "daemon completed 160 calls (one per home and call)");
  check(d.status() == 0, "no spin timeout bit");
  {  // the timeout path: a card's spin kernel sets a bit in ITS block; the host reads and clears all of them
    ep4::devx_st(blocks[2][3] + off + ep4::DevxFlag::kStatus, ep4::kErrActFull | ep4::kErrIn);
    ep4::devx_st(blocks[0][1] + off + ep4::DevxFlag::kStatus, ep4::kErrYFull);
    check(d.status() == 7, "status() or-s the bits of every card (input 1, act 2, output 4)");
    check(d.take_status() == 7 && d.status() == 0 && d.take_status() == 0, "take_status() returns the bits once and clears them");
  }
  check(ep4::devx_host_bytes(g, max_rows) == lay.bytes + in.bytes + ep4::DevxFlag::kBytes, "flag area (8 slots of 128 bytes) follows the exchange block and the staging");
  check(ep4::devx_reached(1u, 0xFFFFFFFFu) && !ep4::devx_reached(0xFFFFFFFFu, 1u), "sequence compare survives the 32-bit wrap");
  std::printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
