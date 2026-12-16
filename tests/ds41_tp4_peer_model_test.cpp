// c721 host model of the TP4 peer collectives (no SYCL): four rank threads run the SAME protocol as tools tp4_sycl.hpp Exchange::peer_gather_rows /
// peer_broadcast with host memory standing in for the mailboxes: write the slice into the receivers' region[parity][sender] (masked receivers only),
// raise a flag in EVERY rank's mailbox, wait for ALL four flags (whatever the mask), assemble. It checks (1) results are exact for 3000 mixed collectives
// (full gather, rank-0-only gather, broadcast from rank 0) with random delays so a sender runs as far ahead as the protocol allows, (2) the two
// alternating buffers (parity = seq & 1) are never overwritten while a receiver still has to read them (a writer asserts the previous use of its target
// region was consumed), (3) the rank-count rule of the 4-way flags.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "tp4_dense.hpp"

namespace tp4 = xenithium::tp4;
static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char *what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  ok ? ++g_pass : ++g_fail;
}

struct Box {  // one rank's mailbox
  std::atomic<uint32_t> flag[4];
  std::vector<uint32_t> data;                  // [2 parities][4 senders][region words]
  std::atomic<uint32_t> consumed[2][4];        // the sequence number whose data in region[par][sender] the owner last finished reading
  Box() { for (auto &f : flag) f = 0; for (auto &a : consumed) for (auto &c : a) c = 0; }
};

int main() {
  check(tp4::peer_ranks_ok(2) && tp4::peer_ranks_ok(4) && !tp4::peer_ranks_ok(1) && !tp4::peer_ranks_ok(5) && !tp4::peer_ranks_ok(8), "peer flags are 4-way: 2..4 ranks only, 5+ refused");
  constexpr int R = 4, REG = 64, N = 3000;
  std::vector<Box> box(R);
  for (auto &b : box) b.data.assign(2 * R * REG, 0);
  std::atomic<int> bad{0};
  auto val = [](uint32_t seq, int sender, int i) { return seq * 1000003u + sender * 10007u + i; };
  // the collective plan is a pure function of the sequence number (every rank derives the same one)
  auto kind = [](uint32_t seq) { return seq % 3; };          // 0 full gather, 1 gather to rank 0 only, 2 broadcast from rank 0
  auto words = [](uint32_t seq) { return 4 + static_cast<int>(seq % 5) * 8; };
  std::vector<std::thread> ts;
  for (int rank = 0; rank < R; ++rank)
    ts.emplace_back([&, rank] {
      std::mt19937 rng(1234 + rank);
      for (uint32_t seq = 1; seq <= N; ++seq) {
        const uint32_t par = seq & 1u;
        const int w = words(seq);
        const uint32_t k = kind(seq);
        if (rng() % 7 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 200));
        // sender side
        const bool sends = (k != 2) || rank == 0;
        for (int rcv = 0; rcv < R; ++rcv) {
          const bool wants = (k == 0) || (k == 1 && rcv == 0) || (k == 2);
          if (!sends || !wants) continue;
          // the region we are about to write must have been consumed for the use two collectives ago
          if (seq > 2 && box[rcv].consumed[par][rank].load(std::memory_order_acquire) < seq - 2) ++bad;
          for (int i = 0; i < w; ++i) box[rcv].data[(par * R + rank) * REG + i] = val(seq, rank, i);
        }
        for (int rcv = 0; rcv < R; ++rcv) box[rcv].flag[rank].store(seq, std::memory_order_release);
        if (rng() % 11 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
        for (int s = 0; s < R; ++s)
          while (box[rank].flag[s].load(std::memory_order_acquire) < seq) std::this_thread::yield();
        // receiver side
        const bool recv = (k != 1) || rank == 0;
        if (recv) {
          for (int s = 0; s < R; ++s) {
            if (k == 2 && s != 0) continue;
            for (int i = 0; i < w; ++i)
              if (box[rank].data[(par * R + s) * REG + i] != val(seq, s, i)) ++bad;
          }
          for (int s = 0; s < R; ++s) box[rank].consumed[par][s].store(seq, std::memory_order_release);
        } else {
          for (int s = 0; s < R; ++s) box[rank].consumed[par][s].store(seq, std::memory_order_release);  // nothing was written for us: the use is "consumed"
        }
      }
    });
  for (auto &t : ts) t.join();
  check(bad.load() == 0, "3000 mixed collectives (full / rank-0-only / broadcast) over 2 alternating buffers: exact data, no buffer overwritten before it was read");
  std::printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
