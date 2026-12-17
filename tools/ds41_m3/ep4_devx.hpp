// c706 EP4 device-side exchange, the HOST half (no SYCL; tested by tests/ds41_ep4_devx_test.cpp).
// XEN_DS41_EP4_DEVX=1 (default off): the exchange of ep4_sycl.hpp's HostExchange without a host wait inside a token. The cards stay
// in their own contexts, so no card touches another card's memory; the host is only the switch:
//   * every (home, card) pair has the pinned block of HostExchange plus a small flag area (DevxFlag, 64 B apart);
//   * a card's queue holds spin kernels that wait on a flag in ITS OWN pinned block and publish kernels that raise a flag in it;
//   * ONE daemon thread watches the flags of all homes, does the same byte copies HostExchange::gather_act / gather_y / the input
//     staging do on the host (memcpy, numerics-neutral), and raises the receivers' flags.
// So the submitting thread never waits: it enqueues the whole layer on the four queues and goes on. Every flag carries the call's
// sequence number (a counter per (card, home) on the device, one per home in the daemon; both advance once per call), so the
// kernels of a recorded step graph are identical on every replay.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "ep4_runner.hpp"

namespace xenithium::ep4 {

// byte offsets inside the flag area (after the HostExchange block and the input staging of one pinned block): one 128-byte slot per flag, because the cards
// access a flag with uncached 64-byte LSC loads / stores (alignment 128)
struct DevxFlag {
  static constexpr int64_t kIn = 0;         // daemon -> card r: the home's x | idx | w are in this card's staging
  static constexpr int64_t kAct = 128;      // card r -> daemon: this card's act slice is in its block
  static constexpr int64_t kActFull = 256;  // daemon -> card r: the full act is in this card's block
  static constexpr int64_t kY = 384;        // card r -> daemon: this card's down slice is in its block
  static constexpr int64_t kYFull = 512;    // daemon -> home: the gathered output is in the home's block
  static constexpr int64_t kX = 640;        // home -> daemon: x | idx | w are in the home's staging
  static constexpr int64_t kRows = 768;     // home -> daemon: rows of the call (written before kX)
  static constexpr int64_t kStatus = 896;   // card -> host: spin timeout bits (see DevxErr)
  static constexpr int64_t kBytes = 1024;
};
enum DevxErr : uint32_t { kErrIn = 1, kErrActFull = 2, kErrYFull = 4 };

// Offset of the flag area in a pinned block (the same on every block: the HostExchange layout at `max_rows`).
inline int64_t devx_flags_off(const Geom &g, int max_rows) { return ExchangeLayout(max_rows, g.np(max_rows), g.nc(), g.inter, g.hc(), g.hidden).bytes + InputLayout(max_rows, g.np(max_rows), g.hidden).bytes; }
inline int64_t devx_host_bytes(const Geom &g, int max_rows) { return devx_flags_off(g, max_rows) + DevxFlag::kBytes; }

inline uint32_t devx_ld(const uint8_t *p) { return std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(const_cast<uint8_t *>(p))).load(std::memory_order_acquire); }
inline void devx_st(uint8_t *p, uint32_t v) { std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(p)).store(v, std::memory_order_release); }
inline bool devx_reached(uint32_t have, uint32_t want) { return static_cast<int32_t>(have - want) >= 0; }

// The switch. blocks[h][r] = the pinned block of card r for home h (every block devx_host_bytes long, flag area zeroed).
class DevxDaemon {
 public:
  DevxDaemon(Geom g, int max_rows, std::vector<std::vector<uint8_t *>> blocks)
      : g_(g), max_rows_(max_rows), lay_(max_rows, g.np(max_rows), g.nc(), g.inter, g.hc(), g.hidden), in_(max_rows, g.np(max_rows), g.hidden),
        off_(devx_flags_off(g, max_rows)), blocks_(std::move(blocks)), home_(blocks_.size()) {}
  ~DevxDaemon() { stop(); }
  DevxDaemon(const DevxDaemon &) = delete;
  DevxDaemon &operator=(const DevxDaemon &) = delete;

  void start() {
    if (th_.joinable()) return;
    stop_.store(false);
    th_ = std::thread([this] { loop(); });
  }
  void stop() {
    stop_.store(true);
    if (th_.joinable()) th_.join();
  }
  uint64_t calls() const { return calls_.load(std::memory_order_relaxed); }
  // one scheduling pass over the homes (the loop body; the host test calls it directly). Returns true when it made progress.
  bool pass() {
    bool any = false;
    for (size_t h = 0; h < home_.size(); ++h) any = step(static_cast<int>(h)) || any;
    return any;
  }
  // one line per home: the daemon's phase and call count, and every card's flags (what a stuck call looks like)
  std::string describe() const {
    std::string out;
    char buf[256];
    for (size_t h = 0; h < home_.size(); ++h) {
      std::snprintf(buf, sizeof buf, "home %zu: daemon phase %d seq %u rows %d | x=%u rows=%u yfull=%u |", h, home_[h].phase, home_[h].seq, home_[h].rows,
                    devx_ld(blocks_[h][h] + off_ + DevxFlag::kX), devx_ld(blocks_[h][h] + off_ + DevxFlag::kRows), devx_ld(blocks_[h][h] + off_ + DevxFlag::kYFull));
      out += buf;
      for (size_t r = 0; r < blocks_[h].size(); ++r) {
        const uint8_t *f = blocks_[h][r] + off_;
        std::snprintf(buf, sizeof buf, " c%zu[in=%u act=%u actfull=%u y=%u st=%u]", r, devx_ld(f + DevxFlag::kIn), devx_ld(f + DevxFlag::kAct), devx_ld(f + DevxFlag::kActFull),
                      devx_ld(f + DevxFlag::kY), devx_ld(f + DevxFlag::kStatus));
        out += buf;
      }
      out += "\n";
    }
    return out;
  }
  // reads the bits and clears them (the kernels keep the protocol in step after a timeout, so the next call can go on)
  uint32_t take_status() {
    uint32_t s = 0;
    for (const auto &row : blocks_)
      for (uint8_t *b : row) {
        s |= devx_ld(b + off_ + DevxFlag::kStatus);
        devx_st(b + off_ + DevxFlag::kStatus, 0);
      }
    return s;
  }
  // non-zero when a card's spin kernel timed out (DevxErr bits, or-ed over all blocks)
  uint32_t status() const {
    uint32_t s = 0;
    for (const auto &row : blocks_)
      for (const uint8_t *b : row) s |= devx_ld(b + off_ + DevxFlag::kStatus);
    return s;
  }

 private:
  struct Home {
    int phase = 0;      // 0 wait x, 1 wait act slices, 2 wait y slices
    uint32_t seq = 0;   // calls completed
    int rows = 0;
  };
  uint8_t *flag(int h, int r, int64_t k) { return blocks_[static_cast<size_t>(h)][static_cast<size_t>(r)] + off_ + k; }
  bool step(int h) {
    Home &S = home_[static_cast<size_t>(h)];
    const uint32_t want = S.seq + 1;
    const int ranks = g_.ranks;
    if (S.phase == 0) {
      if (!devx_reached(devx_ld(flag(h, h, DevxFlag::kX)), want)) return false;
      S.rows = static_cast<int>(devx_ld(flag(h, h, DevxFlag::kRows)));
      const int np = g_.np(S.rows);
      const uint8_t *src = blocks_[static_cast<size_t>(h)][static_cast<size_t>(h)] + lay_.bytes;
      for (int r = 0; r < ranks; ++r) {
        if (r == h) continue;
        uint8_t *dst = blocks_[static_cast<size_t>(h)][static_cast<size_t>(r)] + lay_.bytes;
        std::memcpy(dst + in_.x, src + in_.x, static_cast<size_t>(S.rows) * g_.hidden * 2);
        std::memcpy(dst + in_.idx, src + in_.idx, static_cast<size_t>(np) * 4);
        std::memcpy(dst + in_.w, src + in_.w, static_cast<size_t>(np) * 4);
        devx_st(flag(h, r, DevxFlag::kIn), want);
      }
      S.phase = 1;
      return true;
    }
    if (S.phase == 1) {
      for (int r = 0; r < ranks; ++r)
        if (!devx_reached(devx_ld(flag(h, r, DevxFlag::kAct)), want)) return false;
      Exchange ex(lay_, S.rows);
      for (int r = 0; r < ranks; ++r) ex.block.push_back(blocks_[static_cast<size_t>(h)][static_cast<size_t>(r)]);
      ex.gather_act();
      for (int r = 0; r < ranks; ++r) devx_st(flag(h, r, DevxFlag::kActFull), want);
      S.phase = 2;
      return true;
    }
    for (int r = 0; r < ranks; ++r)
      if (!devx_reached(devx_ld(flag(h, r, DevxFlag::kY)), want)) return false;
    Exchange ex(lay_, S.rows);
    for (int r = 0; r < ranks; ++r) ex.block.push_back(blocks_[static_cast<size_t>(h)][static_cast<size_t>(r)]);
    ex.gather_y(h);
    S.seq = want;
    S.phase = 0;
    calls_.fetch_add(1, std::memory_order_relaxed);
    devx_st(flag(h, h, DevxFlag::kYFull), want);
    return true;
  }
  void loop() {
    int idle = 0;
    while (!stop_.load(std::memory_order_relaxed)) {
      if (pass()) {
        idle = 0;
        continue;
      }
      if (++idle > 20000) std::this_thread::sleep_for(std::chrono::microseconds(20));  // idle between tokens: ~2 ms of spinning, then 20 us naps
    }
  }
  Geom g_;
  int max_rows_;
  ExchangeLayout lay_;
  InputLayout in_;
  int64_t off_;
  std::vector<std::vector<uint8_t *>> blocks_;
  std::vector<Home> home_;
  std::thread th_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> calls_{0};
};

}  // namespace xenithium::ep4
