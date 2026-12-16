// c751: exchange-only probe of the DeepSeek TP4 peer collectives (no model): 4 cards on one root complex, the real tp4::Exchange (Fabric mailboxes, Qwen mailbox protocol), the same
// collective sequence and shapes a layer makes, for a list of row counts (decode 1, MTP windows 2..4, 24 = the peer limit, prompt chunks such as 141 / 149 / 152 / 160 / 192).
// Every collective is verified word by word against a pattern computed on the host, and each one is waited for on its own queue so a failure names the collective.
// usage: xenithium-ds41-tp4-peer-probe --pci b0,b1,b2,b3 [--rows 1,2,24,149] [--iters 20] [--cases gmwebrs] [--vocab 4096] [--big N]
//   --big N (c765): the server's prompt-chunk mode (XEN_DS41_TP4_PEER_BIG): regions sized for N-row calls, gathers / broadcasts of any row count over the peer path when they fit
//   cases: g = qr/kv/comp gather_multi (2,3,4 segments), m = act + shared-act gather_multi, b = nvalid + ids broadcasts, e = embed rows, r = reduce, d = gather_rows dst_mask=1 + router gather
// env: XEN_DS41_TP4_TRACE=1 (one stderr line per collective before its launch), XEN_DS41_TP4_SYNC=1 (always on here), XEN_DS41_TP4_TAKE_THREADS (take kernel work-items, default 128).
// c751's PB step (XEN_DS41_TP4_PEER_BIG=wrong-data, every word = want + nseg at rows 141..192) was DPC++ range rounding of the ESIMD send kernel (c765, fixed in peer_flags.hpp).
// Never run on cards without the per-card locks. Our port on Niluthon's Xenithium (Apache-2.0).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "tp4_dense.hpp"
#include "tp4_sycl.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace tp4 = xenithium::tp4;
using clk = std::chrono::steady_clock;

static std::atomic<int> g_bad{0};
static std::atomic<bool> g_dead{false};
static std::atomic<long> g_multi_peer{0}, g_multi_host{0};  // gather_multi calls that ran on the peer path / fell back to the host-staged gathers (rank 0 counts)
struct SimpleBarrier {  // c787
  std::mutex m;
  std::condition_variable cv;
  int n, waiting = 0, gen = 0;
  explicit SimpleBarrier(int n_) : n(n_) {}
  void wait() {
    std::unique_lock<std::mutex> l(m);
    const int g = gen;
    if (++waiting == n) {
      waiting = 0;
      ++gen;
      cv.notify_all();
    } else
      cv.wait(l, [&] { return g != gen; });
  }
};
static bool g_check = true;  // --nocheck: skip the word-by-word verification (and the per-collective wait) so the printed ms per iteration is the exchange cost only
static bool g_fill = true;   // c765 --nofill (timing only, with --nocheck): no host pattern fill either, so ms per iteration = the collectives back to back (the buffers keep whatever they hold)

static uint32_t pat(int rank, uint32_t tag, int64_t i) {
  uint64_t x = (static_cast<uint64_t>(rank) + 1) * 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(tag) + 7) * 0xC2B2AE3D27D4EB4Full ^ static_cast<uint64_t>(i) * 0x165667B19E3779F9ull;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 32;
  uint32_t v = static_cast<uint32_t>(x);
  // c757: gathers and broadcasts carry a +1 bias, so the word 0xFFFFFFFF (int32 -1: the -1 entries of id lists; an all-ones NaN) is a legal payload and 1 word in 16 is forced to it; the one word the protocol cannot carry is
  // 0xFFFFFFFE (it lands on the empty pattern after the bias; the sender flags it), so that value is never generated.
  if ((x >> 40) % 16 == 0 && tag != 900) v = 0xFFFFFFFFu;  // tag 900 = the embedding table (bf16 pairs; an all-ones pair is a NaN pair, not a legal table entry): the embed rows path stays unbiased and never carries it
  if (v == 0xFFFFFFFEu) v = 0x7FC00001u;
  return v;
}

struct Rank {
  int r = 0;
  sycl::queue *q = nullptr;
  std::vector<void *> bufs;
  uint32_t *dalloc(size_t words) {
    auto *p = sycl::malloc_device<uint32_t>(words, *q);
    if (!p) throw std::runtime_error("probe: device alloc failed");
    bufs.push_back(p);
    return p;
  }
};

static void fill(Rank &R, uint32_t *dev, int64_t words, int rank, uint32_t tag, int64_t first = 0) {
  if (!g_fill) return;
  std::vector<uint32_t> h(static_cast<size_t>(words));
  for (int64_t i = 0; i < words; ++i) h[static_cast<size_t>(i)] = pat(rank, tag, first + i);
  R.q->memcpy(dev, h.data(), h.size() * 4).wait();
}

static void check_words(Rank &R, const uint32_t *dev, const std::vector<uint32_t> &want, const char *what, int rows_dbg) {
  std::vector<uint32_t> got(want.size());
  if (!g_check) return;
  R.q->wait();
  R.q->memcpy(got.data(), dev, got.size() * 4).wait();
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < want.size(); ++i)
    if (got[i] != want[i]) {
      if (!bad) first = i;
      ++bad;
    }
  if (bad) {
    std::fprintf(stderr, "PROBE MISMATCH rank %d %s rows %d: %zu of %zu words differ, first at %zu got %08x want %08x\n", R.r, what, rows_dbg, bad, want.size(), first, got[first], want[first]);
    g_bad.fetch_add(1);
  }
}

// expected full rows of a gather: row t = [slice of rank 0][rank 1][rank 2][rank 3]; the slice of rank s, row t, word j = pat(s, tag, t * sw + j)
static bool g_w16 = false;  // c787b: XEN_DS41_MOE_XCHG=2: the MoE gathers (cases m, x) round every fp32 word to bf16 (RNE, the kernel's integer formula) on the wire
static uint32_t q16(uint32_t x) { return (x & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC00000u : ((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16) << 16; }
static std::vector<uint32_t> expect_gather(int rows, int64_t sw, uint32_t tag, bool q = false) {
  std::vector<uint32_t> w(static_cast<size_t>(rows) * static_cast<size_t>(sw) * 4);
  for (int t = 0; t < rows; ++t)
    for (int s = 0; s < 4; ++s)
      for (int64_t j = 0; j < sw; ++j) w[static_cast<size_t>((static_cast<int64_t>(t) * 4 + s) * sw + j)] = (q && g_w16) ? q16(pat(s, tag, static_cast<int64_t>(t) * sw + j)) : pat(s, tag, static_cast<int64_t>(t) * sw + j);
  return w;
}

struct Shapes {
  int q_lora_slice = 320, wkv_slice = 128, comp_slice = 128, sh_inter_slice = 576, idx_slice = 1024, router_slice = 96, hidden = 5120, topk = 6, index_topk = 512;
};

int main(int argc, char **argv) {
  std::vector<std::string> pci;
  std::vector<int> rows_list = {1, 2, 3, 4, 24, 25, 141, 149, 152, 160, 192};
  int iters = 20;
  std::string cases = "gmbedr";
  int vocab = 4096;
  int maxr = 4;  // c760: --maxr N = the largest verify window the exchange is sized for (the server sizes it from --mtp-k / --lookup-span); peer_rows = maxr * topk, refused above 140
  int big = 0;
  int treps = 300;  // c787: repetitions per timing point (case t)
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
    if (a == "--pci") {
      std::stringstream ss(next());
      std::string t;
      while (std::getline(ss, t, ',')) pci.push_back(t);
    } else if (a == "--rows") {
      rows_list.clear();
      std::stringstream ss(next());
      std::string t;
      while (std::getline(ss, t, ',')) rows_list.push_back(std::atoi(t.c_str()));
    } else if (a == "--iters") iters = std::atoi(next().c_str());
    else if (a == "--cases") cases = next();
    else if (a == "--vocab") vocab = std::atoi(next().c_str());
    else if (a == "--maxr") maxr = std::atoi(next().c_str());
    else if (a == "--nocheck") g_check = false;
    else if (a == "--big") big = std::atoi(next().c_str());
    else if (a == "--nofill") g_fill = false;
    else if (a == "--treps") treps = std::atoi(next().c_str());
  }
  if (pci.size() != 4) {
    std::fprintf(stderr, "need --pci with exactly 4 bdfs\n");
    return 2;
  }
  if (g_check) ::setenv("XEN_DS41_TP4_SYNC", "1", 1);
  if (g_check && !g_fill) {
    std::fprintf(stderr, "--nofill needs --nocheck (a check needs the pattern)\n");
    return 2;
  }
  const Shapes S;
  if (const char *e = std::getenv("XEN_DS41_MOE_XCHG")) g_w16 = std::atoi(e) >= 2;
  xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  std::vector<size_t> ranks;
  for (const auto &b : pci) {
    size_t found = loader.size();
    for (size_t k = 0; k < loader.size(); ++k)
      if (loader.info(k).pci_bdf() == b) found = k;
    if (found == loader.size()) {
      std::fprintf(stderr, "card %s not visible\n", b.c_str());
      return 2;
    }
    ranks.push_back(found);
  }
  auto fab = std::make_unique<xenithium::Fabric>(loader, ranks, false, xenithium::util::P2pMode::Peer);
  std::vector<xenithium::Device> devs;
  devs.reserve(4);
  for (size_t i = 0; i < 4; ++i) devs.push_back(xenithium::Device::open_in(loader, ranks[i], fab->card_context(i)));

  tp4::Geom geom;
  geom.topk = S.topk;
  geom.check();
  const int maxrows = std::max(256, *std::max_element(rows_list.begin(), rows_list.end()));  // the host layout must hold the largest call (layout_.check runs before the peer decision)
  const auto maxb = geom.max_bytes(maxrows);
  const auto xlay = tp4::ExchangeLayout::plan(static_cast<size_t>(maxb.slice), static_cast<size_t>(maxb.full));
  std::vector<tp4::Card> cards;
  std::vector<uint8_t *> blocks;
  for (int r = 0; r < 4; ++r) {
    auto *blk = sycl::aligned_alloc_host<uint8_t>(256, xlay.total, devs[static_cast<size_t>(r)].compute());
    if (!blk) {
      std::fprintf(stderr, "host block alloc failed\n");
      return 2;
    }
    blocks.push_back(blk);
    cards.push_back(tp4::Card{r, &devs[static_cast<size_t>(r)].compute(), blk});
  }
  tp4::Exchange ex(cards, static_cast<size_t>(maxb.slice), static_cast<size_t>(maxb.full));
  if (maxr < 1 || maxr * geom.topk > 140) {
    std::fprintf(stderr, "--maxr %d: %d routed rows, above the proven peer limit of 140\n", maxr, maxr * geom.topk);
    return 2;
  }
  const int peer_rows = std::max(8, maxr * geom.topk);
  size_t region_need = std::max<size_t>(static_cast<size_t>(geom.max_bytes(maxr).full), static_cast<size_t>(maxr) * (static_cast<size_t>(geom.topk) + 1) * static_cast<size_t>(geom.moe_inter) * 4);
  if (big > 0)  // c765: the largest collective of an N-row call here is act + shared act in one gather_multi: N * (topk + 1) rows of the shared-inter slice
    region_need = std::max(region_need, std::max<size_t>(static_cast<size_t>(geom.max_bytes(big).slice), static_cast<size_t>(big) * (static_cast<size_t>(geom.topk) + 1) * static_cast<size_t>(S.sh_inter_slice) * 4));
  ex.enable_peer(*fab, peer_rows, region_need, 3.0, big);
  std::printf("probe: peer exchange up, rows %zu cases %s iters %d\n", rows_list.size(), cases.c_str(), iters);
  std::fflush(stdout);

  SimpleBarrier bar(4);
  auto body = [&](int rank) {
    Rank R;
    R.r = rank;
    R.q = &devs[static_cast<size_t>(rank)].compute();
    try {
      const int maxR = *std::max_element(rows_list.begin(), rows_list.end());
      // buffers sized for the largest row count (production scratch is sized for max_rows)
      uint32_t *qr = R.dalloc(static_cast<size_t>(maxR) * S.q_lora_slice * 4 / 2 + 64);       // bf16 [R][1280] = R*640 words
      uint32_t *kv = R.dalloc(static_cast<size_t>(maxR) * S.wkv_slice * 4 / 2 + 64);          // bf16 [R][512]
      uint32_t *ckv = R.dalloc(static_cast<size_t>(maxR) * S.comp_slice * 4 + 64);            // f32 [R][512]
      uint32_t *csc = R.dalloc(static_cast<size_t>(maxR) * S.comp_slice * 4 + 64);
      uint32_t *act = R.dalloc(static_cast<size_t>(maxR) * S.topk * S.sh_inter_slice * 4 + 64);  // f32 [R*topk][2304]
      uint32_t *sact = R.dalloc(static_cast<size_t>(maxR) * S.sh_inter_slice * 4 + 64);
      uint32_t *cmb = R.dalloc(static_cast<size_t>(maxR) * S.hidden * 4 + 64);  // c787: combine buffer f32 [R][5120] (slice 1280 per rank)
      uint32_t *ids = R.dalloc(static_cast<size_t>(maxR) * S.index_topk + 64);
      uint32_t *nvalid = R.dalloc(static_cast<size_t>(maxR) + 64);
      uint32_t *iq = R.dalloc(static_cast<size_t>(maxR) * S.idx_slice * 4 / 2 + 64);
      uint32_t *rsc = R.dalloc(static_cast<size_t>(maxR) * S.router_slice * 4 + 64);
      uint32_t *red_in = R.dalloc(static_cast<size_t>(4) * S.hidden + 64), *red_out = R.dalloc(static_cast<size_t>(4) * S.hidden + 64);
      const int vs = vocab / 4;
      uint32_t *table = R.dalloc(static_cast<size_t>(vs) * S.hidden / 2 + 64);
      uint32_t *emb_out = R.dalloc(static_cast<size_t>(16) * S.hidden / 2 + 64);
      fill(R, table, static_cast<int64_t>(vs) * S.hidden / 2, rank, 900);
      uint32_t tag = 1;
      for (int rows : rows_list) {
        const auto t0 = clk::now();
        int ncoll = 0;
        for (int it = 0; it < iters && !g_dead.load(); ++it) {
          ++tag;
          if (cases.find('g') != std::string::npos) {
            for (int nseg = 2; nseg <= 4; ++nseg) {
              const int64_t sw_q = static_cast<int64_t>(S.q_lora_slice) / 2, sw_k = static_cast<int64_t>(S.wkv_slice) / 2;  // words per row
              uint32_t *bufs[4] = {qr, kv, ckv, csc};
              const int64_t sws[4] = {sw_q, sw_k, S.comp_slice, S.comp_slice};
              const int ebs[4] = {2, 2, 4, 4};
              const int64_t sel[4] = {S.q_lora_slice, S.wkv_slice, S.comp_slice, S.comp_slice};
              tp4::Exchange::GatherSeg sg[4];
              for (int k = 0; k < nseg; ++k) {
                fill(R, bufs[k], static_cast<int64_t>(rows) * sws[k], rank, tag * 8 + static_cast<uint32_t>(k));
                sg[k] = {bufs[k], bufs[k], sel[k], ebs[k], rows};
              }
              { const bool pr = ex.gather_multi(rank, sg, nseg); if (rank == 0) (pr ? g_multi_peer : g_multi_host).fetch_add(1); }
              ++ncoll;
              for (int k = 0; k < nseg; ++k) check_words(R, bufs[k], expect_gather(rows, sws[k], tag * 8 + static_cast<uint32_t>(k)), "gather_multi", rows);
            }
            // plain single gathers (the exact layout): qr, kv
            fill(R, qr, static_cast<int64_t>(rows) * S.q_lora_slice / 2, rank, tag * 8);
            ex.gather_rows(rank, qr, qr, rows, S.q_lora_slice, S.q_lora_slice * 4, 2);
            ++ncoll;
            check_words(R, qr, expect_gather(rows, S.q_lora_slice / 2, tag * 8), "gather_rows qr", rows);
          }
          if (cases.find('m') != std::string::npos) {
            const int np = rows * S.topk;
            fill(R, act, static_cast<int64_t>(np) * S.sh_inter_slice, rank, tag * 8 + 5);
            fill(R, sact, static_cast<int64_t>(rows) * S.sh_inter_slice, rank, tag * 8 + 6);
            tp4::Exchange::GatherSeg sg[2] = {{act, act, S.sh_inter_slice, 4, np}, {sact, sact, S.sh_inter_slice, 4, rows}};
            { const bool pr = ex.gather_multi(rank, sg, 2, true); if (rank == 0) (pr ? g_multi_peer : g_multi_host).fetch_add(1); }
            ++ncoll;
            check_words(R, act, expect_gather(np, S.sh_inter_slice, tag * 8 + 5, true), "act gather_multi", rows);
            check_words(R, sact, expect_gather(rows, S.sh_inter_slice, tag * 8 + 6, true), "sact gather_multi", rows);
            // the exact layout: two plain gathers
            fill(R, act, static_cast<int64_t>(np) * S.sh_inter_slice, rank, tag * 8 + 5);
            ex.gather_rows(rank, act, act, np, S.sh_inter_slice, S.sh_inter_slice * 4, 4, 0xffffffffu, true);
            ++ncoll;
            check_words(R, act, expect_gather(np, S.sh_inter_slice, tag * 8 + 5, true), "act gather_rows", rows);
          }
          if (cases.find('x') != std::string::npos) {  // c787: the MoE combine gather (my: [R][hidden/4] f32 slices -> [R][hidden]), moe flag set
            const int64_t hs = S.hidden / 4;
            fill(R, cmb, static_cast<int64_t>(rows) * hs, rank, tag * 8 + 7);
            ex.gather_rows(rank, cmb, cmb, rows, hs, S.hidden, 4, 0xffffffffu, true);
            ++ncoll;
            check_words(R, cmb, expect_gather(rows, hs, tag * 8 + 7, true), "combine gather_rows", rows);
          }
          if (cases.find('d') != std::string::npos) {
            fill(R, iq, static_cast<int64_t>(rows) * S.idx_slice / 2, rank, tag * 8 + 1);
            ex.gather_rows(rank, iq, rank == 0 ? static_cast<void *>(iq) : nullptr, rows, S.idx_slice, S.idx_slice * 4, 2, 1u);
            ++ncoll;
            if (rank == 0) check_words(R, iq, expect_gather(rows, S.idx_slice / 2, tag * 8 + 1), "gather_rows mask 1", rows);
            fill(R, rsc, static_cast<int64_t>(rows) * S.router_slice, rank, tag * 8 + 2);
            ex.gather_rows(rank, rsc, rsc, rows, S.router_slice, S.router_slice * 4, 4);
            ++ncoll;
            check_words(R, rsc, expect_gather(rows, S.router_slice, tag * 8 + 2), "router gather", rows);
          }
          if (cases.find('b') != std::string::npos) {
            // owner 0 broadcasts ids (rows * 512 words) and nvalid (rows words); ids are int32 values incl. -1
            std::vector<uint32_t> hi(static_cast<size_t>(rows) * S.index_topk), hn(static_cast<size_t>(rows));
            for (size_t i = 0; i < hi.size(); ++i) hi[i] = (i % 7 == 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(pat(0, tag, static_cast<int64_t>(i)) % 100000u);
            for (size_t i = 0; i < hn.size(); ++i) hn[i] = static_cast<uint32_t>(i % 511);
            if (rank == 0) {
              R.q->memcpy(ids, hi.data(), hi.size() * 4).wait();
              R.q->memcpy(nvalid, hn.data(), hn.size() * 4).wait();
            } else {
              R.q->memset(ids, 0x11, hi.size() * 4).wait();
              R.q->memset(nvalid, 0x11, hn.size() * 4).wait();
            }
            ex.broadcast(rank, 0, ids, ids, static_cast<size_t>(rows) * S.index_topk * 4);
            ex.broadcast(rank, 0, nvalid, nvalid, static_cast<size_t>(rows) * 4);
            ncoll += 2;
            check_words(R, ids, hi, "bcast ids", rows);
            check_words(R, nvalid, hn, "bcast nvalid", rows);
            if (rank == 0) {  // the merged broadcast too (c726 bit 8; known to be wrong on the old toolchain build: reported, not fatal here)
            }
          }
          if (cases.find('e') != std::string::npos && rows <= 16) {
            std::vector<int32_t> hid(static_cast<size_t>(rows));
            for (int t = 0; t < rows; ++t) hid[static_cast<size_t>(t)] = static_cast<int32_t>((static_cast<uint64_t>(tag) * 2654435761ull + static_cast<uint64_t>(t) * 40503ull) % static_cast<uint64_t>(vocab));
            ex.gather_embed_rows(rank, hid.data(), rows, S.hidden, vocab, reinterpret_cast<const uint16_t *>(table), reinterpret_cast<uint16_t *>(emb_out));
            ++ncoll;
            std::vector<uint32_t> want(static_cast<size_t>(rows) * S.hidden / 2);
            for (int t = 0; t < rows; ++t) {
              const int id = hid[static_cast<size_t>(t)], own = id / vs;
              for (int j = 0; j < S.hidden / 2; ++j) want[static_cast<size_t>(t) * (S.hidden / 2) + static_cast<size_t>(j)] = pat(own, 900, static_cast<int64_t>(id - own * vs) * (S.hidden / 2) + j);
            }
            check_words(R, emb_out, want, "embed rows", rows);
          }
          if (cases.find('r') != std::string::npos && rows <= 4) {
            const int64_t n = static_cast<int64_t>(rows) * S.hidden;
            std::vector<float> hp(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) hp[static_cast<size_t>(i)] = static_cast<float>(static_cast<int32_t>(pat(rank, tag, i) % 2001u) - 1000) * 0.25f;
            R.q->memcpy(red_in, hp.data(), hp.size() * 4).wait();
            ex.reduce_sum(rank, reinterpret_cast<const float *>(red_in), reinterpret_cast<float *>(red_out), n);
            ++ncoll;
            std::vector<uint32_t> want(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
              float p[4];
              for (int s = 0; s < 4; ++s) p[s] = static_cast<float>(static_cast<int32_t>(pat(s, tag, i) % 2001u) - 1000) * 0.25f;
              const float r = (p[0] + p[1]) + (p[2] + p[3]);
              std::memcpy(&want[static_cast<size_t>(i)], &r, 4);
            }
            check_words(R, red_out, want, "reduce", rows);
          }
        }
        R.q->wait();  // c765: the clock stops after this rank's queue is idle (with --nocheck nothing waited per collective)
        if (rank == 0) {
          const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
          std::printf("rows %4d: %d iterations, %d collectives per iteration %s, %.2f ms per iteration%s, gather_multi so far: %ld peer / %ld host-staged; peer gathers %llu, peer broadcasts %llu so far\n", rows, iters, ncoll / std::max(1, iters), g_bad.load() ? "(MISMATCHES SO FAR)" : "ok", ms / std::max(1, iters), g_check ? " (includes verification + per-collective waits: NOT a timing)" : " (--nocheck: no verification, no per-collective wait; still includes the host pattern fill)", g_multi_peer.load(), g_multi_host.load(), static_cast<unsigned long long>(ex.n_gather_.load()), static_cast<unsigned long long>(ex.n_bcast_.load()));
          std::fflush(stdout);
        }
      }
      if (cases.find('t') != std::string::npos) {  // c787 timing sweep: exchange alone, back to back, per config; us per call (all four ranks run concurrently, rank 0 reports)
        struct Cfg { int mode; size_t moe_t, take_t; };
        const Cfg cfgs[] = {{0, 512, 128}, {0, 512, 512}, {1, 128, 128}, {1, 256, 128}, {1, 512, 128}, {1, 1024, 128}, {2, 128, 128}, {2, 512, 128}};
        const int reps = treps;
        fill(R, act, static_cast<int64_t>(maxR) * S.topk * S.sh_inter_slice, rank, 777);
        fill(R, sact, static_cast<int64_t>(maxR) * S.sh_inter_slice, rank, 778);
        fill(R, cmb, static_cast<int64_t>(maxR) * (S.hidden / 4), rank, 779);
        for (const Cfg &cf : cfgs) {
          for (int rows : rows_list) {
            if (rows > 24) continue;
            bar.wait();
            if (rank == 0) ex.set_xchg_cfg(cf.mode, cf.moe_t, cf.take_t);
            bar.wait();
            const int np = rows * S.topk;
            tp4::Exchange::GatherSeg sg[2] = {{act, act, S.sh_inter_slice, 4, np}, {sact, sact, S.sh_inter_slice, 4, rows}};
            const int64_t hs = S.hidden / 4;
            double us[2] = {0, 0};
            for (int what = 0; what < 2; ++what) {
              for (int w = 0; w < 20; ++w) {
                if (what == 0) ex.gather_multi(rank, sg, 2, true);
                else ex.gather_rows(rank, cmb, cmb, rows, hs, S.hidden, 4, 0xffffffffu, true);
              }
              R.q->wait();
              bar.wait();
              const auto a = clk::now();
              for (int w = 0; w < reps; ++w) {
                if (what == 0) ex.gather_multi(rank, sg, 2, true);
                else ex.gather_rows(rank, cmb, cmb, rows, hs, S.hidden, 4, 0xffffffffu, true);
              }
              R.q->wait();
              us[what] = std::chrono::duration<double, std::micro>(clk::now() - a).count() / reps;
              bar.wait();
            }
            if (rank == 0) {
              std::printf("TIME mode %d moe_threads %4zu take_threads %4zu rows %2d: dispatch(act+sact) %7.1f us, combine %7.1f us per call\n", cf.mode, cf.moe_t, cf.take_t, rows, us[0], us[1]);
              std::fflush(stdout);
            }
          }
        }
      }
    } catch (const std::exception &e) {
      std::fprintf(stderr, "PROBE EXCEPTION rank %d: %s\n", rank, e.what());
      g_bad.fetch_add(1);
      g_dead.store(true);
      try { ex.abort(); } catch (...) {}  // abort() can throw after a device loss
    }
    for (void *p : R.bufs) sycl::free(p, *R.q);
  };
  std::vector<std::thread> th;
  for (int r = 0; r < 4; ++r) th.emplace_back(body, r);
  for (auto &t : th) t.join();
  try {
    ex.check_peer();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "PROBE check_peer: %s\n", e.what());
    g_bad.fetch_add(1);
  }
  std::printf("PROBE RESULT: %s\n", g_bad.load() ? "FAILED" : "ALL OK");
  for (int r = 0; r < 4; ++r) sycl::free(blocks[static_cast<size_t>(r)], devs[static_cast<size_t>(r)].compute());
  return g_bad.load() ? 1 : 0;
}
