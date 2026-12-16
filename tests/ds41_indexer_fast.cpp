// Xenithium · ds41 host gate (ds-23 sub-1): the c509 fast indexer (src/kernels/ds41/attn_index_fast.cpp, host twins in
// src/arch/ds41/attn_index_fast_cpu.cpp) is BIT-IDENTICAL to the old indexer kernels' CPU path (src/arch/ds41/attn_cpu.cpp)
// on the exact shapes c509 measured: ctx 4K / 64K / 256K / 1M x 1 / 4 / 16 rows x ratio 2 (ctx/2 rows) and ratio 1 (ctx rows,
// the layer-20 shape), the layer-20 block select (2048 blocks of 8 rows), the candidate-block scoring, heavy ties (all key
// rows one of 3 rows, 256K and 1M: > 4096 candidates -> the old path, counted), short rows (< 16384: the old path), a
// partial-visibility ramp, the XEN_DS41_IDX_FAST switch (default ON, "0" = old kernels for A/B) and the scratch sizing.
// What it proves: the fast ALGORITHM (fp32-q fma score in the old order, tile maxima + block keys, provable floor selecting
// only the tiles above it, unchanged top-k contract) is bit-identical to the old kernels on those shapes. What it does NOT
// prove: the card. The SYCL kernels themselves are compile-only (icpx on octo, sub-1); "not proven on a card" until a B70
// window runs them. The device kernels and these twins run the same phase order (see attn_index_fast.cpp / _cpu.cpp headers).
// Build and run: tests/ds41_indexer_fast_build.sh build && tests/ds41_indexer_fast_build.sh run
//   (octo CPUs: nice -n 19 taskset -c 49-63,113-127; on omarchy run through a fake-taskset wrapper dir, see the script's DS41_IDX_FAST_RUN)
// Our port on Niluthon's Xenithium (Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "arch/ds41/runtime_plan.hpp"
#include "attn_args.hpp"
#include "attn_comp.hpp"
#include "idx_fast.hpp"
#include "xenithium/arch/deepseek41/config.hpp"

namespace A = xenithium::ds41::attn;
namespace d = xenithium::arch::deepseek41;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

std::mt19937_64 rng(20261210);  // c509's date; the same seed every run
float nrand(float s) { return std::normal_distribution<float>(0.f, s)(rng); }
std::vector<uint16_t> to_bf(const std::vector<float> &v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = A::f2bf(v[i]);
  return o;
}
std::vector<uint16_t> rand_rows(int64_t rows, int dim) {  // random bf16 key rows, as c509's synthetic data
  std::vector<float> v(static_cast<size_t>(rows) * dim);
  for (auto &x : v) x = nrand(1.f);
  return to_bf(v);
}

d::Config real_shape() {  // the same shape ds41_indexer_cand uses (scratch sizing only needs the fields)
  d::Config c;
  c.layers = 40;
  c.mtp_layers = 3;
  c.compress_ratios.assign(43, 0);
  for (int l = 2; l < 20; ++l) c.compress_ratios[static_cast<size_t>(l)] = 2;
  for (int l = 20; l < 40; ++l) c.compress_ratios[static_cast<size_t>(l)] = 1;
  c.kv_sources = {2, 8, 14, 20};
  c.index_sources = {2, 8, 14, 20, 24, 28, 32, 36};
  c.candidate_source = 20;
  c.candidate_blocks = 2048;
  c.candidate_block_size = 8;
  c.index_topk = 512;
  return c;
}

// ---- one indexer call set, per token (tokens are independent: c509 used the same query for all rows) -------------------------
struct Keys {
  std::vector<uint16_t> rows;  // [width][128]
  int64_t width = 0;
};
Keys make_keys(int64_t width, bool three_rows) {
  Keys k;
  k.width = width;
  if (!three_rows) {
    k.rows = rand_rows(width, A::kIdxDim);
  } else {  // heavy ties: every row is one of 3 distinct rows (c509's tie case)
    const std::vector<uint16_t> three = rand_rows(3, A::kIdxDim);
    k.rows.resize(static_cast<size_t>(width) * A::kIdxDim);
    for (int64_t r = 0; r < width; ++r)
      for (int j = 0; j < A::kIdxDim; ++j) k.rows[static_cast<size_t>(r) * A::kIdxDim + j] = three[static_cast<size_t>(r % 3) * A::kIdxDim + j];
  }
  return k;
}

void score_case(int ctx, int nt, int ratio, bool ramp, bool ties, const std::string &tag) {
  const int64_t width = ratio == 2 ? ctx / 2 : ctx;
  const Keys keys = make_keys(width, ties);
  std::vector<uint16_t> q = rand_rows(1, A::kIdxHeads * A::kIdxDim);   // the same query for all rows (c509)
  std::vector<uint16_t> w = rand_rows(1, A::kIdxHeads);
  const int64_t stride = width;
  const int64_t tmst = (stride + 15) / 16, bkst = (stride + 7) / 8;
  std::vector<float> so(static_cast<size_t>(nt) * stride), sf(static_cast<size_t>(nt) * stride);
  std::vector<uint32_t> tm(static_cast<size_t>(nt) * tmst, 0), bm(static_cast<size_t>(nt) * tmst, 0), bk(static_cast<size_t>(nt) * bkst, 0);
  std::vector<int32_t> ids_o(static_cast<size_t>(nt) * 512, -2), ids_f(static_cast<size_t>(nt) * 512, -2), nv_o(nt, -2), nv_f(nt, -2);
  std::vector<int32_t> cb_o(static_cast<size_t>(nt) * 2048, -2), cb_f(static_cast<size_t>(nt) * 2048, -2), ncb_o(nt, -2), ncb_f(nt, -2);
  std::vector<float> cs_o(static_cast<size_t>(nt) * 16384), cs_f(static_cast<size_t>(nt) * 16384);
  std::vector<int> fbs(nt, 0), fbb(nt, 0);
  std::vector<int32_t> vis(static_cast<size_t>(nt));
  for (int t = 0; t < nt; ++t) vis[static_cast<size_t>(t)] = ramp ? static_cast<int32_t>(width - static_cast<int64_t>(t) * (width / 8)) : static_cast<int32_t>(width);

  auto work = [&](int t) {
    const int64_t o = t;
    A::IdxScoreArgs sa;
    sa.tokens = 1;
    sa.q = q.data();
    sa.w = w.data();
    sa.wscale = 1.0f / std::sqrt(static_cast<float>(A::kIdxDim)) / std::sqrt(static_cast<float>(A::kIdxHeads));
    sa.keys = keys.rows.data();
    sa.keys_tok_stride = 0;
    sa.width = static_cast<int>(width);
    sa.visible = &vis[static_cast<size_t>(t)];
    sa.score = so.data() + o * stride;
    sa.stride = stride;
    A::IdxScoreArgs sa2 = sa;
    sa2.score = sf.data() + o * stride;
    A::idx_score_cpu(sa);
    A::idx_score_fast_cpu(sa2, tm.data() + o * tmst, bm.data() + o * tmst, bk.data() + o * bkst);
    A::SelectArgs se;
    se.tokens = 1;
    se.score = so.data() + o * stride;
    se.stride = stride;
    se.width = static_cast<int>(width);
    se.visible = &vis[static_cast<size_t>(t)];
    se.topk = 512;
    se.ids = ids_o.data() + o * 512;
    se.nvalid = &nv_o[static_cast<size_t>(t)];
    A::SelectArgs se2 = se;
    se2.score = sf.data() + o * stride;
    se2.ids = ids_f.data() + o * 512;
    se2.nvalid = &nv_f[static_cast<size_t>(t)];
    A::idx_select_cpu(se);
    A::idx_select_fast_cpu(se2, tm.data() + o * tmst, &fbs[static_cast<size_t>(t)]);
    A::BlockSelectArgs ba;
    ba.tokens = 1;
    ba.score = so.data() + o * stride;
    ba.stride = stride;
    ba.width = static_cast<int>(width);
    ba.visible = &vis[static_cast<size_t>(t)];
    ba.blocks = 2048;
    ba.cblk = cb_o.data() + o * 2048;
    ba.ncblk = &ncb_o[static_cast<size_t>(t)];
    A::BlockSelectArgs ba2 = ba;
    ba2.score = sf.data() + o * stride;
    ba2.cblk = cb_f.data() + o * 2048;
    ba2.ncblk = &ncb_f[static_cast<size_t>(t)];
    A::idx_block_select_cpu(ba);
    A::idx_block_select_fast_cpu(ba2, bm.data() + o * tmst, bk.data() + o * bkst, &fbb[static_cast<size_t>(t)]);
    // candidate scoring (the level-two layers): the carried blocks' rows, from the OLD block select's cblk (identical, checked)
    A::IdxScoreArgs ca;
    ca = sa;
    ca.width = 2048 * A::kCandBlock;
    ca.cblk = cb_o.data() + o * 2048;
    ca.cblk_w = 2048;
    ca.ncblk = &ncb_o[static_cast<size_t>(t)];
    ca.score = cs_o.data() + o * 16384;
    ca.stride = 16384;
    A::IdxScoreArgs ca2 = ca;
    ca2.score = cs_f.data() + o * 16384;
    A::idx_score_cpu(ca);
    A::idx_score_fast_cpu(ca2, nullptr, nullptr, nullptr);
  };
  unsigned nth = static_cast<unsigned>(std::min(16, nt));  // at most 16 threads (the ds-* CPU rule); tokens are independent
  {
    std::vector<std::thread> th;
    for (unsigned u = 0; u < nth; ++u)
      th.emplace_back([&, u] {
        for (int t = static_cast<int>(u); t < nt; t += static_cast<int>(nth)) work(t);
      });
    for (auto &x : th) x.join();
  }

  // scores: every fp32 word of every token
  bool score_ok = true;
  for (int t = 0; t < nt && score_ok; ++t)
    score_ok = std::memcmp(so.data() + t * stride, sf.data() + t * stride, static_cast<size_t>(stride) * 4) == 0;
  check(score_ok, tag + ": score bit-identical (fp32 words)");

  // tile maxima / pinned tile maxima / block keys: derived from the OLD scores (the independent oracle)
  const auto pin_of = [&](int t) { return vis[static_cast<size_t>(t)] >= 1 ? (vis[static_cast<size_t>(t)] - 1) / A::kCandBlock : -1; };
  bool tm_ok = true, bk_ok = true;
  for (int t = 0; t < nt && (tm_ok || bk_ok); ++t) {
    const int pin = pin_of(t);
    for (int64_t tile = 0; tile < tmst && tm_ok; ++tile) {
      uint32_t m = 0;
      for (int64_t r = tile * 16; r < (tile + 1) * 16 && r < width; ++r) m = std::max(m, A::score_key(so[static_cast<size_t>(t) * stride + r]));
      if (tm[static_cast<size_t>(t) * tmst + tile] != m) tm_ok = false;
      const uint32_t want_bm = (pin >= 0 && tile == pin / 2) ? 0xFFFFFFFFu : m;
      if (bm[static_cast<size_t>(t) * tmst + tile] != want_bm) tm_ok = false;
    }
    for (int64_t b = 0; b < bkst && bk_ok; ++b) {
      uint32_t m = 0;
      for (int64_t r = b * 8; r < (b + 1) * 8 && r < width; ++r) m = std::max(m, A::score_key(so[static_cast<size_t>(t) * stride + r]));
      const uint32_t want = b == pin ? 0xFFFFFFFFu : m;
      if (bk[static_cast<size_t>(t) * bkst + b] != want) bk_ok = false;
    }
  }
  check(tm_ok, tag + ": tile maxima + pinned tile maxima match the old scores");
  check(bk_ok, tag + ": 8-row block keys (+ the newest-block pin) match the old scores");

  // top-512 select: ids + nvalid, and the fallback counter (0 on random scores: the floor path covers the row)
  check(std::memcmp(ids_o.data(), ids_f.data(), static_cast<size_t>(nt) * 512 * 4) == 0, tag + ": top-512 ids identical");
  check(std::memcmp(nv_o.data(), nv_f.data(), static_cast<size_t>(nt) * 4) == 0, tag + ": nvalid identical");
  int fb = 0;
  for (int t = 0; t < nt; ++t) fb += fbs[static_cast<size_t>(t)];
  check(fb == 0, tag + ": select took the floor path (0 fallbacks of " + std::to_string(nt) + " tokens)");

  // layer-20 block select: cblk + ncblk (only the ncblk entries are defined on both sides)
  bool cb_ok = true, ncb_ok = true;
  for (int t = 0; t < nt; ++t) {
    ncb_ok &= ncb_o[static_cast<size_t>(t)] == ncb_f[static_cast<size_t>(t)];
    cb_ok &= std::memcmp(cb_o.data() + t * 2048, cb_f.data() + t * 2048, static_cast<size_t>(ncb_o[static_cast<size_t>(t)]) * 4) == 0;
  }
  check(cb_ok, tag + ": block-select cblk identical");
  check(ncb_ok, tag + ": block-select ncblk identical");
  int fbb_all = 0;
  for (int t = 0; t < nt; ++t) fbb_all += fbb[static_cast<size_t>(t)];
  check(fbb_all == 0, tag + ": block select took the floor path (0 fallbacks)");

  // candidate scoring: the carried blocks' rows (ncblk * 8 per token), fast vs old
  bool cs_ok = true;
  for (int t = 0; t < nt && cs_ok; ++t) {
    const int64_t n = static_cast<int64_t>(ncb_o[static_cast<size_t>(t)]) * A::kCandBlock;
    cs_ok = std::memcmp(cs_o.data() + t * 16384, cs_f.data() + t * 16384, static_cast<size_t>(n) * 4) == 0;
  }
  check(cs_ok, tag + ": candidate-block scores bit-identical");
}

// the heavy-tie variant: the fallbacks MUST fire (c509: > 4096 candidates -> the old path, counted, still identical)
void tie_case(int ctx, int nt) {
  const std::string tag = "ties " + std::to_string(ctx);
  const int64_t width = ctx;
  const Keys keys = make_keys(width, true);
  std::vector<uint16_t> q = rand_rows(1, A::kIdxHeads * A::kIdxDim), w = rand_rows(1, A::kIdxHeads);
  std::vector<float> so(static_cast<size_t>(nt) * width), sf(static_cast<size_t>(nt) * width);
  std::vector<uint32_t> tm(static_cast<size_t>(nt) * ((width + 15) / 16)), bm = tm, bk(static_cast<size_t>(nt) * ((width + 7) / 8));
  std::vector<int32_t> ids_o(static_cast<size_t>(nt) * 512, -2), ids_f(static_cast<size_t>(nt) * 512, -2), nv_o(nt, -2), nv_f(nt, -2);
  std::vector<int32_t> cb_o(static_cast<size_t>(nt) * 2048, -2), cb_f(static_cast<size_t>(nt) * 2048, -2), ncb_o(nt, -2), ncb_f(nt, -2);
  std::vector<int> fbs(nt, 0), fbb(nt, 0);
  std::vector<int32_t> vis(static_cast<size_t>(nt), static_cast<int32_t>(width));
  auto work = [&](int t) {
    const int64_t tmst = (width + 15) / 16, bkst = (width + 7) / 8;
    A::IdxScoreArgs sa;
    sa.tokens = 1;
    sa.q = q.data();
    sa.w = w.data();
    sa.wscale = 0.044194174f;
    sa.keys = keys.rows.data();
    sa.keys_tok_stride = 0;
    sa.width = static_cast<int>(width);
    sa.visible = &vis[static_cast<size_t>(t)];
    sa.score = so.data() + t * width;
    sa.stride = width;
    A::IdxScoreArgs sa2 = sa;
    sa2.score = sf.data() + t * width;
    A::idx_score_cpu(sa);
    A::idx_score_fast_cpu(sa2, tm.data() + t * tmst, bm.data() + t * tmst, bk.data() + t * bkst);
    A::SelectArgs se;
    se.tokens = 1;
    se.score = so.data() + t * width;
    se.stride = width;
    se.width = static_cast<int>(width);
    se.visible = &vis[static_cast<size_t>(t)];
    se.topk = 512;
    se.ids = ids_o.data() + t * 512;
    se.nvalid = &nv_o[static_cast<size_t>(t)];
    A::SelectArgs se2 = se;
    se2.score = sf.data() + t * width;
    se2.ids = ids_f.data() + t * 512;
    se2.nvalid = &nv_f[static_cast<size_t>(t)];
    A::idx_select_cpu(se);
    A::idx_select_fast_cpu(se2, tm.data() + t * tmst, &fbs[static_cast<size_t>(t)]);
    A::BlockSelectArgs ba;
    ba.tokens = 1;
    ba.score = so.data() + t * width;
    ba.stride = width;
    ba.width = static_cast<int>(width);
    ba.visible = &vis[static_cast<size_t>(t)];
    ba.blocks = 2048;
    ba.cblk = cb_o.data() + t * 2048;
    ba.ncblk = &ncb_o[static_cast<size_t>(t)];
    A::BlockSelectArgs ba2 = ba;
    ba2.score = sf.data() + t * width;
    ba2.cblk = cb_f.data() + t * 2048;
    ba2.ncblk = &ncb_f[static_cast<size_t>(t)];
    A::idx_block_select_cpu(ba);
    A::idx_block_select_fast_cpu(ba2, bm.data() + t * tmst, bk.data() + t * bkst, &fbb[static_cast<size_t>(t)]);
  };
  unsigned nth = static_cast<unsigned>(std::min(16, nt));
  {
    std::vector<std::thread> th;
    for (unsigned u = 0; u < nth; ++u)
      th.emplace_back([&, u] {
        for (int t = static_cast<int>(u); t < nt; t += static_cast<int>(nth)) work(t);
      });
    for (auto &x : th) x.join();
  }
  bool score_ok = true, ids_ok = true, ncb_ok = true, cb_ok = true;
  for (int t = 0; t < nt; ++t) {
    score_ok &= std::memcmp(so.data() + t * width, sf.data() + t * width, static_cast<size_t>(width) * 4) == 0;
    ids_ok &= std::memcmp(ids_o.data() + t * 512, ids_f.data() + t * 512, 512 * 4) == 0;
    ncb_ok &= ncb_o[static_cast<size_t>(t)] == ncb_f[static_cast<size_t>(t)];
    cb_ok &= std::memcmp(cb_o.data() + t * 2048, cb_f.data() + t * 2048, static_cast<size_t>(ncb_o[static_cast<size_t>(t)]) * 4) == 0;
  }
  int fb = 0, fbb_all = 0;
  for (int t = 0; t < nt; ++t) {
    fb += fbs[static_cast<size_t>(t)];
    fbb_all += fbb[static_cast<size_t>(t)];
  }
  check(score_ok, tag + ": score bit-identical");
  check(ids_ok, tag + ": top-512 ids identical through the fallback");
  check(std::memcmp(nv_o.data(), nv_f.data(), static_cast<size_t>(nt) * 4) == 0, tag + ": nvalid identical");
  check(fb == nt, tag + ": select fell back to the old path for all " + std::to_string(nt) + " tokens (heavy ties)");
  check(cb_ok && ncb_ok, tag + ": block-select cblk/ncblk identical through the fallback");
  check(fbb_all == nt, tag + ": block select fell back for all " + std::to_string(nt) + " tokens (heavy ties)");
}
}  // namespace

int main() {
  std::printf("[shapes] c509's matrix: 4K/64K/256K/1M x 1/4/16 rows x ratio 2 and 1, block select, candidate scoring\n");
  for (const int ctx : {4096, 65536, 262144, 1048576})
    for (const int nt : {1, 4, 16})
      for (const int ratio : {2, 1}) {
        const std::string tag = std::to_string(ctx) + "x" + std::to_string(nt) + (ratio == 2 ? " r2" : " r1");
        score_case(ctx, nt, ratio, false, false, tag);
      }
  std::printf("[ramp] partial visibility (ids >= visible -> -1, the pinned block moves)\n");
  score_case(65536, 4, 1, true, false, "ramp 64Kx4 r1");
  std::printf("[ties] heavy ties (all key rows one of 3 rows): the fallback path, counted, still identical\n");
  tie_case(262144, 16);
  tie_case(1048576, 16);
  std::printf("[guard] the fast select rejects candidate rows (the candidate select stays the old kernel)\n");
  {
    A::SelectArgs se;
    se.tokens = 1;
    se.topk = 512;
    const std::vector<float> sc(16384, 0.f);
    const std::vector<int32_t> vis(1, 16384), cblk(2048, 0), ncblk(1, 2048);
    std::vector<int32_t> ids(512, -1), nv(1, 0);
    se.score = sc.data();
    se.visible = vis.data();
    se.cblk = cblk.data();
    se.cblk_w = 2048;
    se.ncblk = ncblk.data();
    se.ids = ids.data();
    se.nvalid = nv.data();
    bool threw = false;
    try {
      A::idx_select_fast_cpu(se, nullptr, nullptr);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    check(threw, "idx_select_fast_cpu throws on a.cblk (full row only)");
  }
  std::printf("[switch] XEN_DS41_IDX_FAST: default ON, \"0\" = the old kernels for A/B\n");
  {
    unsetenv("XEN_DS41_IDX_FAST");
    check(xenithium::ds41::idx_fast::enabled(), "unset = ON (default)");
    setenv("XEN_DS41_IDX_FAST", "", 1);
    check(xenithium::ds41::idx_fast::enabled(), "empty = ON (default)");
    setenv("XEN_DS41_IDX_FAST", "1", 1);
    check(xenithium::ds41::idx_fast::enabled(), "\"1\" = ON");
    setenv("XEN_DS41_IDX_FAST", "0", 1);
    check(!xenithium::ds41::idx_fast::enabled(), "\"0\" = OFF (old kernels)");
    unsetenv("XEN_DS41_IDX_FAST");
  }
  std::printf("[sizes] the fast indexer's scratch (tile maxima, pinned tile maxima, block keys) only with the switch\n");
  {
    const d::Config c = real_shape();
    const auto off = xenithium::arch::ds41::scratch_layout(c, 512, 4096);
    const auto on = xenithium::arch::ds41::scratch_layout(c, 512, 4096, 4, 5, 0, false, true);
    auto find = [](const auto &v, const char *n) -> const xenithium::arch::ds41::ScratchBuf * {
      for (const auto &b : v)
        if (b.name == n) return &b;
      return nullptr;
    };
    check(find(off, "idx_tm") == nullptr && find(off, "idx_bm") == nullptr && find(off, "idx_bk") == nullptr, "switch off: no idx_tm/idx_bm/idx_bk");
    check(find(on, "idx_tm") && find(on, "idx_bm")->bytes == find(on, "idx_tm")->bytes && find(on, "idx_tm")->bytes == static_cast<int64_t>(512) * ((4096 + 15) / 16) * 4, "idx_tm = rows x ceil(stride/16) x 4 (bm same)");
    check(find(on, "idx_bk") && find(on, "idx_bk")->bytes == static_cast<int64_t>(512) * ((4096 + 7) / 8) * 4, "idx_bk = rows x ceil(stride/8) x 4");
  }
  std::printf("ds41-indexer-fast: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
