// Xenithium · ds41 c715 host gate: nvfp4 KV pools, token-split layout and merge math, indexer tile sizing. Host only (plain g++), never opens a device.
//  1 codec: decode(encode(x)) == fq_fp4_block(x) bit for bit (kv e4m3/16, index e8m0/32), byte sizes 288 / 68 (356 per row, 890 per token)
//  2 attention: core_cpu and core_fast_cpu over an nvfp4 pool == over the bf16 pool after the fq round trip, bit-identical; idx score twins likewise
//  3 token split: row map bijection, local_count, per-card bytes (the 8 x 1M table), cross-card merge of partials vs unsplit (tolerance printed),
//    top-k merge == unsplit select (ties included)
//  4 indexer tile: the score work space at 1M with tiles of 128 / 256 tokens
// Build and run: tests/ds41_kvfp4_build.sh build && tests/ds41_kvfp4_build.sh run
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "arch/ds41/runtime_plan.hpp"
#include "attn_args.hpp"
#include "attn_comp.hpp"
#include "kv_fp4.hpp"
#include "kv_split.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/model/config.hpp"
#ifndef XENITHIUM_SOURCE_DIR
#define XENITHIUM_SOURCE_DIR "."
#endif

namespace A = xenithium::ds41::attn;
namespace S = xenithium::ds41::split;
namespace d = xenithium::arch::deepseek41;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}
std::mt19937_64 rng(20261215);
bool g_fq_o = true;  // the core's fp8 output round trip; the split test runs both ways
float nrand(float s) { return std::normal_distribution<float>(0.f, s)(rng); }
uint32_t bits(float f) { return __builtin_bit_cast(uint32_t, f); }

// a row as the compressor leaves it before the quant: bf16-representable floats of a given scale, optional outliers / zero blocks
std::vector<float> rand_row(int n, float scale, int mode) {
  std::vector<float> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    float x = nrand(scale);
    if (mode == 1 && i % 37 == 0) x *= 40.f;          // outliers
    if (mode == 2 && (i / 16) % 3 == 0) x = 0.f;      // zero blocks
    if (mode == 3) x = (i % 2 ? -1.f : 1.f) * scale * static_cast<float>(1 << (i % 9)) * 0.01f;  // wide range
    v[static_cast<size_t>(i)] = A::bfround(x);
  }
  return v;
}

void test_codec() {
  int bad = 0, total = 0;
  for (int trial = 0; trial < 400; ++trial) {
    const float scale = std::pow(10.f, static_cast<float>(trial % 9) - 5.f);  // 1e-5 .. 1e3
    const int mode = trial % 4;
    for (int kind = 0; kind < 2; ++kind) {
      const int n = kind == 0 ? A::kD : A::kIdxDim, blk = kind == 0 ? 16 : 32;
      std::vector<float> x = rand_row(n, scale, mode), ref = x;
      A::fq_fp4_block(ref.data(), n, blk, kind == 0);
      std::vector<uint8_t> codes(static_cast<size_t>(n) / 2), sc(static_cast<size_t>(n / blk));
      for (int b = 0; b < n / blk; ++b) A::fp4_enc_block(x.data() + b * blk, blk, kind == 0, codes.data() + b * blk / 2, sc.data() + b);
      for (int e = 0; e < n; ++e) {
        const float got = A::fp4_dec_elem(codes.data(), sc.data(), e, blk, kind == 0);
        ++total;
        if (bits(got) != bits(ref[static_cast<size_t>(e)]) && !(got == 0.f && ref[static_cast<size_t>(e)] == 0.f)) ++bad;  // +0 / -0 differ only in the sign bit of a zero
        if (A::f2bf(got) != A::f2bf(ref[static_cast<size_t>(e)]) && !(got == 0.f && ref[static_cast<size_t>(e)] == 0.f)) ++bad;
      }
    }
  }
  std::printf("codec: %d values, %d mismatches against fq_fp4_block\n", total, bad);
  check(bad == 0, "decode(encode(x)) == fq_fp4_block(x) on 400 trials x (kv + index) over 9 decades");
  // e4m3 / e8m0 byte round trips
  bool ok = true;
  for (int b = 1; b < 127; ++b) ok = ok && A::e4m3_byte(A::e4m3_val(static_cast<uint8_t>(b))) == b;
  check(ok, "e4m3 scale byte round trip (1..126)");
  ok = true;
  for (int e = -126; e <= 100; ++e) ok = ok && A::e8m0_byte(A::pow2i(e)) == e + 127 && A::e8m0_val(static_cast<uint8_t>(e + 127)) == A::pow2i(e);
  check(ok, "e8m0 scale byte round trip");
  check(A::kKvQBytes + A::kKvSBytes == 288 && A::kIdxQBytes + A::kIdxSBytes == 68 && xenithium::ds41::kvfp4::kRowBytesFp4 == 356 && xenithium::ds41::kvfp4::kRowBytesBf16 == 1280, "row bytes 288 + 68 = 356 (bf16 1280)");
  check(std::abs(xenithium::ds41::kvfp4::kRowBytesFp4 * 2.5 - 890.0) < 1e-9 && std::abs(xenithium::ds41::kvfp4::kRowBytesBf16 * 2.5 - 3200.0) < 1e-9, "2.5 rows per token: 890 B nvfp4, 3200 B bf16 per token");
}

struct Pool {
  int64_t rows;
  std::vector<uint16_t> bf;       // after fq round trip
  std::vector<uint8_t> q, s;      // nvfp4
  std::vector<uint16_t> ibf;
  std::vector<uint8_t> iq, is;
};
Pool make_pool(int64_t rows, float scale) {
  Pool p;
  p.rows = rows;
  p.bf.resize(static_cast<size_t>(rows) * A::kD), p.q.resize(static_cast<size_t>(rows) * 256), p.s.resize(static_cast<size_t>(rows) * 32);
  p.ibf.resize(static_cast<size_t>(rows) * 128), p.iq.resize(static_cast<size_t>(rows) * 64), p.is.resize(static_cast<size_t>(rows) * 4);
  for (int64_t r = 0; r < rows; ++r) {
    std::vector<float> x = rand_row(A::kD, scale * (1.f + static_cast<float>(r % 7)), static_cast<int>(r % 4));
    for (int b = 0; b < 32; ++b) A::fp4_enc_block(x.data() + b * 16, 16, true, p.q.data() + r * 256 + b * 8, p.s.data() + r * 32 + b);
    A::fq_fp4_block(x.data(), A::kD, 16, true);
    for (int i = 0; i < A::kD; ++i) p.bf[static_cast<size_t>(r * A::kD + i)] = A::f2bf(x[static_cast<size_t>(i)]);
    std::vector<float> y = rand_row(128, 1.f, static_cast<int>(r % 4));
    for (int b = 0; b < 4; ++b) A::fp4_enc_block(y.data() + b * 32, 32, false, p.iq.data() + r * 64 + b * 16, p.is.data() + r * 4 + b);
    A::fq_fp4_block(y.data(), 128, 32, false);
    for (int i = 0; i < 128; ++i) p.ibf[static_cast<size_t>(r * 128 + i)] = A::f2bf(y[static_cast<size_t>(i)]);
  }
  return p;
}

struct CoreCase {
  int tokens = 3, hg = 2, nsplit = 3;
  std::vector<uint16_t> q, win, out;
  std::vector<int64_t> pos;
  std::vector<float> sink, inv, po, pm, pl;
  std::vector<int32_t> cid, ncid;
  int cid_w = 512;
};
CoreCase make_core(const Pool &p, int ncid_each) {
  CoreCase c;
  c.q.resize(static_cast<size_t>(c.tokens) * c.hg * 16 * 512);
  for (auto &v : c.q) v = A::f2bf(nrand(1.f));
  c.win.resize(static_cast<size_t>(128) * 512);
  for (auto &v : c.win) v = A::f2bf(nrand(1.f));
  c.pos = {500, 1000, 1500};
  c.sink.assign(static_cast<size_t>(c.hg) * 16, 0.3f);
  c.inv = A::inv_freq_f32(64, 160000.0, 0, 1.0, 0, 0);
  c.cid.assign(static_cast<size_t>(c.tokens) * 512, -1);
  c.ncid.assign(static_cast<size_t>(c.tokens), 0);
  for (int t = 0; t < c.tokens; ++t) {
    std::vector<int32_t> all(static_cast<size_t>(p.rows));
    for (int i = 0; i < p.rows; ++i) all[static_cast<size_t>(i)] = i;
    std::shuffle(all.begin(), all.end(), rng);
    const int n = std::min<int>(ncid_each, static_cast<int>(p.rows));
    std::sort(all.begin(), all.begin() + n);
    for (int i = 0; i < n; ++i) c.cid[static_cast<size_t>(t) * 512 + i] = all[static_cast<size_t>(i)];
    c.ncid[static_cast<size_t>(t)] = n;
  }
  return c;
}
A::CoreArgs core_args(CoreCase &c, int nsplit) {
  A::CoreArgs a;
  a.tokens = c.tokens, a.hgroups = c.hg, a.nsplit = nsplit, a.q = c.q.data(), a.pos = c.pos.data();
  a.win_ring = true, a.win = c.win.data(), a.win_tok_stride = 0;
  a.cid = c.cid.data(), a.cid_w = 512, a.ncid = c.ncid.data(), a.sink = c.sink.data(), a.inv = c.inv.data();
  a.round_p = true, a.inv_rope = true, a.fq_o = g_fq_o;
  c.out.assign(static_cast<size_t>(c.tokens) * c.hg * 8192, 0);
  c.po.assign(static_cast<size_t>(c.tokens) * c.hg * nsplit * 8192, 0), c.pm.assign(static_cast<size_t>(c.tokens) * c.hg * nsplit * 16, 0), c.pl = c.pm;
  a.out = c.out.data(), a.part_o = c.po.data(), a.part_m = c.pm.data(), a.part_l = c.pl.data();
  return a;
}

void test_attention_parity() {
  const Pool p = make_pool(700, 0.7f);
  for (int fast = 0; fast < 2; ++fast) {
    CoreCase c1 = make_core(p, 400);
    CoreCase c2 = c1;
    A::CoreArgs a1 = core_args(c1, 3), a2 = core_args(c2, 3);
    a1.pool = p.bf.data();
    a2.poolq = p.q.data(), a2.pools = p.s.data();
    if (fast) A::core_fast_cpu(a1), A::core_fast_cpu(a2);
    else A::core_cpu(a1), A::core_cpu(a2);
    check(c1.out == c2.out, std::string(fast ? "core_fast_cpu" : "core_cpu") + ": nvfp4 pool output == bf16 pool output (bit-identical, 3 tokens x 2 head groups x 400 rows)");
  }
  // indexer scores
  const int n = 3, rows = 700;
  std::vector<uint16_t> q(static_cast<size_t>(n) * 32 * 128), w(static_cast<size_t>(n) * 32);
  for (auto &v : q) v = A::f2bf(nrand(1.f));
  for (auto &v : w) v = A::f2bf(nrand(1.f));
  std::vector<int32_t> vis = {300, 550, 700};
  std::vector<float> s1(static_cast<size_t>(n) * rows), s2 = s1, s3 = s1, s4 = s1;
  A::IdxScoreArgs sa;
  sa.tokens = n, sa.q = q.data(), sa.w = w.data(), sa.wscale = 0.0156f, sa.width = rows, sa.visible = vis.data(), sa.stride = rows;
  A::IdxScoreArgs b1 = sa, b2 = sa;
  b1.keys = p.ibf.data(), b1.score = s1.data();
  b2.keysq = p.iq.data(), b2.keyss = p.is.data(), b2.score = s2.data();
  A::idx_score_cpu(b1), A::idx_score_cpu(b2);
  check(std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0, "idx_score_cpu: nvfp4 keys == bf16 keys (bit-identical)");
  b1.score = s3.data(), b2.score = s4.data();
  A::idx_score_fast_cpu(b1, nullptr, nullptr, nullptr), A::idx_score_fast_cpu(b2, nullptr, nullptr, nullptr);
  check(std::memcmp(s3.data(), s4.data(), s3.size() * 4) == 0, "idx_score_fast_cpu: nvfp4 keys == bf16 keys (bit-identical)");
}

void test_split_layout() {
  for (int ratio : {1, 2}) {
    const S::RowMap m = S::RowMap::make(4, ratio);
    bool ok = true;
    std::vector<int64_t> seen[4];
    for (int64_t j = 0; j < 5000; ++j) {
      const int c = m.owner(j);
      const int64_t lr = m.local(j);
      ok = ok && m.global(c, lr) == j && static_cast<int64_t>(seen[c].size()) == lr;  // local rows of a card are dense and ascending
      seen[c].push_back(j);
    }
    check(ok, "row map ratio " + std::to_string(ratio) + ": global <-> (card, local) bijection, local rows dense and ascending");
    ok = true;
    for (int c = 0; c < 4; ++c)
      for (int64_t V : {0, 1, 31, 32, 33, 63, 64, 127, 128, 129, 1000, 4999, 5000}) {
        int64_t cnt = 0;
        for (int64_t j = 0; j < V; ++j) cnt += m.owner(j) == c;
        ok = ok && m.local_count(c, V) == cnt;
      }
    check(ok, "local_count(card, V) == rows below V on that card (ratio " + std::to_string(ratio) + ")");
    int64_t mx = 0, mn = 1 << 30;
    for (int c = 0; c < 4; ++c) mx = std::max<int64_t>(mx, m.local_count(c, 1 << 20)), mn = std::min<int64_t>(mn, m.local_count(c, 1 << 20));
    check(mx == mn, "equal rows per card at 1M tokens");
  }
  // per-card bytes of one session at 1M (sources 2, 8, 14 ratio 2; 20 ratio 1) and 8 sessions
  const std::vector<int> ratios = {2, 2, 2, 1};
  const int64_t k1M = 1048576;
  const double GiB = 1073741824.0;
  const double bf = S::card_pool_bytes(4, ratios, k1M, 1280) / GiB, fp = S::card_pool_bytes(4, ratios, k1M, 356) / GiB;
  std::printf("token split over 4: per card per 1M session bf16 %.4f GiB, nvfp4 %.4f GiB; 8 sessions bf16 %.3f nvfp4 %.3f GiB\n", bf, fp, bf * 8, fp * 8);
  check(std::abs(bf - 3.125 / 4) < 0.002 && std::abs(fp - 0.869 / 4) < 0.002, "per card per 1M session = 1/4 of 3.125 / 0.869 GiB");
  check(fp * 8 < 1.8 && fp * 8 > 1.7, "8 x 1M nvfp4 token-split = ~1.74 GiB per card");
}

// partials of a softmax over `keys` (scores s_i, values v_i[dims]) split between cards
S::Partial make_partial(const std::vector<double> &s, const std::vector<std::vector<double>> &v, const std::vector<int> &idx, int dims) {
  S::Partial p;
  p.acc.assign(static_cast<size_t>(dims), 0.0);
  for (int i : idx) p.m = std::max(p.m, s[static_cast<size_t>(i)]);
  if (idx.empty()) return p;
  for (int i : idx) {
    const double e = std::exp(s[static_cast<size_t>(i)] - p.m);
    p.l += e;
    for (int dd = 0; dd < dims; ++dd) p.acc[static_cast<size_t>(dd)] += e * v[static_cast<size_t>(i)][static_cast<size_t>(dd)];
  }
  return p;
}
void test_merge_math() {
  // real-number identity of the log-sum-exp merge (double): 1..4 cards, shifted scores, empty cards, sink dominating
  double worst = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const int nk = 1 + static_cast<int>(rng() % 700), dims = 8;
    std::vector<double> s(static_cast<size_t>(nk));
    std::vector<std::vector<double>> v(static_cast<size_t>(nk), std::vector<double>(static_cast<size_t>(dims)));
    const double shift = trial % 3 == 0 ? 80.0 : (trial % 3 == 1 ? -80.0 : 0.0);
    for (int i = 0; i < nk; ++i) {
      s[static_cast<size_t>(i)] = nrand(3.f) + shift;
      for (auto &x : v[static_cast<size_t>(i)]) x = nrand(1.f);
    }
    const double sink = trial % 5 == 0 ? shift + 30.0 : nrand(1.f) + shift;
    std::vector<int> all(static_cast<size_t>(nk));
    for (int i = 0; i < nk; ++i) all[static_cast<size_t>(i)] = i;
    const S::Partial whole = make_partial(s, v, all, dims);
    const std::vector<double> ref = S::lse_merge({whole}, sink, dims);
    // direct softmax with the sink in the denominator
    double M = sink;
    for (double x : s) M = std::max(M, x);
    double den = std::exp(sink - M);
    for (double x : s) den += std::exp(x - M);
    std::vector<double> direct(static_cast<size_t>(dims), 0.0);
    for (int i = 0; i < nk; ++i)
      for (int dd = 0; dd < dims; ++dd) direct[static_cast<size_t>(dd)] += std::exp(s[static_cast<size_t>(i)] - M) / den * v[static_cast<size_t>(i)][static_cast<size_t>(dd)];
    std::vector<std::vector<int>> shard(4);
    for (int i = 0; i < nk; ++i) shard[static_cast<size_t>(S::RowMap::make(4, 2).owner(i))].push_back(i);
    std::vector<S::Partial> parts;
    for (auto &sh : shard) parts.push_back(make_partial(s, v, sh, dims));
    const std::vector<double> got = S::lse_merge(parts, sink, dims);
    for (int dd = 0; dd < dims; ++dd) worst = std::max(worst, std::max(std::abs(got[static_cast<size_t>(dd)] - direct[static_cast<size_t>(dd)]), std::abs(ref[static_cast<size_t>(dd)] - direct[static_cast<size_t>(dd)])));
  }
  std::printf("merge math (double): worst |split merge - direct softmax| = %.3e over 200 cases\n", worst);
  check(worst < 1e-12, "log-sum-exp merge of 4 card partials == direct softmax with the sink (double, < 1e-12)");
}

// cross-card merge with the real kernels' CPU twins: unsplit core vs 4 shards (page round robin) + merge_item over the 4 partials
void test_core_split(bool fq_o) {
  g_fq_o = fq_o;
  const Pool p = make_pool(1600, 0.6f);  // 1600 rows = 50 pages of 32 (ratio 2)
  const S::RowMap m = S::RowMap::make(4, 2);
  CoreCase full = make_core(p, 480);
  A::CoreArgs af = core_args(full, 2);
  af.poolq = p.q.data(), af.pools = p.s.data();
  A::core_cpu(af);
  // shards: card c keeps the rows it owns, local row ids, window only on card 0
  std::vector<Pool> pools(4);
  std::vector<CoreCase> sh(4, full);
  const int nparts = 4 * 2;
  std::vector<float> po(static_cast<size_t>(full.tokens) * full.hg * nparts * 8192), pm(static_cast<size_t>(full.tokens) * full.hg * nparts * 16), pl(pm.size());
  for (int c = 0; c < 4; ++c) {
    Pool &q = pools[static_cast<size_t>(c)];
    q.rows = m.card_rows(1600 * 2);
    q.q.assign(static_cast<size_t>(q.rows) * 256, 0), q.s.assign(static_cast<size_t>(q.rows) * 32, 0);
    for (int64_t j = 0; j < 1600; ++j)
      if (m.owner(j) == c) {
        std::memcpy(q.q.data() + m.local(j) * 256, p.q.data() + j * 256, 256);
        std::memcpy(q.s.data() + m.local(j) * 32, p.s.data() + j * 32, 32);
      }
    CoreCase &cc = sh[static_cast<size_t>(c)];
    cc.cid.assign(static_cast<size_t>(cc.tokens) * 512, -1);
    for (int t = 0; t < cc.tokens; ++t) {
      int n = 0;
      for (int i = 0; i < full.ncid[static_cast<size_t>(t)]; ++i) {
        const int32_t g = full.cid[static_cast<size_t>(t) * 512 + i];
        if (m.owner(g) == c) cc.cid[static_cast<size_t>(t) * 512 + n++] = static_cast<int32_t>(m.local(g));  // ascending global -> ascending local on one card
      }
      cc.ncid[static_cast<size_t>(t)] = n;
    }
    A::CoreArgs a = core_args(cc, 2);
    a.poolq = q.q.data(), a.pools = q.s.data(), a.skip_window = c != 0, a.part_only = true;
    A::core_cpu(a);
    // place this card's splits at parts 2c, 2c+1 of every (token, head group)
    for (int th = 0; th < full.tokens * full.hg; ++th)
      for (int s = 0; s < 2; ++s) {
        const int64_t src = th * 2 + s, dst = static_cast<int64_t>(th) * nparts + c * 2 + s;
        std::memcpy(po.data() + dst * 8192, cc.po.data() + src * 8192, 8192 * 4);
        std::memcpy(pm.data() + dst * 16, cc.pm.data() + src * 16, 16 * 4);
        std::memcpy(pl.data() + dst * 16, cc.pl.data() + src * 16, 16 * 4);
      }
  }
  std::vector<uint16_t> out(full.out.size());
  A::MergeOpts mo;
  mo.inverse_rope = true, mo.fq_fp8 = fq_o;
  for (int t = 0; t < full.tokens; ++t)
    for (int hg = 0; hg < full.hg; ++hg) {
      const int64_t th = static_cast<int64_t>(t) * full.hg + hg;
      for (int li = 0; li < A::kWG; ++li)
        A::merge_item(li, nparts, po.data() + th * nparts * 8192, pm.data() + th * nparts * 16, pl.data() + th * nparts * 16, 8192, full.sink.data() + hg * 16, full.inv.data(), full.pos[static_cast<size_t>(t)], mo, out.data() + th * 8192);
    }
  double mxd = 0, mxr = 0, mxo = 0;
  size_t diff = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    const double a = A::bf16f(out[i]), b = A::bf16f(full.out[i]);
    mxo = std::max(mxo, std::abs(b));
    mxd = std::max(mxd, std::abs(a - b));
    mxr = std::max(mxr, std::abs(a - b) / (std::abs(b) + 1e-2));
    diff += out[i] != full.out[i];
  }
  std::printf("fp8 output round trip %s: token split core (4 cards x 2 splits, 3 tokens x 2 head groups x 480 rows + window): %zu of %zu bf16 outputs differ, max abs %.3e (%.2f %% of the largest output %.1f), max rel %.3e\n", fq_o ? "on " : "off", diff, out.size(), mxd, 100.0 * mxd / mxo, mxo, mxr);
  if (!fq_o) check(mxd < 0.01 * mxo && static_cast<double>(diff) < 0.2 * static_cast<double>(out.size()), "cross-card merge == unsplit core: max abs error < 1 % of the largest output (the same size as the noise between nsplit 1 and 8 of one core), < 20 % of outputs differ in the last bf16 digit (fp8 output round trip off)");
  else check(mxd < 0.01 * mxo && static_cast<double>(diff) < 0.01 * static_cast<double>(out.size()), "with the fp8 output round trip on, < 1 % of outputs land on the neighbouring fp8 step (a reordered sum crosses a rounding edge)");
}

void test_split_noise() {  // how far two splittings of the SAME core are apart (the floor the cross-card merge is measured against)
  const Pool p = make_pool(1600, 0.6f);
  g_fq_o = false;
  CoreCase a = make_core(p, 480), b = a;
  A::CoreArgs x = core_args(a, 1), y = core_args(b, 8);
  x.poolq = y.poolq = p.q.data(), x.pools = y.pools = p.s.data();
  A::core_cpu(x), A::core_cpu(y);
  double mxd = 0, mxr = 0, mxb = 0;
  size_t diff = 0;
  for (size_t i = 0; i < a.out.size(); ++i) {
    const double u = A::bf16f(a.out[i]), v = A::bf16f(b.out[i]);
    mxd = std::max(mxd, std::abs(u - v)), mxr = std::max(mxr, std::abs(u - v) / (std::abs(v) + 1e-2)), mxb = std::max(mxb, std::abs(v));
    diff += a.out[i] != b.out[i];
  }
  std::printf("noise floor: nsplit 1 vs 8 of the same core: %zu of %zu differ, max abs %.3e, max rel %.3e, max |out| %.1f\n", diff, a.out.size(), mxd, mxr, mxb);
}
void test_topk_merge() {
  const S::RowMap m = S::RowMap::make(4, 2);
  int bad = 0;
  for (int trial = 0; trial < 60; ++trial) {
    const int rows = 600 + static_cast<int>(rng() % 3000), K = 512;
    const int vis = 1 + static_cast<int>(rng() % rows);
    std::vector<float> sc(static_cast<size_t>(rows));
    const bool ties = trial % 3 == 0;
    for (auto &x : sc) x = ties ? static_cast<float>(static_cast<int>(rng() % 20)) * 0.25f : nrand(1.f);
    // unsplit select: top-K of rows < vis by (score desc, id asc)
    std::vector<S::Cand> all;
    for (int i = 0; i < std::min(rows, vis); ++i) all.push_back({i, sc[static_cast<size_t>(i)]});
    const std::vector<int32_t> ref = S::topk_merge(all, K);
    // per card: local rows with global < vis, local top-K, mapped back
    std::vector<S::Cand> cand;
    for (int c = 0; c < 4; ++c) {
      std::vector<S::Cand> loc;
      const int64_t nl = m.local_count(c, std::min(rows, vis));
      for (int64_t lr = 0; lr < nl; ++lr) loc.push_back({static_cast<int32_t>(lr), sc[static_cast<size_t>(m.global(c, lr))]});
      for (int32_t lid : S::topk_merge(loc, K)) cand.push_back({static_cast<int32_t>(m.global(c, lid)), sc[static_cast<size_t>(m.global(c, lid))]});
    }
    if (S::topk_merge(cand, K) != ref) ++bad;
  }
  check(bad == 0, "row-split top-512 merged across 4 cards == unsplit top-512 (60 cases, 1/3 with heavy ties, partial visibility)");
}

void test_tile_workspace() {
  const d::Config c = d::Config::parse(xenithium::model::ModelConfig::load(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/ds41"));
  namespace R = xenithium::arch::ds41;
  auto score_bytes = [&](int tile) {
    int64_t b = 0;
    R::ScratchTp4 tp;
    tp.ranks = 4, tp.rank = 0, tp.idx_tile = tile;
    for (const auto &x : R::scratch_layout(c, 2048, 1048576, 4, 5, 0, false, true, &tp))
      if (x.name == "idx_score" || x.name == "idx_tm" || x.name == "idx_bm" || x.name == "idx_bk") b += x.bytes;
    return b;
  };
  const double GiB = 1073741824.0;
  const double b0 = score_bytes(0) / GiB, b128 = score_bytes(128) / GiB, b256 = score_bytes(256) / GiB;
  std::printf("indexer work space at ctx 1M, rows 2048, stride 1M (ratio 1): untiled %.2f GiB, tile 256 %.2f GiB, tile 128 %.2f GiB\n", b0, b256, b128);
  check(b0 > 9.0 && b128 < 1.0 && std::abs(b256 - 2 * b128) < 1e-6, "tile 128 cuts the 1M indexer work space from ~10 GiB (12 on the ratio-1 stage) to < 1 GiB, linear in the tile");
  check(score_bytes(2048) == score_bytes(0) && score_bytes(4096) == score_bytes(0), "a tile >= rows is the old layout");
}

// c786: e2m1_val equals the {0, .5, 1, 1.5, 2, 3, 4, 6} table for all 16 nibbles; the e8m0 scale code of the encoder is always 1..253 (OCP: 0 = 2^-127 and 255 = NaN must never be produced / read), over zero blocks,
// subnormal-scale blocks, huge blocks and random magnitudes of every decade
void test_edges() {
  const float tab[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  bool ok = true;
  for (int n = 0; n < 16; ++n) {
    const float want = (n & 8) ? -tab[n & 7] : tab[n & 7];
    ok = ok && (bits(A::e2m1_val(static_cast<uint8_t>(n))) == bits(want));
  }
  std::printf("%s  e2m1_val: all 16 nibbles equal the table\n", ok ? "ok  " : "FAIL");
  ok ? ++g_pass : ++g_fail;
  int lo = 255, hi = 0;
  std::vector<float> x(32);
  for (int t = 0; t < 4000; ++t) {
    const float mag = std::ldexp(1.0f, static_cast<int>(rng() % 250) - 126);  // 2^-126 .. 2^123
    for (int j = 0; j < 32; ++j) x[static_cast<size_t>(j)] = (t % 7 == 0) ? 0.f : nrand(mag) * (t % 5 == 0 ? 3e-3f : 1.f);
    if (t % 11 == 0) x[3] = (t % 2 ? 1.0f : -1.0f) * 3.0e38f;                    // near fp32 max
    if (t % 13 == 0) for (float &v : x) v = std::ldexp(1.0f, -149);                   // fp32 denormal inputs
    uint8_t codes[16], sb = 0;
    A::fp4_enc_block(x.data(), 32, false, codes, &sb);
    lo = std::min<int>(lo, sb), hi = std::max<int>(hi, sb);
  }
  const bool rng_ok = lo >= 1 && hi <= 253;
  std::printf("%s  e8m0 scale codes over the sweep: min %d max %d (must be inside 1..253)\n", rng_ok ? "ok  " : "FAIL", lo, hi);
  rng_ok ? ++g_pass : ++g_fail;
}
}  // namespace

int main() {
  test_codec();
  test_attention_parity();
  test_split_layout();
  test_merge_math();
  test_split_noise();
  test_core_split(false);
  test_core_split(true);
  test_topk_merge();
  test_tile_workspace();
  test_edges();
  std::printf("ds41-kvfp4: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
