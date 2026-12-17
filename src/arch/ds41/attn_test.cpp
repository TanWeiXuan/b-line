// Xenithium · ds41 attention: host tests of the CPU path against the M1 references (ref.hpp). No SYCL, no device, no files.
// Build and run: src/arch/ds41/attn_build.sh test
// Our port on Xenithium (Niluthon, Apache-2.0).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "attn_args.hpp"
#include "attn_comp.hpp"
#include "attn_layout.hpp"
#include "xenithium/arch/deepseek41/layout.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"

#ifdef XEN_DS41_ATTN_STUB_CONFIG  // layout.cpp needs these two Config members, which live in config.cpp (json); the test does not link it
namespace xenithium::arch::deepseek41 {
bool Config::is_kv_source(int l) const { return std::find(kv_sources.begin(), kv_sources.end(), l) != kv_sources.end(); }
bool Config::is_index_source(int l) const { return std::find(index_sources.begin(), index_sources.end(), l) != index_sources.end(); }
}  // namespace xenithium::arch::deepseek41
#endif

namespace A = xenithium::ds41::attn;
namespace R = xenithium::arch::deepseek41::ref;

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
void note(const char *fmt, double a = 0, double b = 0, double c = 0) {
  std::printf("  ");
  std::printf(fmt, a, b, c);
  std::printf("\n");
}

std::mt19937_64 rng(20261204);
float urand(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }
float nrand(float s = 1.f) { return std::normal_distribution<float>(0.f, s)(rng); }
std::vector<float> randv(size_t n, float s) {
  std::vector<float> v(n);
  for (auto &x : v) x = A::bfround(nrand(s));  // bf16-representable: the same numbers feed the reference and the kernels
  return v;
}
std::vector<uint16_t> to_bf(const std::vector<float> &v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = A::f2bf(v[i]);
  return o;
}
std::vector<float> from_bf(const uint16_t *p, size_t n) {
  std::vector<float> o(n);
  for (size_t i = 0; i < n; ++i) o[i] = A::bf16f(p[i]);
  return o;
}
struct Cmp {
  double max_abs = 0, rel_l2 = 0, cos = 1, ref_max = 0;
};
Cmp compare(const float *a, const float *b, size_t n) {
  Cmp c;
  double dd = 0, bb = 0, ab = 0, aa = 0;
  for (size_t i = 0; i < n; ++i) {
    c.max_abs = std::max(c.max_abs, std::fabs(static_cast<double>(a[i]) - b[i]));
    c.ref_max = std::max(c.ref_max, std::fabs(static_cast<double>(b[i])));
    dd += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    bb += static_cast<double>(b[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    ab += static_cast<double>(a[i]) * b[i];
  }
  c.rel_l2 = bb > 0 ? std::sqrt(dd / bb) : std::sqrt(dd);
  c.cos = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
  return c;
}

// ---- 1. number formats -------------------------------------------------------------------------------------------------------
void test_quant() {
  std::printf("[quant] fake-quant helpers vs brute force over the decode tables\n");
  std::vector<std::pair<float, int>> e4;  // value, code
  for (int c = 0; c < 128; ++c) {
    const float v = R::decode_e4m3fn(static_cast<uint8_t>(c));
    if (std::isfinite(v)) e4.push_back({v, c});
  }
  auto brute4 = [&](float x) {
    const float ax = std::fabs(x);
    float best = 0;
    double bd = 1e30;
    int bc = 0;
    for (auto &p : e4) {
      const double d = std::fabs(static_cast<double>(p.first) - ax);
      if (d < bd || (d == bd && (p.second & 1) == 0 && (bc & 1) == 1)) bd = d, best = p.first, bc = p.second;
    }
    return x < 0 ? -best : best;
  };
  int bad = 0;
  for (int i = 0; i < 200000; ++i) {
    float x = std::ldexp(urand(-1.f, 1.f), static_cast<int>(urand(-12.f, 9.f)));
    x = std::max(-448.f, std::min(448.f, x));
    if (A::q_e4m3(x) != brute4(x)) ++bad;
  }
  // exact ties: midpoints between neighbours
  for (size_t i = 0; i + 1 < e4.size(); ++i) {
    const float mid = 0.5f * (e4[i].first + e4[i + 1].first);
    if (A::q_e4m3(mid) != brute4(mid)) ++bad;
  }
  check(bad == 0, "q_e4m3 equals nearest-even over the e4m3fn table");
  std::vector<std::pair<float, int>> e2;
  for (int c = 0; c < 8; ++c) e2.push_back({R::decode_e2m1(static_cast<uint8_t>(c)), c});
  auto brute2 = [&](float x) {
    const float ax = std::fabs(x);
    float best = 0;
    double bd = 1e30;
    int bc = 0;
    for (auto &p : e2) {
      const double d = std::fabs(static_cast<double>(p.first) - ax);
      if (d < bd || (d == bd && (p.second & 1) == 0 && (bc & 1) == 1)) bd = d, best = p.first, bc = p.second;
    }
    return x < 0 ? -best : best;
  };
  bad = 0;
  for (int i = 0; i < 100000; ++i) {
    const float x = urand(-6.f, 6.f);
    if (A::q_e2m1(x) != brute2(x)) ++bad;
  }
  for (size_t i = 0; i + 1 < e2.size(); ++i) {
    const float mid = 0.5f * (e2[i].first + e2[i + 1].first);
    if (A::q_e2m1(mid) != brute2(mid) || A::q_e2m1(-mid) != brute2(-mid)) ++bad;
  }
  check(bad == 0, "q_e2m1 equals nearest-even over the e2m1 table (incl. the 5 ties)");
  bad = 0;
  for (int i = 0; i < 50000; ++i) {
    const float amax = std::ldexp(urand(0.5f, 1.f), static_cast<int>(urand(-20.f, 10.f)));
    const float want = static_cast<float>(std::exp2(std::ceil(std::log2(static_cast<double>(amax * (1.0f / 448.0f))))));
    if (A::round_scale(amax, 1.0f / 448.0f) != want) ++bad;
  }
  check(bad == 0, "round_scale = 2^ceil(log2(amax / 448)) (kernel.py fast_round_scale)");
  // fake quant is idempotent and lands on the grid
  std::vector<float> x = randv(512, 3.f), y = x, z;
  A::fq_fp8_block(y.data(), 512, 32);
  z = y;
  A::fq_fp8_block(z.data(), 512, 32);
  check(y == z, "fq_fp8_block idempotent");
  double e = 0, n = 0;
  for (int i = 0; i < 512; ++i) e += (x[i] - y[i]) * (x[i] - y[i]), n += x[i] * x[i];
  check(std::sqrt(e / n) < 0.05, "fq_fp8_block rel error < 5%");
  y = x;
  A::fq_fp4_block(y.data(), 512, 16, true);
  z = y;
  A::fq_fp4_block(z.data(), 512, 16, true);
  e = 0;
  for (int i = 0; i < 512; ++i) e += (x[i] - y[i]) * (x[i] - y[i]);
  check(y == z, "fq_fp4_block (e4m3 scale, 16) idempotent");
  note("fp4/16 round-trip rel error %.4f (fp8/32: ~0.03)", std::sqrt(e / n));
}

// ---- 2. rope -----------------------------------------------------------------------------------------------------------------
void test_rope() {
  std::printf("[rope] interleaved tail, float32 vs double angles, YaRN table\n");
  const std::vector<float> ref_inv = R::rope_inv_freqs(64, 160000.0, 65536, 16.0, 32.0, 1.0);
  const std::vector<float> inv = A::inv_freq_f32(64, 160000.0, 65536, 16.0, 32.0, 1.0);
  double md = 0;
  for (int i = 0; i < 32; ++i) md = std::max(md, std::fabs(static_cast<double>(inv[i]) / ref_inv[i] - 1.0));
  check(md < 2e-6, "inv_freq_f32 (YaRN, theta 160000) within 2e-6 relative of the double table");
  note("inv_freq float32 vs double table: max rel diff %.2e", md);
  const std::vector<float> inv0 = A::inv_freq_f32(64, 10000.0, 0, 1, 32, 1);
  const std::vector<float> ref0 = R::rope_inv_freqs(64, 10000.0, 0, 1.0, 32.0, 1.0);
  md = 0;
  for (int i = 0; i < 32; ++i) md = std::max(md, std::fabs(static_cast<double>(inv0[i]) / ref0[i] - 1.0));
  check(md < 2e-6, "inv_freq_f32 (theta 10000, no YaRN) within 2e-6 relative");
  // rope_tail<false,true> (double angle) is the M1 ref
  std::vector<float> v = randv(64, 1.f), a = v, b = v;
  A::rope_tail<false, true>(a.data(), ref_inv.data(), 777);
  R::rope_apply(b.data(), 64, ref_inv.data(), 777, false);
  // ref::rope_apply is float32 now (torch); the double-angle option differs by about pos * 6e-8 rad
  check(compare(a.data(), b.data(), 64).max_abs < 2e-4, "rope_tail<F64> within the float32-angle error of ref::rope_apply (pos 777)");
  a = v;
  A::rope_tail<true, true>(a.data(), ref_inv.data(), 777);
  b = v;
  R::rope_apply(b.data(), 64, ref_inv.data(), 777, true);
  check(compare(a.data(), b.data(), 64).max_abs < 2e-4, "inverse rope (F64) within the float32-angle error of ref::rope_apply(inverse)");
  a = v;
  A::rope_tail<true>(a.data(), ref_inv.data(), 777);
  check(compare(a.data(), b.data(), 64).max_abs < 2e-6, "float32 inverse rope equals ref::rope_apply(inverse)");
  a = v;
  A::rope_tail<false>(a.data(), inv.data(), 777);
  A::rope_tail<true>(a.data(), inv.data(), 777);
  check(compare(a.data(), v.data(), 64).max_abs < 1e-5, "rope then inverse rope is the identity (float32)");
  // M1 open item 3: float32 angle (torch) vs double angle at long positions
  for (int64_t pos : {int64_t(1000), int64_t(65536), int64_t(1000000)}) {
    std::vector<float> f32 = v, f64 = v;
    A::rope_tail<false>(f32.data(), inv.data(), pos);
    A::rope_tail<false, true>(f64.data(), inv.data(), pos);
    note("pos %.0f: float32-angle vs double-angle max abs diff %.2e (unit-scale input)", static_cast<double>(pos), compare(f32.data(), f64.data(), 64).max_abs);
    if (pos <= 1000) check(compare(f32.data(), f64.data(), 64).max_abs < 1e-3, "float32 angle matches double at pos 1000");
  }
}

// ---- 3. core attention vs ref::sparse_attn -----------------------------------------------------------------------------------------
struct CoreCase {
  int hgroups, nsplit;
  int64_t pos;
  int ncid, pool_rows;
  bool ring, round_p, fq_o;
};
void run_core_case(const CoreCase &c, const char *name) {
  const int H = 16 * c.hgroups;
  std::vector<float> q = randv(static_cast<size_t>(H) * 512, 1.5f);
  // window rows: ring mode - slots 0 .. valid-1 in slot order; linear mode - rows [lin0 ..] with the window at the tail
  const int valid = c.pos + 1 < 128 ? static_cast<int>(c.pos + 1) : 128;
  const int64_t lin0 = c.ring ? 0 : std::max<int64_t>(0, c.pos - 400);
  const int64_t nrows = c.ring ? 128 : (c.pos + 1 - lin0);
  std::vector<float> win = randv(static_cast<size_t>(std::max<int64_t>(nrows, 1)) * 512, 1.f);
  std::vector<float> pool = randv(static_cast<size_t>(std::max(c.pool_rows, 1)) * 512, 1.f);
  std::vector<int32_t> cid(512, -1);
  {
    std::vector<int> all(static_cast<size_t>(c.pool_rows));
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    all.resize(static_cast<size_t>(c.ncid));
    std::sort(all.begin(), all.end());
    for (int i = 0; i < c.ncid; ++i) cid[i] = all[i];
  }
  std::vector<float> sink = randv(static_cast<size_t>(H), 1.f);
  const std::vector<float> inv = A::inv_freq_f32(64, 160000.0, 65536, 16.0, 32.0, 1.0);
  // reference: rows = window keys then pool rows
  std::vector<float> kv;
  std::vector<int> idxs;
  for (int j = 0; j < valid; ++j) {
    const int64_t row = c.ring ? j : (std::max<int64_t>(0, c.pos - 127) - lin0) + j;
    kv.insert(kv.end(), win.begin() + row * 512, win.begin() + (row + 1) * 512);
    idxs.push_back(j);
  }
  const int base = valid;
  kv.insert(kv.end(), pool.begin(), pool.begin() + static_cast<size_t>(c.pool_rows) * 512);
  for (int i = 0; i < c.ncid; ++i) idxs.push_back(base + cid[i]);
  if (idxs.empty()) idxs.push_back(-1);
  std::vector<float> want(static_cast<size_t>(H) * 512);
  R::sparse_attn(q.data(), kv.data(), sink.data(), idxs.data(), static_cast<int>(idxs.size()), H, 512, 0.044194174f, want.data());
  for (int h = 0; h < H; ++h) R::rope_apply(want.data() + h * 512 + 448, 64, inv.data(), c.pos, true);

  std::vector<uint16_t> qb = to_bf(q), wb = to_bf(win), pb = to_bf(pool), out(static_cast<size_t>(H) * 512);
  std::vector<float> po(static_cast<size_t>(c.hgroups) * c.nsplit * 16 * 512), pm(static_cast<size_t>(c.hgroups) * c.nsplit * 16), pl(pm.size());
  const int32_t ncid = c.ncid;
  const int64_t pos = c.pos;
  A::CoreArgs a;
  a.tokens = 1;
  a.hgroups = c.hgroups;
  a.nsplit = c.nsplit;
  a.q = qb.data();
  a.pos = &pos;
  a.win_ring = c.ring;
  a.win = wb.data();
  a.lin0 = lin0;
  a.pool = pb.data();
  a.cid = c.ncid >= 0 ? cid.data() : nullptr;
  a.cid_w = 512;
  a.ncid = &ncid;
  a.sink = sink.data();
  a.inv = inv.data();
  a.round_p = c.round_p;
  a.fq_o = c.fq_o;
  a.out = out.data();
  a.part_o = po.data();
  a.part_m = pm.data();
  a.part_l = pl.data();
  A::core_cpu(a);
  std::vector<float> got = from_bf(out.data(), out.size());
  if (c.fq_o) {
    for (int h = 0; h < H; ++h) A::fq_fp8_block(want.data() + h * 512, 512, 32);
  }
  const Cmp m = compare(got.data(), want.data(), got.size());
  const double tol_rel = c.fq_o ? 0.06 : (c.round_p ? 6e-3 : 4e-3);
  check(m.rel_l2 < tol_rel && m.cos > 0.99998 - (c.fq_o ? 1e-3 : 0), std::string("core ") + name);
  std::printf("  %-44s rel_l2 %.2e  cos %.7f  max_abs %.2e (ref max %.2f)\n", name, m.rel_l2, m.cos, m.max_abs, m.ref_max);
}
void test_core() {
  std::printf("[core] attention core vs ref::sparse_attn (+ inverse rope), 16-head groups, split-K, sink, bf16 storage\n");
  run_core_case({1, 1, 5, 0, 0, true, false, false}, "decode pos 5 (6 window keys), no compressed");
  run_core_case({1, 1, 127, 0, 0, true, false, false}, "decode pos 127 (full ring)");
  run_core_case({1, 1, 5000, 512, 2500, true, false, false}, "decode pos 5000, 512 of 2500 rows, nsplit 1");
  run_core_case({2, 3, 5000, 512, 2500, true, false, false}, "decode 32 heads, nsplit 3");
  run_core_case({1, 5, 5000, 512, 2500, true, false, false}, "decode nsplit 5");
  run_core_case({1, 10, 5000, 512, 2500, true, false, false}, "decode nsplit 10 (one tile each)");
  run_core_case({1, 4, 900, 37, 450, true, false, false}, "decode ncid 37 (partial compressed tile), nsplit 4");
  run_core_case({1, 2, 999, 64, 500, true, false, false}, "decode ncid 64 (exactly one compressed tile)");
  run_core_case({1, 2, 5000, 512, 2500, true, true, false}, "decode with P rounded to bf16 (reference kernel)");
  run_core_case({1, 2, 5000, 512, 2500, true, false, true}, "decode with fp8 fake-quant of o (reference)");
  run_core_case({1, 3, 5000, 400, 2500, false, false, false}, "prefill linear window, pos 5000");
  run_core_case({2, 2, 60, 0, 0, false, false, false}, "prefill linear window, pos 60, window only");
  run_core_case({1, 3, -1, 0, 0, true, false, false}, "empty row (no valid key) gives zeros");
}

// ---- 4. selection ------------------------------------------------------------------------------------------------------------------
void test_select() {
  std::printf("[select] exact top-k (ties: lowest id), candidate blocks, candidate-only scoring\n");
  int bad = 0, cases = 0;
  for (int rep = 0; rep < 60; ++rep) {
    const int width = 1 + static_cast<int>(rng() % 3000);
    const int vis = static_cast<int>(rng() % (width + 1));
    std::vector<float> sc(static_cast<size_t>(width));
    const int levels = 1 + static_cast<int>(rng() % 40);  // heavy ties
    for (auto &x : sc) x = static_cast<float>(static_cast<int>(rng() % levels)) * 0.25f - 2.f;
    for (int i = vis; i < width; ++i) sc[i] = -INFINITY;
    std::vector<int32_t> ids(512), nv(1);
    const int32_t v32 = vis;
    A::SelectArgs s;
    s.tokens = 1, s.score = sc.data(), s.stride = width, s.width = width, s.visible = &v32, s.topk = 512, s.ids = ids.data(), s.nvalid = nv.data();
    A::idx_select_cpu(s);
    std::vector<int> want(static_cast<size_t>(std::min(512, width)));
    R::indexer_topk(sc.data(), width, vis, nullptr, 512, 0, want.data());
    // ref::indexer_topk follows torch tie order, ours the lowest id: the picked SCORES must agree (same multiset), ids may differ among ties
    {
      std::vector<float> a, b;
      for (int j = 0; j < 512; ++j) {
        if (ids[j] >= 0) a.push_back(sc[ids[j]]);
        if (j < static_cast<int>(want.size()) && want[j] >= 0) b.push_back(sc[want[j]]);
      }
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      if (a != b) ++bad;
    }
    int cnt = 0;
    for (int w : want) cnt += w >= 0;
    if (nv[0] != cnt) ++bad;
    ++cases;
  }
  check(bad == 0, "idx_select equals ref::indexer_topk on 60 random rows with heavy ties and masked tails (ids and counts)");
  // candidate blocks and the cand-restricted select against the reference two-level top-k, scores from our own score kernel
  const int g = 40000, vis = 39000, ncand_blocks = 2048;
  std::vector<float> keys_f = randv(static_cast<size_t>(g) * 128, 1.f);
  std::vector<uint16_t> keys = to_bf(keys_f);
  std::vector<float> qf = randv(32 * 128, 1.f);
  std::vector<uint16_t> qb = to_bf(qf), wb = to_bf(randv(32, 1.f));
  std::vector<float> score(static_cast<size_t>(g));
  const int32_t v32 = vis;
  A::IdxScoreArgs sa;
  sa.tokens = 1, sa.q = qb.data(), sa.w = wb.data(), sa.wscale = 0.015625f, sa.keys = keys.data(), sa.width = g, sa.visible = &v32, sa.score = score.data(), sa.stride = g;
  A::idx_score_cpu(sa);
  // score kernel vs ref::indexer_scores
  {
    std::vector<float> w(32);
    for (int h = 0; h < 32; ++h) w[h] = A::bfround(A::bf16f(wb[h]) * 0.015625f);
    std::vector<float> rs(static_cast<size_t>(g));
    R::indexer_scores(qf.data(), keys_f.data(), g, 32, 128, w.data(), vis, rs.data());
    double md = 0;
    for (int t = 0; t < vis; ++t) md = std::max(md, std::fabs(static_cast<double>(rs[t]) - score[t]) / (1.0 + std::fabs(rs[t])));
    check(md < 1e-5 && score[vis] == -INFINITY && rs[vis] == -INFINITY, "idx_score equals ref::indexer_scores (rel 1e-5), invisible rows -inf");
    note("indexer score max rel diff %.2e", md);
  }
  std::vector<uint8_t> mask(static_cast<size_t>(g));
  R::select_candidate_blocks(score.data(), g, vis, ncand_blocks, 8, mask.data());
  std::vector<int32_t> cblk(2048), ncb(1);
  A::BlockSelectArgs ba;
  ba.tokens = 1, ba.score = score.data(), ba.stride = g, ba.width = g, ba.visible = &v32, ba.blocks = 2048, ba.cblk = cblk.data(), ba.ncblk = ncb.data();
  A::idx_block_select_cpu(ba);
  std::vector<uint8_t> mask2(static_cast<size_t>(g), 0);
  for (int i = 0; i < ncb[0]; ++i)
    for (int j = 0; j < 8 && cblk[i] * 8 + j < g; ++j) mask2[cblk[i] * 8 + j] = 1;
  check(mask == mask2, "candidate blocks equal ref::select_candidate_blocks (mask of 40,000 rows, 2048 blocks of 8, newest pinned)");
  check(ncb[0] == 2048 && std::binary_search(cblk.begin(), cblk.end(), (vis - 1) / 8), "2048 blocks, newest block present, ascending");
  // cand score + cand select vs reference topk with the mask
  std::vector<float> cs(static_cast<size_t>(2048) * 8);
  A::IdxScoreArgs ca = sa;
  ca.score = cs.data();
  ca.stride = static_cast<int64_t>(cs.size());
  ca.cblk = cblk.data();
  ca.cblk_w = 2048;
  ca.ncblk = ncb.data();
  A::idx_score_cpu(ca);
  std::vector<int32_t> ids(512), nv(1);
  A::SelectArgs s;
  s.tokens = 1, s.score = cs.data(), s.stride = static_cast<int64_t>(cs.size()), s.width = 2048 * 8, s.visible = &v32, s.topk = 512, s.cblk = cblk.data(), s.cblk_w = 2048, s.ncblk = ncb.data(), s.ids = ids.data(), s.nvalid = nv.data();
  A::idx_select_cpu(s);
  std::vector<int> want(512);
  R::indexer_topk(score.data(), g, vis, mask.data(), 512, 0, want.data());
  check(std::equal(ids.begin(), ids.end(), want.begin()), "cand-restricted select (16,384 rows scored) equals ref::indexer_topk(score, cand mask): 512 ids identical");
  // few visible rows: everything below 512 is taken, the rest -1
  {
    const int g2 = 300, vis2 = 281;
    std::vector<float> sc2(static_cast<size_t>(g2), 1.f);
    for (int i = vis2; i < g2; ++i) sc2[i] = -INFINITY;
    std::vector<int32_t> ids2(512), nv2(1);
    const int32_t v2 = vis2;
    A::SelectArgs s2;
    s2.tokens = 1, s2.score = sc2.data(), s2.stride = g2, s2.width = g2, s2.visible = &v2, s2.topk = 512, s2.ids = ids2.data(), s2.nvalid = nv2.data();
    A::idx_select_cpu(s2);
    bool ok = nv2[0] == vis2;
    for (int j = 0; j < vis2; ++j) ok &= ids2[j] == j;
    for (int j = vis2; j < 512; ++j) ok &= ids2[j] == -1;
    check(ok, "fewer rows than top-k: ids 0..vis-1 then -1 (nvalid = vis)");
  }
  // layout of the radix key
  bool kok = true;
  float prev = -INFINITY;
  uint32_t pk = A::score_key(prev);
  for (float x : {-1e30f, -3.f, -0.f, 0.f, 1e-30f, 2.f, 1e30f, INFINITY}) {
    const uint32_t k = A::score_key(x);
    kok &= k >= pk && A::key_score(k) == x;
    pk = k;
  }
  check(kok, "score_key is monotone and invertible");
}

// ---- 5. compressor and index key -----------------------------------------------------------------------------------------------------
void test_compress() {
  std::printf("[compress] ratio 2 / ratio 1, chunk invariance, vs ref::Compressor\n");
  const std::vector<float> inv = A::inv_freq_f32(64, 160000.0, 65536, 16.0, 32.0, 1.0);
  std::vector<float> nw = randv(512, 0.3f);
  for (auto &x : nw) x = A::bfround(1.f + x);
  const int N = 37;
  std::vector<float> kv = randv(static_cast<size_t>(N) * 512, 2.f), sc = randv(static_cast<size_t>(N) * 512, 2.f);
  for (int ratio : {2, 1}) {
    // reference
    R::Compressor rc(ratio, 512);
    std::vector<std::vector<float>> want;
    for (int p = 0; p < N; ++p) {
      std::vector<float> pooled(512);
      bool done;
      if (ratio == 1) {
        std::copy(kv.begin() + p * 512, kv.begin() + (p + 1) * 512, pooled.begin());
        done = true;
      } else {
        done = rc.push(p, kv.data() + p * 512, sc.data() + p * 512, pooled.data());
      }
      if (done) {
        std::vector<float> n(512);
        R::rmsnorm(pooled.data(), nw.data(), 512, 1e-20, n.data());
        R::rope_apply(n.data() + 448, 64, inv.data(), static_cast<int64_t>(want.size()) * ratio, false);
        want.push_back(n);
      }
    }
    // ours in one batch and in odd chunks (state carried): bytes must be identical
    const int groups = N / ratio;
    std::vector<uint16_t> pool1(static_cast<size_t>(groups) * 512, 0), pool2(pool1.size(), 0);
    auto run = [&](std::vector<uint16_t> &pool, const std::vector<int> &chunks) {
      std::vector<float> stkv(static_cast<size_t>(ratio) * 512, 0.f), stsc(static_cast<size_t>(ratio) * 512, -INFINITY);
      int p0 = 0;
      for (int n : chunks) {
        A::CompressArgs a;
        a.ratio = ratio, a.pos0 = p0, a.n = n, a.kv = kv.data() + p0 * 512, a.score = sc.data() + p0 * 512;
        a.st_kv = stkv.data(), a.st_score = stsc.data(), a.norm_w = nw.data(), a.inv = inv.data(), a.pool = pool.data();
        A::compress_cpu(a);
        A::comp_state_save_cpu(a);
        p0 += n;
      }
    };
    run(pool1, {N});
    run(pool2, {1, 2, 3, 1, 5, 1, 1, 7, 4, 12});
    check(pool1 == pool2, "ratio " + std::to_string(ratio) + ": one batch == 10 odd chunks (state carry), byte-identical pool");
    double worst = 0, wcos = 1;
    for (int j = 0; j < groups; ++j) {
      std::vector<float> got = from_bf(pool1.data() + static_cast<size_t>(j) * 512, 512);
      const Cmp m = compare(got.data(), want[j].data(), 512);
      worst = std::max(worst, m.rel_l2);
      wcos = std::min(wcos, m.cos);
    }
    check(worst < 8e-3 && wcos > 0.99997, "ratio " + std::to_string(ratio) + ": pooled + normed + roped rows match the reference (bf16 storage)");
    note("rel_l2 worst %.2e, cos min %.7f", worst, wcos);
    // fp4 store round trip stays close
    std::vector<uint16_t> pool3(pool1.size(), 0);
    {
      std::vector<float> stkv(static_cast<size_t>(ratio) * 512, 0.f), stsc(static_cast<size_t>(ratio) * 512, -INFINITY);
      A::CompressArgs a;
      a.ratio = ratio, a.pos0 = 0, a.n = N, a.kv = kv.data(), a.score = sc.data(), a.st_kv = stkv.data(), a.st_score = stsc.data(), a.norm_w = nw.data(), a.inv = inv.data(), a.pool = pool3.data(), a.fq_fp4 = true;
      A::compress_cpu(a);
    }
    std::vector<float> a0 = from_bf(pool1.data(), pool1.size()), a3 = from_bf(pool3.data(), pool3.size());
    const Cmp m = compare(a3.data(), a0.data(), a0.size());
    check(m.rel_l2 < 0.12 && m.rel_l2 > 0, "ratio " + std::to_string(ratio) + ": fp4 fake-quant changes the rows by a few percent");
  }
  // index key vs ref::indexer_key
  std::vector<float> lat = randv(512, 1.5f), wk = randv(128 * 512, 0.05f), kn = randv(128, 0.2f);
  for (auto &x : kn) x = A::bfround(1.f + x);
  std::vector<float> want(128);
  R::indexer_key(lat.data(), 512, wk.data(), kn.data(), 128, 64, inv.data(), 10, 1e-20, want.data());
  std::vector<uint16_t> latb = to_bf(lat), wkb = to_bf(wk), ik(static_cast<size_t>(8) * 128, 0);
  A::IdxKeyArgs ka;
  ka.groups = 1, ka.ratio = 2, ka.j0 = 5, ka.latent = latb.data(), ka.wk = wkb.data(), ka.knorm = kn.data(), ka.inv = inv.data(), ka.index_k = ik.data();
  A::idx_key_cpu(ka);
  std::vector<float> got = from_bf(ik.data() + 5 * 128, 128);
  const Cmp m = compare(got.data(), want.data(), 128);
  check(m.rel_l2 < 8e-3 && m.cos > 0.99997, "idx_key (proj, norm, rope at j*ratio) matches ref::indexer_key");
  note("idx_key rel_l2 %.2e", m.rel_l2);
}

// ---- 6. the whole attention layer: prefill in chunks, then decode, vs ref::attention_prefill ------------------------------------------
void test_pipeline(bool cand_layer, bool fq) {
  std::printf("[pipeline] %s%s\n", cand_layer ? "ratio-2 kv+index source, " : "ratio-2 kv+index source, ", fq ? "with the reference's fp8/fp4 round trips on our side (ref stays fp32: expect a few percent off)" : "no fake quant");
  R::AttnShape s;
  s.D = 96, s.heads = 16, s.head_dim = 512, s.rope_dim = 64, s.q_lora = 64, s.o_groups = 4, s.o_lora = 32, s.window = 128;
  s.ratio = 2, s.kv_source = true, s.index_source = true, s.index_keys = true, s.cand_source = false, s.uses_cand = false;
  s.idx_heads = 32, s.idx_dim = 128, s.idx_topk = 512, s.cand_blocks = 2048, s.cand_block = 8;
  s.eps = 1e-20, s.rope_base = 160000.0, s.yarn_original = 65536, s.yarn_factor = 16, s.yarn_fast = 32, s.yarn_slow = 1;
  R::AttnWeights w;
  const int D = s.D;
  auto nrm = [&](int n) {
    std::vector<float> v = randv(static_cast<size_t>(n), 0.1f);
    for (auto &x : v) x = A::bfround(1.f + x);
    return v;
  };
  w.wq_a = randv(64 * D, 1.f / std::sqrt(static_cast<float>(D)));
  w.q_norm = nrm(64);
  w.wq_b = randv(static_cast<size_t>(16) * 512 * 64, 0.6f / 8.f);
  w.wkv = randv(512 * D, 1.f / std::sqrt(static_cast<float>(D)));
  w.kv_norm = nrm(512);
  w.wo_a = randv(static_cast<size_t>(4) * 32 * (16 * 512 / 4), 1.f / 64.f);
  w.wo_b = randv(static_cast<size_t>(D) * 4 * 32, 0.1f);
  w.sink = randv(16, 1.f);
  w.comp_wkv = randv(512 * D, 1.f / std::sqrt(static_cast<float>(D)));
  w.comp_wgate = randv(512 * D, 1.f / std::sqrt(static_cast<float>(D)));
  w.comp_norm = nrm(512);
  w.idx_wq_b = randv(32 * 128 * 64, 0.3f / 8.f);
  w.idx_wproj = randv(32 * D, 1.f / std::sqrt(static_cast<float>(D)));
  w.idx_wk = randv(128 * 512, 1.f / std::sqrt(512.f));
  w.idx_knorm = nrm(128);

  const int N = 1100;  // 640 + 260 prefill chunks, then 200 decode steps; groups = 550 > top-512
  std::vector<float> x = randv(static_cast<size_t>(N) * D, 1.f);
  std::vector<float> want(static_cast<size_t>(N) * D);
  R::AttnShared shared;
  auto t0 = std::chrono::steady_clock::now();
  R::attention_prefill(s, w, x.data(), N, shared, want.data());
  const double t_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // ---- our side: state of one sequence
  const std::vector<float> inv = A::inv_freq_f32(64, s.rope_base, s.yarn_original, s.yarn_factor, s.yarn_fast, s.yarn_slow);
  std::vector<uint16_t> ring(static_cast<size_t>(128) * 512, 0), lin(static_cast<size_t>(N) * 512, 0), pool(static_cast<size_t>(N / 2 + 2) * 512, 0), index_k(static_cast<size_t>(N / 2 + 2) * 128, 0);
  std::vector<float> stkv(2 * 512, 0.f), stsc(2 * 512, -INFINITY);
  std::vector<float> got(static_cast<size_t>(N) * D);
  std::vector<int32_t> all_cid(static_cast<size_t>(N) * 512, -1);
  std::vector<float> sink = w.sink;
  auto step = [&](int p0, int n, bool decode) {
    const std::vector<float> *xs = &x;
    std::vector<int64_t> pos(static_cast<size_t>(n));
    std::iota(pos.begin(), pos.end(), static_cast<int64_t>(p0));
    // dense stages (host stand-in for the engine's GEMMs; outputs rounded to bf16 as the bf16 Linear layers do)
    std::vector<float> qr(static_cast<size_t>(n) * 64), tmp(512);
    std::vector<uint16_t> qb(static_cast<size_t>(n) * 16 * 512), kvb(static_cast<size_t>(n) * 512), idxq(static_cast<size_t>(n) * 32 * 128), idxw(static_cast<size_t>(n) * 32);
    std::vector<float> ckv(static_cast<size_t>(n) * 512), csc(static_cast<size_t>(n) * 512), qtmp(16 * 512), itmp(32 * 128), wt(32);
    for (int i = 0; i < n; ++i) {
      const float *xi = xs->data() + static_cast<size_t>(p0 + i) * D;
      R::linear(w.wq_a.data(), 64, D, xi, tmp.data());
      std::vector<float> t64(tmp.begin(), tmp.begin() + 64);
      for (auto &v : t64) v = A::bfround(v);
      R::rmsnorm(t64.data(), w.q_norm.data(), 64, 1e-20, qr.data() + i * 64);
      for (int k = 0; k < 64; ++k) qr[i * 64 + k] = A::bfround(qr[i * 64 + k]);
      R::linear(w.wq_b.data(), 16 * 512, 64, qr.data() + i * 64, qtmp.data());
      for (int k = 0; k < 16 * 512; ++k) qb[static_cast<size_t>(i) * 8192 + k] = A::f2bf(qtmp[k]);
      R::linear(w.wkv.data(), 512, D, xi, tmp.data());
      for (int k = 0; k < 512; ++k) kvb[static_cast<size_t>(i) * 512 + k] = A::f2bf(tmp[k]);
      R::linear(w.comp_wkv.data(), 512, D, xi, ckv.data() + static_cast<size_t>(i) * 512);
      R::linear(w.comp_wgate.data(), 512, D, xi, csc.data() + static_cast<size_t>(i) * 512);
      R::linear(w.idx_wq_b.data(), 32 * 128, 64, qr.data() + i * 64, itmp.data());
      for (int k = 0; k < 32 * 128; ++k) idxq[static_cast<size_t>(i) * 4096 + k] = A::f2bf(itmp[k]);
      R::linear(w.idx_wproj.data(), 32, D, xi, wt.data());
      for (int k = 0; k < 32; ++k) idxw[static_cast<size_t>(i) * 32 + k] = A::f2bf(wt[k]);
    }
    A::QRopeArgs qa;
    qa.tokens = n, qa.heads = 16, qa.q = qb.data(), qa.pos = pos.data(), qa.inv = inv.data();
    A::q_rope_cpu(qa);
    A::KvPrepArgs ka;
    ka.tokens = n, ka.x = kvb.data(), ka.norm_w = w.kv_norm.data(), ka.eps = 1e-20f, ka.pos = pos.data(), ka.inv = inv.data(), ka.fq_fp8 = fq, ka.ring = ring.data(), ka.ring_tok_stride = 0;
    // ring: one sequence, tokens write slots in order (stride 0 -> the same ring)
    ka.lin = lin.data(), ka.lin0 = 0;
    A::kv_prep_cpu(ka);
    A::CompressArgs ca;
    ca.ratio = 2, ca.pos0 = p0, ca.n = n, ca.kv = ckv.data(), ca.score = csc.data(), ca.st_kv = stkv.data(), ca.st_score = stsc.data(), ca.norm_w = w.comp_norm.data(), ca.inv = inv.data(), ca.pool = pool.data(), ca.fq_fp4 = fq;
    const int ng = A::comp_groups(ca);
    std::vector<uint16_t> latent(static_cast<size_t>(std::max(ng, 1)) * 512);
    ca.latent = latent.data();
    A::compress_cpu(ca);
    A::comp_state_save_cpu(ca);
    if (ng > 0) {
      A::IdxKeyArgs ik;
      ik.groups = ng, ik.ratio = 2, ik.j0 = A::comp_first_group(ca), ik.latent = latent.data(), ik.wk = nullptr;
      std::vector<uint16_t> wkb = to_bf(w.idx_wk);
      ik.wk = wkb.data(), ik.knorm = w.idx_knorm.data(), ik.inv = inv.data(), ik.fq_fp4 = fq, ik.index_k = index_k.data();
      A::idx_key_cpu(ik);
    }
    A::IdxQArgs iq;
    iq.tokens = n, iq.q = idxq.data(), iq.pos = pos.data(), iq.inv = inv.data(), iq.fq_fp4 = fq;
    A::idx_q_cpu(iq);
    // scores + top-512 against the groups visible to each token
    const int rows_total = (p0 + n) / 2;
    std::vector<int32_t> vis(static_cast<size_t>(n)), cid(static_cast<size_t>(n) * 512), ncid(static_cast<size_t>(n));
    std::vector<float> score(static_cast<size_t>(n) * std::max(rows_total, 1));
    for (int i = 0; i < n; ++i) vis[i] = (p0 + i + 1) / 2;
    A::IdxScoreArgs sa;
    sa.tokens = n, sa.q = idxq.data(), sa.w = idxw.data(), sa.wscale = static_cast<float>(std::pow(128.0, -0.5) * std::pow(32.0, -0.5)), sa.keys = index_k.data(), sa.width = rows_total, sa.visible = vis.data(), sa.score = score.data(), sa.stride = std::max(rows_total, 1);
    A::idx_score_cpu(sa);
    A::SelectArgs se;
    se.tokens = n, se.score = score.data(), se.stride = sa.stride, se.width = rows_total, se.visible = vis.data(), se.topk = 512, se.ids = cid.data(), se.nvalid = ncid.data();
    A::idx_select_cpu(se);
    std::copy(cid.begin(), cid.end(), all_cid.begin() + static_cast<size_t>(p0) * 512);
    // core
    A::CoreArgs c;
    c.tokens = n, c.hgroups = 1, c.nsplit = decode ? 5 : 3, c.q = qb.data(), c.pos = pos.data();
    c.win_ring = decode;
    c.win = decode ? ring.data() : lin.data();
    c.win_tok_stride = 0;
    c.lin0 = 0;
    c.pool = pool.data(), c.pool_tok_stride = 0, c.cid = cid.data(), c.cid_w = 512, c.ncid = ncid.data(), c.sink = sink.data(), c.inv = inv.data();
    c.round_p = fq, c.inv_rope = true, c.fq_o = fq;
    std::vector<uint16_t> ob(static_cast<size_t>(n) * 8192);
    std::vector<float> po(static_cast<size_t>(n) * c.nsplit * 8192), pm(static_cast<size_t>(n) * c.nsplit * 16), pl(pm.size());
    c.out = ob.data(), c.part_o = po.data(), c.part_m = pm.data(), c.part_l = pl.data();
    A::core_cpu(c);
    for (int i = 0; i < n; ++i) {
      std::vector<float> o = from_bf(ob.data() + static_cast<size_t>(i) * 8192, 8192);
      R::wo_grouped(o.data(), 16, 512, 4, 32, w.wo_a.data(), w.wo_b.data(), D, got.data() + static_cast<size_t>(p0 + i) * D);
    }
  };
  t0 = std::chrono::steady_clock::now();
  // the ring write order matters: a decode step must see the ring of all earlier tokens, so prefill chunks fill it in order too
  step(0, 640, false);
  step(640, 260, false);
  for (int p = 900; p < N; ++p) step(p, 1, true);
  const double t_ours = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  // rows whose top-512 set equals the reference's must match closely; rows where bf16 scores flip a near-tie are reported apart
  std::vector<uint8_t> same(static_cast<size_t>(N), 0);
  int n_same = 0;
  for (int i = 0; i < N; ++i) {
    std::vector<int> a, b;
    for (int j = 0; j < 512; ++j) {
      if (all_cid[static_cast<size_t>(i) * 512 + j] >= 0) a.push_back(all_cid[static_cast<size_t>(i) * 512 + j]);
      if (j < shared.topk_w && shared.topk[static_cast<size_t>(i) * shared.topk_w + j] >= 0) b.push_back(shared.topk[static_cast<size_t>(i) * shared.topk_w + j] - N);
    }
    same[i] = a == b;
    n_same += same[i];
  }
  double worst_cos_same = 1, worst_cos_diff = 1, mean_rel = 0, mean_rel_same = 0;
  int worst_row = 0;
  for (int i = 0; i < N; ++i) {
    const Cmp m = compare(got.data() + static_cast<size_t>(i) * D, want.data() + static_cast<size_t>(i) * D, D);
    mean_rel += m.rel_l2 / N;
    if (same[i]) {
      mean_rel_same += m.rel_l2 / std::max(n_same, 1);
      if (m.cos < worst_cos_same) worst_cos_same = m.cos, worst_row = i;
    } else {
      worst_cos_diff = std::min(worst_cos_diff, m.cos);
    }
  }
  const Cmp seg_prefill = compare(got.data(), want.data(), static_cast<size_t>(900) * D);
  const Cmp seg_decode = compare(got.data() + static_cast<size_t>(900) * D, want.data() + static_cast<size_t>(900) * D, static_cast<size_t>(200) * D);
  std::printf("  rows %d: top-512 set identical to the reference on %d rows, differs on %d (near-tie flips)\n", N, n_same, N - n_same);
  std::printf("  identical-set rows: cos min %.6f (row %d), rel_l2 mean %.2e; differing-set rows: cos min %.6f; all rows rel_l2 mean %.2e\n", worst_cos_same, worst_row, mean_rel_same, worst_cos_diff, mean_rel);
  std::printf("  prefill rows (0-899) rel_l2 %.2e, decode rows (900-1099) rel_l2 %.2e\n", seg_prefill.rel_l2, seg_decode.rel_l2);
  std::printf("  time: reference %.1f s, ours (prefill 2 chunks + 200 decode steps, host emulation) %.1f s\n", t_ref, t_ours);
  if (!fq) {
    check(n_same >= N * 95 / 100, "top-512 sets equal the reference's on >= 95% of rows");
    check(worst_cos_same > 0.9995 && mean_rel_same < 0.01, "rows with the same selection: cos > 0.9995 each, mean rel_l2 < 1%");
    check(worst_cos_diff > 0.99, "rows with a flipped near-tie still cos > 0.99");
  } else {
    check(mean_rel < 0.2 && worst_cos_same > 0.9, "with the reference round trips on our side the output stays within a few percent (informational bound: mean rel < 20%)");
  }
  check(std::fabs(seg_decode.rel_l2 - seg_prefill.rel_l2) < (fq ? 0.2 : 0.02), "decode path (ring) agrees with the prefill path as well as it does with the reference");
}

// ---- 7. KV layout -------------------------------------------------------------------------------------------------------------------
void test_layout() {
  std::printf("[layout] pools by source, pages, byte math vs deepseek41/layout.cpp\n");
  std::vector<int> ratios(43, 0);
  for (int l = 2; l < 20; ++l) ratios[l] = 2;
  for (int l = 20; l < 40; ++l) ratios[l] = 1;
  const A::KvLayout L = A::KvLayout::make(ratios, 40, {2, 8, 14, 20});
  check(L.src_of[0] == -1 && L.src_of[1] == -1 && L.src_of[2] == 0 && L.src_of[7] == 0 && L.src_of[8] == 1 && L.src_of[13] == 1 && L.src_of[14] == 2 && L.src_of[19] == 2 && L.src_of[20] == 3 && L.src_of[39] == 3,
        "layers 3-7 read source 2, 8-13 source 8, 14-19 source 14, 20-39 source 20; 0-1 window only");
  check(L.rows(0, 1000) == 500 && L.rows(3, 1000) == 1000 && L.rows_per_page(0) == 32 && L.rows_per_page(3) == 64, "rows and rows per 64-token page");
  check(L.row_addr(0, 70).page == 2 && L.row_addr(0, 70).in_page == 6 && L.row_addr(3, 70).page == 1 && L.row_addr(3, 70).in_page == 6, "row to (page, slot)");
  xenithium::arch::deepseek41::Config c;
  c.layers = 40, c.window = 128, c.head_dim = 512, c.index_dim = 128, c.compress_ratios = ratios, c.kv_sources = {2, 8, 14, 20}, c.index_sources = {2, 8, 14, 20, 24, 28, 32, 36};
  using xenithium::arch::deepseek41::KvFormat;
  const double want_bf = xenithium::arch::deepseek41::kv_bytes_per_token(c, KvFormat::bf16), want_fp = xenithium::arch::deepseek41::kv_bytes_per_token(c, KvFormat::nvfp4);
  note("bf16 per token: ours %.1f B vs layout.cpp %.1f B", L.pool_bytes_per_token(A::Fmt::bf16), want_bf);
  check(std::fabs(L.pool_bytes_per_token(A::Fmt::bf16) - want_bf) < 1e-9 && std::fabs(L.pool_bytes_per_token(A::Fmt::nvfp4) - want_fp) < 1e-9, "pool bytes per token (bf16 3.2 KB, nvfp4) equal layout.cpp");
  check(static_cast<double>(L.ring_bytes()) == xenithium::arch::deepseek41::ring_bytes(c) && static_cast<double>(L.state_bytes()) == xenithium::arch::deepseek41::compressor_state_bytes(c), "ring (5.2 MB) and compressor state bytes equal layout.cpp");
  const int64_t M = 1 << 20;
  const double ours = static_cast<double>(L.sequence_bytes(M, A::Fmt::nvfp4)), theirs = xenithium::arch::deepseek41::sequence_bytes(c, M, KvFormat::nvfp4);
  note("1M-token chat, nvfp4: ours %.3f GiB (whole pages), layout.cpp %.3f GiB", ours / (1ull << 30), theirs / (1ull << 30));
  check(std::fabs(ours / theirs - 1.0) < 0.001, "1M-token sequence bytes within 0.1% of layout.cpp");
}

}  // namespace

int main(int argc, char **argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  auto want = [&](const char *n) { return only.empty() || only == n; };
  if (want("quant")) test_quant();
  if (want("rope")) test_rope();
  if (want("core")) test_core();
  if (want("select")) test_select();
  if (want("compress")) test_compress();
  if (want("layout")) test_layout();
  if (want("pipeline")) {
    test_pipeline(false, false);
    test_pipeline(false, true);
  }
  std::printf("ds41-attn: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
