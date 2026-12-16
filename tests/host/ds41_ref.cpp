// deepseek41 host reference ops vs the golden data (tests/data/ds41/golden.txt from gen_golden.py): number formats, mHC + Sinkhorn,
// both rope variants, the compressor, indexer, candidates, window + sink attention with the shared K = V head (a whole
// attention stack, prefill), router, MoE with the clamp, the Engram hash. No device code.
#include <algorithm>
#include <cstring>

#include "ds41_common.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"

namespace r = xenithium::arch::deepseek41::ref;
using ds41test::Golden;
using ds41test::Tally;

static void formats(Tally &t, const Golden &g) {
  std::printf("[formats]\n");
  std::vector<float> e4(256), e2(16), e8(255);
  for (int i = 0; i < 256; ++i) e4[i] = r::decode_e4m3fn(static_cast<uint8_t>(i));
  for (int i = 0; i < 16; ++i) e2[i] = r::decode_e2m1(static_cast<uint8_t>(i));
  for (int i = 0; i < 255; ++i) e8[i] = r::decode_e8m0(static_cast<uint8_t>(i));
  const auto &w4 = g.d("fmt.e4m3");
  bool ok = true;
  for (int i = 0; i < 256; ++i) ok &= (std::isnan(w4[i]) && std::isnan(e4[i])) || w4[i] == e4[i];
  t.check(ok, "e4m3 decode, all 256 codes");
  t.check(r::decode_e4m3fn(0x38) == 1.0f && r::decode_e4m3fn(0x7e) == 448.0f && std::isnan(r::decode_e4m3fn(0x7f)) && r::decode_e4m3fn(0x01) == std::ldexp(1.0f, -9),
          "e4m3 known values (1.0, 448, NaN, 2^-9)");
  ds41test::exact(t, "e2m1 decode, 16 codes", e2, g.d("fmt.e2m1"));
  ds41test::exact(t, "e8m0 decode, 255 codes", e8, g.d("fmt.e8m0"));
  t.check(std::isnan(r::decode_e8m0(255)), "e8m0 255 is NaN");
  const auto pk = g.i("fp4.packed"), sc = g.i("fp4.scales");
  std::vector<uint8_t> p(pk.begin(), pk.end()), s(sc.begin(), sc.end());
  std::vector<float> row(64);
  r::dequant_fp4_row(p.data(), s.data(), 64, row.data());
  ds41test::exact(t, "fp4 row (low nibble first, e8m0 / 32)", row, g.d("fp4.expect"));
  const auto cd = g.i("fp8.codes"), sc8 = g.i("fp8.scales");
  std::vector<uint8_t> c(cd.begin(), cd.end()), s8(sc8.begin(), sc8.end());
  r::dequant_fp8_row(c.data(), s8.data(), 64, row.data());
  ds41test::exact(t, "fp8 row (e8m0 / 32)", row, g.d("fp8.expect"));
}

static void hc(Tally &t, const Golden &g) {
  std::printf("[hyper-connections]\n");
  const int hc = 4, d = 32;
  const auto x = g.f("hc.x"), fn = g.f("hc.fn"), scale = g.f("hc.scale"), base = g.f("hc.base");
  std::vector<float> pre(hc), post(hc), comb(hc * hc);
  r::hc_mixes(x.data(), hc, d, fn.data(), scale.data(), base.data(), 20, 1e-20, 1e-6f, pre.data(), post.data(), comb.data());
  ds41test::close(t, "pre", pre, g.d("hc.pre"));
  ds41test::close(t, "post", post, g.d("hc.post"));
  ds41test::close(t, "comb (Sinkhorn x20)", comb, g.d("hc.comb"));
  double worst_col = 0, worst_row = 0;
  for (int k = 0; k < hc; ++k) {
    double col = 0, row = 0;
    for (int j = 0; j < hc; ++j) {
      col += comb[j * hc + k];
      row += comb[k * hc + j];
    }
    worst_col = std::max(worst_col, std::fabs(col - 1));
    worst_row = std::max(worst_row, std::fabs(row - 1));
  }
  std::printf("  sinkhorn: worst |col sum - 1| = %.2e, worst |row sum - 1| = %.2e\n", worst_col, worst_row);
  t.check(worst_col < 1e-5 && worst_row < 1e-5, "Sinkhorn rows and columns sum to 1 within 1e-5");
  std::vector<float> y(d), out(hc * d);
  r::hc_pre(x.data(), hc, d, pre.data(), y.data());
  ds41test::close(t, "hc_pre", y, g.d("hc.y"));
  const auto sub = g.f("hc.sub");
  r::hc_post(sub.data(), x.data(), hc, d, post.data(), comb.data(), out.data());
  ds41test::close(t, "hc_post", out, g.d("hc.out"));
}

static void ropes(Tally &t, const Golden &g) {
  std::printf("[rope]\n");
  struct V { const char *tag; int64_t orig; double base; };
  for (V v : {V{"plain", 0, 10000.0}, V{"yarn", 65536, 160000.0}, V{"yarn_small", 4096, 160000.0}}) {
    const auto f = r::rope_inv_freqs(64, v.base, v.orig, 16, 32, 1);
    const std::string p = std::string("rope.") + v.tag;
    ds41test::close(t, p + " freqs", f, g.d(p + ".freqs"), 1e-6);
    auto x = g.f(p + ".x");
    std::vector<float> a = x, b = x;
    r::rope_apply(a.data(), 64, f.data(), 37, false);
    r::rope_apply(b.data(), 64, f.data(), 37, true);
    ds41test::close(t, p + " forward (interleaved pairs)", a, g.d(p + ".fwd"), 1e-5);
    ds41test::close(t, p + " inverse", b, g.d(p + ".inv"), 1e-5);
    r::rope_apply(a.data(), 64, f.data(), 37, true);
    ds41test::close(t, p + " forward then inverse = x", a, x, 1e-5);
  }
  // YaRN leaves the high-frequency dims alone and divides the low ones by the factor: sanity on the two ends
  const auto plain = r::rope_inv_freqs(64, 160000.0, 0, 16, 32, 1), yarn = r::rope_inv_freqs(64, 160000.0, 65536, 16, 32, 1);
  t.check(yarn[0] == plain[0] && std::fabs(yarn[31] - plain[31] / 16) < 1e-6 * plain[31], "YaRN: first dim unchanged, last dim / factor");
}

static void compressors(Tally &t, const Golden &g) {
  std::printf("[compressor]\n");
  const int d = 12, D = 20, n = 7;
  for (int ratio : {2, 3}) {
    const std::string p = "comp" + std::to_string(ratio);
    const auto x = g.f(p + ".x"), wkv = g.f(p + ".wkv"), wg = g.f(p + ".wgate"), nw = g.f(p + ".norm");
    r::Compressor c(ratio, d);
    std::vector<float> kv(d), sc(d), pooled(d), rows, normed;
    int groups = 0;
    for (int i = 0; i < n; ++i) {
      r::linear(wkv.data(), d, D, x.data() + i * D, kv.data());
      r::linear(wg.data(), d, D, x.data() + i * D, sc.data());
      if (c.push(i, kv.data(), sc.data(), pooled.data())) {
        ++groups;
        rows.insert(rows.end(), pooled.begin(), pooled.end());
        normed.resize(normed.size() + d);
        r::rmsnorm(pooled.data(), nw.data(), d, 1e-20, normed.data() + normed.size() - d);
      }
    }
    t.check(groups == n / ratio, p + ": one pooled row per full group, the tail waits");
    ds41test::close(t, p + " pooled rows", rows, g.d(p + ".pooled"));
    ds41test::close(t, p + " rows after norm", normed, g.d(p + ".out"));
  }
  const auto x = g.f("comp1.x"), wkv = g.f("comp1.wkv"), nw = g.f("comp1.norm");
  std::vector<float> out, kv(d);
  for (int i = 0; i < 5; ++i) {
    r::linear(wkv.data(), d, D, x.data() + i * D, kv.data());
    out.resize(out.size() + d);
    r::rmsnorm(kv.data(), nw.data(), d, 1e-20, out.data() + out.size() - d);
  }
  ds41test::close(t, "comp1 (ratio 1: project + norm)", out, g.d("comp1.out"));
}

static void window_and_sink(Tally &t) {
  std::printf("[window / sink units]\n");
  std::vector<int> w(4);
  r::window_topk_decode(4, 6, w.data());
  t.check(w == std::vector<int>({3, 0, 1, 2}), "decode ring order, full (start 6, window 4)");
  r::window_topk_decode(4, 2, w.data());
  t.check(w == std::vector<int>({-1, 0, 1, 2}), "decode ring order, still filling (start 2, window 4)");
  std::vector<int> p(5 * 4);
  r::window_topk_prefill(4, 5, p.data());
  const std::vector<int> want = {0, -1, -1, -1, 0, 1, -1, -1, 0, 1, 2, -1, 0, 1, 2, 3, 1, 2, 3, 4};
  // seqlen 5, window 4: row i sees max(i - 3, 0) .. i; a row of width min(5, 4) = 4
  t.check(p == want, "prefill windows (causal, width min(seqlen, window))");
  // a row without any valid index gives zeros; a huge sink almost removes the output; K = V
  const float q[4] = {1, 0, 0, 0}, kv[8] = {1, 0, 0, 0, 0, 1, 0, 0}, sink0[1] = {0}, sinkBig[1] = {50};
  const int none[2] = {-1, -1}, both[2] = {0, 1};
  float o[4];
  r::sparse_attn(q, kv, sink0, none, 2, 1, 4, 1.f, o);
  t.check(o[0] == 0 && o[1] == 0 && o[2] == 0 && o[3] == 0, "sparse_attn: an empty row gives zeros");
  r::sparse_attn(q, kv, sinkBig, both, 2, 1, 4, 1.f, o);
  t.check(std::fabs(o[0]) < 1e-18, "sparse_attn: a huge sink swallows the row");
  r::sparse_attn(q, kv, sink0, both, 2, 1, 4, 1.f, o);
  const double e = std::exp(1.0), den = e + 1 + 1;  // scores 1 and 0, sink 0
  t.check(std::fabs(o[0] - e / den) < 1e-6 && std::fabs(o[1] - 1 / den) < 1e-6, "sparse_attn: sink joins the denominator only (hand value)");
}

static r::AttnShape shape_of(const Golden &g, const std::string &name, double base) {
  const std::vector<int> c = g.i("attn.cfg");
  const std::vector<double> &y = g.d("attn.yarn"), &s = g.d("attn." + name + ".spec");
  r::AttnShape a;
  a.D = c[0], a.heads = c[1], a.head_dim = c[2], a.rope_dim = c[3], a.q_lora = c[4], a.o_groups = c[5], a.o_lora = c[6], a.window = c[7];
  a.idx_heads = c[8], a.idx_dim = c[9], a.idx_topk = c[10], a.cand_blocks = c[11], a.cand_block = c[12];
  a.ratio = static_cast<int>(s[0]), a.kv_source = s[1] != 0, a.index_source = s[2] != 0, a.index_keys = s[3] != 0, a.cand_source = s[4] != 0, a.uses_cand = s[5] != 0;
  a.rope_base = base;
  a.yarn_original = static_cast<int64_t>(y[0]), a.yarn_factor = y[1], a.yarn_fast = y[2], a.yarn_slow = y[3];
  return a;
}

static void attention_stack(Tally &t, const Golden &g) {
  std::printf("[attention stack: D=512-style shared K = V head, window + sink, compressor, indexer, candidates]\n");
  const int n = g.i("attn.cfg")[13];
  r::AttnShared shared;
  for (const char *name : {"W", "A", "B", "C", "Dd", "E"}) {
    const std::string p = std::string("attn.") + name + ".";
    r::AttnShape s = shape_of(g, name, g.d(p + "spec")[6]);
    r::AttnWeights w;
    w.wq_a = g.f(p + "wq_a"), w.q_norm = g.f(p + "q_norm"), w.wq_b = g.f(p + "wq_b"), w.wkv = g.f(p + "wkv"), w.kv_norm = g.f(p + "kv_norm");
    w.wo_a = g.f(p + "wo_a"), w.wo_b = g.f(p + "wo_b"), w.sink = g.f(p + "sink");
    if (s.kv_source) {
      w.comp_wkv = g.f(p + "comp_wkv"), w.comp_norm = g.f(p + "comp_norm");
      if (s.ratio > 1) w.comp_wgate = g.f(p + "comp_wgate");
    }
    if (s.index_source) {
      w.idx_wq_b = g.f(p + "idx_wq_b"), w.idx_wproj = g.f(p + "idx_wproj");
      if (s.index_keys) w.idx_wk = g.f(p + "idx_wk"), w.idx_knorm = g.f(p + "idx_knorm");
    }
    const auto x = g.f(p + "x");
    std::vector<float> out(static_cast<size_t>(n) * s.D);
    r::attention_prefill(s, w, x.data(), n, shared, out.data());
    ds41test::close(t, std::string("layer ") + name + " output", out, g.d(p + "out"));
    if (s.ratio) {
      // golden topk rows = window ids then compressed ids; compare the compressed part (exact: routing-like integers)
      const auto gt = g.i(p + "topk");
      const int ww = std::min(n, s.window), cw = shared.topk_w, row = ww + cw;
      std::vector<int> got, want;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < cw; ++j) {
          got.push_back(shared.topk[static_cast<size_t>(i) * cw + j]);
          want.push_back(gt[static_cast<size_t>(i) * row + ww + j]);
        }
      ds41test::exact(t, std::string("layer ") + name + " top-k ids", got, want);
      int valid = 0, empty = 0;
      for (int v : got) (v >= 0 ? valid : empty)++;
      std::printf("    (top-k ids: %d valid, %d empty)\n", valid, empty);
      t.check(valid > 0, std::string("layer ") + name + ": the top-k test is not vacuous");
    }
    if (s.cand_source) {
      const auto &gc = g.d(p + "cand");
      std::vector<double> got(shared.cand.begin(), shared.cand.end());
      ds41test::exact(t, std::string("layer ") + name + " candidate blocks", got, gc);
      const size_t ones = std::count(got.begin(), got.end(), 1.0);
      t.check(ones > 0 && ones < got.size(), "candidate mask keeps some blocks and drops some");
    }
    if (s.index_source && s.index_keys) ds41test::close(t, std::string("layer ") + name + " index keys", shared.index_k, g.d(p + "index_k"));
    if (s.kv_source) ds41test::close(t, std::string("layer ") + name + " compressed KV (after rope)", shared.compress_kv, g.d(p + "compress_kv"));
    double nrm = 0;
    for (float v : out) nrm += v * v;
    t.check(nrm > 0, std::string("layer ") + name + ": output is not all zero");
  }
}

static void moe_tests(Tally &t, const Golden &g) {
  std::printf("[router + MoE with clamp]\n");
  const auto c = g.d("moe.cfg");
  r::MoeWeights m;
  m.d = static_cast<int>(c[0]), m.inter = static_cast<int>(c[1]), m.n_experts = static_cast<int>(c[2]), m.topk = static_cast<int>(c[3]);
  m.limit = static_cast<float>(c[4]), m.route_scale = static_cast<float>(c[5]);
  m.gate_w = g.f("moe.gate_w"), m.bias = g.f("moe.bias");
  for (int i = 0; i < m.n_experts; ++i) {
    m.w1.push_back(g.f("moe.w1." + std::to_string(i))), m.w2.push_back(g.f("moe.w2." + std::to_string(i))), m.w3.push_back(g.f("moe.w3." + std::to_string(i)));
  }
  m.s1 = g.f("moe.s1"), m.s2 = g.f("moe.s2"), m.s3 = g.f("moe.s3");
  const auto x = g.f("moe.x");
  std::vector<int> idx(m.topk);
  std::vector<float> w(m.topk), y(m.d);
  r::route(x.data(), m.d, m.gate_w.data(), m.bias.data(), m.n_experts, m.topk, true, m.route_scale, idx.data(), w.data());
  ds41test::exact(t, "route: top-k ids, best first", idx, g.d("moe.idx"));
  ds41test::close(t, "route: weights (normalised x scale)", w, g.d("moe.weight"));
  double sum = 0;
  for (float v : w) sum += v;
  t.check(std::fabs(sum - m.route_scale) < 1e-5, "route: weights sum to the route scale");
  std::vector<float> e(m.d);
  r::expert(x.data(), m.d, m.inter, m.w1[idx[0]].data(), m.w3[idx[0]].data(), m.w2[idx[0]].data(), m.limit, w[0], e.data());
  ds41test::close(t, "expert (clamp, weight before w2)", e, g.d("moe.e_out"));
  r::moe(m, x.data(), y.data());
  ds41test::close(t, "moe: routed + shared", y, g.d("moe.y"));
  double clamped = 0;
  for (double v : g.d("moe.clamped")) clamped += v;
  std::printf("    (clamp bites on %g pre-activations of the picked experts)\n", clamped);
  t.check(clamped > 0, "the swiglu clamp is exercised");
  // the bias picks but does not weigh: a huge bias on expert 0 must put it first and leave its weight the raw score share
  std::vector<float> b2 = m.bias;
  b2[0] += 100.f;
  std::vector<int> i2(m.topk);
  std::vector<float> w2(m.topk);
  r::route(x.data(), m.d, m.gate_w.data(), b2.data(), m.n_experts, m.topk, true, m.route_scale, i2.data(), w2.data());
  double s2 = 0;
  for (float v : w2) s2 += v;
  t.check(i2[0] == 0 && std::fabs(s2 - m.route_scale) < 1e-5, "route: the bias steers selection only");
  // all scores equal: which ids win is torch's CPU tie order, pinned against real torch in ds41-fixes; here only that the pick is valid
  std::vector<float> zero_gate(static_cast<size_t>(m.n_experts) * m.d, 0.f), zero_bias(static_cast<size_t>(m.n_experts), 0.f);
  r::route(x.data(), m.d, zero_gate.data(), zero_bias.data(), m.n_experts, m.topk, true, 1.f, i2.data(), w2.data());
  std::vector<int> srt = i2;
  std::sort(srt.begin(), srt.end());
  t.check(std::adjacent_find(srt.begin(), srt.end()) == srt.end() && srt.front() >= 0 && srt.back() < m.n_experts && std::fabs(w2[0] - 0.25f) < 1e-6, "route: tied scores still give distinct valid ids with equal weights");
}

static void engram_tests(Tally &t, const Golden &g) {
  std::printf("[engram]\n");
  t.check(r::is_prime(2) && r::is_prime(16000057) && r::is_prime((1ull << 61) - 1) && !r::is_prime(561) && !r::is_prime(1) && !r::is_prime(16000001) && !r::is_prime(3215031751ull),
          "is_prime (primes, Carmichael 561, a strong pseudoprime to bases 2 3 5 7)");
  // the real layout: the prime ranges of each layer sum to the table rows the config declares
  const auto real = r::engram_primes(2, 4, 8, 16000000);
  int64_t s0 = 0, s1 = 0;
  for (const auto &pn : real[0]) for (int64_t p : pn) s0 += p;
  for (const auto &pn : real[1]) for (int64_t p : pn) s1 += p;
  std::printf("  real layout: layer sums %lld / %lld (config rows 384006168 / 384016682)\n", static_cast<long long>(s0), static_cast<long long>(s1));
  t.check(s0 == 384006168 && s1 == 384016682, "the 24 primes per layer sum to engram_num_embeddings (both layers)");
  t.check(real[0][0][0] == 16000057 && real[0][0][7] == 16000183 && real[1][2][7] == 16000889, "first / last primes (16000057, 16000183, 16000889)");

  const auto primes = r::engram_primes(2, 4, 3, 1000);
  std::vector<int64_t> flat;
  for (const auto &l : primes) for (const auto &pn : l) for (int64_t p : pn) flat.push_back(p);
  ds41test::exact(t, "primes (2 layers x 3 orders x 3 heads)", flat, g.d("eng.primes"));
  const auto off = r::engram_offsets(primes);
  std::vector<int64_t> offf;
  for (const auto &o : off) offf.insert(offf.end(), o.begin(), o.end());
  ds41test::exact(t, "offsets (cumulative, exclusive)", offf, g.d("eng.offsets"));
  const auto toks = g.l("eng.toks"), mult = g.l("eng.mult"), want = g.l("eng.ids");
  const int64_t pad = g.l("eng.pad")[0];
  const int n = static_cast<int>(toks.size()), cols = 3 * 3;
  std::vector<int64_t> ids;
  for (int pos = 0; pos < n; ++pos)
    for (int l = 0; l < 2; ++l) {
      std::vector<int64_t> o(cols);
      r::engram_hash_ids(toks.data(), pos, 4, 3, mult.data() + l * 4, primes[l], off[l], pad, o.data());
      ids.insert(ids.end(), o.begin(), o.end());
    }
  ds41test::exact(t, "hash ids (12 positions x 2 layers x 9)", ids, want);
  const auto hh = g.f("eng.h"), key = g.f("eng.key"), val = g.f("eng.val"), qw = g.f("eng.qw"), kw = g.f("eng.kw");
  std::vector<float> h = hh;
  r::engram_gate(h.data(), 4, 16, key.data(), val.data(), qw.data(), kw.data(), 1e-20, true);
  ds41test::close(t, "gate and add", h, g.d("eng.gate_out"));
  std::vector<float> h2 = hh;
  r::engram_gate(h2.data(), 4, 16, key.data(), val.data(), qw.data(), kw.data(), 1e-20, false);
  ds41test::exact(t, "closed gate (masked token) leaves h", h2, hh);
}

int main() {
  const char *src =
#ifdef XENITHIUM_SOURCE_DIR
      XENITHIUM_SOURCE_DIR "/";
#else
      "";
#endif
  Tally t;
  try {
    Golden g(std::string(src) + "tests/data/ds41/golden.txt");
    formats(t, g);
    hc(t, g);
    ropes(t, g);
    compressors(t, g);
    window_and_sink(t);
    attention_stack(t, g);
    moe_tests(t, g);
    engram_tests(t, g);
  } catch (const std::exception &e) {
    std::printf("EXCEPTION %s\n", e.what());
    t.check(false, e.what());
  }
  return t.finish("ds41-ref");
}
