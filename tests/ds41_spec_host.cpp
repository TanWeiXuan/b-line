// c749 host gate (no SYCL): (1) rollback_plan restores the window ring and the ratio-2 compressor state exactly as decoding the kept rows alone,
// and throws on a ratio > 2 group that started before the call; (2) c673::spec_decode / spec_accept arithmetic, stop handling, the greedy-pick path equals the logits path,
// prompt lookup drafts; (3) pick_merge tie rule.
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#include "../tools/ds41_serve/ds41_1214_spec.hpp"
#include "../tools/ds41_serve/ds41_draft_policy.hpp"
#include "../tools/ds41_serve/ds41_prompt_lookup.hpp"
#include "rollback_plan.hpp"

using xenithium::arch::ds41::UndoCopy;
using xenithium::arch::ds41::rollback_plan;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// ---- rollback ----
struct LayerSim {
  static constexpr int W = 128, MV = 16;  // c760: 8 -> 16 = SeqState::kMaxVerify
  int ratio;
  std::vector<float> ring, kv, sc;  // row_elems = 1
  std::vector<float> rsave, csave;
  explicit LayerSim(int r) : ratio(r), ring(W, -1.f), kv(r > 0 ? r : 1, -1.f), sc(r > 0 ? r : 1, -1.f), rsave(MV), csave(2 * MV) {}
  static float rv(int64_t p) { return 100.f + static_cast<float>(p); }
  static float kvv(int64_t p) { return 1000.f + static_cast<float>(p); }
  static float scv(int64_t p) { return 5000.f + static_cast<float>(p); }
  void decode(int64_t p) { ring[p % W] = rv(p); if (ratio > 1) kv[p % ratio] = kvv(p), sc[p % ratio] = scv(p); }
  void call(int64_t pos0, int n) {
    for (int j = 0; j < n; ++j) {
      rsave[j] = ring[(pos0 + j) % W];
      csave[j] = kvv(pos0 + j);
      csave[LayerSim::MV + j] = scv(pos0 + j);
    }
    for (int j = 0; j < n; ++j) decode(pos0 + j);
  }
  void undo(const std::vector<UndoCopy> &plan) {
    for (const UndoCopy &u : plan) {
      if (u.kind == UndoCopy::kRing) ring[u.dst_elem] = rsave[u.src_elem];
      else if (u.kind == UndoCopy::kKv) kv[u.dst_elem] = csave[u.src_elem];
      else sc[u.dst_elem] = csave[u.src_elem];
    }
  }
};

static void test_rollback() {
  for (int ratio : {0, 1, 2}) {
    for (int64_t pos0 = 1; pos0 < 400; pos0 += (pos0 < 40 ? 1 : 7)) {
      for (int n = 2; n <= 16; ++n)
        for (int keep = 1; keep <= n; ++keep) {
          LayerSim a(ratio), ref(ratio);
          for (int64_t p = 0; p < pos0; ++p) a.decode(p), ref.decode(p);
          a.call(pos0, n);
          for (int64_t p = pos0; p < pos0 + keep; ++p) ref.decode(p);
          std::vector<UndoCopy> plan;
          try { plan = rollback_plan(pos0, n, keep, ratio, LayerSim::W, 1, LayerSim::MV); } catch (...) { CHECK(false); continue; }
          if (keep == n) CHECK(plan.size() == 0 || ratio > 1);  // nothing dropped: ring part empty
          a.undo(plan);
          CHECK(a.ring == ref.ring);
          if (ratio > 1) {  // only the slots of the unfinished group matter (the others are rewritten before use)
            const int64_t E = pos0 + keep;
            for (int64_t p = E / ratio * ratio; p < E; ++p) CHECK(a.kv[p % ratio] == ref.kv[p % ratio] && a.sc[p % ratio] == ref.sc[p % ratio]);
          }
        }
    }
  }
  // ratio 4: a group that started before the call (pos0 = 5, keep = 1: E = 6, group start 4 < 5) cannot be restored: the plan must throw, not corrupt
  bool threw = false;
  try { rollback_plan(5, 4, 1, 4, 128, 1, 16); } catch (const std::exception &) { threw = true; }
  CHECK(threw);
  threw = false;
  try { rollback_plan(4, 4, 1, 4, 128, 1, 16); } catch (const std::exception &) { threw = true; }  // group starts at pos0: fine
  CHECK(!threw);
}

// ---- spec loop ----
// A deterministic "model": next token after context ending in t at position p = f(t, p). Logits row has a clear arg-max, optional NaN.
static int32_t nxt(int32_t t, int64_t p) { return static_cast<int32_t>((t * 7 + p * 3 + 11) % 50); }
struct Ops {
  size_t V = 64;
  int64_t first_pos = 0;
  bool use_pick = false, lk = false;
  std::vector<int32_t> prompt;
  int rollbacks = 0, drafts_calls = 0, last_keep = 0;
  std::vector<int> drafter_wrong_at;  // make the drafter wrong at this draft index (when the pass number matches)
  int pass = 0;
  int64_t pos = 0;
  std::vector<float> verify(const int32_t *t, int n) {
    std::vector<float> lg(static_cast<size_t>(n) * V, 0.f);
    for (int j = 0; j < n; ++j) lg[static_cast<size_t>(j) * V + static_cast<size_t>(nxt(t[j], pos + j))] = 1.f;
    return lg;
  }
  std::vector<int> nf_rows;  // injected non-finite counts per row (to test the counting rule)
  int nf_seen = 0;
  void verify_pick(const int32_t *t, int n, std::vector<int32_t> &o, std::vector<int> &nf) { o.clear(); nf.assign(static_cast<size_t>(n), 0); for (int j = 0; j < n; ++j) { o.push_back(nxt(t[j], pos + j)); if (!nf_rows.empty()) nf[static_cast<size_t>(j)] = nf_rows[static_cast<size_t>(j) % nf_rows.size()]; } }
  bool pick_on() const { return use_pick; }
  bool lookup_on() const { return lk; }
  int lk_cap = 4;
  c673::DraftPolicy *pol = nullptr;
  c673::DraftPolicy *policy() { return pol; }
  int lookup_cap() const { return lk_cap; }
  int lookup(const std::vector<int32_t> &h, int m, int32_t *o) {  // copy from the prompt after the last emitted token's earlier occurrence
    std::vector<int32_t> all = prompt; all.insert(all.end(), h.begin(), h.end());
    const int64_t L = static_cast<int64_t>(all.size());
    for (int64_t s = L - 2; s >= 0; --s)
      if (all[static_cast<size_t>(s)] == all.back()) { int g = 0; for (int64_t q = s + 1; q < L && g < m; ++q) o[g++] = all[static_cast<size_t>(q)]; return g; }
    return 0;
  }
  void draft(int64_t p, int bonus, int k, int32_t *o) {
    ++drafts_calls;
    int32_t t = bonus;
    for (int i = 0; i < k; ++i) { t = nxt(t, p + 1 + i); o[i] = t; }
    if (!drafter_wrong_at.empty()) { int w = drafter_wrong_at[static_cast<size_t>(pass % drafter_wrong_at.size())]; if (w >= 0 && w < k) o[w] = (o[w] + 1) % 50; }
    ++pass;
  }
  void rollback(int keep, int64_t np) { ++rollbacks; last_keep = keep; pos = np; }
  void append(int, int m, int64_t) { pos_after_append = m; }
  int pos_after_append = 0;
  size_t vocab() { return V; }
};
// verify() uses `pos`: spec_decode feeds rows at p.., and after a pass pos advances by kept; track it in the wrapper
struct Wrap : Ops {
  int64_t P;  // position of the next row 0
  std::vector<float> verify(const int32_t *t, int n) { pos = P; return Ops::verify(t, n); }
  void verify_pick(const int32_t *t, int n, std::vector<int32_t> &o, std::vector<int> &nf) { pos = P; Ops::verify_pick(t, n, o, nf); }
  int64_t expect_nf = 0;  // exact: the rows a pass keeps (= the rows spec_accept examined: accepted + 1) are the ones counted
  void append(int r0, int m, int64_t pf) { Ops::append(r0, m, pf); P = pf + m; for (int j = 0; j < m; ++j) if (!nf_rows.empty()) expect_nf += nf_rows[static_cast<size_t>(j) % nf_rows.size()]; }
};

static std::vector<int32_t> plain(int32_t first, int64_t pos, int count, const std::vector<int32_t> &stops) {
  std::vector<int32_t> ids{first};
  int32_t t = first;
  int64_t p = pos;
  while (static_cast<int>(ids.size()) < count) {
    t = nxt(t, p++);
    ids.push_back(t);
    for (int32_t s : stops) if (s == t) return ids;
  }
  return ids;
}

static void test_spec() {
  std::mt19937_64 rng(1);
  for (int pickmode = 0; pickmode < 2; ++pickmode)
    for (int lookup = 0; lookup < 2; ++lookup)
      for (int k = 0; k <= 8; ++k)
        for (int stop : {-1, 17}) {
          for (std::vector<int> wrong : {std::vector<int>{}, std::vector<int>{0}, std::vector<int>{1, -1, 2}}) {
            Wrap w;
            w.use_pick = pickmode; w.lk = lookup; w.drafter_wrong_at = wrong;
            w.lk_cap = 4 + 8 * (k & 1);  // 4 or 12
            const int64_t P0 = 10;
            w.P = P0;  // the first row is first_token at position P0 ... spec_decode: p = pos (position of ids.back())
            w.prompt = {3, 9, 1, 4, 12, 30, 7, 25, 2, 40};
            std::vector<int32_t> stops;
            if (stop >= 0) stops.push_back(stop);
            std::mt19937_64 r2(2);
            const int count = 40;
            const auto res = c673::spec_decode(w, 5, P0, count, k, 0.0, 1.0, r2, stops);
            const auto ref = plain(5, P0, count, stops);
            CHECK(res.ids == ref);
            if (stop >= 0 && ref.back() == stop) CHECK(res.finish == "eos");
            else CHECK(res.finish == "length" && static_cast<int>(res.ids.size()) == count);
            CHECK(res.accepted <= res.drafted);
            if (k == 0 && !lookup) CHECK(res.drafted == 0);
          }
        }
}

// c760: the adaptive policy never changes what is emitted, picks deep drafts when everything is accepted and cheap, none when nothing is, and learns the per-row cost
static void test_policy() {
  for (int mode = 0; mode < 3; ++mode)
    for (int lookup = 0; lookup < 2; ++lookup)
      for (std::vector<int> wrong : {std::vector<int>{}, std::vector<int>{0}, std::vector<int>{3, -1, 6}}) {
        c673::DraftPolicy::Cfg cfg;
        cfg.kmax = 8; cfg.chunk = 5; cfg.lookup_cap = 12; cfg.max_rows = 13;
        if (mode == 1) cfg.v1 = 0.5;  // cheap rows
        if (mode == 2) cfg.prior_a = 0.1;
        c673::DraftPolicy pol(cfg);
        Wrap w;
        w.pol = &pol; w.lk = lookup; w.lk_cap = 12; w.drafter_wrong_at = wrong;
        w.P = 10;
        w.prompt = {3, 9, 1, 4, 12, 30, 7, 25, 2, 40};
        std::mt19937_64 r2(2);
        const auto res = c673::spec_decode(w, 5, 10, 60, 8, 0.0, 1.0, r2, {});
        CHECK(res.ids == plain(5, 10, 60, {}));
        int rounds = 0;
        for (int i = 0; i < c673::SpecResult::kRows; ++i) rounds += res.rounds_n[i] + res.lk_rounds_n[i];
        CHECK(rounds == res.passes);
      }
  {  // all accepted and rows nearly free -> deepest; nothing accepted -> shallow
    c673::DraftPolicy::Cfg cfg; cfg.kmax = 8; cfg.max_rows = 13; cfg.v1 = 0.2;
    c673::DraftPolicy hi(cfg), lo(cfg);
    for (int i = 0; i < 200; ++i) {
      hi.observe(false, 8, 8, 40.0 + 0.2 * 9, 14.0, 2, 1.0);
      lo.observe(false, 4, 0, 40.0 + 0.2 * 5, 7.0, 1, 1.0);
    }
    CHECK(hi.choose_k(12) == 8);
    CHECK(lo.choose_k(12) <= 1);
    CHECK(hi.choose_k(3) == 3);  // never more than the budget
  }
  {  // the cost fit recovers 30 + 6 n from observations at several window sizes
    c673::DraftPolicy::Cfg cfg; cfg.kmax = 8; cfg.max_rows = 13;
    c673::DraftPolicy pol(cfg);
    for (int i = 0; i < 400; ++i) { const int kd = 1 + i % 8; pol.observe(false, kd, kd / 2, 30.0 + 6.0 * (kd + 1), 7.0, 1, 1.5); }
    CHECK(std::fabs(pol.verify_ms(3) - 48.0) < 3.0 && std::fabs(pol.verify_ms(9) - 84.0) < 5.0);
  }
  {  // a lookup span that is always right beats DSpark; a span that never is is refused
    c673::DraftPolicy::Cfg cfg; cfg.kmax = 8; cfg.lookup_cap = 12; cfg.max_rows = 13;
    c673::DraftPolicy good(cfg), bad(cfg);
    for (int i = 0; i < 100; ++i) { good.observe(true, 12, 12, 100.0, 0.0, 0, 1.0); bad.observe(true, 12, 0, 100.0, 0.0, 0, 1.0); }
    CHECK(good.choose_lookup(12, 12, good.choose_k(12)) >= 8);
    CHECK(bad.choose_lookup(12, 12, 4) == 0);
  }
}

static void test_nonfinite_rule() {  // rows after the first mismatch are not counted (spec_accept never looks at them); the logits path and the pick path must agree
  for (int k = 1; k <= 3; ++k) {
    Wrap a, b;
    a.use_pick = false; b.use_pick = true;
    a.P = b.P = 10;
    a.drafter_wrong_at = b.drafter_wrong_at = {1};
    b.nf_rows = {1, 10, 100, 1000, 10000};
    std::mt19937_64 r1(1), r2(1);
    const auto ra = c673::spec_decode(a, 5, 10, 30, k, 0.0, 1.0, r1, {});
    const auto rb = c673::spec_decode(b, 5, 10, 30, k, 0.0, 1.0, r2, {});
    CHECK(ra.ids == rb.ids);
    CHECK(ra.nonfinite == 0 && rb.nonfinite > 0);
    // every counted row is a row spec_accept examined: per pass the count is the digit-sum prefix 1, 11, 111 ... of rows 0..emitted-1 (<= accepted + 1 rows)
    CHECK(rb.nonfinite == b.expect_nf);  // exact per-run sum; a sum-over-all-rows bug differs as soon as one pass drops a row
    CHECK(b.expect_nf > 0);
  }
}

// the real trigram lookup: brute-force reference = latest earlier occurrence with the longest backward match (<= 8) among the 16 latest candidates
static int lookup_ref(const std::vector<int32_t> &h, int cap, int32_t *o) {
  const int64_t Ln = static_cast<int64_t>(h.size());
  if (Ln < 4) return 0;
  std::vector<int64_t> cands;
  for (int64_t st = Ln - 4; st >= 0 && cands.size() < 16; --st)
    if (h[static_cast<size_t>(st)] == h[static_cast<size_t>(Ln - 3)] && h[static_cast<size_t>(st + 1)] == h[static_cast<size_t>(Ln - 2)] && h[static_cast<size_t>(st + 2)] == h[static_cast<size_t>(Ln - 1)]) cands.push_back(st);
  int best = 0; int64_t bst = -1;
  for (int64_t st : cands) { int m = 0; while (m < 8 && st + 2 - m >= 0 && h[static_cast<size_t>(st + 2 - m)] == h[static_cast<size_t>(Ln - 1 - m)]) ++m; if (m > best) best = m, bst = st; }
  if (bst < 0) return 0;
  int got = 0;
  for (int64_t q = bst + 3; q < Ln - best && got < cap; ++q) o[got++] = h[static_cast<size_t>(q)];
  return got;
}
static void test_lookup() {
  std::mt19937_64 rng(5);
  for (int t = 0; t < 300; ++t) {
    const int alpha = 3 + static_cast<int>(rng() % 6);  // small alphabet: many repeats
    std::vector<int32_t> prompt(static_cast<size_t>(5 + rng() % 120));
    for (auto &x : prompt) x = static_cast<int32_t>(rng() % alpha);
    c673::PromptLookup pl(prompt);
    std::vector<int32_t> em;
    for (int step = 0; step < 40; ++step) {
      em.push_back(static_cast<int32_t>(rng() % alpha));
      std::vector<int32_t> hist = prompt; hist.insert(hist.end(), em.begin(), em.end());
      int32_t a[6] = {0}, b[6] = {0};
      const int cap = 1 + static_cast<int>(rng() % 5);
      const int ga = pl.draft(em, cap, a), gb = lookup_ref(hist, cap, b);
      CHECK(ga == gb);
      for (int i = 0; i < std::min(ga, gb); ++i) CHECK(a[i] == b[i]);
      CHECK(ga <= cap);
    }
  }
  // a known case: history 1..7 9 3 4 + 5: suffix 3 4 5 matches at index 2 -> draft 6 7 9
  c673::PromptLookup pl({1, 2, 3, 4, 5, 6, 7, 9, 3, 4});
  int32_t o[4];
  CHECK(pl.draft({5}, 4, o) == 3 && o[0] == 6 && o[1] == 7 && o[2] == 9);  // the span stops at the current suffix start (index 8)
}

static void test_pick() {
  const float v1[4] = {3.f, 5.f, 5.f, 1.f};
  const int32_t i1[4] = {10, 40000, 70000, 100000};
  CHECK(c673::pick_merge(v1, i1, 4) == 40000);  // tie between rank 1 and 2: the lowest index (lowest rank)
  const float v2[4] = {-INFINITY, 2.f, 2.f, 2.f};
  const int32_t i2[4] = {0x7fffffff, 33000, 66000, 99000};
  CHECK(c673::pick_merge(v2, i2, 4) == 33000);
  const float v3[2] = {-INFINITY, -INFINITY};
  const int32_t i3[2] = {0x7fffffff, 0x7fffffff};
  CHECK(c673::pick_merge(v3, i3, 2) == 0);  // no finite logit: token 0, like sample_next_token
  // agrees with sample_next_token on a random slice split
  std::mt19937_64 rng(3);
  for (int t = 0; t < 200; ++t) {
    std::vector<float> lg(400);
    for (auto &x : lg) x = static_cast<float>(rng() % 20);  // many ties
    std::mt19937_64 r2(1);
    const int32_t host = c673::sample_next_token(lg, 0.0, 1.0, r2).token;
    float val[4]; int32_t idx[4];
    for (int c = 0; c < 4; ++c) {
      float bv = -INFINITY; int32_t bi = 0x7fffffff;
      for (int v = 0; v < 100; ++v) if (lg[static_cast<size_t>(c * 100 + v)] > bv) bv = lg[static_cast<size_t>(c * 100 + v)], bi = c * 100 + v;
      val[c] = bv; idx[c] = bi;
    }
    CHECK(c673::pick_merge(val, idx, 4) == host);
  }
}

static void test_top_k() {  // c810: top_k keeps the k most likely tokens (ties: lowest id), top_p then applies to their mass; 0 = off
  std::vector<float> lg(50);
  for (int i = 0; i < 50; ++i) lg[static_cast<size_t>(i)] = static_cast<float>((i * 7) % 50) * 0.1f;  // distinct values, argmax = id 7*? (49-th step)
  int best = 0, second = 0;
  for (int i = 0; i < 50; ++i) if (lg[static_cast<size_t>(i)] > lg[static_cast<size_t>(best)]) best = i;
  for (int i = 0; i < 50; ++i) if (i != best && lg[static_cast<size_t>(i)] > lg[static_cast<size_t>(second)]) second = i;
  std::mt19937_64 r(1);
  std::map<int, int> h1, h2, h0;
  for (int n = 0; n < 4000; ++n) {
    h1[c673::sample_next_token(lg, 1.0, 1.0, r, 1).token]++;
    h2[c673::sample_next_token(lg, 1.0, 1.0, r, 2).token]++;
    h0[c673::sample_next_token(lg, 1.0, 1.0, r, 0).token]++;
  }
  CHECK(h1.size() == 1 && h1.count(best) == 1);
  CHECK(h2.size() == 2 && h2.count(best) == 1 && h2.count(second) == 1);
  CHECK(h0.size() > 10);
  // spec_accept with top_k 1 equals greedy at any temperature
  std::mt19937_64 r2(5);
  std::vector<float> rows(3 * 50, 0.f);
  for (int j = 0; j < 3; ++j) std::copy(lg.begin(), lg.end(), rows.begin() + j * 50);
  const int32_t dr[2] = {best, best};
  const auto a = c673::spec_accept(rows, 3, 50, dr, 1.0, 1.0, r2, 1);
  CHECK(a.accepted == 2 && a.tokens.size() == 3);
}

int main() {
  {  // c757: the undo record exists only for the verify-window path (drafter held, continuation, <= kMaxVerify rows)
    CHECK(xenithium::arch::ds41::undo_record_pos0(true, 5, 100, 16) == 100);
    CHECK(xenithium::arch::ds41::undo_record_pos0(true, 16, 100, 16) == 100);
    CHECK(xenithium::arch::ds41::undo_record_pos0(true, 17, 100, 16) == -1);   // a larger chunk takes the linear path
    CHECK(xenithium::arch::ds41::undo_record_pos0(false, 5, 100, 16) == -1);   // a server without the drafter never saves an undo record
    CHECK(xenithium::arch::ds41::undo_record_pos0(true, 1, 100, 16) == -1);    // a decode step is not a verify window
    CHECK(xenithium::arch::ds41::undo_record_pos0(true, 5, 0, 16) == -1);      // the first prompt chunk is not a continuation
  }
  test_rollback();
  test_spec();
  test_policy();
  test_pick();
  test_lookup();
  test_nonfinite_rule();
  test_top_k();
  std::printf(fails ? "ds41_spec_host: %d FAILED\n" : "ds41_spec_host: all passed\n", fails);
  return fails ? 1 : 0;
}
