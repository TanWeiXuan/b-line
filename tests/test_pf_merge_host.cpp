// Host gate for the qwen38 merged prefill call's planner (include/xenithium/arch/qwen38/pf_merge.hpp), no GPU.
//  - the plan: lanes are exactly the segments, contiguous, within the cap, head row = row0 + m - 1, one record per slice
//    with the slot's own position / parity / accept / rope
//  - the mergeable predicate refuses what Model::prefill refuses and what the lanes cannot carry
//  - a toy hybrid model (a per-slot recurrent scan for the GDN, causal prefix attention over the slot's rows for the QSA,
//    a PLE-like conv that reads the rows BEFORE a row, a row-wise nonlinearity for the MoE): the merged call, driven only by
//    the plan's records, is bit-identical to each segment run alone, in outputs and in every slot's final state. An
//    off-by-one in a segment offset, a conv that reads a neighbour's row or a state indexed by the wrong slot breaks it.
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/pf_merge.hpp"

namespace pfm = xenithium::arch::qwen38::pfm;
namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// ---- the toy ------------------------------------------------------------------------------------------------------
struct SlotState {
  uint64_t scan = 0;                 // GDN: a recurrent state
  std::vector<uint64_t> kv;          // QSA: the slot's rows so far (position p = kv[p])
  uint64_t ring = 0;                 // PLE: the last row of the previous call (the conv's history)
  int parity = 0;                    // GDN parity: flips per committed call
  int64_t pos = 0;
  bool operator==(const SlotState &o) const { return scan == o.scan && kv == o.kv && ring == o.ring && parity == o.parity && pos == o.pos; }
};
using States = std::map<int, SlotState>;
uint64_t mix(uint64_t a, uint64_t b) {
  uint64_t x = a * 0x9E3779B97F4A7C15ull + b + 0x7F4A7C15ull;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 32;
  return x;
}
uint64_t embed(int32_t t) { return mix(static_cast<uint64_t>(t), 11); }
uint64_t moe(uint64_t x) { return mix(x, 17) ^ (x >> 7); }  // row-wise only

// One layer of the toy over rows [r0, r0 + m) of the call's row vector x, on `slot` at position `pos`: reads only its own
// rows and its slot's state.
void layer(std::vector<uint64_t> &x, int r0, int m, int64_t pos, SlotState &S, const std::vector<int32_t> &ids, int row_base_unused) {
  (void)row_base_unused;
  (void)ids;
  // PLE-like conv: x[r] += x[r - 1], the first row reading the slot's ring (and nothing before the first row of the call)
  std::vector<uint64_t> y(static_cast<size_t>(m));
  for (int r = 0; r < m; ++r) y[static_cast<size_t>(r)] = mix(x[static_cast<size_t>(r0 + r)], r == 0 ? S.ring : x[static_cast<size_t>(r0 + r - 1)]);
  S.ring = x[static_cast<size_t>(r0 + m - 1)];
  // GDN: a sequential scan
  for (int r = 0; r < m; ++r) {
    S.scan = mix(S.scan, y[static_cast<size_t>(r)]);
    y[static_cast<size_t>(r)] ^= S.scan;
  }
  // QSA: causal attention = a hash of every row of the slot up to and including this one
  if (S.kv.size() < static_cast<size_t>(pos + m)) S.kv.resize(static_cast<size_t>(pos + m), 0);
  for (int r = 0; r < m; ++r) S.kv[static_cast<size_t>(pos + r)] = y[static_cast<size_t>(r)];
  for (int r = 0; r < m; ++r) {
    uint64_t a = 0;
    for (int64_t p = 0; p <= pos + r; ++p) a = mix(a, S.kv[static_cast<size_t>(p)]);
    y[static_cast<size_t>(r)] = a;
  }
  for (int r = 0; r < m; ++r) x[static_cast<size_t>(r0 + r)] = y[static_cast<size_t>(r)];
}

struct Out {
  std::vector<uint64_t> head;  // per member: the head row's value
  States st;
};

// The reference: each segment alone, one call each.
Out run_solo(const std::vector<pfm::SegIn> &in, const std::vector<std::vector<int32_t>> &toks, States st) {
  Out o;
  for (size_t i = 0; i < in.size(); ++i) {
    SlotState &S = st[in[i].slot];
    std::vector<uint64_t> x(static_cast<size_t>(in[i].n));
    for (int r = 0; r < in[i].n; ++r) x[static_cast<size_t>(r)] = embed(toks[i][static_cast<size_t>(r)]);
    for (int l = 0; l < 3; ++l) {
      layer(x, 0, in[i].n, S.pos, S, toks[i], 0);
      for (auto &v : x) v = moe(v);
    }
    o.head.push_back(x[static_cast<size_t>(in[i].n - 1)]);
    S.pos += in[i].n;
    S.parity ^= 1;
  }
  o.st = st;
  return o;
}

// The merged call: ONE row vector, the lanes from the plan, the row-wise work over every row at once.
Out run_merged(const pfm::Plan &p, const std::vector<std::vector<int32_t>> &toks, States st) {
  Out o;
  std::vector<uint64_t> x(static_cast<size_t>(p.rows));
  for (size_t i = 0; i < p.lanes.size(); ++i)
    for (int r = 0; r < p.lanes[i].m; ++r) x[static_cast<size_t>(p.lanes[i].row0 + r)] = embed(toks[i][static_cast<size_t>(r)]);
  for (int l = 0; l < 3; ++l) {
    for (const pfm::Lane &ln : p.lanes) layer(x, ln.row0, ln.m, ln.pos, st[ln.slot], toks[0], 0);  // per lane: own slot, own position
    for (auto &v : x) v = moe(v);                                                                    // one pass over every row
  }
  for (const pfm::Lane &ln : p.lanes) o.head.push_back(x[static_cast<size_t>(ln.head_row())]);
  for (const pfm::Done &d : pfm::after(p)) {
    st[d.slot].pos = d.pos;
    st[d.slot].parity = d.gdn_par;
  }
  o.st = st;
  return o;
}

std::vector<int32_t> ids_of(int seed, int n) {
  std::vector<int32_t> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = static_cast<int32_t>(mix(static_cast<uint64_t>(seed), static_cast<uint64_t>(i)) % 151000);
  return v;
}

void test_plan() {
  std::vector<pfm::SegIn> in;
  const int ns[] = {79, 64, 128, 100, 79};
  for (int i = 0; i < 5; ++i) in.push_back({10 + i, ns[i], i == 1 ? 256 : 0, i == 1 ? 3 : 0, i == 3 ? 4096 : 0, i == 1 ? 1 : 0});
  pfm::Plan p;
  std::string err;
  expect(pfm::plan(in, 1280, p, &err), "plan: five segments fit one call");
  int row = 0, w = 0;
  bool contiguous = true, lanes_are_segments = p.lanes.size() == in.size(), heads = true;
  for (size_t i = 0; i < p.lanes.size(); ++i) {
    contiguous = contiguous && p.lanes[i].row0 == row && p.lanes[i].w0 == w;
    lanes_are_segments = lanes_are_segments && p.lanes[i].m == in[i].n && p.lanes[i].slot == in[i].slot;
    heads = heads && p.lanes[i].head_row() == row + in[i].n - 1;
    row += in[i].n;
    w += (in[i].n + 3) / 4;
  }
  expect(contiguous && p.rows == row && p.slices == w, "plan: lanes are contiguous (no padding rows), the slice records follow in lane order");
  expect(lanes_are_segments, "plan: one lane per segment, in order");
  expect(heads, "plan: each member's head row is row0 + m - 1");
  const auto recs = pfm::lane_records(p);
  expect(static_cast<int>(recs.size()) == p.slices, "records: one per slice");
  // lane 1 (slot 11): position 256, accept 3, parity 1; its second slice accepts 4 and starts 4 rows later
  const pfm::Lane &l1 = p.lanes[1];
  expect(recs[static_cast<size_t>(l1.w0)].pos == 256 && recs[static_cast<size_t>(l1.w0)].accept == 3 && recs[static_cast<size_t>(l1.w0)].parity == 1 &&
             recs[static_cast<size_t>(l1.w0)].slot == 11,
         "records: a continued slot keeps its own position, pending-row accept, parity and slot in its first slice");
  expect(recs[static_cast<size_t>(l1.w0 + 1)].pos == 260 && recs[static_cast<size_t>(l1.w0 + 1)].accept == 4 && recs[static_cast<size_t>(l1.w0 + 1)].parity == 1,
         "records: later slices start 4 rows on, accept 4, keep the parity");
  expect(recs[static_cast<size_t>(p.lanes[3].w0)].rope == 4096 && recs[static_cast<size_t>(p.lanes[0].w0)].rope == 0, "records: the YaRN tier base is per slot");
  const auto done = pfm::after(p);
  expect(done[1].gdn_par == 0 && done[0].gdn_par == 1 && done[1].pos == 256 + 64, "after: one commit per slot (parity flips once), position advances by the segment");
  // refusals
  auto in2 = in;
  in2[2].slot = in2[0].slot;
  expect(!pfm::plan(in2, 1280, p, &err), "plan: a duplicate slot is refused (" + err + ")");
  in2 = in;
  in2[0].n = 63;
  expect(!pfm::plan(in2, 1280, p, &err), "plan: a segment under the lane minimum is refused");
  in2 = in;
  in2[0].n = 129;
  expect(!pfm::plan(in2, 1280, p, &err), "plan: a segment over the lane buffers is refused");
  expect(!pfm::plan(in, 300, p, &err), "plan: more rows than the call holds is refused");
  expect(!pfm::plan({in[0]}, 1280, p, &err), "plan: one sequence is not a merge");
  std::vector<pfm::SegIn> many;
  for (int i = 0; i < 17; ++i) many.push_back({i, 64, 0, 0, 0, 0});
  expect(!pfm::plan(many, 4096, p, &err), "plan: 17 sequences are more than the lanes");
  many.pop_back();
  expect(pfm::plan(many, 4096, p, &err) && p.rows == 16 * 64, "plan: 16 sequences are the most");
  // a group of two always reaches kPfOwnerMinRows (128)
  expect(pfm::kSegMin * 2 >= 128, "bounds: any two segments reach the rows-by-owner path's minimum of 128 rows");
}


void test_mergeable_rules() {
  auto ok = [](auto edit) {
    pfm::Check c;
    c.n = 79, c.cap = 262144, c.pf_committed = true;
    edit(c);
    return pfm::mergeable(c);
  };
  expect(ok([](pfm::Check &) {}), "mergeable: a fresh text prompt of 79 rows");
  expect(!ok([](pfm::Check &c) { c.n = 63; }), "mergeable: n < 64 refused");
  expect(!ok([](pfm::Check &c) { c.n = 129; }), "mergeable: n > 128 refused");
  expect(!ok([](pfm::Check &c) { c.text_only = false; }), "mergeable: an image id refused");
  expect(!ok([](pfm::Check &c) { c.broken = true; }), "mergeable: a broken slot refused");
  expect(!ok([](pfm::Check &c) { c.pending = true; }), "mergeable: a pending verify refused");
  expect(!ok([](pfm::Check &c) { c.pos = 262144 - 40; }), "mergeable: pos + n past the capacity refused");
  expect(!ok([](pfm::Check &c) { c.pf_committed = false; c.last_rows = 5; }), "mergeable: a step that kept more than 4 rows refused");
  expect(ok([](pfm::Check &c) { c.pf_committed = false; c.last_rows = 3; }), "mergeable: a step that kept 3 rows is replayed by the first slice");
  expect(!ok([](pfm::Check &c) { c.pf_committed = false; c.last_rows = 2; c.path = 1; }), "mergeable: a tree step that kept a branch refused");
  expect(!ok([](pfm::Check &c) { c.prompt_logprobs = true; }), "mergeable: prompt logprobs refused");
}

void test_equivalence() {
  struct Case {
    const char *name;
    std::vector<pfm::SegIn> in;
  };
  const Case cases[] = {
      {"two fresh slots", {{3, 79, 0, 0, 0, 0}, {7, 80, 0, 0, 0, 0}}},
      {"64 prompts of 79 rows in groups of 16", {}},
      {"continued slots beside fresh ones", {{1, 70, 130, 0, 0, 1}, {2, 64, 0, 0, 0, 0}, {5, 128, 64, 0, 0, 0}}},
  };
  for (const Case &cs : cases) {
    std::vector<pfm::SegIn> in = cs.in;
    if (in.empty())
      for (int i = 0; i < 16; ++i) in.push_back({i * 3 % 64, 79, 0, 0, 0, 0});
    std::vector<std::vector<int32_t>> toks;
    States st;
    for (size_t i = 0; i < in.size(); ++i) {
      toks.push_back(ids_of(static_cast<int>(i) + 5, in[i].n));
      SlotState S;  // a continued slot has rows behind it
      S.pos = in[i].pos;
      S.parity = in[i].gdn_par;
      S.kv.assign(static_cast<size_t>(in[i].pos), 0);
      for (int64_t p = 0; p < in[i].pos; ++p) S.kv[static_cast<size_t>(p)] = mix(static_cast<uint64_t>(in[i].slot), static_cast<uint64_t>(p));
      S.scan = mix(static_cast<uint64_t>(in[i].slot), 99);
      S.ring = mix(static_cast<uint64_t>(in[i].slot), 123);
      st[in[i].slot] = S;
    }
    pfm::Plan p;
    std::string err;
    const bool planned = pfm::plan(in, 4096, p, &err);
    expect(planned, std::string(cs.name) + ": planned");
    if (!planned) continue;
    const Out a = run_solo(in, toks, st), b = run_merged(p, toks, st);
    expect(a.head == b.head, std::string(cs.name) + ": every member's head row == the segment run alone");
    expect(a.st == b.st, std::string(cs.name) + ": every slot's final state (scan, rows, ring, parity, position) == the segment run alone");
  }
  // the checker catches a leak: a conv that reads the previous lane's last row instead of its slot's ring
  std::vector<pfm::SegIn> in = {{1, 80, 0, 0, 0, 0}, {2, 80, 0, 0, 0, 0}};
  std::vector<std::vector<int32_t>> toks = {ids_of(1, 80), ids_of(2, 80)};
  States st;
  st[1], st[2];
  st[2].ring = 4242;
  pfm::Plan p;
  pfm::plan(in, 4096, p);
  const Out a = run_solo(in, toks, st);
  pfm::Plan bad = p;
  bad.lanes[1].pos = 80;  // an off-by-one-segment position: the slot's rows land in the wrong place
  const Out b = run_merged(bad, toks, st);
  expect(a.st != b.st || a.head != b.head, "the equivalence check detects a wrong segment offset");
}

// c110x: pfm::fuse / pfm::fusable (groups are contiguous member ranges, rows add up, record bases line up)
void test_fuse() {
  uint32_t rng = 12345;
  auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
  int bad = 0, cases = 0;
  for (int members : {2, 3, 4, 5, 8, 16}) {
    for (int groups : {1, 2, 3, 4, 7}) {
      for (int trial = 0; trial < 20; ++trial) {
        std::vector<pfm::SegIn> in;
        for (int i = 0; i < members; ++i) in.push_back({i + 1, 64 + static_cast<int>(next() % 65), static_cast<int64_t>(next() % 3) * 64, 0, 0, 0});
        pfm::Plan p;
        if (!pfm::plan(in, 4096, p)) continue;
        ++cases;
        const std::vector<pfm::Group> g = pfm::fuse(p, groups);
        const int want = std::max(1, std::min({groups, members, pfm::kMaxGroups}));
        bool ok = static_cast<int>(g.size()) == want && g.front().mem0 == 0 && g.back().mem1 == members;
        int rows = 0;
        for (size_t i = 0; i < g.size(); ++i) {
          ok = ok && g[i].mem1 > g[i].mem0;
          if (i) ok = ok && g[i].mem0 == g[i - 1].mem1 && g[i].row0 == g[i - 1].row0 + g[i - 1].m;
          const pfm::Lane &first = p.lanes[static_cast<size_t>(g[i].mem0)];
          ok = ok && g[i].row0 == first.row0 && g[i].w0 == first.w0;
          int m = 0;
          for (int j = g[i].mem0; j < g[i].mem1; ++j) m += p.lanes[static_cast<size_t>(j)].m;
          ok = ok && g[i].m == m;
          rows += g[i].m;
        }
        ok = ok && rows == p.rows;
        // balance: a group with more than one member exceeds the even share by less than one member (<= 128 rows)
        for (const pfm::Group &x : g)
          if (g.size() > 1 && x.m > p.rows / static_cast<int>(g.size()) + pfm::kSegMax) ok = false;
        if (!ok) ++bad;
      }
    }
  }
  expect(cases > 100 && bad == 0, "fuse: contiguous groups, rows and record bases add up, balanced (" + std::to_string(cases) + " layouts)");
  std::vector<pfm::SegIn> in = {{1, 79, 0, 0, 0, 0}, {2, 79, 0, 0, 0, 0}};
  pfm::Plan p;
  pfm::plan(in, 4096, p);
  expect(pfm::fusable(p), "fusable: two fresh prompts");
  in[1].pos = 2048;  // ends past 512 blocks of 4 tokens: the QSA score / select would run
  pfm::plan(in, 4096, p);
  expect(!pfm::fusable(p), "fusable: refuses a member whose end is past 2048 tokens");
  in = {{1, 79, 0, 0, 0, 0}};
  in.push_back({2, 79, 0, 0, 0, 0});
  in[0].pos = 1900;
  pfm::plan(in, 4096, p);
  expect(pfm::fusable(p), "fusable: 1900 + 79 < 2048 stays fusable");
}

// C3b (XEN_QWEN38_PF_FUSED_OWNER=1): verify 4-card owner-row partitioning and gx_q / gx_s / gx_ab indexing across fused
// group lanes (1..4 groups, 2..16 members) match single-row reference values with zero overlap or missed rows.
void test_fused_owner() {
  constexpr int kCards = 4, kAbn = 16;
  uint32_t rng = 987654321u;
  auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
  int cases = 0, bad = 0;
  for (int members : {2, 3, 4, 7, 12, 16}) {
    for (int groups : {1, 2, 3, 4}) {
      for (int trial = 0; trial < 10; ++trial) {
        std::vector<pfm::SegIn> in;
        for (int i = 0; i < members; ++i) in.push_back({i + 1, 64 + static_cast<int>(next() % 65), 0, 0, 0, 0});
        pfm::Plan p;
        if (!pfm::plan(in, 4096, p) || !pfm::fusable(p)) continue;
        const std::vector<pfm::Group> gs = pfm::fuse(p, groups);
        ++cases;
        // Simulate pf_lane_mixers writing gx_q / gx_s / gx_ab by owner card, then pf_group_attention reading
        // gx_q/gx_s over each group lane and gx_ab per member with stride kCards * kAbn.
        std::vector<uint64_t> gx_q(static_cast<size_t>(p.rows), 0);
        std::vector<uint64_t> gx_ab(static_cast<size_t>(p.rows) * kCards * kAbn, 0);
        std::vector<int> writes(static_cast<size_t>(p.rows), 0);
        bool ok = gs.size() >= 1 && gs.size() <= static_cast<size_t>(pfm::kMaxGroups);
        for (const pfm::Group &g : gs) {
          for (int c = 0; c < kCards; ++c) {
            const int lo = g.row0 + g.m * c / kCards;
            const int hi = g.row0 + g.m * (c + 1) / kCards;
            for (int r = lo; r < hi; ++r) {
              ++writes[static_cast<size_t>(r)];
              gx_q[static_cast<size_t>(r)] = mix(static_cast<uint64_t>(r + 1), 101);
              for (int dst = 0; dst < kCards; ++dst)
                for (int k = 0; k < kAbn; ++k)
                  gx_ab[(static_cast<size_t>(r) * kCards + static_cast<size_t>(dst)) * kAbn + static_cast<size_t>(k)] =
                      mix(static_cast<uint64_t>(r + 1), static_cast<uint64_t>(dst * 1000 + k + 7));
            }
          }
          // Group qkvz reads [g.row0, g.row0 + g.m); each member reads its own mb.row0..mb.row0+mb.m from gx_ab
          for (int r = g.row0; r < g.row0 + g.m; ++r)
            if (gx_q[static_cast<size_t>(r)] != mix(static_cast<uint64_t>(r + 1), 101)) ok = false;
          for (int i = g.mem0; i < g.mem1; ++i) {
            const pfm::Lane &mb = p.lanes[static_cast<size_t>(i)];
            if (mb.row0 < g.row0 || mb.row0 + mb.m > g.row0 + g.m) ok = false;
            for (int c = 0; c < kCards; ++c) {
              const uint64_t *ab_in = gx_ab.data() + (static_cast<size_t>(mb.row0) * kCards + static_cast<size_t>(c)) * kAbn;
              const int ab_ld = kCards * kAbn;
              for (int rel = 0; rel < mb.m; ++rel) {
                const int r = mb.row0 + rel;
                for (int k = 0; k < kAbn; ++k)
                  if (ab_in[static_cast<size_t>(rel) * ab_ld + static_cast<size_t>(k)] !=
                      mix(static_cast<uint64_t>(r + 1), static_cast<uint64_t>(c * 1000 + k + 7)))
                    ok = false;
              }
            }
          }
        }
        for (int w : writes)
          if (w != 1) ok = false;
        if (!ok) ++bad;
      }
    }
  }
  expect(cases > 100 && bad == 0, "fused owner: 4-card owner partition + per-member gx_ab stride exact (" + std::to_string(cases) + " layouts)");
}
}  // namespace

int main() {
  test_plan();
  test_fuse();
  test_fused_owner();
  test_mergeable_rules();
  test_equivalence();
  std::printf(g_failures ? "FAILED: %d failure(s)\n" : "ALL PASS\n", g_failures);
  return g_failures ? 1 : 0;
}
