// c774 host gate (no SYCL): draft trees on the DeepSeek verify path.
// (1) tree_layout tiles / depths / ancestors, tree_walk = the brute-force walk; (2) build_tree best-first + preorder + cut; (3) the trunk's tree
// bookkeeping simulated per layer kind (window ring, ratio 1 / 2 compressor pool + state, the branch-tile stash, the readers' view through the
// stash / remap, accept_plan) equals a sequential decode of the accepted path, for random trees, paths, positions and ratios; (4) Engram ids of a
// tree row = the ids of a decode of its path; (5) spec_decode with trees (verify, oracle, chain-shaped trees, stop ids) gives the plain greedy output.
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#include "../tools/ds41_serve/ds41_1214_spec.hpp"
#include "../tools/ds41_serve/ds41_tree.hpp"
#include "engram_flow.hpp"
#include "tree_plan.hpp"

namespace ds = xenithium::arch::ds41;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// a random tree in DFS preorder (children of a node contiguous subtrees), n rows
static std::vector<int> rand_tree(std::mt19937_64 &g, int n) {
  // build a random rooted tree, then emit preorder with random child order
  std::vector<int> p0(static_cast<size_t>(n), -1);
  for (int i = 1; i < n; ++i) p0[static_cast<size_t>(i)] = static_cast<int>(g() % static_cast<uint64_t>(i));
  std::vector<std::vector<int>> kids(static_cast<size_t>(n));
  for (int i = 1; i < n; ++i) kids[static_cast<size_t>(p0[static_cast<size_t>(i)])].push_back(i);
  std::vector<int> par;
  std::vector<int> row_of(static_cast<size_t>(n));
  std::vector<std::pair<int, int>> st{{0, -1}};
  while (!st.empty()) {
    auto [x, pr] = st.back();
    st.pop_back();
    row_of[static_cast<size_t>(x)] = static_cast<int>(par.size());
    par.push_back(pr);
    auto k = kids[static_cast<size_t>(x)];
    std::shuffle(k.begin(), k.end(), g);
    for (auto it = k.rbegin(); it != k.rend(); ++it) st.push_back({*it, row_of[static_cast<size_t>(x)]});
  }
  return par;
}

static void test_layout_walk() {
  const int par[] = {-1, 0, 1, 2, 2, 1, 0, 6};  // chain 0-1-2-3, leaf 4 (child of 2), leaf 5 (child of 1), b-chain 6-7
  const ds::TreeLayout t = ds::tree_layout(par, 8);
  CHECK(t.nc == 4);
  CHECK(t.tiles.size() == 4);
  CHECK(t.tiles[0].r0 == 0 && t.tiles[0].m == 4 && t.tiles[0].parent == -1);
  CHECK(t.tiles[1].r0 == 4 && t.tiles[1].m == 1 && t.tiles[1].d0 == 3 && t.tiles[1].parent == 2);
  CHECK(t.tiles[2].r0 == 5 && t.tiles[2].m == 1 && t.tiles[2].d0 == 2 && t.tiles[2].parent == 1);
  CHECK(t.tiles[3].r0 == 6 && t.tiles[3].m == 2 && t.tiles[3].d0 == 1 && t.tiles[3].parent == 0);
  CHECK(t.depth[7] == 2 && t.anc[7] == ((1u << 0) | (1u << 6) | (1u << 7)));
  CHECK(t.at_depth(7, 1) == 6 && t.at_depth(4, 1) == 1 && t.max_depth == 3);
  const int32_t tok[] = {9, 1, 2, 3, 4, 5, 6, 7};
  const int32_t pick_a[] = {1, 2, 4, 0, 0, 0, 0, 0};  // root -> 1, row1 -> 2, row2 -> 4 (row 4), row4 -> 0: stop
  auto w = ds::tree_walk(t, tok, pick_a);
  CHECK((w == std::vector<int>{0, 1, 2, 4}));
  const int32_t pick_b[] = {6, 0, 0, 0, 0, 0, 7, 3};
  w = ds::tree_walk(t, tok, pick_b);
  CHECK((w == std::vector<int>{0, 6, 7}));
  // random: walk = brute force
  std::mt19937_64 g(7);
  for (int it = 0; it < 3000; ++it) {
    const int n = 1 + static_cast<int>(g() % 16);
    const auto p = rand_tree(g, n);
    const ds::TreeLayout L = ds::tree_layout(p.data(), n);
    for (int r = 1; r < n; ++r) CHECK(L.par[r] < r);
    int tiles_rows = 0;
    for (const auto &tl : L.tiles) {
      tiles_rows += tl.m;
      for (int r = tl.r0 + 1; r < tl.r0 + tl.m; ++r) CHECK(L.par[r] == r - 1);
      if (tl.r0 > 0) CHECK(L.par[tl.r0] != tl.r0 - 1 && L.depth[tl.r0] == tl.d0);
    }
    CHECK(tiles_rows == n);
    std::vector<int32_t> tk(static_cast<size_t>(n)), pk(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) tk[static_cast<size_t>(r)] = static_cast<int32_t>(g() % 4), pk[static_cast<size_t>(r)] = static_cast<int32_t>(g() % 4);
    const auto path = ds::tree_walk(L, tk.data(), pk.data());
    // brute force: the deepest prefix path; first matching child in row order
    std::vector<int> bf{0};
    int j = 0;
    while (true) {
      int c = -1;
      for (int x = 0; x < n && c < 0; ++x)
        if (x > j && p[static_cast<size_t>(x)] == j && tk[static_cast<size_t>(x)] == pk[static_cast<size_t>(j)]) c = x;
      if (c < 0) break;
      bf.push_back(c);
      j = c;
    }
    CHECK(path == bf);
  }
}

static void test_build_tree() {
  const c673::TreeLattice lat = c673::TreeLattice::standard(5);
  lat.check();
  CHECK(lat.exps.size() == 11 && lat.levels == 5);
  c673::LatticeOut o;
  const size_t E = lat.exps.size();
  o.ids.resize(E * 3);
  o.x.resize(E * 3);
  o.lse.assign(E, 0.f);
  // expansion e: ids 100 e + k, probabilities p0 / p1 / p2 (log)
  for (size_t e = 0; e < E; ++e) {
    const double p[3] = {e == 0 ? 0.5 : 0.8, e == 0 ? 0.3 : 0.1, e == 0 ? 0.1 : 0.05};
    for (int k = 0; k < 3; ++k) o.ids[e * 3 + static_cast<size_t>(k)] = static_cast<int32_t>(100 * e + static_cast<size_t>(k)), o.x[e * 3 + static_cast<size_t>(k)] = static_cast<float>(std::log(p[k]));
  }
  // 4 rows: best 3 nodes: a1 (.5), a2 (.4), a3 (.32) -> a chain
  auto t = c673::build_tree(lat, o, 7, 4, 0.0);
  CHECK(t.n() == 4);
  CHECK((t.tok == std::vector<int32_t>{7, 0, 100, 400}));
  CHECK((t.par == std::vector<int>{-1, 0, 1, 2}));
  CHECK(t.chain_rows() == 4);
  // 5 rows: + b1 (.3) -> root a1 a2 a3 b1
  t = c673::build_tree(lat, o, 7, 5, 0.0);
  CHECK((t.tok == std::vector<int32_t>{7, 0, 100, 400, 1}));
  CHECK((t.par == std::vector<int>{-1, 0, 1, 2, 0}));
  CHECK(t.chain_rows() == 4);
  // 9 rows: a1 .5, a2 .4, a3 .32, b1 .3, a4 .256, b2 .24, a5 .2048, b3 .192 -> 8 nodes
  t = c673::build_tree(lat, o, 7, 9, 0.0);
  CHECK(t.n() == 9);
  const ds::TreeLayout L = ds::tree_layout(t.par.data(), t.n());
  CHECK(L.nc == 6);  // root a1 a2 a3 a4 a5
  CHECK(t.tok[1] == 0 && t.tok[2] == 100 && t.tok[3] == 400 && t.tok[4] == 700 && t.tok[5] == 1000);
  CHECK(t.tok[6] == 1 && t.par[6] == 0 && t.tok[7] == 200 && t.par[7] == 6 && t.tok[8] == 600 && t.par[8] == 7);
  for (int r = 1; r < t.n(); ++r) CHECK(t.logp[static_cast<size_t>(r)] <= t.logp[static_cast<size_t>(t.par[static_cast<size_t>(r)])] + 1e-12);
  // cut 0.25: a1 a2 a3 b1 a4 -> 6 rows
  t = c673::build_tree(lat, o, 7, 9, 0.25);
  CHECK(t.n() == 6);
  // oracle match + lattice chain
  const int32_t ref[] = {1, 200, 600, 5};
  t = c673::build_tree(lat, o, 7, 9, 0.0);
  const auto m = c673::tree_match(t, ref, 4);
  CHECK((m == std::vector<int>{0, 6, 7, 8}));
  const auto lc = c673::lattice_chain(lat, o, 8);
  CHECK((lc == std::vector<int32_t>{0, 100, 400, 700, 1000}));
  // invalid candidates are skipped, their children too
  o.ids[0] = -1;
  t = c673::build_tree(lat, o, 7, 9, 0.0);
  for (int r = 1; r < t.n(); ++r) CHECK(t.tok[static_cast<size_t>(r)] != 0 && t.tok[static_cast<size_t>(r)] != 100);
}

// ---- (3) the trunk bookkeeping, simulated ---------------------------------------------------------------------------------------------------
// values: a row's KV / compressor input depends on its position, token and the previous token (so a path mix-up shows); a ratio-2 group combines
// its two members' inputs in order; ratio 1 = the row's own.
static double kvv(int64_t p, int32_t tok, int32_t prev) { return 1e6 * static_cast<double>(p) + 1e3 * tok + prev; }
static double comb(double a, double b) { return a * 3.0 + b * 7.0 + 0.5; }
static double kf(double v) { return v * 1.25 + 17.0; }  // c796: the index key of a pool row (its own function, so a key / pool mix-up shows)
struct LayerState {
  static constexpr int W = 128;
  int q = 0;                        // ratio 0 / 1 / 2
  std::vector<double> ring = std::vector<double>(W, -1.0);
  std::map<int64_t, double> pool;   // logical group -> value; stash rows at kStash + a
  std::map<int64_t, double> keys;   // c796: the indexer keys, same indices (written next to every pool row; kKeys copies them)
  double st0 = -7.0;                // ratio-2 state slot 0 (an unfinished group's first member)
  static constexpr int64_t kStash = 1000000;
  // a decode step at position p, compressor input v
  void decode(int64_t p, double v) {
    ring[static_cast<size_t>(p % W)] = v;
    if (q == 1) pool[p] = v, keys[p] = kf(v);
    if (q == 2) {
      if (p % 2 == 0) st0 = v;
      else pool[p / 2] = comb(st0, v), keys[p / 2] = kf(comb(st0, v));
    }
  }
};
static void test_trunk_sim() {
  std::mt19937_64 g(11);
  int checks = 0;
  for (int it = 0; it < 4000; ++it) {
    const int q = static_cast<int>(g() % 3);
    const int n = 1 + static_cast<int>(g() % 16);
    const auto par = rand_tree(g, n);
    const ds::TreeLayout t = ds::tree_layout(par.data(), n);
    const int64_t P0 = 1 + static_cast<int64_t>(g() % 300);  // the root's position (committed positions 0 .. P0 - 1)
    std::vector<int32_t> S(static_cast<size_t>(P0));
    for (auto &x : S) x = static_cast<int32_t>(g() % 50);
    std::vector<int32_t> tok(static_cast<size_t>(n));
    for (auto &x : tok) x = static_cast<int32_t>(g() % 50);
    LayerState base;
    base.q = q;
    for (int64_t p = 0; p < P0; ++p) base.decode(p, kvv(p, S[static_cast<size_t>(p)], p ? S[static_cast<size_t>(p - 1)] : -1));
    auto row_v = [&](int r) {  // row r's compressor / KV input: position pos0 + depth, its token, its parent's token (root: the committed last)
      const int32_t prev = r == 0 ? S.back() : tok[static_cast<size_t>(t.par[r])];
      return kvv(P0 + t.depth[r], tok[static_cast<size_t>(r)], prev);
    };
    // --- the device, emulated ---
    LayerState dev = base;
    std::vector<double> rsave(static_cast<size_t>(n)), csave(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) rsave[static_cast<size_t>(r)] = dev.ring[static_cast<size_t>((P0 + r) % LayerState::W)];
    const std::vector<double> ring_before = dev.ring;
    for (int r = 0; r < n; ++r) csave[static_cast<size_t>(r)] = row_v(r);
    // tile 0 (the chain) through the compressor as a plain call of nc rows
    for (int r = 0; r < t.nc; ++r) {
      const int64_t p = P0 + r;
      if (q == 1) dev.pool[p] = row_v(r), dev.keys[p] = kf(row_v(r));
      if (q == 2) {
        if (p % 2 == 0) dev.st0 = row_v(r);
        else dev.pool[p / 2] = comb(p - 1 >= P0 ? row_v(r - 1) : dev.st0, row_v(r)), dev.keys[p / 2] = kf(dev.pool[p / 2]);
      }
    }
    // branch tiles: save the logical rows, the parent's input in state slot 0, compress the tile, stash, restore
    for (size_t ti = 1; ti < t.tiles.size(); ++ti) {
      const auto &tl = t.tiles[ti];
      std::map<int64_t, double> saved, saved_k;
      const double st_save = dev.st0;
      for (int a = tl.r0; a < tl.r0 + tl.m; ++a) {
        const int64_t gg = ds::tree_group_of(t, P0, a, q);
        if (gg >= 0 && dev.pool.count(gg)) saved[gg] = dev.pool[gg], saved_k[gg] = dev.keys[gg];
      }
      const int sr = ds::tree_tile_state_row(t, P0, tl, q);
      if (sr >= 0) dev.st0 = csave[static_cast<size_t>(sr)];
      for (int j = 0; j < tl.m; ++j) {  // the compressor on the tile's rows at positions P0 + d0 ..
        const int64_t p = P0 + tl.d0 + j;
        const int r = tl.r0 + j;
        if (q == 1) dev.pool[p] = csave[static_cast<size_t>(r)], dev.keys[p] = kf(csave[static_cast<size_t>(r)]);
        if (q == 2) {
          if (p % 2 == 0) dev.st0 = csave[static_cast<size_t>(r)];
          else dev.pool[p / 2] = comb(j > 0 ? csave[static_cast<size_t>(r - 1)] : dev.st0, csave[static_cast<size_t>(r)]), dev.keys[p / 2] = kf(dev.pool[p / 2]);
        }
      }
      for (int a = tl.r0; a < tl.r0 + tl.m; ++a) {
        const int64_t gg = ds::tree_group_of(t, P0, a, q);
        if (gg >= 0) dev.pool[LayerState::kStash + a] = dev.pool[gg], dev.keys[LayerState::kStash + a] = dev.keys[gg];
      }
      for (int a = tl.r0; a < tl.r0 + tl.m; ++a) {
        const int64_t gg = ds::tree_group_of(t, P0, a, q);
        if (gg >= 0) {
          if (saved.count(gg)) dev.pool[gg] = saved[gg], dev.keys[gg] = saved_k[gg];
          else dev.pool.erase(gg), dev.keys.erase(gg);
        }
      }
      dev.st0 = st_save;
    }
    // ring after the call: physical rows at their physical slots
    for (int r = 0; r < n; ++r) dev.ring[static_cast<size_t>((P0 + r) % LayerState::W)] = row_v(r);
    // --- the readers: every row's view (ring copy + compressed rows through the stash) = a decode of its path ---
    for (int r = 0; r < n; ++r) {
      LayerState ref = base;
      std::vector<int> path;
      for (int x = r; x >= 0; x = t.par[x]) path.insert(path.begin(), x);
      for (size_t d = 0; d < path.size(); ++d) ref.decode(P0 + static_cast<int64_t>(d), row_v(path[d]));
      const int64_t vp = P0 + t.depth[r];
      // ring copy of row r: ancestors at slot P0 + depth, the rest as before the call
      std::vector<double> view = ring_before;
      for (int a = 0; a <= r; ++a)
        if ((t.anc[r] >> a) & 1u) view[static_cast<size_t>((P0 + t.depth[a]) % LayerState::W)] = row_v(a);
      for (int64_t p = std::max<int64_t>(0, vp - 127); p <= vp; ++p) {
        CHECK(view[static_cast<size_t>(p % LayerState::W)] == ref.ring[static_cast<size_t>(p % LayerState::W)]);
        ++checks;
      }
      if (q > 0) {  // c796: the indexer's view of row r: the keys of its tile, with the stash keys of the TILE's last row's path swapped into the logical rows (tree_prepare)
        size_t ti = 0;
        while (ti + 1 < t.tiles.size() && t.tiles[ti + 1].r0 <= r) ++ti;
        auto view = dev.keys;
        if (ti > 0) {
          const int last = t.tiles[ti].r0 + t.tiles[ti].m - 1;
          for (const auto &u : ds::tree_stash_uses(t, P0, last, q)) view[u.group] = dev.keys[LayerState::kStash + u.row];
        }
        for (int64_t gg = 0; gg < (vp + 1) / q; ++gg) {
          CHECK(view.count(gg) && ref.keys.count(gg) && view[gg] == ref.keys[gg]);
          ++checks;
        }
      }
      if (q > 0) {
        const auto uses = ds::tree_stash_uses(t, P0, r, q);
        for (int64_t gg = 0; gg < (vp + 1) / q; ++gg) {
          int64_t src = gg;
          for (const auto &u : uses)
            if (u.group == gg) src = LayerState::kStash + u.row;
          CHECK(dev.pool.count(src) && ref.pool.count(gg) && dev.pool[src] == ref.pool[gg]);
          ++checks;
        }
      }
    }
    // --- accept a random root path (a prefix of a root-to-leaf path), keep 1 .. its length ---
    std::vector<int> path{0};
    while (true) {
      std::vector<int> kids;
      for (int x = path.back() + 1; x < n; ++x)
        if (t.par[x] == path.back()) kids.push_back(x);
      if (kids.empty() || g() % 5 == 0) break;
      path.push_back(kids[static_cast<size_t>(g() % kids.size())]);
    }
    const int keep = 1 + static_cast<int>(g() % path.size());
    const auto plan = ds::accept_plan(t, P0, path.data(), keep, q, true, true, LayerState::W, LayerState::kStash);
    for (const auto &c : plan) {  // in order
      switch (c.kind) {
        case ds::TreeCopy::kRing: dev.ring[static_cast<size_t>(c.dst)] = dev.ring[static_cast<size_t>(c.src)]; break;
        case ds::TreeCopy::kRsave: dev.ring[static_cast<size_t>(c.dst)] = rsave[static_cast<size_t>(c.src)]; break;
        case ds::TreeCopy::kStKv: if (c.dst == 0) dev.st0 = csave[static_cast<size_t>(c.src)]; break;
        case ds::TreeCopy::kStSc: break;
        case ds::TreeCopy::kPool: dev.pool[c.dst] = dev.pool[c.src]; break;
        case ds::TreeCopy::kKeys: dev.keys[c.dst] = dev.keys[c.src]; break;
      }
    }
    LayerState ref = base;
    for (int d = 0; d < keep; ++d) ref.decode(P0 + d, row_v(path[static_cast<size_t>(d)]));
    CHECK(dev.ring == ref.ring);
    ++checks;
    if (q > 0)
      for (int64_t gg = 0; gg < (P0 + keep) / q; ++gg) {
        CHECK(dev.pool[gg] == ref.pool[gg]);
        CHECK(dev.keys[gg] == ref.keys[gg]);  // c796: kKeys moves the accepted path's index keys
        ++checks;
      }
    if (q == 2 && (P0 + keep) % 2 == 1) CHECK(dev.st0 == ref.st0);
  }
  std::printf("trunk sim: %d checks\n", checks);
}

// ---- (4) Engram ids ----
static void test_engram() {
  namespace E = xenithium::ds41::engram;
  E::Geometry geo;
  geo.ngram = 4;
  geo.heads = 2;
  std::vector<int64_t> primes = {1009, 1013, 1019, 1021, 1031, 1033};  // 1 layer x 3 x 2
  std::vector<int64_t> mult = {3, 5, 7, 11};
  std::vector<int64_t> map(64);
  for (int i = 0; i < 64; ++i) map[static_cast<size_t>(i)] = i == 13 ? -1 : i + 100;  // token 13 is dead
  std::mt19937_64 g(5);
  for (int it = 0; it < 2000; ++it) {
    const int n = 1 + static_cast<int>(g() % 16);
    const auto par = rand_tree(g, n);
    const int64_t P0 = static_cast<int64_t>((it % 2) ? g() % 6 : g() % 90);  // c796: also positions past the 64-entry map
    std::vector<int32_t> S(static_cast<size_t>(P0)), tok(static_cast<size_t>(n));
    for (auto &x : S) x = static_cast<int32_t>(g() % 20);
    for (auto &x : tok) x = static_cast<int32_t>(g() % 20);
    E::HashState hs(geo, {1}, primes, mult, 2, map);
    if (P0) hs.push_tokens(S.data(), static_cast<int>(P0));
    hs.push_tokens(tok.data(), n);
    hs.set_tree(P0, par.data(), n);
    std::vector<int64_t> got(static_cast<size_t>(n) * 6);
    hs.ids(1, P0, n, got.data());
    hs.clear_tree();
    for (int r = 0; r < n; ++r) {
      std::vector<int32_t> h = S;
      std::vector<int> path;
      for (int x = r; x >= 0; x = par[static_cast<size_t>(x)]) path.insert(path.begin(), x);
      for (int x : path) h.push_back(tok[static_cast<size_t>(x)]);
      E::HashState hr(geo, {1}, primes, mult, 2, map);
      hr.push_tokens(h.data(), static_cast<int>(h.size()));
      std::vector<int64_t> want(6);
      hr.ids(1, static_cast<int64_t>(h.size()) - 1, 1, want.data());
      for (int c = 0; c < 6; ++c) CHECK(got[static_cast<size_t>(r) * 6 + static_cast<size_t>(c)] == want[static_cast<size_t>(c)]);
    }
  }
}

// ---- (5) spec_decode with trees ----
static int32_t nxt(int32_t t, int64_t p) { return static_cast<int32_t>((t * 7 + p * 3 + 11) % 50); }
struct TOps {
  size_t V = 64;
  int64_t P = 0;  // position of the next row 0
  int rows = 0;
  double cut = 0.0;
  int mode = 0;   // drafter quality pattern
  std::vector<int32_t> ref;
  bool oracle = false;
  int calls = 0, tree_verifies = 0, branch_hits = 0;
  bool tauto = false;  // c796
  c673::DraftPolicy *pol = nullptr;
  double tpred = 0.0;
  int rows_sum = 0;
  bool tree_auto() const { return tauto; }
  double tree_pred() const { return tpred; }
  c673::DraftPolicy *policy() { return pol; }
  std::mt19937_64 g{3};
  std::vector<float> verify(const int32_t *t, int n) {
    std::vector<float> lg(static_cast<size_t>(n) * V, 0.f);
    for (int j = 0; j < n; ++j) lg[static_cast<size_t>(j) * V + static_cast<size_t>(nxt(t[j], P + j))] = 1.f;
    return lg;
  }
  void draft(int64_t p, int bonus, int k, int32_t *o) {
    int32_t t = bonus;
    for (int i = 0; i < k; ++i) { t = nxt(t, p + 1 + i); o[i] = (g() % 3 == 0) ? (t + 1) % 50 : t; t = o[i]; }
  }
  void rollback(int, int64_t) {}
  void append(int, int m, int64_t pf) { P = pf + m; }
  size_t vocab() { return V; }
  int tree_rows() const { return rows; }
  double tree_cut() const { return cut; }
  const std::vector<int32_t> *tree_ref() const { return oracle ? &ref : nullptr; }
  c673::TreeDraft draft_tree(int64_t p, int bonus, int nrows, int depth, double c, std::vector<int32_t> *lchain) {
    ++calls;
    const c673::TreeLattice lat = c673::TreeLattice::standard(depth);
    c673::LatticeOut o;
    const size_t E = lat.exps.size();
    o.ids.resize(E * 3);
    o.x.resize(E * 3);
    o.lse.assign(E, 0.f);
    std::vector<int32_t> node_tok(E * 3);
    for (size_t e = 0; e < E; ++e) {
      const auto &x = lat.exps[e];
      const int32_t parent = x.pe < 0 ? bonus : o.ids[static_cast<size_t>(x.pe) * 3 + static_cast<size_t>(x.pk)];
      const int32_t truth = nxt(parent, p + 1 + x.level);
      // the truth is top-1, top-2, top-3 or absent
      const int where = static_cast<int>(g() % (mode == 0 ? 2 : 4));
      int32_t c3[3] = {(truth + 1) % 50, (truth + 2) % 50, (truth + 3) % 50};
      if (where < 3) c3[where] = truth;
      const double pr[3] = {0.6, 0.25, 0.1};
      for (int k = 0; k < 3; ++k) o.ids[e * 3 + static_cast<size_t>(k)] = c3[k], o.x[e * 3 + static_cast<size_t>(k)] = static_cast<float>(std::log(pr[k]));
    }
    if (lchain) *lchain = c673::lattice_chain(lat, o, nrows - 1);
    if (tauto && pol) {  // c796: the cost-aware size
      const std::vector<double> ps = c673::tree_node_probs(lat, o);
      nrows = pol->choose_tree_rows(ps, nrows);
      tpred = pol->tree_pred(ps, nrows);
      c = 0.0;
      rows_sum += nrows;
    }
    return c673::build_tree(lat, o, static_cast<int32_t>(bonus), nrows, c);
  }
  void verify_tree(const c673::TreeDraft &t, std::vector<int32_t> &picks, std::vector<int> &nf) {
    ++tree_verifies;
    const ds::TreeLayout L = ds::tree_layout(t.par.data(), t.n());
    picks.assign(static_cast<size_t>(t.n()), 0);
    nf.assign(static_cast<size_t>(t.n()), 0);
    for (int r = 0; r < t.n(); ++r) picks[static_cast<size_t>(r)] = nxt(t.tok[static_cast<size_t>(r)], P + L.depth[r]);
  }
  void rollback_tree(const c673::TreeDraft &t, const std::vector<int> &path, int keep, int64_t np) {
    CHECK(keep >= 1 && keep <= static_cast<int>(path.size()) && keep < t.n() + 1);
    for (int d = 1; d < keep; ++d) if (path[static_cast<size_t>(d)] != d) { ++branch_hits; break; }
    (void)np;
  }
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
static void test_spec_trees() {
  int branch = 0, verifies = 0;
  for (int rows = 2; rows <= 9; ++rows)
    for (double cut : {0.0, 0.05})
      for (int mode = 0; mode < 2; ++mode)
        for (int oracle = 0; oracle < 2; ++oracle)
          for (int stop : {-1, 17}) {
            TOps o;
            o.rows = rows;
            o.cut = cut;
            o.mode = mode;
            o.oracle = oracle;
            const int64_t P0 = 10;
            o.P = P0;
            std::vector<int32_t> stops;
            if (stop >= 0) stops.push_back(stop);
            const int count = 60;
            const auto ref = plain(5, P0, count, stops);
            o.ref = ref;
            std::mt19937_64 r2(2);
            const auto res = c673::spec_decode(o, 5, P0, count, 3, 0.0, 1.0, r2, stops);
            CHECK(res.ids == ref);
            CHECK(res.accepted <= res.drafted);
            if (oracle) CHECK(res.oracle_rounds > 0 && res.tree_rounds == 0 && res.oracle_tree_acc == res.accepted);
            branch += o.branch_hits;
            verifies += o.tree_verifies;
          }
  CHECK(branch > 0 && verifies > 0);
  std::printf("spec trees: %d tree verifies, %d accepted paths off the top-1 chain\n", verifies, branch);
}

// c796: the cost-aware tree size and TREE_AUTO's spec loop
static void test_tree_auto() {
  c673::DraftPolicy::Cfg cfg;
  cfg.kmax = 8, cfg.max_rows = 9;
  c673::DraftPolicy pol(cfg);
  // sure nodes -> big trees, doubtful nodes -> the smallest tree
  CHECK(pol.choose_tree_rows(std::vector<double>(8, 0.95), 9) >= 8);
  CHECK(pol.choose_tree_rows(std::vector<double>(8, 0.03), 9) == 2);
  // a monotone set of probabilities: N grows with the confidence
  int last = 0;
  for (double p : {0.05, 0.15, 0.3, 0.5, 0.7, 0.9}) {
    std::vector<double> ps;
    for (int i = 0; i < 8; ++i) ps.push_back(p * std::pow(0.9, i));
    const int n = pol.choose_tree_rows(ps, 9);
    CHECK(n >= last && n >= 2 && n <= 9);
    last = n;
  }
  // calibration: a drafter that is half as good as it claims shrinks the trees
  c673::DraftPolicy pc(cfg);
  const std::vector<double> ps = {0.7, 0.55, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15};
  const int n0 = pc.choose_tree_rows(ps, 9);
  for (int i = 0; i < 60; ++i) pc.observe_tree(6, 1, 3.0, 50.0, 6.0, 1.0);
  CHECK(pc.tree_calib() < 0.6 && pc.choose_tree_rows(ps, 9) <= n0);
  CHECK(pol.chain_rows({0.95, 0.9, 0.85, 0.8, 0.75}, 9) == 6);
  CHECK(pol.chain_rows({0.6, 0.3, 0.1}, 9) == 0);
  CHECK(pol.chain_rows({0.9, 0.8, 0.4, 0.2}, 5) == 3);
  // the spec loop with auto trees = plain, on every drafter pattern
  int auto_rounds = 0, sizes = 0;
  for (int mode = 0; mode < 2; ++mode)
    for (int stop : {-1, 17}) {
      TOps o;
      o.rows = 9;
      o.mode = mode;
      o.tauto = true;
      c673::DraftPolicy p2(cfg);
      o.pol = &p2;
      const int64_t P0 = 10;
      o.P = P0;
      std::vector<int32_t> stops;
      if (stop >= 0) stops.push_back(stop);
      const auto ref = plain(5, P0, 80, stops);
      o.ref = ref;
      std::mt19937_64 r2(2);
      const auto res = c673::spec_decode(o, 5, P0, 80, 3, 0.0, 1.0, r2, stops);
      CHECK(res.ids == ref);
      CHECK(res.tree_rounds + res.tree_chain_rounds > 0);
      auto_rounds += res.tree_rounds + res.tree_chain_rounds;
      sizes += o.rows_sum;
    }
  std::printf("tree auto: %d auto rounds, mean %.2f rows\n", auto_rounds, auto_rounds ? static_cast<double>(sizes) / auto_rounds : 0.0);
}

int main() {
  test_layout_walk();
  test_build_tree();
  test_trunk_sim();
  test_engram();
  test_spec_trees();
  test_tree_auto();
  if (fails) {
    std::printf("ds41-tree-host: %d FAILED\n", fails);
    return 1;
  }
  std::printf("ds41-tree-host: all passed\n");
  return 0;
}
