// c774: DSpark draft TREES, the host side of the drafter (no SYCL; tests/ds41_tree_host.cpp).
// Built from B-Line Qwen's best-first draft tree (src/arch/common/dflash.cpp: a best-first tree of the step's row budget, tree_cut on the path
// probability; src/core/batch_engine.cpp: the greedy walk) for DeepSeek's DSpark drafter. DSpark's block rows do not depend on the drafted tokens;
// only the Markov bias does (x_i = logits_i + markov_head . markov_embed[token at depth i]). So a tree is cheap to draft: the card computes a fixed
// LATTICE of expansions (an expansion = one node's next-token distribution: top-3 ids, their x and the log-sum-exp over the whole vocab), level by
// level (one launch set per depth), and the host picks the best N - 1 nodes by path log-probability (a child's path probability is never above
// its parent's, so the best set is a tree). Rows: depth-first preorder, children by probability (the top-1 chain first = tile 0 of the trunk).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace c673 {

struct TreeLattice {
  static constexpr int kTop = 3;     // candidates per expansion
  static constexpr int kMaxExp = 16;  // expansions at most (device result rows)
  static constexpr int kMaxLevel = 4;  // expansions per level at most (one launch set)
  struct Exp {
    int level = 0;
    int pe = -1, pk = 0;  // the expanded node = candidate pk of expansion pe (pe = -1: the bonus / root)
  };
  std::vector<Exp> exps;  // sorted by level
  int levels = 0;
  // The standard lattice up to depth `depth` (1..5 = the DSpark block): the top-1 chain to `depth`, the 2nd candidate's chain to depth 4,
  // the 3rd candidate at depth 1 expanded once, the 2nd candidate at depth 2 expanded once. Every expansion yields 3 candidates.
  static TreeLattice standard(int depth) {
    if (depth < 1 || depth > 5) throw std::invalid_argument("TreeLattice: depth 1..5");
    TreeLattice t;
    auto add = [&](int level, int pe, int pk) {
      if (level >= depth) return -1;
      t.exps.push_back({level, pe, pk});
      return static_cast<int>(t.exps.size()) - 1;
    };
    const int e0 = add(0, -1, 0);                   // root -> depth 1 (a1, b1, c1)
    const int ea1 = add(1, e0, 0), eb1 = add(1, e0, 1), ec1 = add(1, e0, 2);  // a1 / b1 / c1 -> depth 2
    (void)ec1;
    const int ea2 = add(2, ea1, 0), ea2b = add(2, ea1, 1), eb2 = add(2, eb1, 0);  // a2 / a2' / b2 -> depth 3
    const int ea3 = add(3, ea2, 0);
    add(3, eb2, 0);
    add(3, ea2b, 0);
    add(4, ea3, 0);  // a4 -> depth 5
    for (const Exp &e : t.exps) t.levels = std::max(t.levels, e.level + 1);
    return t;
  }
  int count(int level) const {
    int c = 0;
    for (const Exp &e : exps) c += e.level == level;
    return c;
  }
  void check() const {
    if (exps.empty() || static_cast<int>(exps.size()) > kMaxExp) throw std::invalid_argument("TreeLattice: 1..16 expansions");
    for (size_t i = 0; i < exps.size(); ++i) {
      const Exp &e = exps[i];
      if (i > 0 && e.level < exps[i - 1].level) throw std::invalid_argument("TreeLattice: expansions must be sorted by level");
      if (e.level == 0 ? e.pe != -1 : (e.pe < 0 || e.pe >= static_cast<int>(i) || exps[static_cast<size_t>(e.pe)].level != e.level - 1 || e.pk < 0 || e.pk >= kTop))
        throw std::invalid_argument("TreeLattice: expansion " + std::to_string(i) + " has a bad parent");
    }
    for (int l = 0; l < levels; ++l)
      if (count(l) < 1 || count(l) > kMaxLevel) throw std::invalid_argument("TreeLattice: 1..4 expansions a level");
  }
};

// The card's answer: per expansion, kTop candidate ids (best first; ties to the lowest id), their biased logits x and the log-sum-exp of x.
struct LatticeOut {
  std::vector<int32_t> ids;  // [E][kTop]
  std::vector<float> x;      // [E][kTop]
  std::vector<float> lse;    // [E]
};

// A draft tree: rows 1..n-1 (row 0 = the root, the token the round feeds). par[0] = -1.
struct TreeDraft {
  std::vector<int32_t> tok;  // [n], tok[0] = root
  std::vector<int> par;      // [n]
  std::vector<double> logp;  // [n] path log-probability (0 for the root)
  int n() const { return static_cast<int>(tok.size()); }
  // rows 0..nc-1 are a chain
  int chain_rows() const {
    int c = 1;
    while (c < n() && par[static_cast<size_t>(c)] == c - 1) ++c;
    return c;
  }
};

// Best-first: the N - 1 candidates with the highest path log-probability (ties: shallower, then lattice order), each with its parent in the tree;
// with cut > 0 only candidates whose path probability is >= cut. Rows in depth-first preorder, a node's children best first.
inline TreeDraft build_tree(const TreeLattice &lat, const LatticeOut &out, int32_t root, int rows, double cut) {
  struct Node {
    int e, k, parent_node, depth;  // parent_node: index into nodes (-1 = root)
    int32_t tok;
    double lp;
  };
  const size_t E = lat.exps.size();
  if (out.ids.size() != E * TreeLattice::kTop || out.x.size() != E * TreeLattice::kTop || out.lse.size() != E) throw std::invalid_argument("build_tree: lattice output size");
  std::vector<Node> nodes;
  std::vector<int> node_of(E * TreeLattice::kTop, -1);  // candidate (e, k) -> node index
  for (size_t e = 0; e < E; ++e) {
    const TreeLattice::Exp &x = lat.exps[e];
    const int pn = x.pe < 0 ? -1 : node_of[static_cast<size_t>(x.pe) * TreeLattice::kTop + static_cast<size_t>(x.pk)];
    if (x.pe >= 0 && pn < 0) continue;  // the parent candidate was invalid
    const double plp = pn < 0 ? 0.0 : nodes[static_cast<size_t>(pn)].lp;
    const float lse = out.lse[e];
    for (int k = 0; k < TreeLattice::kTop; ++k) {
      const int32_t id = out.ids[e * TreeLattice::kTop + static_cast<size_t>(k)];
      const float v = out.x[e * TreeLattice::kTop + static_cast<size_t>(k)];
      if (id < 0) continue;
      double lp = std::isfinite(v) && std::isfinite(lse) ? static_cast<double>(v) - static_cast<double>(lse) : (k == 0 ? 0.0 : -INFINITY);
      if (lp > 0.0) lp = 0.0;
      if (!std::isfinite(lp)) continue;
      node_of[e * TreeLattice::kTop + static_cast<size_t>(k)] = static_cast<int>(nodes.size());
      nodes.push_back({static_cast<int>(e), k, pn, x.level + 1, id, plp + lp});
    }
  }
  std::vector<int> order(nodes.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    const Node &A = nodes[static_cast<size_t>(a)], &B = nodes[static_cast<size_t>(b)];
    if (A.lp != B.lp) return A.lp > B.lp;
    return A.depth < B.depth;
  });
  std::vector<char> in(nodes.size(), 0);
  int taken = 0;
  for (int i : order) {
    if (taken >= rows - 1) break;
    const Node &nd = nodes[static_cast<size_t>(i)];
    if (cut > 0.0 && std::exp(nd.lp) < cut) break;
    if (nd.parent_node >= 0 && !in[static_cast<size_t>(nd.parent_node)]) continue;
    in[static_cast<size_t>(i)] = 1;
    ++taken;
  }
  // preorder: children of a node sorted by their own rank (k = probability order within the expansion)
  TreeDraft t;
  t.tok.push_back(root);
  t.par.push_back(-1);
  t.logp.push_back(0.0);
  auto kids = [&](int pn) {
    std::vector<int> k;
    for (size_t i = 0; i < nodes.size(); ++i)
      if (in[i] && nodes[i].parent_node == pn) k.push_back(static_cast<int>(i));
    std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return nodes[static_cast<size_t>(a)].k < nodes[static_cast<size_t>(b)].k; });
    return k;
  };
  std::vector<int> stack_node{-1}, stack_row{0};  // explicit DFS (depth <= 5): a node's subtree right after it, the best child first
  std::vector<std::vector<int>> pending{kids(-1)};
  while (!pending.empty()) {
    if (pending.back().empty()) {
      pending.pop_back();
      stack_node.pop_back();
      stack_row.pop_back();
      continue;
    }
    const int c = pending.back().front();
    pending.back().erase(pending.back().begin());
    const Node &nd = nodes[static_cast<size_t>(c)];
    const int row = static_cast<int>(t.tok.size());
    t.tok.push_back(nd.tok);
    t.par.push_back(stack_row.back());
    t.logp.push_back(nd.lp);
    stack_node.push_back(c);
    stack_row.push_back(row);
    pending.push_back(kids(c));
  }
  return t;
}

// c796: path probabilities of every admissible lattice node, best first (the cost-aware tree size picks how many of them to keep; build_tree keeps the same set).
inline std::vector<double> tree_node_probs(const TreeLattice &lat, const LatticeOut &out) {
  const TreeDraft all = build_tree(lat, out, 0, 1 + static_cast<int>(lat.exps.size()) * TreeLattice::kTop, 0.0);
  std::vector<double> p;
  for (size_t r = 1; r < all.logp.size(); ++r) p.push_back(std::exp(all.logp[r]));
  std::sort(p.begin(), p.end(), [](double a, double b) { return a > b; });
  return p;
}

// c796 round 3: cumulative path probability of the lattice's top-1 chain (a1, a1a2, ..) up to k drafts (same walk as lattice_chain).
inline std::vector<double> lattice_chain_probs(const TreeLattice &lat, const LatticeOut &out, int k) {
  std::vector<double> p;
  double lp = 0.0;
  int e = 0;
  while (static_cast<int>(p.size()) < k && e >= 0 && e < static_cast<int>(lat.exps.size())) {
    const size_t i = static_cast<size_t>(e) * TreeLattice::kTop;
    const float x = out.x[i], lse = out.lse[static_cast<size_t>(e)];
    if (out.ids[i] < 0 || !std::isfinite(x) || !std::isfinite(lse)) break;
    lp += std::min(0.0, static_cast<double>(x) - static_cast<double>(lse));
    p.push_back(std::exp(lp));
    int next = -1;
    for (size_t j = 0; j < lat.exps.size(); ++j)
      if (lat.exps[j].pe == e && lat.exps[j].pk == 0) next = static_cast<int>(j);
    e = next;
  }
  return p;
}

// The rows of the path that the reference continuation ref[0..) (the tokens after the root) follows: path[0] = 0.
inline std::vector<int> tree_match(const TreeDraft &t, const int32_t *ref, int ref_n) {
  std::vector<int> path{0};
  for (int j = 0, d = 0; d < ref_n;) {
    int c = -1;
    for (int x = j + 1; x < t.n() && c < 0; ++x)
      if (t.par[static_cast<size_t>(x)] == j && t.tok[static_cast<size_t>(x)] == ref[d]) c = x;
    if (c < 0) break;
    path.push_back(c);
    j = c;
    ++d;
  }
  return path;
}

// The lattice's own top-1 chain (a1, a2, ..) up to `k` drafts: the single-chain draft of the same drafter call (for paired stats).
inline std::vector<int32_t> lattice_chain(const TreeLattice &lat, const LatticeOut &out, int k) {
  std::vector<int32_t> c;
  int e = 0;
  while (static_cast<int>(c.size()) < k && e >= 0 && e < static_cast<int>(lat.exps.size())) {
    c.push_back(out.ids[static_cast<size_t>(e) * TreeLattice::kTop]);
    int next = -1;
    for (size_t i = 0; i < lat.exps.size(); ++i)
      if (lat.exps[i].pe == e && lat.exps[i].pk == 0) next = static_cast<int>(i);
    e = next;
  }
  return c;
}

}  // namespace c673
