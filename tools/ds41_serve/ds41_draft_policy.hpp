// c760: adaptive draft length for the DSpark spec loop. Host-only C++20, no SYCL.
// Idea (own code; precedent in our Qwen path: c513 history-based depth, c372 calibrated length): each round pick the number of drafts k that maximises
// expected emitted tokens per millisecond,
//     E(k) = 1 + sum_{i=1..k} prod_{j<=i} a_j        (a_j = chance that draft j is accepted given drafts 1..j-1 were)
//     T(k) = draft_ms(k) + verify_ms(k + 1 rows) + other_ms
// a_j comes from decayed counts of recent rounds (with a prior, and extrapolated geometrically for positions never reached); verify_ms(n) is a ridge-regularised
// straight line fit to the measured (rows, ms) of recent rounds, so a cheaper per-row cost (e.g. DPAS trunk kernels) is picked up at run time without a code change.
// A prompt-lookup span competes on the same scale (no draft cost; its own accept rate) and is preferred when it wins.
// The policy never changes WHAT is emitted (every draft is verified by the trunk), only how many rows a round verifies.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace c673 {

class DraftPolicy {
 public:
  struct Cfg {
    int kmax = 8;           // deepest DSpark draft
    int chunk = 5;          // drafts one drafter block yields (deeper = chained blocks, one more drafter call each)
    int lookup_cap = 12;    // longest lookup span
    int max_rows = 13;      // largest verify window a round may use (every limit is checked by the server)
    double decay = 0.97;    // per-round forgetting of the acceptance counts and the cost fit
    double prior_a = 0.6;   // prior chance of a draft being accepted (first position)
    double prior_fall = 0.93;  // prior: each further position is this much less likely
    double prior_w = 3.0;   // pseudo-rounds the prior is worth
    double v0 = 40.0, v1 = 5.0;   // prior verify cost: v0 + v1 * rows (ms)
    double prior_draft_ms = 7.0;  // prior cost of one drafter block
    double prior_other_ms = 1.5;  // rollback + append
    double lk_prior = 0.8;        // prior accept rate of a lookup span per token
  };
  explicit DraftPolicy(const Cfg &c) : c_(c), num_(c.kmax + 2, 0.0), den_(c.kmax + 2, 0.0) {
    for (int j = 1; j <= c.kmax; ++j) {
      num_[static_cast<size_t>(j)] = prior_a(j) * c.prior_w;
      den_[static_cast<size_t>(j)] = c.prior_w;
    }
    draft_ms_ = c.prior_draft_ms;
    other_ms_ = c.prior_other_ms;
    lk_num_ = c.lk_prior * 2.0, lk_den_ = 2.0;
    // ridge prior on the cost line: a pseudo-observation at rows 2 and rows 10 on the prior line
    add_cost(2, c.v0 + 2 * c.v1, 1.0);
    add_cost(10, c.v0 + 10 * c.v1, 1.0);
    prior_weight_ = 1.0;
  }
  const Cfg &cfg() const { return c_; }

  double accept(int j) const { return den_[static_cast<size_t>(j)] > 0 ? num_[static_cast<size_t>(j)] / den_[static_cast<size_t>(j)] : prior_a(j); }
  double lookup_rate() const { return lk_num_ / lk_den_; }
  // fitted verify cost of an n-row window (ms), never below 1 ms
  double verify_ms(int n) const {
    const double det = sw_ * sxx_ - sx_ * sx_;
    double v1 = c_.v1, v0 = c_.v0;
    if (det > 1e-9) {
      v1 = (sw_ * sxy_ - sx_ * sy_) / det;
      v0 = (sy_ - v1 * sx_) / sw_;
    }
    if (v1 < 0.0) v1 = 0.0;  // a window cannot get cheaper with more rows
    return std::max(1.0, v0 + v1 * n);
  }
  double draft_cost(int k) const { return k <= 0 ? 0.0 : std::ceil(static_cast<double>(k) / c_.chunk) * draft_ms_; }
  double expected_tokens(int k) const {
    double e = 1.0, p = 1.0;
    for (int i = 1; i <= k; ++i) {
      p *= accept(std::min(i, c_.kmax));
      e += p;
    }
    return e;
  }
  double rate_dspark(int k) const { return expected_tokens(k) / (draft_cost(k) + verify_ms(k + 1) + other_ms_); }
  double expected_lookup(int m) const {
    double e = 1.0, p = 1.0;
    for (int i = 1; i <= m; ++i) p *= lookup_rate(), e += p;
    return e;
  }
  double rate_lookup(int m) const { return expected_lookup(m) / (verify_ms(m + 1) + other_ms_); }

  // best DSpark depth for this round, 0 .. min(kmax, budget, max_rows - 1); k = 0 means "no draft" (a one-row round)
  int choose_k(int budget) const {
    const int hi = std::min({c_.kmax, budget, c_.max_rows - 1});
    int best = 0;
    double br = rate_dspark(0);
    for (int k = 1; k <= hi; ++k) {
      const double r = rate_dspark(k);
      if (r > br * 1.0005) br = r, best = k;  // ties and noise-level gains keep the shallower draft
    }
    return best;
  }
  // a lookup span of `got` ids was found: the length to use (<= got), or 0 when the DSpark draft of this round is expected to be faster
  int choose_lookup(int got, int budget, int dspark_k) const {
    const int hi = std::min({got, c_.lookup_cap, budget, c_.max_rows - 1});
    if (hi < 2) return 0;
    int best = 0;
    double br = 0.0;
    for (int m = 2; m <= hi; ++m) {
      const double r = rate_lookup(m);
      if (r > br * 1.0005) br = r, best = m;
    }
    return best > 0 && br >= rate_dspark(dspark_k) ? best : 0;
  }

  // ---- c796 XEN_DS41_TREE_AUTO: a draft TREE per round, sized by the cost model ----------------------------------------------------------------
  // The lattice gives every candidate node a path probability p_i (best first). A tree of N rows keeps the N - 1 best nodes, so it is expected to emit
  //     E(N) = 1 + calib * sum_{i < N} p_i      tokens in      T(N) = draft_ms + verify_ms(N) + other_ms      (same cost line as the chain policy)
  // and the round takes the N in [2, max_rows] with the best E / T (ties keep the smaller tree). `calib` = decayed (accepted drafts / predicted drafts) of
  // the request's own tree rounds, so a drafter that is over- or under-confident for this kind of text is corrected within a few rounds. This is the
  // cost-aware tree cut (a fixed `tree_cut` ignores what a row costs). Class by class it behaves like: code / edit / maths (high p) big trees, chat / agent small.
  double tree_calib() const { return std::min(1.6, std::max(0.5, tc_num_ / tc_den_)); }
  double tree_rate_ref() const { return tree_rate_ > 0.0 ? tree_rate_ : rate_dspark(3); }  // tokens per ms of the tree rounds so far (prior: the chain k = 3)
  int choose_tree_rows(const std::vector<double> &p_sorted, int max_rows) const {
    const double c = tree_calib();
    const int hi = std::max(2, std::min(max_rows, static_cast<int>(p_sorted.size()) + 1));
    int best = 2;
    double br = 0.0, s = 0.0;
    for (int n = 2; n <= hi; ++n) {
      s += p_sorted[static_cast<size_t>(n - 2)];
      const double r = (1.0 + c * s) / (draft_ms_ + verify_ms(n) + other_ms_);
      if (r > br * 1.002) br = r, best = n;
    }
    return best;
  }
  // c796 round 3: a confident drafter (maths, code) wants a long PURE chain: the deepest top-1 chain draft whose cumulative path probability is still >= 0.55 (a row that is
  // accepted that often pays for its ~5 ms), as rows = drafts + 1. 0 = no such draft. Used as a floor under choose_tree_rows when the calibration is not poor.
  int chain_rows(const std::vector<double> &chain_p, int max_rows) const {
    if (tree_calib() < 0.85) return 0;
    int d = 0;
    for (size_t i = 0; i < chain_p.size(); ++i)
      if (chain_p[i] >= 0.55) d = static_cast<int>(i) + 1;
    return d >= 2 ? std::min(d + 1, max_rows) : 0;
  }
  double tree_pred(const std::vector<double> &p_sorted, int rows) const {  // predicted accepted drafts of a rows-row tree (uncalibrated)
    double s = 0.0;
    for (int i = 0; i < rows - 1 && i < static_cast<int>(p_sorted.size()); ++i) s += p_sorted[static_cast<size_t>(i)];
    return s;
  }
  // a lookup span of `got` ids: the length to use, or 0 when the tree round is expected to be faster (ref_rate = tree_rate_ref())
  int choose_lookup_rate(int got, int budget, double ref_rate) const {
    // c796 (lookup-aware): a copied span is accepted nearly all-or-nothing, so the model is LINEAR in the span (1 + f * m), f = decayed accepted / drafted tokens of this
    // request's lookup rounds (prior 0.7); the geometric model of the chain policy undervalued long copy spans (edit) and a failing f (maths) sends the round to the tree.
    const int hi = std::min({got, c_.lookup_cap, budget, c_.max_rows - 1});
    int best = 0;
    double br = 0.0;
    const double f = lkf_num_ / lkf_den_;
    for (int m = 2; m <= hi; ++m) {
      const double r = (1.0 + f * m) / (verify_ms(m + 1) + other_ms_);
      if (r > br * 1.0005) br = r, best = m;
    }
    return best > 0 && br >= ref_rate ? best : 0;
  }
  void observe_tree(int rows, int accepted, double predicted, double verify_ms_meas, double draft_ms_meas, double other_ms_meas) {
    const double d = c_.decay;
    for (size_t j = 0; j < num_.size(); ++j) num_[j] *= d, den_[j] *= d;
    lk_num_ *= d, lk_den_ *= d;
    sw_ *= d, sx_ *= d, sy_ *= d, sxx_ *= d, sxy_ *= d;
    tc_num_ = tc_num_ * d + accepted, tc_den_ = tc_den_ * d + predicted;
    add_cost(rows, verify_ms_meas, 1.0);
    if (draft_ms_meas > 0.0) draft_ms_ = 0.9 * draft_ms_ + 0.1 * draft_ms_meas;
    other_ms_ = 0.9 * other_ms_ + 0.1 * other_ms_meas;
    const double ms = std::max(1.0, verify_ms_meas + draft_ms_meas + other_ms_meas);
    tree_rate_ = tree_rate_ > 0.0 ? 0.9 * tree_rate_ + 0.1 * (1.0 + accepted) / ms : (1.0 + accepted) / ms;
  }

  // one finished round: kd drafts verified (rows = kd + 1), `accepted` of them kept, wall times of the pieces
  void observe(bool lookup, int kd, int accepted, double verify_ms_meas, double draft_ms_meas, int draft_calls, double other_ms_meas) {
    const double d = c_.decay;
    for (size_t j = 0; j < num_.size(); ++j) num_[j] *= d, den_[j] *= d;
    lk_num_ *= d, lk_den_ *= d;
    lkf_num_ *= d, lkf_den_ *= d;
    sw_ *= d, sx_ *= d, sy_ *= d, sxx_ *= d, sxy_ *= d;
    const int reached = std::min(kd, accepted + 1);  // positions 1 .. accepted were accepted, accepted + 1 was refused (if it existed)
    if (lookup) {
      lkf_num_ += accepted, lkf_den_ += kd;
      lk_num_ += accepted;
      lk_den_ += reached;
    } else {
      for (int j = 1; j <= reached && j <= c_.kmax; ++j) {
        den_[static_cast<size_t>(j)] += 1.0;
        if (j <= accepted) num_[static_cast<size_t>(j)] += 1.0;
      }
    }
    add_cost(kd + 1, verify_ms_meas, 1.0);
    if (draft_calls > 0) draft_ms_ = 0.9 * draft_ms_ + 0.1 * (draft_ms_meas / draft_calls);
    other_ms_ = 0.9 * other_ms_ + 0.1 * other_ms_meas;
  }

 private:
  double prior_a(int j) const { return c_.prior_a * std::pow(c_.prior_fall, j - 1); }
  void add_cost(int rows, double ms, double w) {
    sw_ += w, sx_ += w * rows, sy_ += w * ms, sxx_ += w * rows * rows, sxy_ += w * rows * ms;
  }
  Cfg c_;
  std::vector<double> num_, den_;
  double lk_num_ = 0, lk_den_ = 1;
  double lkf_num_ = 2.1, lkf_den_ = 3.0;  // c796: accepted / drafted tokens of lookup rounds (prior 0.7, 3 pseudo-tokens)
  double tc_num_ = 2.0, tc_den_ = 2.0, tree_rate_ = 0.0;  // c796: tree calibration (prior: the lattice is right, 2 pseudo-drafts) and the realised tokens per ms of tree rounds
  double sw_ = 0, sx_ = 0, sy_ = 0, sxx_ = 0, sxy_ = 0, prior_weight_ = 0;
  double draft_ms_ = 7.0, other_ms_ = 1.5;
};

}  // namespace c673
