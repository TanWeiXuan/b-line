// c680: speculative-decode loop (draft -> verify -> accept -> rollback -> append) as a callback header.
// Host-only C++20. Port of the c555 loop (REF_m3_device.cpp ~1127-1235). Rewritten by the lead after the Qwen draft failed 4 of 9
// of its own checks; the stop-id rule matches the plain server loop (the stop id IS emitted, then the run ends).
// Needs ds41_1214_core.hpp (sample_next_token, spec_accept).
#pragma once
#include "ds41_1214_core.hpp"
#include "ds41_draft_policy.hpp"
#include "ds41_tree.hpp"
#include "../../src/arch/ds41/tree_plan.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace c673 {

struct SpecResult {
  std::vector<int32_t> ids;  // every emitted token, first_token first (a stop id is the last one when finish == "eos")
  int passes = 0, drafted = 0, accepted = 0, nonfinite = 0, lookup_passes = 0;
  // c760: per verify-window size n (rows = drafts + 1, 0..16): rounds, accepted drafts, verify wall seconds; and the same for lookup rounds
  static constexpr int kRows = 17;
  int rounds_n[kRows] = {}, acc_n[kRows] = {}, lk_rounds_n[kRows] = {}, lk_acc_n[kRows] = {};
  double verify_s_n[kRows] = {}, lk_verify_s_n[kRows] = {};
  double mean_tokens_per_pass = 0.0;
  std::string finish;  // "eos" | "length"
  // c774 draft trees: verified tree rounds, their rows, accepted drafts, rounds whose path left the top-1 chain, per tree size n the rounds /
  // accepted / verify seconds; oracle rounds (tree_ref): what the tree WOULD accept and what the lattice's own top-1 chain of n - 1 drafts would
  int tree_rounds = 0, tree_rows = 0, tree_acc = 0, tree_branch = 0, tree_chain_rounds = 0;
  int tr_rounds_n[kRows] = {}, tr_acc_n[kRows] = {};
  double tr_verify_s_n[kRows] = {}, tree_draft_s = 0.0;
  int oracle_rounds = 0, oracle_tree_acc = 0, oracle_chain_acc = 0, oracle_rows = 0;
};

// Ops: std::vector<float> verify(const int32_t *toks, int n)  n rows at positions p.., ALL n x V logits
//      void draft(int64_t p, int bonus, int k, int32_t *out)   = Forward::mtp_draft (p = position of the last fed token, bonus = last emitted)
//      void rollback(int keep, int64_t new_pos)                = every stage's rollback(st, keep) + hs.truncate(new_pos) (undo all but the first `keep` rows; new_pos = tokens in the KV afterwards)
//      void append(int r0, int m, int64_t pos_first)           = mtp_append of the kept rows
//      size_t vocab()
// first_token: sampled from the prefill logits (not yet fed). pos = tokens already in the KV (prompt length). max_new counts first_token.
template <class Ops>
SpecResult spec_decode(Ops &ops, int32_t first_token, int64_t pos, int max_new, int k, double temperature, double top_p,
                       std::mt19937_64 &rng, const std::vector<int32_t> &stop_ids, int top_k = 0) {
  SpecResult r;
  auto is_stop = [&](int32_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
  // c810: sampled requests whose draws the cards make (Gumbel-max pick: full-vocab T > 0): the cards return the DRAWN token of every verify row (the draw of output position q depends on (key, q) only),
  // so a draft is accepted iff it equals that draw, exactly the greedy rule, and the output has the target's distribution whatever the drafts are (chains, lookup, trees).
  bool gk = false;
  if constexpr (requires(Ops &o) { o.gumbel_on(); }) gk = temperature > 0.0 && ops.gumbel_on();
  const bool cards_pick = temperature <= 0.0 || gk;
  r.ids.push_back(first_token);
  if (max_new <= 1 || is_stop(first_token)) {
    r.finish = is_stop(first_token) ? "eos" : "length";
    return r;
  }
  if (k < 0) k = 0;
  int64_t p = pos;  // position of r.ids.back() (the next row 0)
  const size_t V = ops.vocab();
  while (static_cast<int>(r.ids.size()) < max_new) {
    if constexpr (requires(Ops &o, const std::vector<int32_t> &v) { o.stream_ids(v); }) ops.stream_ids(r.ids);  // c810: hand the tokens of the finished round to the stream NOW (before, a spec request streamed nothing until it was done: first token = whole reply)
    const int budget = max_new - static_cast<int>(r.ids.size());
    DraftPolicy *pol = nullptr;
    if constexpr (requires(Ops &o) { o.policy(); }) pol = ops.policy();
    bool tauto = false;  // c796 XEN_DS41_TREE_AUTO: the policy sizes a draft tree every round (and decides lookup vs tree on the same tokens-per-ms scale)
    if constexpr (requires(Ops &o) { o.tree_auto(); }) tauto = ops.tree_auto() && pol != nullptr;
    int kk = std::min(k, budget - 1);  // a pass emits at most kk + 1 tokens
    if (pol && !tauto) kk = pol->choose_k(budget - 1);  // c760: the adaptive depth (0 = no draft this round)
    bool used_lookup = false;
    const auto t_round = std::chrono::steady_clock::now();
    std::vector<int32_t> rows(1, r.ids.back()), drafts;
    int kd = kk;  // drafts of this pass (c749: a prompt-lookup draft may be longer than k)
    if constexpr (requires(Ops &o, const std::vector<int32_t> &h, int m, int32_t *d) { o.lookup(h, m, d); }) {
      // c749: prompt lookup (idea from mw00/project-maya, own code): copy the span that followed the last earlier occurrence of the current suffix; no model cost.
      // Used only when it finds >= 2 tokens; otherwise the DSpark drafter below. Every draft is verified, so the output is the plain decode's.
      const int cap = std::min(ops.lookup_cap(), budget - 1);
      if (ops.lookup_on() && cap >= 2) {
        std::vector<int32_t> d(static_cast<size_t>(cap), 0);
        const int got = ops.lookup(r.ids, cap, d.data());
        int use = got;
        if (tauto) use = pol->choose_lookup_rate(got, budget - 1, pol->tree_rate_ref());  // c796
        else if (pol) use = pol->choose_lookup(got, budget - 1, kk);  // c760: the span length that wins per millisecond, or 0 = the DSpark draft is expected to do better
        if (use >= 2) {
          drafts.assign(d.begin(), d.begin() + use);
          kd = use;
          used_lookup = true;
          ++r.lookup_passes;
        }
      }
    }
    if constexpr (requires(Ops &o) { o.force_kd(); }) {  // c760 bisect: every round verifies exactly this many drafts (the DSpark drafts, padded with a repeat of the last token): output must still equal plain
      const int fk = ops.force_kd();
      if (fk > 0 && !used_lookup) {
        kd = std::min(fk, budget - 1);
        drafts.clear();
      }
    }
    double draft_ms = 0.0;
    int tree_n = 0;  // c796: rows of this round's auto-sized tree (0 = no tree this round)
    double tree_pred_v = 0.0, tree_draft_ms = 0.0;
    const auto t_d0 = std::chrono::steady_clock::now();
    // c774: a draft TREE (greedy, no adaptive policy, no lookup span this round): best-first over the DSpark lattice, rows <= tree_rows()
    if constexpr (requires(Ops &o, int64_t pp, int b, int rr, int dd, double c, std::vector<int32_t> *lc) { o.tree_rows(); o.draft_tree(pp, b, rr, dd, c, lc); }) {
      const int trows = ops.tree_rows();
      if (trows >= 2 && cards_pick && (!pol || tauto) && !used_lookup && budget >= 2) {
        const int depth = std::min({5, budget - 1, trows - 1});
        std::vector<int32_t> lchain;
        const auto tt0 = std::chrono::steady_clock::now();
        TreeDraft t = ops.draft_tree(p - 1, r.ids.back(), trows, depth, ops.tree_cut(), &lchain);
        const double tdraft = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
        r.tree_draft_s += tdraft / 1000.0;
        if (tauto) {
          if constexpr (requires(Ops &o) { o.tree_pred(); }) tree_pred_v = ops.tree_pred();
          tree_n = t.n();
          tree_draft_ms = tdraft;
        }
        const std::vector<int32_t> *ref = nullptr;
        if constexpr (requires(Ops &o) { o.tree_ref(); }) ref = ops.tree_ref();
        if (ref) {  // oracle: the path the reference output follows, verified as a chain (exact tree acceptance at the real round boundaries)
          const int64_t at = static_cast<int64_t>(r.ids.size());  // ref[at] = the token after the root
          const int ref_n = static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(ref->size()) - at));
          const std::vector<int> path = tree_match(t, ref->data() + std::min<int64_t>(at, static_cast<int64_t>(ref->size())), ref_n);
          int lc = 0;
          while (lc < static_cast<int>(lchain.size()) && lc < trows - 1 && lc < ref_n && lchain[static_cast<size_t>(lc)] == (*ref)[static_cast<size_t>(at + lc)]) ++lc;
          ++r.oracle_rounds;
          r.oracle_rows += t.n();
          r.oracle_tree_acc += static_cast<int>(path.size()) - 1;
          r.oracle_chain_acc += lc;
          for (size_t i = 1; i < path.size(); ++i) drafts.push_back(t.tok[static_cast<size_t>(path[i])]);
          kd = static_cast<int>(drafts.size());
          draft_ms = tdraft;
        } else if (t.chain_rows() == t.n()) {  // the best set is a chain: the chain verify (no tree bookkeeping)
          drafts.assign(t.tok.begin() + 1, t.tok.end());
          kd = static_cast<int>(drafts.size());
          draft_ms = tdraft;
          ++r.tree_chain_rounds;
        } else if constexpr (requires(Ops &o, const TreeDraft &td, std::vector<int32_t> &v, std::vector<int> &nf, const std::vector<int> &ph, int kp, int64_t np) {
                               o.verify_tree(td, v, nf); o.rollback_tree(td, ph, kp, np); }) {
          const auto tv0 = std::chrono::steady_clock::now();
          std::vector<int32_t> picks;
          std::vector<int> nfr;
          if constexpr (requires(Ops &o) { o.set_pick_base(int64_t{}); }) ops.set_pick_base(static_cast<int64_t>(r.ids.size()));  // c810: row i draws output position size + depth(i)
          ops.verify_tree(t, picks, nfr);
          if (static_cast<int>(picks.size()) != t.n() || static_cast<int>(nfr.size()) != t.n()) throw std::runtime_error("spec_decode: verify_tree returned " + std::to_string(picks.size()) + " picks");
          const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
          const xenithium::arch::ds41::TreeLayout lay = xenithium::arch::ds41::tree_layout(t.par.data(), t.n());
          const std::vector<int> path = xenithium::arch::ds41::tree_walk(lay, t.tok.data(), picks.data());
          int emitted = 0;
          bool stop = false;
          for (size_t i = 0; i < path.size(); ++i) {
            const int32_t tok = picks[static_cast<size_t>(path[i])];
            r.nonfinite += nfr[static_cast<size_t>(path[i])];
            r.ids.push_back(tok);
            ++emitted;
            if (is_stop(tok)) {
              stop = true;
              break;
            }
          }
          const int accepted = static_cast<int>(path.size()) - 1;
          const int kept = 1 + std::min(emitted, accepted);
          ops.rollback_tree(t, path, kept, p + kept);
          ops.append(0, kept, p);
          p += kept;
          ++r.passes;
          r.drafted += t.n() - 1;
          r.accepted += accepted;
          ++r.tree_rounds;
          r.tree_rows += t.n();
          r.tree_acc += accepted;
          for (int d = 1; d < static_cast<int>(path.size()); ++d)
            if (path[static_cast<size_t>(d)] != d) {
              ++r.tree_branch;
              break;
            }
          if (tauto) {  // c796
            const double round_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_round).count();
            pol->observe_tree(t.n(), accepted, tree_pred_v, verify_ms, tree_draft_ms, std::max(0.0, round_ms - verify_ms - tree_draft_ms));
          }
          const int nr = std::min(t.n(), SpecResult::kRows - 1);
          r.tr_rounds_n[nr] += 1;
          r.tr_acc_n[nr] += accepted;
          r.tr_verify_s_n[nr] += verify_ms / 1000.0;
          if (stop) {
            r.finish = "eos";
            break;
          }
          continue;
        }
      }
    }
    if (kd > 0 && drafts.empty()) {
      drafts.assign(static_cast<size_t>(kd), 0);
      int forced_pad_from = kd;
      if constexpr (requires(Ops &o) { o.force_kd(); }) if (ops.force_kd() > 0) forced_pad_from = std::min(kd, 5);  // c760 bisect: a drafter block yields <= 5, the rest is padding
      ops.draft(p - 1, r.ids.back(), forced_pad_from, drafts.data());  // reference: mtp_draft(w, P - 1, em.back(), k, d)
      for (int i = forced_pad_from; i < kd; ++i) drafts[static_cast<size_t>(i)] = (i % 2) ? r.ids.back() : drafts[0];
      draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
    }
    const auto t_v0 = std::chrono::steady_clock::now();
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    const int n = static_cast<int>(rows.size());
    SpecAccept a;
    bool picked = false;
    if constexpr (requires(Ops &o, const int32_t *t, int m, std::vector<int32_t> &v, std::vector<int> &nf) { o.verify_pick(t, m, v, nf); }) {
      if (cards_pick && ops.pick_on()) {  // c749: greedy (c810: or the cards' own draw): the cards return only the arg-max token of each row (Qwen's greedy_pick); same rule as spec_accept
        std::vector<int32_t> tk;
        std::vector<int> nfr;  // non-finite logits per row; like spec_accept only the rows it looks at (0 .. the first mismatch) are counted
        if constexpr (requires(Ops &o) { o.set_pick_base(int64_t{}); }) ops.set_pick_base(static_cast<int64_t>(r.ids.size()));  // c810: row j draws output position size + j
        ops.verify_pick(rows.data(), n, tk, nfr);
        if (static_cast<int>(tk.size()) != n || static_cast<int>(nfr.size()) != n) throw std::runtime_error("spec_decode: verify_pick returned " + std::to_string(tk.size()) + " ids");
        for (int j = 0; j <= kd; ++j) {
          a.nonfinite += nfr[static_cast<size_t>(j)];
          a.tokens.push_back(tk[static_cast<size_t>(j)]);
          if (j < kd) {
            if (tk[static_cast<size_t>(j)] != drafts[static_cast<size_t>(j)]) break;
            ++a.accepted;
          }
        }
        picked = true;
      }
    }
    if (!picked) {
      const std::vector<float> lg = ops.verify(rows.data(), n);
      if (lg.size() != static_cast<size_t>(n) * V) throw std::runtime_error("spec_decode: verify returned " + std::to_string(lg.size()) + " floats");
      a = spec_accept(lg, n, V, kd > 0 ? drafts.data() : nullptr, temperature, top_p, rng, top_k);
    }
    const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
    r.nonfinite += a.nonfinite;
    int emitted = 0;
    bool stop = false;
    for (int32_t t : a.tokens) {
      r.ids.push_back(t);
      ++emitted;
      if (is_stop(t)) {
        stop = true;
        break;
      }
    }
    // rows kept = row 0 (the re-fed token) + the rows of the emitted tokens that were drafts (token i < accepted has row i + 1)
    const int kept = 1 + std::min(emitted, a.accepted);
    if (kept < n) ops.rollback(kept, p + kept);
    ops.append(0, kept, p);
    p += kept;
    ++r.passes;
    r.drafted += kd;
    r.accepted += a.accepted;
    {
      const int nr = std::min(kd + 1, SpecResult::kRows - 1);
      (used_lookup ? r.lk_rounds_n : r.rounds_n)[nr] += 1;
      (used_lookup ? r.lk_acc_n : r.acc_n)[nr] += a.accepted;
      (used_lookup ? r.lk_verify_s_n : r.verify_s_n)[nr] += verify_ms / 1000.0;
    }
    if (pol && tauto && tree_n > 0) {  // c796: a chain-shaped auto tree, verified as a chain
      const double other_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_round).count() - verify_ms - draft_ms;
      pol->observe_tree(tree_n, a.accepted, tree_pred_v, verify_ms, draft_ms, std::max(0.0, other_ms));
    } else if (pol) {
      const double other_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_round).count() - verify_ms - draft_ms;
      const int calls = (used_lookup || kd == 0) ? 0 : (kd + pol->cfg().chunk - 1) / pol->cfg().chunk;
      pol->observe(used_lookup, kd, a.accepted, verify_ms, draft_ms, calls, std::max(0.0, other_ms));
    }
    if (stop) {
      r.finish = "eos";
      break;
    }
  }
  if (r.finish.empty()) r.finish = "length";
  r.mean_tokens_per_pass = r.passes ? static_cast<double>(r.ids.size() - 1) / r.passes : 0.0;
  return r;
}

}  // namespace c673
