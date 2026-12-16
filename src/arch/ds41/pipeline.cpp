// Xenithium · ds41 runtime: pipeline layout, schedule and --plan. See pipeline.hpp. Host only.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "pipeline.hpp"
#include "engram_flow.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "expert_pool.hpp"
#include "cand_flow.hpp"
#include "idx_fast.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/model/dtype.hpp"

namespace xenithium::arch::ds41 {

namespace d = xenithium::arch::deepseek41;
namespace cand = xenithium::ds41::cand;
namespace ifast = xenithium::ds41::idx_fast;

namespace {
[[noreturn]] void fail(const std::string &w) { throw std::runtime_error("ds41 pipeline: " + w); }
}  // namespace

// ---- split -----------------------------------------------------------------------------------------------------------------------------
std::vector<int> split_by_cost(const std::vector<double> &cost, int stages) {
  const int n = static_cast<int>(cost.size());
  if (stages < 1 || n < stages) fail("cannot split " + std::to_string(n) + " layers over " + std::to_string(stages) + " stages");
  std::vector<double> pre(static_cast<size_t>(n) + 1, 0.0);
  for (int i = 0; i < n; ++i) {
    if (!(cost[static_cast<size_t>(i)] > 0)) fail("layer cost must be positive");
    pre[static_cast<size_t>(i) + 1] = pre[static_cast<size_t>(i)] + cost[static_cast<size_t>(i)];
  }
  struct Best {
    bool ok = false;
    double mx = 0, sq = 0;
    std::vector<int> sizes;
  };
  auto better = [](const Best &a, const Best &b) {  // a better than b
    if (!b.ok) return true;
    if (std::fabs(a.mx - b.mx) > 1e-9 * std::max(1.0, b.mx)) return a.mx < b.mx;
    if (std::fabs(a.sq - b.sq) > 1e-9 * std::max(1.0, b.sq)) return a.sq < b.sq;
    return a.sizes > b.sizes;  // lexicographically larger first stages
  };
  std::vector<std::vector<Best>> dp(static_cast<size_t>(stages) + 1, std::vector<Best>(static_cast<size_t>(n) + 1));
  dp[0][0].ok = true;
  for (int k = 1; k <= stages; ++k)
    for (int j = k; j <= n; ++j)
      for (int i = k - 1; i < j; ++i) {
        const Best &p = dp[static_cast<size_t>(k) - 1][static_cast<size_t>(i)];
        if (!p.ok) continue;
        const double c = pre[static_cast<size_t>(j)] - pre[static_cast<size_t>(i)];
        Best b;
        b.ok = true;
        b.mx = std::max(p.mx, c);
        b.sq = p.sq + c * c;
        b.sizes = p.sizes;
        b.sizes.push_back(j - i);
        if (better(b, dp[static_cast<size_t>(k)][static_cast<size_t>(j)])) dp[static_cast<size_t>(k)][static_cast<size_t>(j)] = std::move(b);
      }
  const Best &r = dp[static_cast<size_t>(stages)][static_cast<size_t>(n)];
  std::vector<int> first;
  int at = 0;
  for (int s : r.sizes) {
    first.push_back(at);
    at += s;
  }
  return first;
}

// ---- stage plan ------------------------------------------------------------------------------------------------------------------------
int StagePlan::stage_of(int layer) const {
  for (const StageSpec &s : stages)
    if (layer >= s.first && layer < s.last) return s.id;
  fail("layer " + std::to_string(layer) + " is in no stage");
}

StagePlan plan_stages(int n_layers, const std::vector<int> &kv_from, const PipeOptions &o) {
  if (static_cast<int>(kv_from.size()) != n_layers) fail("kv_from needs one entry per layer");
  if (o.tp < 1) fail("tp < 1");
  std::vector<int> first = o.first_layers;
  if (first.empty()) {
    std::vector<double> cost = o.layer_cost;
    if (cost.empty()) cost.assign(static_cast<size_t>(n_layers), 1.0);
    if (static_cast<int>(cost.size()) != n_layers) fail("layer_cost needs one entry per layer");
    first = split_by_cost(cost, o.stages);
  } else {
    if (static_cast<int>(first.size()) != o.stages || first[0] != 0) fail("first_layers: one entry per stage, the first is 0");
    for (size_t i = 1; i < first.size(); ++i)
      if (first[i] <= first[i - 1] || first[i] >= n_layers) fail("first_layers must increase and stay below the layer count");
  }
  StagePlan p;
  p.tp = o.tp;
  for (int s = 0; s < o.stages; ++s) {
    StageSpec st;
    st.id = s;
    st.first = first[static_cast<size_t>(s)];
    st.last = s + 1 < o.stages ? first[static_cast<size_t>(s) + 1] : n_layers;
    for (int l = st.first; l < st.last; ++l) st.layers.push_back(l);
    for (int r = 0; r < o.tp; ++r) st.cards.push_back(s * o.tp + r);
    st.has_embed = s == 0;
    st.has_head = s == o.stages - 1;
    p.stages.push_back(st);
  }
  for (StageSpec &st : p.stages) {
    std::set<int> rep;
    for (int l : st.layers) {
      const int src = kv_from[static_cast<size_t>(l)];
      if (src < 0) continue;
      if (src >= n_layers) fail("kv_from outside the layers");
      if (src == l) {
        st.kv_owned.push_back(l);
        continue;
      }
      const int os = p.stage_of(src);
      if (os > st.id) fail("layer " + std::to_string(l) + " reads the cache of layer " + std::to_string(src) + " on a LATER stage");
      if (os < st.id) rep.insert(src);
      else if (std::find(st.kv_owned.begin(), st.kv_owned.end(), src) == st.kv_owned.end() && kv_from[static_cast<size_t>(src)] != src) fail("source layer " + std::to_string(src) + " does not own its cache");
    }
    st.kv_replica.assign(rep.begin(), rep.end());
  }
  p.carry.resize(static_cast<size_t>(o.stages > 0 ? o.stages - 1 : 0));
  for (int b = 0; b + 1 < o.stages; ++b) {
    std::set<int> c;
    for (int t = b + 1; t < o.stages; ++t)
      for (int src : p.stages[static_cast<size_t>(t)].kv_replica)
        if (p.stage_of(src) <= b) c.insert(src);
    p.carry[static_cast<size_t>(b)].assign(c.begin(), c.end());
  }
  return p;
}

StagePlan plan_stages(const d::Config &c, const PipeOptions &o) {
  const auto roles = d::role_table(c);
  std::vector<int> from;
  for (int l = 0; l < c.layers; ++l) from.push_back(roles[static_cast<size_t>(l)].kv_from);
  StagePlan p = plan_stages(c.layers, from, o);
  for (StageSpec &st : p.stages)
    for (int l : st.layers)
      if (c.has_engram(l)) st.engram.push_back(l);
  return p;
}

std::string StagePlan::text() const {
  std::string s;
  char b[256];
  for (const StageSpec &st : stages) {
    std::snprintf(b, sizeof b, "  stage %d: layers %d-%d (%zu), cards", st.id, st.first, st.last - 1, st.layers.size());
    s += b;
    for (int c : st.cards) s += " " + std::to_string(c);
    s += "; kv owned";
    for (int k : st.kv_owned) s += " " + std::to_string(k);
    s += st.kv_owned.empty() ? " -" : "";
    s += "; kv replica";
    for (int k : st.kv_replica) s += " " + std::to_string(k);
    s += st.kv_replica.empty() ? " -" : "";
    if (!st.engram.empty()) {
      s += "; engram";
      for (int k : st.engram) s += " " + std::to_string(k);
    }
    if (st.has_embed) s += "; embed (host)";
    if (st.has_head) s += "; head";
    s += "\n";
  }
  for (size_t b = 0; b < carry.size(); ++b) {
    s += "  border " + std::to_string(b) + "->" + std::to_string(b + 1) + ": hidden state via host buffer; kv rows carried:";
    for (int k : carry[b]) s += " " + std::to_string(k);
    s += carry[b].empty() ? " none" : "";
    s += "\n";
  }
  return s;
}

// ---- schedule --------------------------------------------------------------------------------------------------------------------------
std::vector<SchedItem> make_schedule(int stages, int micros) {
  std::vector<SchedItem> v;
  for (int t = 0; t < schedule_ticks(stages, micros); ++t)
    for (int s = 0; s < stages; ++s) {
      const int m = t - s;
      if (m >= 0 && m < micros) v.push_back({t, s, m});
    }
  return v;
}
int schedule_ticks(int stages, int micros) { return stages + micros - 1; }

// ---- KV --------------------------------------------------------------------------------------------------------------------------------
int64_t StageKvSpec::bytes_per_slot() const {
  int64_t b = ring_bytes * static_cast<int64_t>(ring_layers.size());
  for (const KvPoolSpec &p : pools) b += p.bytes();
  return b;
}

StageKvSpec make_stage_kv_spec(const d::Config &c, const StageSpec &s, int64_t ctx, d::KvFormat kv) {
  StageKvSpec k;
  k.ring_layers = s.layers;
  k.ring_bytes = static_cast<int64_t>(c.window) * c.head_dim * 2;
  const int64_t row = static_cast<int64_t>(std::ceil(d::kv_row_bytes(c, kv) + d::index_row_bytes(c, kv)));
  auto add = [&](int src, bool owner) {
    const int ratio = c.compress_ratios.at(static_cast<size_t>(src));
    if (ratio < 1) fail("layer " + std::to_string(src) + " has no compressed cache");
    KvPoolSpec p;
    p.layer = src;
    p.owner = owner;
    p.rows = ((ctx + 63) / 64) * (64 / ratio);
    p.row_bytes = row;
    p.state_bytes = owner && ratio > 1 ? static_cast<int64_t>(ratio) * c.head_dim * 4 * 2 : 0;
    k.pools.push_back(p);
  };
  for (int o : s.kv_owned) add(o, true);
  for (int r : s.kv_replica) add(r, false);
  return k;
}

// ---- plan ------------------------------------------------------------------------------------------------------------------------------
PipePlan make_pipe_plan(const d::Config &c, const PipePlanOptions &o) {
  PipePlan P;
  P.o = o;
  P.stages = plan_stages(c, o.pipe);
  const int tp = o.pipe.tp, NS = o.pipe.stages, NC = NS * tp;
  const auto roles = d::role_table(c);
  const ExpertSlot slice = slice_slot(c.hidden, c.moe_inter, tp, o.experts);
  P.slice_bytes = slice.bytes;
  const ExpertSlot fullslot = ExpertSlot::make(c.hidden, c.moe_inter, o.experts);

  auto line = [&](const std::string &what) -> PlanLine & {
    P.lines.push_back({what, std::vector<double>(static_cast<size_t>(NC), 0.0)});
    return P.lines.back();
  };
  P.lines.reserve(8);
  PlanLine &att = line("attention trunk (bf16, TP" + std::to_string(tp) + ")");
  PlanLine &moe = line("shared expert, router, hc, norms (bf16 / f32)");
  PlanLine &head = line("head + final norm (stage " + std::to_string(NS - 1) + " only, rows over its pair)");
  PlanLine &kvl = line(std::string("KV of the stage (") + (o.kv == d::KvFormat::bf16 ? "bf16" : "nvfp4") + ", ctx " + std::to_string(o.ctx) + " x " + std::to_string(o.slots) + ", replicated on the pair)");
  PlanLine &wsp = line("work space (" + std::to_string(o.rows) + " rows per call)");
  PlanLine &rsv = line("free reserve");
  for (const StageSpec &st : P.stages.stages) {
    for (int l : st.layers) {
      const std::string pre = d::layer_prefix(c, l);
      for (const d::TensorSpec &t : d::layer_tensors(c, roles, l)) {
        const std::string rel = t.name.substr(pre.size());
        int64_t n = 1;
        for (int64_t x : t.shape) n *= x;
        const int64_t bytes = trunk_device_bytes(c, t.name, n, static_cast<int>(model::dtype_size(t.dtype)), t.dtype == model::DType::f8_e4m3, t.dtype == model::DType::f8_e8m0);
        if (bytes == 0) continue;
        const TrunkClass k = classify_trunk(rel);
        const double share = k.split == Split::replicate ? static_cast<double>(bytes) : static_cast<double>(bytes) / tp;
        for (int cd : st.cards) (k.attention ? att : moe).gib[static_cast<size_t>(cd)] += share / kGiB;
      }
    }
    const StageKvSpec kvs = make_stage_kv_spec(c, st, o.ctx, o.kv);
    const double ws = static_cast<double>(scratch_total(scratch_layout(c, o.rows, cand::enabled() ? cand::score_stride(index_stride(c, st.layers, o.ctx)) : index_stride(c, st.layers, o.ctx), 4, 5, cand::enabled() ? c.candidate_blocks : 0, xenithium::ds41::engram::enabled(), ifast::enabled()))) / kGiB;
    for (int cd : st.cards) {
      kvl.gib[static_cast<size_t>(cd)] = static_cast<double>(kvs.bytes_per_slot()) * o.slots / kGiB;
      wsp.gib[static_cast<size_t>(cd)] = ws;
      rsv.gib[static_cast<size_t>(cd)] = o.reserve_gib;
      if (st.has_head) head.gib[static_cast<size_t>(cd)] = (static_cast<double>(c.vocab) * c.hidden * 2 / tp + static_cast<double>(c.hidden) * 2) / kGiB;
    }
  }
  P.fixed_gib.assign(static_cast<size_t>(NC), 0.0);
  P.room_gib.assign(static_cast<size_t>(NC), 0.0);
  P.hot_slots.assign(static_cast<size_t>(NC), 0);
  bool ok = true;
  for (int cd = 0; cd < NC; ++cd) {
    for (const PlanLine &l : P.lines) P.fixed_gib[static_cast<size_t>(cd)] += l.gib[static_cast<size_t>(cd)];
    P.room_gib[static_cast<size_t>(cd)] = o.card_gib - P.fixed_gib[static_cast<size_t>(cd)];
    if (P.room_gib[static_cast<size_t>(cd)] < 0) ok = false;
    P.hot_slots[static_cast<size_t>(cd)] = static_cast<int64_t>(std::floor(std::max(0.0, P.room_gib[static_cast<size_t>(cd)]) * kGiB / static_cast<double>(slice.bytes)));
  }
  // per stage: hit rate, misses, bytes
  const double tok_bytes = static_cast<double>(hidden_token_bytes(c));
  double pool_total = 0, expert_bytes = 0, hand_bytes = 0;
  for (const StageSpec &st : P.stages.stages) {
    StageNumbers n;
    n.stage = st.id;
    n.layers = static_cast<int>(st.layers.size());
    n.experts = static_cast<int64_t>(n.layers) * c.n_routed;
    const int64_t slots = P.hot_slots[static_cast<size_t>(st.cards[0])];
    n.hot_experts = std::min(slots, n.experts);
    const int64_t lru = static_cast<int64_t>(std::ceil(static_cast<double>(n.hot_experts) * o.lru_fraction));
    const int64_t pinned = n.hot_experts - lru;
    n.cold_experts = n.experts - pinned;  // the LRU tail experts stay in the pool too
    n.share = n.experts ? static_cast<double>(n.hot_experts) / static_cast<double>(n.experts) : 1.0;
    n.hit = n.share >= 1.0 ? 1.0 : std::pow(n.share, o.hit_exponent);
    n.misses_per_token = static_cast<double>(n.layers) * c.topk * (1.0 - n.hit);
    n.miss_bytes_per_card = n.misses_per_token * static_cast<double>(slice.bytes);
    n.link_ms = n.miss_bytes_per_card / (o.link_gbs * 1e9) * 1e3;
    n.handoff_out_bytes = st.id + 1 < NS ? tok_bytes : 0;
    n.handoff_in_bytes = st.id > 0 ? tok_bytes : 0;
    if (st.id + 1 < NS)
      for (int src : P.stages.carry[static_cast<size_t>(st.id)]) {
        const double rows = 1.0 / c.compress_ratios.at(static_cast<size_t>(src));
        n.carry_bytes += rows * (d::kv_row_bytes(c, o.kv) + d::index_row_bytes(c, o.kv));
      }
    n.pool_gib = static_cast<double>(n.cold_experts) * static_cast<double>(slice.bytes) * tp / kGiB;
    n.kv_gib = kvl.gib[static_cast<size_t>(st.cards[0])];
    pool_total += n.pool_gib;
    expert_bytes += n.miss_bytes_per_card * tp;
    hand_bytes += (n.handoff_out_bytes + n.carry_bytes) * (1 + tp);  // one card writes it out, the next pair's cards read it (tp copies)
    P.st.push_back(n);
  }
  (void)fullslot;
  P.host_pool_gib = pool_total;
  P.host_embed_gib = static_cast<double>(c.vocab) * c.hidden * 2 / kGiB;
  P.host_handoff_gib = static_cast<double>(NS - 1) * o.handoff_packets * o.rows * tok_bytes / kGiB;
  P.host_pinned_gib = P.host_pool_gib + P.host_embed_gib + P.host_handoff_gib;
  P.expert_bytes_total = expert_bytes;
  P.pcie_h2d_per_token = expert_bytes + hand_bytes;
  double ms = 0, worst = 0;
  for (const StageNumbers &n : P.st) {
    ms += n.link_ms;
    worst = std::max(worst, n.link_ms);
  }
  P.ms_1user = ms;
  P.tok_s_1user = ms > 0 ? 1000.0 / ms : 0;
  P.tok_s_aggregate = worst > 0 ? 1000.0 / worst : 0;
  P.tok_s_per_user = o.users > 0 ? P.tok_s_aggregate / o.users : 0;
  P.fits = ok && P.host_pinned_gib <= o.host_gib;
  P.notes.push_back("expert slice on a card = " + std::to_string(slice.bytes) + " bytes (" + expert_fmt_name(o.experts) + ", the layout of an expert of width " + std::to_string(c.moe_inter / tp) + "); the pair holds the same experts, each its half");
  P.notes.push_back("hit = share^" + std::to_string(o.hit_exponent).substr(0, 4) + " is FIT's one-point fit, not measured on this model; link " + std::to_string(static_cast<int>(o.link_gbs)) + " GB/s per x8 link is an assumption (never measured); compute time is NOT in the speed lines");
  P.notes.push_back("pinned host pool = every expert that is not pinned hot on a card (the LRU tail experts stay in the pool); Engram (2 x 95 GiB) is page cache, not counted; MTP not included");
  P.notes.push_back("no peer access: stage hand-off = card -> host buffer -> next pair (40 KiB per token each way); inside a pair only the TP2 partial sums (mailbox)");
  return P;
}

std::string format_pipe_plan(const PipePlan &p) {
  std::string s;
  char b[640];
  const int NC = p.o.pipe.stages * p.o.pipe.tp;
  std::snprintf(b, sizeof b, "PIPELINE plan: %d stages x %d cards (PP%d x TP%d), ctx %lld x %d slot(s), experts %s, card %.1f GiB usable, reserve %.1f GiB\n", p.o.pipe.stages, p.o.pipe.tp,
                p.o.pipe.stages, p.o.pipe.tp, static_cast<long long>(p.o.ctx), p.o.slots, expert_fmt_name(p.o.experts), p.o.card_gib, p.o.reserve_gib);
  s += b;
  s += p.stages.text() + "\n";
  std::snprintf(b, sizeof b, "  %-76s", "VRAM, GiB per card");
  s += b;
  for (int cd = 0; cd < NC; ++cd) {
    std::snprintf(b, sizeof b, " %7s", (std::string("c") + (cd < static_cast<int>(p.o.card_names.size()) ? p.o.card_names[static_cast<size_t>(cd)] : std::to_string(cd))).c_str());
    s += b;
  }
  s += "\n";
  auto row = [&](const std::string &what, const std::vector<double> &v) {
    std::snprintf(b, sizeof b, "  %-76.76s", what.c_str());
    s += b;
    for (double x : v) {
      std::snprintf(b, sizeof b, " %7.2f", x);
      s += b;
    }
    s += "\n";
  };
  for (const PlanLine &l : p.lines) row(l.what, l.gib);
  row("= fixed total", p.fixed_gib);
  row("room left for hot experts", p.room_gib);
  std::snprintf(b, sizeof b, "  %-76s", "expert slice slots on the card");
  s += b;
  for (int64_t x : p.hot_slots) {
    std::snprintf(b, sizeof b, " %7lld", static_cast<long long>(x));
    s += b;
  }
  s += "\n\n  per stage        layers  experts  on cards  share   hit   miss/token  MB/token/card  link ms  pool GiB  KV GiB/card  hand-off KiB (out/in)  carry B\n";
  for (const StageNumbers &n : p.st) {
    std::snprintf(b, sizeof b, "  stage %d         %6d %8lld %9lld %6.1f%% %5.1f%% %11.1f %14.1f %8.2f %9.1f %12.3f %11.1f / %-6.1f %8.0f\n", n.stage, n.layers, static_cast<long long>(n.experts),
                  static_cast<long long>(n.hot_experts), 100 * n.share, 100 * n.hit, n.misses_per_token, n.miss_bytes_per_card / 1e6, n.link_ms, n.pool_gib, n.kv_gib,
                  n.handoff_out_bytes / 1024, n.handoff_in_bytes / 1024, n.carry_bytes);
    s += b;
  }
  std::snprintf(b, sizeof b,
                "\n  host RAM (pinned): cold expert pool %.1f GiB + embedding %.2f GiB + hand-off buffers %.2f GiB = %.1f GiB  (budget %.0f GiB: %s)\n"
                "  PCIe host<->card per token, all cards: %.1f MB (experts %.1f MB, hand-off + carry %.3f MB)\n"
                "  estimate (link only, no compute): 1 user %.1f ms/token = %.1f tok/s; %d users, pipe full: %.1f tok/s total = %.1f per user\n"
                "  verdict: %s\n",
                p.host_pool_gib, p.host_embed_gib, p.host_handoff_gib, p.host_pinned_gib, p.o.host_gib, p.host_pinned_gib <= p.o.host_gib ? "fits" : "TOO BIG", p.pcie_h2d_per_token / 1e6,
                p.expert_bytes_total / 1e6, (p.pcie_h2d_per_token - p.expert_bytes_total) / 1e6, p.ms_1user, p.tok_s_1user, p.o.users, p.tok_s_aggregate, p.tok_s_per_user,
                p.fits ? "FITS" : "DOES NOT FIT as configured");
  s += b;
  for (const std::string &n : p.notes) s += "  note: " + n + "\n";
  return s;
}

}  // namespace xenithium::arch::ds41
