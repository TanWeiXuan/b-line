// Xenithium · ds41 runtime: the per-card VRAM plan. See runtime_plan.hpp. Host only.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <cstdlib>
#include "runtime_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>

#include "cand_flow.hpp"
#include "idx_fast.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/model/dtype.hpp"

namespace xenithium::arch::ds41 {

namespace d = xenithium::arch::deepseek41;
namespace cand = xenithium::ds41::cand;
namespace ifast = xenithium::ds41::idx_fast;

namespace {
bool starts(const std::string &s, const char *p) { return s.rfind(p, 0) == 0; }
bool has(const std::string &s, const char *p) { return s.find(p) != std::string::npos; }
int64_t round_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }
constexpr int64_t kAlign = 256;
}  // namespace

TrunkClass classify_trunk(const std::string &rel) {
  TrunkClass t;
  if (starts(rel, "attn.")) {
    t.attention = true;
    if (has(rel, "attn.wq_b.weight") || has(rel, "attn.wo_a.weight")) t.split = Split::rows;  // heads / o-groups over the cards
    else if (has(rel, "attn.wo_b.weight")) t.split = Split::cols;                                // partial sums, added by the wire
    return t;
  }
  if (has(rel, "shared_experts.w1") || has(rel, "shared_experts.w3")) t.split = Split::rows;      // inter 2304 over every card
  else if (has(rel, "shared_experts.w2")) t.split = Split::cols;
  return t;  // norms, hc_*, gate, bias: replicated on every card
}

int64_t trunk_device_bytes(const d::Config &, const std::string &name, int64_t numel, int dtype_bytes, bool is_fp8, bool is_scale) {
  if (is_scale) return 0;
  auto ends = [&](const char *suf) { const size_t n = std::strlen(suf); return name.size() >= n && name.compare(name.size() - n, n, suf) == 0; };
  if (ends("bias_vl") || ends("hc_attn_scale") || ends("hc_ffn_scale")) return 0;  // image-span bias is not served; hc scales stay on the host (launch arguments)
  const bool norm = ends("norm.weight");
  if (norm && dtype_bytes == 2) return numel * 4;  // bf16 -> f32 on upload
  return numel * (is_fp8 ? 2 : dtype_bytes);
}

int64_t trunk_layer_bytes(const d::Config &c, int layer) {
  const auto roles = d::role_table(c);
  int64_t b = 0;
  for (const d::TensorSpec &t : d::layer_tensors(c, roles, layer)) {
    int64_t n = 1;
    for (int64_t s : t.shape) n *= s;
    b += trunk_device_bytes(c, t.name, n, static_cast<int>(model::dtype_size(t.dtype)), t.dtype == model::DType::f8_e4m3, t.dtype == model::DType::f8_e8m0);
  }
  return b;
}

int64_t expert_device_bytes(const d::Config &c) {
  const int64_t D = c.hidden, I = c.moe_inter;
  const int64_t codes = D * I /*gate|up*/ + I * D / 2 /*down*/;
  const int64_t scales = (D / 128) * (2 * I) * 2 + (I / 128) * D * 2;
  return codes + scales;
}

std::vector<ScratchBuf> scratch_layout(const d::Config &c, int rows, int64_t max_comp_rows, int head_rows, int core_split, int cand_blocks, bool engram, bool idx_fast, const ScratchTp4 *tp4) {
  const int64_t R = rows, D = c.hidden, S = c.hc_mult;
  const int64_t nsplit = 128, mix = c.hc_mix();  // c542: room for XEN_DS41_HC_SPLIT up to 128 (the partials of a row; 20 = the default split)
  const bool tp = tp4 && tp4->ranks > 1;
  const int64_t hgroups = c.heads / 16 / (tp ? tp4->ranks : 1);  // c743: this card's head groups under TP4 (1 of 4)
  const int64_t qdim = c.q_dim() / (tp ? tp4->ranks : 1);
  const bool owner = !tp || tp4->rank == 0 || tp4->idx_shard;  // the indexer scores on rank 0 only (c793: on every rank with XEN_DS41_IDX_SHARD)
  const int64_t IR = !owner ? 1 : ((tp && tp4->idx_tile > 0 && tp4->idx_tile < rows) ? tp4->idx_tile : R);  // token rows of the indexer score / tile buffers
  std::vector<ScratchBuf> v;
  auto add = [&](const char *n, int64_t b) { v.push_back({n, round_up(std::max<int64_t>(b, 1), kAlign)}); };
  add("pos", R * 8);
  add("ids", R * 4);
  add("stream", R * S * D * 2);  // the 4 streams, bf16 (the reference's residual dtype); hc_post writes in place
  add("stream2", tp ? (tp4->hc_norm ? R * S * D * 2 : (tp4->mtp ? std::max<int64_t>(R, kPlanMaxVerifyRows) * D * 2 : 16)) : R * S * D * 2);  // the second stream buffer of the fused mHC path (ds-23 sub-2): hc_post + the next partial is out of place
  add("hc_partial", R * nsplit * (mix + 1) * 4);
  add("hc_counter", R * 4);  // c732 / c738 XEN_DS41_HC_NORM: per-row arrival counter of hc_norm_fused (zero at start, every launch leaves it zero)
  add("coef_attn", R * mix * 4);
  add("coef_ffn", R * mix * 4);
  add("coef_carry", R * mix * 4);  // pre-mix handed to the next layer's attention (identity before layer 0)
  add("y", R * D * 4);             // hc_pre output / sublayer output, fp32
  add("xn", R * D * 2);            // normed sublayer input, bf16
  add("xn_q", R * D * 2);          // the same after the fp8 activation round trip (input of the fp8 linears)
  add("qr", R * c.q_lora * 2);
  add("qr_n", R * c.q_lora * 2);
  add("q", R * std::max<int64_t>(qdim, D) * 2);  // c743: also holds the gathered embedding rows [R][hidden]
  add("kv", R * c.head_dim * 2);
  add("kv_lin", (R + 127) * c.head_dim * 2);  // prefill: the window rows of the whole call (linear), preceded by the up-to-127 window rows of the earlier chunks (c681 chunked prefill)
  add("latent", (R + 1) * c.head_dim * 2);  // compressor pre-rope latents of the groups finished in the call
  add("attn_o", R * qdim * 2);
  add("wo_a_out", R * c.o_groups * c.o_lora * 2);
  add("core_part_o", R * hgroups * core_split * 16 * c.head_dim * 4);
  add("core_part_ml", R * hgroups * core_split * 2 * 16 * 4);
  add("comp_kv", R * c.head_dim * 4);      // compressor projections (fp32)
  add("comp_score", R * c.head_dim * 4);
  add("idx_q", R * c.index_heads * c.index_dim * 2);
  add("idx_w", R * c.index_heads * 2);  // c750: R rows on every card (only the owner writes it today; a kernel that writes R rows can never overrun)  // the weights of the whole call (the tiles index into it)
  add("idx_score", IR * std::max<int64_t>(max_comp_rows, 1) * 4);
  add("idx_ids", R * c.index_topk * 4);
  add("idx_meta", R * 4 * 4);  // visible, nvalid, ncblk, spare
  if (cand_blocks > 0) add("idx_cblk", (owner ? R : 1) * cand_blocks * 4);  // candidate block ids per token (layer 20 -> layers 24 .. 36), only with XEN_DS41_CAND
  if (idx_fast) {  // c509 fast indexer (attn_index_fast.cpp): per-16-row tile maxima, pinned tile maxima, 8-row block keys
    const int64_t mr = std::max<int64_t>(max_comp_rows, 1);
    add("idx_tm", IR * ((mr + 15) / 16) * 4);
    add("idx_bm", IR * ((mr + 15) / 16) * 4);
    add("idx_bk", IR * ((mr + 7) / 8) * 4);
  }
  if (engram) {  // c360: Engram layers 1 and 14 (engram_flow.hpp): embedding [R][24 x 256] bf16 and wkv output [R][(hc + 1) x hidden] bf16
    add("eng_emb", R * (c.engram_max_ngram - 1) * c.engram_heads * c.engram_head_dim * 2);
    add("eng_kv", R * (S + 1) * D * 2);
  }
  add("router_score", R * c.n_routed * 4);
  add("router_idx", R * 8 * 4);
  add("router_w", R * 8 * 4);
  add("moe_act", (tp ? std::min<int64_t>(std::max<int64_t>(R, kPlanMaxVerifyRows), kPlanMaxVerifyRows) : R) * c.topk * c.moe_inter * 4);  // c743 TP4: only the drafter block uses it (5 rows per block); c757: sized for kPlanMaxVerifyRows (16), not 8 (mtp_block_tp4 reads it through the checked Arena::as(name, count), which throws on a miss)
  add("moe_sact", R * c.moe_inter * 4);
  add("moe_y", R * D * 4);
  add("head_x", static_cast<int64_t>(head_rows) * D * 4);
  add("logits", static_cast<int64_t>(head_rows) * c.vocab * 4);
  return v;
}

int idx_tile_env(int rows) {
  const char *e = std::getenv("XEN_DS41_IDX_TILE");
  const int t = (e && e[0]) ? std::atoi(e) : 0;
  return (t > 0 && t < rows) ? t : 0;
}

int64_t scratch_total(const std::vector<ScratchBuf> &v) {
  int64_t t = 0;
  for (const auto &b : v) t += b.bytes;
  return t;
}

int64_t index_stride(const d::Config &c, const std::vector<int> &layers, int64_t ctx) {
  int64_t rows = 1;
  const auto roles = d::role_table(c);
  for (int s : c.kv_sources) {
    // c542: a source the stage owns OR reads (a stage cut inside 20..39 keeps a replica of layer 20 and indexes its rows)
    bool used = std::find(layers.begin(), layers.end(), s) != layers.end();
    for (int l : layers) used = used || roles.at(static_cast<size_t>(l)).kv_from == s;
    if (!used) continue;
    const int r = c.compress_ratios.at(static_cast<size_t>(s));
    rows = std::max<int64_t>(rows, (ctx + r - 1) / r);
  }
  return rows;
}

PlanOptions truncated_plan_options() {
  PlanOptions o;
  o.name = "truncated (layers 0 + 2 + head, 1 card)";
  o.layers = {0, 2};
  o.cards = 1;
  o.attn_cards = 1;
  o.experts = ExpertHome::card;
  o.ctx = 4096;
  o.rows = 2048;
  o.embed_on_card = true;
  return o;
}

PlanOptions full_plan_options(const d::Config &c) {
  PlanOptions o;
  o.name = "full (40 layers, 6 cards: attention TP4, MoE TP6)";
  for (int l = 0; l < c.layers; ++l) o.layers.push_back(l);
  o.cards = 6;
  o.attn_cards = 4;
  o.experts = ExpertHome::card;  // hot by rank on the cards, the rest pinned in host RAM
  o.ctx = 65536;                 // M3: up to 64K
  o.rows = 2048;
  o.embed_on_card = false;       // FIT 3.2: the embedding stays in host RAM, one row per token
  return o;
}

namespace {

double kv_bytes(const d::Config &c, const PlanOptions &o) {
  const int64_t ring = static_cast<int64_t>(c.window) * c.head_dim * 2;
  double b = 0;
  const std::set<int> held(o.layers.begin(), o.layers.end());
  b += static_cast<double>(ring) * static_cast<double>(held.size());
  const double row = d::kv_row_bytes(c, o.kv) + d::index_row_bytes(c, o.kv);
  for (int s : c.kv_sources) {
    if (!held.count(s)) continue;
    const int ratio = c.compress_ratios.at(static_cast<size_t>(s));
    const int64_t pages = (o.ctx + 63) / 64;
    const int64_t rows = pages * (64 / ratio);
    b += static_cast<double>(rows) * row;
    if (ratio > 1) b += static_cast<double>(ratio) * c.head_dim * 4 * 2;  // compressor running state (kv + score, fp32)
  }
  return b * o.slots;
}

}  // namespace

Plan make_plan(const d::Config &c, const PlanOptions &o) {
  if (o.cards < 1 || o.attn_cards < 1 || o.attn_cards > o.cards) throw std::invalid_argument("plan: bad card counts");
  Plan p;
  p.o = o;
  const size_t N = static_cast<size_t>(o.cards);
  p.lines.reserve(16);  // the references below stay valid: no more than 8 lines are added
  auto line = [&](const std::string &what) -> PlanLine & {
    if (p.lines.size() >= p.lines.capacity()) throw std::logic_error("plan: too many lines");
    p.lines.push_back({what, std::vector<double>(N, 0.0)});
    return p.lines.back();
  };
  const auto roles = d::role_table(c);

  // ---- trunk, per class ----
  PlanLine &att = line("attention trunk (bf16" + std::string(o.attn_cards > 1 ? ", TP" + std::to_string(o.attn_cards) : "") + ")");
  PlanLine &moe = line("shared expert, router, hc, norms (bf16 / f32" + std::string(o.cards > 1 ? ", TP" + std::to_string(o.cards) + " / replicated" : "") + ")");
  auto layer_set = o.layers;
  if (o.mtp)
    for (int i = 0; i < c.mtp_layers; ++i) layer_set.push_back(c.layers + i);
  for (int l : layer_set) {
    const std::string pre = d::layer_prefix(c, l);
    for (const d::TensorSpec &t : d::layer_tensors(c, roles, l)) {
      const std::string rel = t.name.substr(pre.size());
      const bool fp8 = t.dtype == model::DType::f8_e4m3, scale = t.dtype == model::DType::f8_e8m0;
      int64_t n = 1;
      for (int64_t s : t.shape) n *= s;
      const int64_t bytes = trunk_device_bytes(c, t.name, n, static_cast<int>(model::dtype_size(t.dtype)), fp8, scale);
      if (bytes == 0) continue;
      const TrunkClass k = classify_trunk(rel);
      PlanLine &dst = k.attention ? att : moe;
      const int span = k.attention ? o.attn_cards : o.cards;
      const double share = k.split == Split::replicate ? static_cast<double>(bytes) : static_cast<double>(bytes) / span;
      for (int cd = 0; cd < span; ++cd) dst.gib[static_cast<size_t>(cd)] += share / kGiB;
    }
  }
  // ---- top: embed, final norm, head ----
  if (o.head) {
    PlanLine &h = line("head (bf16, rows split over the cards)");
    const double hb = static_cast<double>(c.vocab) * c.hidden * 2;
    for (size_t cd = 0; cd < N; ++cd) h.gib[cd] = hb / static_cast<double>(N) / kGiB + static_cast<double>(c.hidden) * 2 / kGiB;
  }
  if (o.embed_on_card) {
    PlanLine &e = line("embedding table (bf16, card 0)");
    e.gib[0] = static_cast<double>(c.vocab) * c.hidden * 2 / kGiB;
  } else {
    char eb[96];
    std::snprintf(eb, sizeof eb, "embedding table stays in host RAM (%.2f GiB), one row per token is copied in", static_cast<double>(c.vocab) * c.hidden * 2 / kGiB);
    p.notes.push_back(eb);
  }
  // ---- KV ----
  {
    PlanLine &k = line(std::string("KV (") + (o.kv == d::KvFormat::bf16 ? "bf16" : "nvfp4") + ", ctx " + std::to_string(o.ctx) + " x " + std::to_string(o.slots) + " slot" +
                       (o.slots > 1 ? "s" : "") + (o.attn_cards > 1 ? ", replicated on the attention cards" : "") + ")");
    const double kb = kv_bytes(c, o) / kGiB;
    for (int cd = 0; cd < o.attn_cards; ++cd) k.gib[static_cast<size_t>(cd)] = kb;
  }
  // ---- work space ----
  {
    PlanLine &w = line("work space (" + std::to_string(o.rows) + " rows per call)");
    const double wb = static_cast<double>(scratch_total(scratch_layout(c, o.rows, cand::enabled() ? cand::score_stride(index_stride(c, o.layers, o.ctx)) : index_stride(c, o.layers, o.ctx), 4, 5, cand::enabled() ? c.candidate_blocks : 0, false, ifast::enabled()))) / kGiB;
    for (size_t cd = 0; cd < N; ++cd) w.gib[cd] = wb;  // every card runs the MoE part; attention cards the rest: same bound, kept simple
  }
  {
    PlanLine &r = line("free reserve");
    for (size_t cd = 0; cd < N; ++cd) r.gib[cd] = o.reserve_gib;
  }
  p.fixed_gib.assign(N, 0.0);
  p.room_gib.assign(N, 0.0);
  bool fixed_ok = true;
  for (size_t cd = 0; cd < N; ++cd) {
    for (const PlanLine &l : p.lines) p.fixed_gib[cd] += l.gib[cd];
    p.room_gib[cd] = o.card_gib - p.fixed_gib[cd];
    if (p.room_gib[cd] < 0) fixed_ok = false;
  }
  // ---- routed experts ----
  p.experts = static_cast<int64_t>(o.layers.size()) * c.n_routed + (o.mtp ? static_cast<int64_t>(c.mtp_layers) * c.dspark_experts : 0);
  p.expert_bytes = expert_device_bytes(c);
  p.experts_total_gib = static_cast<double>(p.experts) * static_cast<double>(p.expert_bytes) / kGiB;
  double room = 0;
  for (double r : p.room_gib) room += std::max(0.0, r);
  if (o.experts == ExpertHome::host) {
    p.experts_on_cards_gib = 0;
    p.experts_host_gib = p.experts_total_gib;
  } else {
    p.experts_on_cards_gib = std::min(p.experts_total_gib, room);
    p.experts_host_gib = p.experts_total_gib - p.experts_on_cards_gib;
  }
  // 1 card: the truncated test wants every expert on the card (nothing is read over PCIe); the full plan accepts a pinned host tail
  p.fits = fixed_ok && (o.cards > 1 || o.experts == ExpertHome::host || p.experts_host_gib < 1e-9);
  p.notes.push_back("expert blob on the card = " + std::to_string(expert_device_bytes(c)) + " bytes (int4 g128 tiles + fp16 scales; qzeros dropped, they are the constant 8)");
  if (o.cards > 1) p.notes.push_back("attention cards 0-" + std::to_string(o.attn_cards - 1) + " hold the whole KV; cards " + std::to_string(o.attn_cards) + "-" + std::to_string(o.cards - 1) + " get the attention result over the wire");
  p.notes.push_back("Engram tables (2 x 95 GiB) are read in place from disk, not counted; MTP is " + std::string(o.mtp ? "included" : "not included"));
  return p;
}

std::string format_plan(const Plan &p) {
  std::string s;
  char b[512];
  const size_t N = static_cast<size_t>(p.o.cards);
  std::snprintf(b, sizeof b, "VRAM plan: %s\n  card = %.1f GiB usable, reserve %.1f GiB, experts %s, weight format v1 (bf16 trunk, int4 g128 experts)\n  layers:", p.o.name.c_str(), p.o.card_gib,
                p.o.reserve_gib, p.o.experts == ExpertHome::card ? "hot on the cards (rest pinned host)" : "all in pinned host RAM");
  s += b;
  if (p.o.layers.size() <= 6) {
    for (int l : p.o.layers) s += " " + std::to_string(l);
  } else {
    s += " 0.." + std::to_string(p.o.layers.back()) + " (" + std::to_string(p.o.layers.size()) + ")";
  }
  s += p.o.head ? " + final norm + head\n\n" : "\n\n";
  std::snprintf(b, sizeof b, "  %-78s", "GiB per card");
  s += b;
  for (size_t cd = 0; cd < N; ++cd) {
    std::snprintf(b, sizeof b, " %7s%zu", "card", cd);
    s += b;
  }
  s += "\n";
  auto row = [&](const std::string &name, const std::vector<double> &v) {
    std::snprintf(b, sizeof b, "  %-78.78s", name.c_str());
    s += b;
    for (double x : v) {
      std::snprintf(b, sizeof b, " %8.2f", x);
      s += b;
    }
    s += "\n";
  };
  for (const PlanLine &l : p.lines) row(l.what, l.gib);
  row("= fixed total", p.fixed_gib);
  row("room left for routed experts", p.room_gib);
  std::snprintf(b, sizeof b, "\n  routed experts: %lld x %.2f MB = %.2f GiB; on cards %.2f GiB, pinned host %.2f GiB (%.0f%% on cards)\n", static_cast<long long>(p.experts),
                static_cast<double>(p.expert_bytes) / 1e6, p.experts_total_gib, p.experts_on_cards_gib, p.experts_host_gib,
                p.experts_total_gib > 0 ? 100.0 * p.experts_on_cards_gib / p.experts_total_gib : 0.0);
  s += b;
  s += std::string("  verdict: ") + (p.fits ? "FITS" : "DOES NOT FIT as configured") + "\n";
  for (const std::string &n : p.notes) s += "  note: " + n + "\n";
  return s;
}

}  // namespace xenithium::arch::ds41
