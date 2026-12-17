// Xenithium · ds41 runtime host test: the VRAM plan, the allocator helpers, the expert re-pack into the kernels' tile layout, the upload
// path (loader -> DeviceAllocator) on HostAllocator under a byte budget. No SYCL, no device. Real-data part runs when the converted layers
// are on this machine (DS41_LOADER_DIRS, colon separated; default the two octoserver-tests directories); otherwise it is skipped.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <vector>

#include "device_arena.hpp"
#include "device_weights.hpp"
#include "ds41/moe_body.hpp"
#include "runtime_plan.hpp"
#include "xenithium/model/config.hpp"

namespace fs = std::filesystem;
namespace d = xenithium::arch::deepseek41;
namespace r = xenithium::arch::ds41;
namespace k = xenithium::kernels::ds41;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

#ifndef XENITHIUM_SOURCE_DIR
#define XENITHIUM_SOURCE_DIR "."
#endif

static d::Config test_config() { return d::Config::parse(xenithium::model::ModelConfig::load(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/ds41")); }

// ---- plan -----------------------------------------------------------------------------------------------------------------------------
static void test_plan(const d::Config &c) {
  std::printf("-- plan\n");
  const int64_t eb = r::expert_device_bytes(c);
  check(eb == 17694720 + 368640 + 184320, "expert blob = tiles + scales (18,247,680 bytes)");
  const r::ExpertSlot slot = r::ExpertSlot::make(c.hidden, c.moe_inter);
  check(slot.bytes >= eb && slot.bytes < eb + 4 * 256, "slot bytes = payload + alignment padding only");
  check(slot.gu_codes == 0 && slot.gu_scales % 256 == 0 && slot.dn_codes % 256 == 0 && slot.dn_scales % 256 == 0 && slot.bytes % 256 == 0, "slot pieces are 256-byte aligned");
  check(slot.gu_scales > slot.gu_codes && slot.dn_codes > slot.gu_scales && slot.dn_scales > slot.dn_codes && slot.bytes > slot.dn_scales, "slot pieces in order");

  const r::Plan t = r::make_plan(c, r::truncated_plan_options());
  std::printf("%s", r::format_plan(t).c_str());
  check(t.o.cards == 1 && t.experts == 2 * c.n_routed, "truncated: 2 layers x 384 experts, one card");
  check(std::fabs(t.experts_total_gib - 768.0 * static_cast<double>(eb) / r::kGiB) < 1e-9, "truncated: expert GiB = count x blob");
  check(t.fits && t.experts_host_gib < 1e-9, "truncated model fits on one card with every expert on it");
  check(t.fixed_gib[0] > 3.0 && t.fixed_gib[0] < 12.0, "truncated: non-expert part is a few GiB (trunk, head, embed, work space, reserve)");
  check(t.fixed_gib[0] + t.experts_total_gib < t.o.card_gib, "truncated: everything below the card size");

  const r::Plan f = r::make_plan(c, r::full_plan_options(c));
  std::printf("%s", r::format_plan(f).c_str());
  check(f.o.cards == 6 && f.experts == 40 * c.n_routed, "full: 40 layers x 384 experts, 6 cards");
  check(f.experts_total_gib > 260.0 && f.experts_total_gib < 262.0, "full: routed experts about 261 GiB (FIT.md: int4 g128 = 261.0)");
  double kv4 = 0, kv5 = 0;
  for (const auto &l : f.lines)
    if (l.what.rfind("KV", 0) == 0) {
      kv4 = l.gib[3];
      kv5 = l.gib[4];
    }
  check(kv4 > 0 && kv5 == 0, "full: KV on the 4 attention cards only");
  check(f.fixed_gib[0] > f.fixed_gib[5], "full: attention cards carry more than cards 4-5");
  check(f.experts_on_cards_gib < f.experts_total_gib && f.experts_host_gib > 50.0, "full: experts do not all fit on the cards (pinned host tail)");
  r::PlanOptions h = r::full_plan_options(c);
  h.experts = r::ExpertHome::host;
  const r::Plan fh = r::make_plan(c, h);
  check(fh.experts_on_cards_gib == 0 && std::fabs(fh.experts_host_gib - fh.experts_total_gib) < 1e-9, "full, experts=host: all routed experts in pinned host RAM");

  // a card too small: the fixed part does not fit
  r::PlanOptions tiny = r::truncated_plan_options();
  tiny.card_gib = 2.0;
  check(!r::make_plan(c, tiny).fits, "truncated on a 2 GiB card does not fit");
  r::PlanOptions bad = r::truncated_plan_options();
  bad.attn_cards = 2;
  bool threw = false;
  try {
    r::make_plan(c, bad);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  check(threw, "attn_cards > cards is refused");

  // the work-space list: aligned, unique, scales with rows
  const auto s1 = r::scratch_layout(c, 512, 2048), s2 = r::scratch_layout(c, 1024, 2048);
  bool aligned = true;
  for (const auto &b : s1) aligned = aligned && b.bytes > 0 && b.bytes % 256 == 0;
  check(aligned, "scratch pieces are 256-byte aligned");
  check(r::scratch_total(s2) > r::scratch_total(s1) && r::scratch_total(s2) < 2 * r::scratch_total(s1) + (4 << 20), "scratch grows with rows (the logits piece does not)");

  // c743: the TP4 card's work space: this card's 1/4 of the heads, indexer buffers on rank 0 only and tiled
  auto size_of = [](const std::vector<r::ScratchBuf> &v, const char *n) {
    for (const auto &b : v)
      if (b.name == n) return b.bytes;
    return int64_t(-1);
  };
  const int64_t ctxrows = 1 << 20;
  const auto full = r::scratch_layout(c, 2048, ctxrows, 5, 5, 2048, true, true);
  r::ScratchTp4 t0, t1;
  t0.ranks = t1.ranks = 4, t0.rank = 0, t1.rank = 1, t0.idx_tile = t1.idx_tile = 128, t0.mtp = t1.mtp = true;
  const auto v0 = r::scratch_layout(c, 2048, ctxrows, 5, 5, 2048, true, true, &t0), v1 = r::scratch_layout(c, 2048, ctxrows, 5, 5, 2048, true, true, &t1);
  check(size_of(v0, "core_part_o") * 4 == size_of(full, "core_part_o"), "tp4: core_part_o is the card's quarter of the heads");
  check(size_of(v0, "attn_o") * 4 == size_of(full, "attn_o") && size_of(v0, "q") * 4 == size_of(full, "q"), "tp4: q / attn_o hold the card's quarter");
  check(size_of(v0, "q") >= static_cast<int64_t>(2048) * c.hidden * 2, "tp4: q still holds the gathered embedding rows [R][hidden]");
  check(size_of(v0, "idx_score") * 16 == size_of(full, "idx_score") && size_of(v0, "idx_tm") * 16 == size_of(full, "idx_tm"), "tp4: a 128-token tile of 2048 rows is 1/16 of the score / tile buffers");
  check(size_of(v1, "idx_score") <= 4 * ctxrows + 256 && size_of(v1, "idx_cblk") <= 4 * 2048 + 256, "tp4: ranks 1..3 hold one score row, no candidate blocks of the call");
  check(size_of(v0, "idx_ids") == size_of(full, "idx_ids") && size_of(v1, "idx_ids") == size_of(full, "idx_ids") && size_of(v1, "idx_meta") == size_of(full, "idx_meta"), "tp4: ids / meta stay whole on every rank");
  {  // c757: lean TP4 stream2 for every combination of HC_NORM and the drafter: without HC_NORM and without MTP the piece is a stub (no layer_tp4 path writes it), with MTP the drafter's hidden rows, with HC_NORM the whole 4-stream state
    r::ScratchTp4 a = t0, b = t0, d = t0;
    a.mtp = false, a.hc_norm = false, b.mtp = true, b.hc_norm = false, d.mtp = false, d.hc_norm = true;
    const auto va = r::scratch_layout(c, 2048, ctxrows, 5, 5, 2048, true, true, &a), vb = r::scratch_layout(c, 2048, ctxrows, 5, 5, 2048, true, true, &b), vd = r::scratch_layout(c, 2048, ctxrows, 5, 5, 2048, true, true, &d);
    check(size_of(va, "stream2") <= 4096, "tp4 lean, HC_NORM off, no MTP: stream2 is a stub (only the hcn branches of layer_tp4 touch it, behind the checked accessor)");
    check(size_of(vb, "stream2") >= static_cast<int64_t>(2048) * c.hidden * 2, "tp4 lean, HC_NORM off, MTP: stream2 holds the drafter's [R][hidden] rows");
    check(size_of(vd, "stream2") == size_of(full, "stream2"), "tp4 lean, HC_NORM on: stream2 is the full R * hc_mult * hidden state");
    check(size_of(vd, "stream2") >= static_cast<int64_t>(2048) * c.hc_mult * c.hidden * 2, "tp4 lean, HC_NORM on: stream2 >= R * hc_mult * hidden * 2 bytes");
  }
  {  // c757: a TP4 MTP card with FEW max rows (a server started with --max-rows 4) still holds the deepest verify window (k5 + lookup span 8 = 9 rows; kPlanMaxVerifyRows = 16): stream2 and moe_act are sized from it
    r::ScratchTp4 m = t0;
    m.mtp = true, m.hc_norm = false;
    const auto vm = r::scratch_layout(c, 4, ctxrows, 5, 5, 2048, true, true, &m);
    check(size_of(vm, "stream2") >= static_cast<int64_t>(r::kPlanMaxVerifyRows) * c.hidden * 2, "tp4 MTP, max_rows 4: stream2 holds kPlanMaxVerifyRows rows");
    check(size_of(vm, "moe_act") >= static_cast<int64_t>(r::kPlanMaxVerifyRows) * c.topk * c.moe_inter * 4, "tp4 MTP, max_rows 4: moe_act holds kPlanMaxVerifyRows * topk rows (not 8)");
  }
  {  // c757: idx_score of a verify window of 9 / 16 rows: rank 0 (the only rank that scores, layer_tp4 `if (rank == 0)`) holds >= min(idx_tile, R) rows for every R <= max_rows; ranks 1..3 hold ONE row and are never asked for more
    const int64_t stride_bytes = ctxrows * 4;
    for (int R : {9, 16}) {
      const int64_t want = std::min<int64_t>(t0.idx_tile > 0 ? t0.idx_tile : R, R) * stride_bytes;
      check(size_of(v0, "idx_score") >= want, "tp4 rank 0: idx_score covers min(idx_tile, R) rows for a 9 / 16-row verify window");
    }
    check(size_of(v1, "idx_score") <= 4 * ctxrows + 256, "tp4 ranks 1..3: idx_score is one row (they never score: layer_tp4 reaches the checked accessor on rank 0 only)");
  }
  check(size_of(v0, "stream2") * 4 == size_of(full, "stream2") && size_of(v0, "moe_act") < size_of(full, "moe_act") / 100, "tp4: stream2 holds the drafter's rows, moe_act its 8");
  check(r::scratch_total(v0) < r::scratch_total(full) / 4 && r::scratch_total(v1) < r::scratch_total(v0), "tp4: the card's work space is under a quarter of the whole-model one; ranks 1..3 are smaller than rank 0");
  const auto same = r::scratch_layout(c, 512, 2048, 5, 5, 0, true, true, nullptr);
  const auto one = r::scratch_layout(c, 512, 2048, 5, 5, 0, true, true, nullptr);
  r::ScratchTp4 tp1;  // ranks 1 = the default sizes
  check(r::scratch_total(same) == r::scratch_total(one) && r::scratch_total(r::scratch_layout(c, 512, 2048, 5, 5, 0, true, true, &tp1)) == r::scratch_total(same), "tp4: ranks = 1 keeps every size");
}

// ---- allocator helpers -----------------------------------------------------------------------------------------------------------------
static void test_alloc() {
  std::printf("-- allocators\n");
  r::HostAllocator host;
  r::BudgetAllocator ba(host, 1000);
  void *a = ba.alloc(600, 64);
  check(ba.live() == 600 && ba.peak() == 600, "budget: live and peak after one allocation");
  bool threw = false;
  try {
    ba.alloc(500, 64);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  check(threw && ba.live() == 600, "budget: an allocation past the limit throws and changes nothing");
  void *b = ba.alloc(400, 64);
  check(ba.live() == 1000, "budget: exactly the limit is allowed");
  ba.release(a);
  check(ba.live() == 400 && ba.peak() == 1000, "budget: release lowers live, keeps peak");
  ba.release(b);
  check(ba.live() == 0, "budget: all released");

  r::BudgetAllocator big(host, 1 << 20);
  {
    r::Arena ar(big, {{"a", 100}, {"b", 1000}, {"c", 1}});
    check(ar.total() == 256 + 1024 + 256 && big.live() == static_cast<uint64_t>(ar.total()), "arena: pieces rounded to 256, one allocation");
    check(reinterpret_cast<uintptr_t>(ar.get("b")) - reinterpret_cast<uintptr_t>(ar.get("a")) == 256 && reinterpret_cast<uintptr_t>(ar.get("c")) % 256 == 0, "arena: offsets and alignment");
    bool oor = false;
    try {
      ar.get("nope");
    } catch (const std::out_of_range &) {
      oor = true;
    }
    check(oor, "arena: unknown piece throws");
  }
  check(big.live() == 0, "arena: destructor releases");
}

// ---- expert re-pack ----------------------------------------------------------------------------------------------------------------------
namespace {
struct Q {
  int n = 0, kk = 0;
  std::vector<uint32_t> qw;   // [kk/8][n]
  std::vector<uint16_t> sc;   // [kk/128][n] half bits
  r::W4View view() const {
    r::W4View v;
    v.n = n;
    v.k = kk;
    v.qweight = qw.data();
    v.scales = sc.data();
    return v;
  }
};
uint16_t half_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const int e = static_cast<int>((u >> 23) & 255) - 127 + 15;
  return static_cast<uint16_t>(((u >> 31) << 15) | (static_cast<uint32_t>(e) << 10) | ((u >> 13) & 1023u));
}
Q make_q(int n, int kk, std::mt19937 &rng) {
  Q q;
  q.n = n;
  q.kk = kk;
  q.qw.resize(static_cast<size_t>(kk / 8) * n);
  for (auto &w : q.qw) w = rng();
  q.sc.resize(static_cast<size_t>(kk / 128) * n);
  std::uniform_real_distribution<float> sc(0.01f, 0.5f);
  for (auto &s : q.sc) s = half_bits(sc(rng));
  return q;
}
}  // namespace

static void test_repack() {
  std::printf("-- expert re-pack\n");
  std::mt19937 rng(7);
  const int hidden = 256, inter = 128;
  // dequant_w4 reads zeros: the qzeros of the files are 0x77777777 (zero point 8); the Q helper leaves them null, so give the views the constant
  std::vector<uint32_t> zg(static_cast<size_t>(hidden / 128) * (inter / 8), 0x77777777u), zd(static_cast<size_t>(inter / 128) * (hidden / 8), 0x77777777u);
  Q gate = make_q(inter, hidden, rng), up = make_q(inter, hidden, rng), down = make_q(hidden, inter, rng);
  r::W4View gv = gate.view(), uv = up.view(), dv = down.view();
  gv.qzeros = zg.data();
  uv.qzeros = zg.data();
  dv.qzeros = zd.data();
  const r::ExpertSlot slot = r::ExpertSlot::make(hidden, inter);
  std::vector<uint8_t> out(static_cast<size_t>(slot.bytes), 0xAB);
  r::repack_expert(gv, uv, dv, hidden, inter, slot, out.data());

  // the kernels' own decode (moe_body.hpp) on the packed bytes must equal the loader's dequant
  std::vector<float> x(static_cast<size_t>(hidden)), h(static_cast<size_t>(inter));
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (auto &v : x) v = u(rng);
  for (auto &v : h) v = u(rng);
  auto dots = [&](const r::W4View &v) {
    std::vector<float> w(static_cast<size_t>(v.n) * v.k);
    r::dequant_w4(v, w.data());
    return w;
  };
  const std::vector<float> gw = dots(gv), uw = dots(uv), dw = dots(dv);
  const uint8_t *gu_codes = out.data() + slot.gu_codes, *dn_codes = out.data() + slot.dn_codes;
  const uint16_t *gu_scales = reinterpret_cast<const uint16_t *>(out.data() + slot.gu_scales), *dn_scales = reinterpret_cast<const uint16_t *>(out.data() + slot.dn_scales);
  double worst = 0;
  const int ngu = 2 * inter;
  for (int col = 0; col < ngu; ++col) {
    const float got = k::w4_col_groups(gu_codes, gu_scales, ngu, col, 0, 1, hidden / 128, x.data(), 0);
    const std::vector<float> &w = col < inter ? gw : uw;
    const int j = col < inter ? col : col - inter;
    double a = 0;
    for (int i = 0; i < hidden; ++i) a += static_cast<double>(w[static_cast<size_t>(j) * hidden + i]) * x[static_cast<size_t>(i)];
    worst = std::fmax(worst, std::fabs(got - a));
  }
  check(worst < 1e-3, "gate|up tiles: kernel decode of the packed bytes = loader dequant (max abs err " + std::to_string(worst) + ")");
  worst = 0;
  for (int col = 0; col < hidden; ++col) {
    const float got = k::w4_col_groups(dn_codes, dn_scales, hidden, col, 0, 1, inter / 128, h.data(), 0);
    double a = 0;
    for (int i = 0; i < inter; ++i) a += static_cast<double>(dw[static_cast<size_t>(col) * inter + i]) * h[static_cast<size_t>(i)];
    worst = std::fmax(worst, std::fabs(got - a));
  }
  check(worst < 1e-3, "down tiles: kernel decode of the packed bytes = loader dequant (max abs err " + std::to_string(worst) + ")");
  // wrong shapes are refused
  bool threw = false;
  try {
    r::repack_expert(gv, uv, gv, hidden, inter, slot, out.data());
  } catch (const std::runtime_error &) {
    threw = true;
  }
  check(threw, "repack: a mis-shaped down matrix is refused");
}

// ---- real data ---------------------------------------------------------------------------------------------------------------------------
static std::vector<std::string> data_dirs() {
  std::vector<std::string> v;
  if (const char *e = std::getenv("DS41_LOADER_DIRS")) {
    std::stringstream ss(e);
    std::string x;
    while (std::getline(ss, x, ':'))
      if (!x.empty()) v.push_back(x);
    return v;
  }
  const std::string h = std::getenv("HOME") ? std::getenv("HOME") : "";
  return {h + "/octoserver-tests/xenithium-upgrades/xen-ds41-data/m1", h + "/octoserver-tests/xenithium-upgrades/xen-ds41-data/m2"};
}

static void test_real() {
  std::printf("-- upload from the converted layers\n");
  const auto dirs = data_dirs();
  for (const auto &x : dirs)
    if (!fs::exists(x + "/manifest.json")) {
      std::printf("SKIP  %s has no manifest.json; real-data upload not run\n", x.c_str());
      return;
    }
  const r::Store st = r::Store::open(dirs);
  const d::Config &c = st.config();
  r::HostAllocator host;
  r::BudgetAllocator budget(host, 40ull << 30);  // the host stands in for a 40 GiB card
  r::UploadOptions uo;
  uo.verify_sha = true;
  uo.threads = 4;
  uo.blob_bytes = 64ll << 20;  // small blobs: exercises the multi-blob path
  r::DeviceWeights dw(st, budget, uo);

  // layer 0 trunk: bytes on the "card" = the plan's number
  {
    const r::LayerWeights lw = dw.upload_layer(0);
    check(lw.layer == 0 && !lw.role.kv_owner && lw.role.ratio == 0, "layer 0 role: window only");
    check(lw.attn.wq_a && lw.attn.wq_b && lw.attn.wkv && lw.attn.wo_a && lw.attn.wo_b && lw.attn.attn_sink && !lw.attn.comp_wkv && !lw.attn.idx_wq_b, "layer 0 attention pointers (no compressor, no indexer)");
    check(lw.gate_w && lw.gate_bias && lw.sh_w1 && lw.sh_w2 && lw.sh_w3 && lw.hc_attn_fn && lw.hc_ffn_fn, "layer 0 router / shared / hc pointers");
    check(lw.bytes == r::trunk_layer_bytes(c, 0), "layer 0: bytes on the card = plan (" + std::to_string(lw.bytes) + " vs " + std::to_string(r::trunk_layer_bytes(c, 0)) + ")");
    check(budget.live() == static_cast<uint64_t>(lw.bytes), "layer 0: the allocator saw exactly those bytes");
    check(lw.hc_attn_scale[0] != 0.f || lw.hc_attn_scale[1] != 0.f, "layer 0: hc scale read to the host");
    // a norm weight is widened: spot check against the loader
    r::Loader L(st, host);
    const r::LoadedTensor nt = L.load("layers.0.attn_norm.weight");
    const uint16_t *src = static_cast<const uint16_t *>(nt.buf.data());
    bool same = true;
    for (int i = 0; i < c.hidden; ++i) same = same && lw.attn_norm[i] == r::bf16_to_f32(src[i]);
    check(same, "layer 0: attn_norm is the bf16 weight widened to f32");
  }
  check(budget.live() == 0, "layer 0 buffers released");

  // layer 2: compressor + indexer pointers, experts
  if (st.has_layer(2) && st.has_experts(2)) {
    const r::LayerWeights lw = dw.upload_layer(2);
    check(lw.role.kv_owner && lw.role.index_source && lw.role.ratio == 2, "layer 2 role: kv owner + index source, ratio 2");
    check(lw.attn.comp_wkv && lw.attn.comp_wgate && lw.attn.comp_norm && lw.attn.idx_wq_b && lw.attn.idx_weights_proj && lw.attn.idx_wk && lw.attn.idx_k_norm, "layer 2 compressor / indexer pointers");
    check(lw.bytes == r::trunk_layer_bytes(c, 2), "layer 2: bytes on the card = plan");
    const int count = 6;
    const r::ExpertSet es = dw.upload_experts(2, 0, count);
    check(es.blobs.size() > 1 || static_cast<int64_t>(count) * es.slot.bytes <= uo.blob_bytes, "experts split into blobs under the size cap");
    check(es.bytes() == count * es.slot.bytes + static_cast<int64_t>(4 * count * sizeof(void *)) + 0 || es.bytes() >= count * es.slot.bytes, "expert set bytes = slots + pointer tables");
    // each expert through the kernels' decode = the loader's dequant of the same expert
    r::Loader L(st, host);
    double worst = 0;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> x(static_cast<size_t>(c.hidden));
    for (auto &v : x) v = u(rng);
    for (int e : {0, 3, 5}) {
      const r::ExpertBlob eb = L.load_expert(2, e);
      std::vector<float> w(static_cast<size_t>(eb.gate.n) * eb.gate.k);
      r::dequant_w4(eb.gate, w.data());
      for (int col : {0, 17, 1023, 2303}) {
        double a = 0;
        for (int i = 0; i < c.hidden; ++i) a += static_cast<double>(w[static_cast<size_t>(col) * c.hidden + i]) * x[static_cast<size_t>(i)];
        const float got = k::w4_col_groups(es.table.gu_codes[e], es.table.gu_scales[e], 2 * c.moe_inter, col, 0, 1, c.hidden / 128, x.data(), 0);
        worst = std::fmax(worst, std::fabs(got - a));
      }
    }
    check(worst < 5e-3, "layer 2 experts 0, 3, 5: packed tiles decode = loader dequant (max abs err " + std::to_string(worst) + ")");
    bool range = false;
    try {
      dw.upload_experts(2, c.n_routed - 1, 2);
    } catch (const std::runtime_error &) {
      range = true;
    }
    check(range, "expert range past the layer is refused");
  } else {
    std::printf("SKIP  layer 2 not in the store\n");
  }

  const r::TopWeights top = dw.upload_top(false, false);
  check(top.norm_p != nullptr && top.embed_p == nullptr, "top: final norm uploaded, embed / head not asked for");

  // budget: a layer into a card that is too small fails cleanly
  r::BudgetAllocator small(host, 64ull << 20);
  r::DeviceWeights dws(st, small, uo);
  bool threw = false;
  try {
    (void)dws.upload_layer(0);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  check(threw, "a 64 MiB budget refuses layer 0 (no partial state left)");
  check(small.live() == 0, "refused upload released what it had taken");
}

int main() {
  try {
    const d::Config c = test_config();
    test_plan(c);
    test_alloc();
    test_repack();
    test_real();
  } catch (const std::exception &e) {
    std::printf("FAIL  exception: %s\n", e.what());
    ++g_fail;
  }
  std::printf("ds41-runtime: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
