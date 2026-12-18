// ds41 launch sizes (host only, no device, no SYCL): the global range of every ds41 SYCL launch for the shapes of the design (up to
// 1M-token contexts, 8 slots, prefill chunks up to 64K rows), against INT_MAX (the default -fsycl-id-queries-range=int) and the
// Level Zero group-count limit (2^32 - 1 per dimension). Also checks that the source tree is consistent with the model: every
// parallel_for<Kernel> in the ds41 sources has a launch function in src/arch/ds41/launch_sizes.hpp (and the reverse), every launch
// TU includes the id-range guard, and the build flags carry -fsycl-id-queries-range=size_t.
// TSV of the maxima: set DS41_LAUNCH_TSV=path. Our port on Xenithium (Niluthon, Apache-2.0).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

#include "attn_core.hpp"
#include "ds41_common.hpp"
#include "launch_sizes.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/util/json.hpp"

namespace d41 = xenithium::arch::deepseek41;
namespace L = xenithium::arch::ds41::launch;
namespace A = xenithium::ds41::attn;
namespace json = xenithium::json;
namespace fs = std::filesystem;
using ds41test::Tally;

static_assert(L::kWg == A::kWG && L::kWg == A::kPrepWG, "work-group size mirrors attn_core.hpp");
static_assert(L::kD == A::kD && L::kWindow == A::kWindow && L::kHG == A::kHG, "attention geometry mirrors attn_core.hpp");
static_assert(A::kMaxSplit == 10, "core_nsplit worst case in launch_sizes.hpp");
static_assert(L::kHcItems == 256 && L::kSelItems == 1024, "mirrored kernel constants (hc.cpp kItems, topk_wg.hpp kSelItems)");

static std::string src_dir() {
#ifdef XENITHIUM_SOURCE_DIR
  return XENITHIUM_SOURCE_DIR;
#else
  return ".";
#endif
}
static std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
static std::string commas(uint64_t v) {
  std::string s = std::to_string(v), o;
  for (size_t i = 0; i < s.size(); ++i) {
    if (i && (s.size() - i) % 3 == 0) o += ',';
    o += s[i];
  }
  return o;
}

struct Scenario {
  std::string name;
  uint64_t rows, idx_rows, ratio;  // idx_rows = key rows scored per token (0 = no indexer launch)
};

int main() {
  Tally t;
  json::Value fx;
  std::string err;
  if (!json::parse(read_all(src_dir() + "/tests/data/ds41/config.json"), fx, &err)) {
    std::printf("config.json: %s\n", err.c_str());
    return 1;
  }
  const d41::Config c = d41::Config::parse(fx);
  L::Shape s{static_cast<uint64_t>(c.hidden), static_cast<uint64_t>(c.hc_mult), static_cast<uint64_t>(c.heads), static_cast<uint64_t>(c.head_dim),
             static_cast<uint64_t>(c.q_lora), static_cast<uint64_t>(c.o_groups), static_cast<uint64_t>(c.o_lora), static_cast<uint64_t>(c.index_heads),
             static_cast<uint64_t>(c.index_dim), static_cast<uint64_t>(c.vocab), static_cast<uint64_t>(c.n_routed), static_cast<uint64_t>(c.topk),
             static_cast<uint64_t>(c.moe_inter)};
  const uint64_t M1 = 1048576;
  t.check(s.hidden == 5120 && s.q_dim() == 32768 && s.q_lora == 1280 && s.vocab == 129280 && s.n_routed == 384 && s.moe_inter == 2304 && c.max_positions == (int64_t)M1,
          "shape from tests/data/ds41/config.json is the SPEC 1 shape");
  t.check(A::kIdxHeads == (int)s.idx_heads && A::kIdxDim == (int)s.idx_dim, "indexer geometry equals the kernels' constants");

  // ---- scenarios -------------------------------------------------------------------------------------------------------------
  std::vector<Scenario> sc;
  const uint64_t chunks[] = {1, 8, 40, 512, 1724, 2048, 4096, 8192, 16384, 65536};
  for (uint64_t rows : chunks) {
    sc.push_back({"ratio2 ctx4096 rows" + std::to_string(rows), rows, 2048, 2});
    sc.push_back({"ratio2 ctx1M rows" + std::to_string(rows), rows, M1 / 2, 2});
    sc.push_back({"ratio1 ctx1M full rows" + std::to_string(rows), rows, M1, 1});
    sc.push_back({"candidate blocks rows" + std::to_string(rows), rows, 2048 * 8, 1});
  }
  // decode: 8 slots x 1 token (plain) or x 5 tokens (MTP / DSpark block), every slot at 1M
  sc.push_back({"decode 8 slots ratio2 ctx1M", 8, M1 / 2, 2});
  sc.push_back({"decode 8 slots ratio1 ctx1M", 8, M1, 1});
  sc.push_back({"decode 8x5 slots ratio2 ctx1M", 40, M1 / 2, 2});
  sc.push_back({"decode 8x5 slots ratio1 ctx1M", 40, M1, 1});

  struct Max {
    uint64_t items = 0, g0 = 0, g1 = 0, grp0 = 0, grp1 = 0;
    std::string scen;
  };
  std::map<std::string, Max> mx;  // per kernel, over all scenarios
  uint64_t worst_group = 0;
  for (const auto &x : sc) {
    auto v = L::layer_launches(s, x.rows, x.idx_rows, (x.rows + x.ratio - 1) / x.ratio);
    for (auto &e : L::edge_launches(s, x.rows, std::min<uint64_t>(x.rows, 16))) v.push_back(e);
    for (const auto &r : v) {
      worst_group = std::max({worst_group, r.groups0(), r.groups1()});
      auto &m = mx[r.kernel];
      if (r.items() > m.items) m = {r.items(), r.g0, r.g1, r.groups0(), r.groups1(), x.name};
    }
  }
  // decode (8 slots, or 8 x 5 with the MTP block) never needs the flag: every launch of the decode scenarios fits int
  for (const auto &x : sc) {
    if (x.name.rfind("decode", 0) != 0) continue;
    uint64_t big = 0;
    for (const auto &r : L::layer_launches(s, x.rows, x.idx_rows, x.rows)) big = std::max(big, r.items());
    for (const auto &r : L::edge_launches(s, x.rows, x.rows)) big = std::max(big, r.items());
    t.check(big <= L::kIntMax, x.name + ": largest launch " + commas(big) + " fits int");
  }
  t.check(worst_group <= L::kGroupMax, "no launch needs more than 2^32 - 1 groups in a dimension (largest " + commas(worst_group) + ")");
  // c686: the XMX prefill launches (iqk_xmx.cpp) are not part of a layer's launch list; check their thread counts against the 64k-row chunk
  // shape directly. One thread per (32 rows, 16 columns) for the ESIMD kernels; gather and combine are plain data-parallel ranges.
  {
    const uint64_t R = 65536, T = s.topk, S = (R * T + 31) / 32 * 32, tiles = S / 32;
    t.check(L::pf_gather(S, s.hidden).items() == S * (s.hidden / 32), "PfGather: (padded slots) x (hidden sub-blocks) threads");
    t.check(L::pf_gate_up(tiles, s.moe_inter).items() == tiles * (s.moe_inter / 32), "PfGateUp: (32-row tiles) x (32-column tiles) threads");
    t.check(L::pf_down(tiles, s.hidden).items() == tiles * (s.hidden / 16), "PfDown: (32-row tiles) x (16-column tiles) threads");
    t.check(L::pf_combine(R, s.hidden).items() == R * s.hidden, "PfCombine: one thread per (token, hidden column)");
    t.check(L::iq_xmx(R, s.vocab).items() == (R / 32) * (s.vocab / 16), "IqXmx: one thread per (32 rows, 16 columns)");
    t.check(L::pf_gather(S, s.hidden).items() < L::kIntMax && L::pf_combine(R, s.hidden).items() < L::kIntMax, "XMX prefill thread counts at 64k rows fit int");
    for (const auto &r : {L::pf_gather(S, s.hidden), L::pf_gate_up(tiles, s.moe_inter), L::pf_down(tiles, s.hidden), L::pf_combine(R, s.hidden), L::iq_xmx(R, s.vocab)})
      if (r.items() > mx[r.kernel].items) mx[r.kernel] = {r.items(), r.g0, r.g1, r.groups0(), r.groups1(), "xmx prefill 64k rows"};  // joins the source <-> model check below
  }
  // c763: the TP4-slice grouped MoE prefill (iq_pf_tp.cpp), 4 cards (nc = inter / 4, hc = hidden / 4), at the 64k-row chunk shape
  {
    const uint64_t R = 65536, nc = s.moe_inter / 4, hc = s.hidden / 4, mt = L::pf_tp_max_tiles(R, s.topk, s.n_routed);
    t.check(mt == R * s.topk / 32 + s.n_routed + 1, "PfTp: worst tile count = pairs / 32 + E + 1");
    t.check(L::pf_tp_gate_up(R, s.topk, s.n_routed, nc).items() == (mt * (2 * nc / 16) + 3) / 4 * 4, "PfTpGateUpK: (tile) x (16 gate | up columns) threads");
    t.check(L::pf_tp_down(R, s.topk, s.n_routed, hc).items() == (mt * (hc / 16) + 3) / 4 * 4, "PfTpDownK: (tile) x (16 output rows) threads");
    t.check(L::pf_ex_gate_up(R, s.topk, s.n_routed, nc).items() == mt * nc * 16 && L::pf_ex_gate_up(R, s.topk, s.n_routed, nc).items() < L::kIntMax, "PfExGateUpK: (tile) x (nc columns) x 16 lanes, fits int");
    t.check(L::pf_ex_down(R, s.topk, s.n_routed, hc).items() == mt * hc * 16 && L::pf_ex_down(R, s.topk, s.n_routed, hc).items() < L::kIntMax, "PfExDownK: (tile) x (hc columns) x 16 lanes, fits int");
    t.check(L::pf_q8_gate_up(R, s.topk, s.n_routed, nc).items() == L::pf_tp_gate_up(R, s.topk, s.n_routed, nc).items() && L::pf_q8_down(R, s.topk, s.n_routed, hc).items() == L::pf_tp_down(R, s.topk, s.n_routed, hc).items(), "PfQ8: same tile geometry as PfTp");
    t.check(L::pf_q8_quant(R, s.topk, s.n_routed, std::max<uint64_t>(s.hidden, s.moe_inter)).items() < L::kIntMax && L::pf_q8_combine(R, hc).items() < L::kIntMax, "PfQ8: quantiser and combine thread counts at 64k rows fit int");
    t.check(nc % 8 == 0 && hc % 8 == 0 && s.moe_inter % 256 == 0, "PfEx: slice widths are multiples of KC = 8 (the kernels throw otherwise)");
    // c840: the auto tile (trunk_tile): at 64k rows the 32-row x 32-column tile is chosen (2048 mtiles x 256 column tiles); a 32-row call keeps 32 x 16
    t.check(L::trunk_xmx(R, s.q_dim() / 4).items() == (R / 32) * (s.q_dim() / 4 / 32), "TrunkGemmK: c840 auto tile at 64k rows = one thread per (32 rows, 32 columns)");
    t.check(L::trunk_xmx(32, 2048).items() == 128, "TrunkGemmK: a 32-row call keeps the 32 x 16 tile (128 work-items for 2048 columns)");
    t.check(L::trunk_xmx_tile(R, s.q_dim() / 4).items() == (R / 32) * (s.q_dim() / 4 / 16), "TrunkGemmTileK: the worst-case grid is the c691 32-row x 16-column tile (any larger tile has fewer work-items)");
    // c840: the tile policy itself (the c840 one-card bench picked it: 32 x 32 on the wide prompt projections, 32 x 16 on the narrow ones)
    {
      namespace txl = xenithium::kernels::ds41::trunk_xmx;
      t.check(txl::trunk_tile(512, 128).mb == 32 && txl::trunk_tile(512, 128).nc == 2, "c840 trunk tile: wo_a at R=512 -> 32 rows x 32 columns (1024 work-items)");
      t.check(txl::trunk_tile(512, 80).nc == 2, "c840 trunk tile: wo_b at R=512 -> 32 x 32 (640 work-items)");
      t.check(txl::trunk_tile(512, 512).nc == 2, "c840 trunk tile: wq_b at R=512 -> 32 x 32 (4096 work-items)");
      t.check(txl::trunk_tile(512, 20).mb == 32 && txl::trunk_tile(512, 20).nc == 1, "c840 trunk tile: wq_a at R=512 -> 32 x 16 (160 items at nc=2 is under the 512 floor)");
      t.check(txl::trunk_tile(512, 8).nc == 1, "c840 trunk tile: wkv at R=512 -> 32 x 16");
      t.check(txl::trunk_tile(1024, 20).nc == 1, "c840 trunk tile: wq_a at R=1024 -> 32 x 16 (320 items)");
      t.check(txl::trunk_tile(1024, 80).nc == 2, "c840 trunk tile: wo_b at R=1024 -> 32 x 32");
      t.check(txl::trunk_tile(64, 80).nc == 1, "c840 trunk tile: a 64-row chunk of wo_b keeps 32 x 16 (80 items)");
      t.check(txl::trunk_tile_ku(1280) == 2 && txl::trunk_tile_ku(5120) == 2, "c840 trunk tile: k batch 32 for the real k (all multiples of 32)");
    }
    for (const auto &r : {L::pf_tp_gate_up(R, s.topk, s.n_routed, nc), L::pf_tp_down(R, s.topk, s.n_routed, hc), L::pf_tp_act(R, s.topk, nc), L::pf_tp_combine(R, hc), L::pf_ex_gate_up(R, s.topk, s.n_routed, nc), L::pf_ex_down(R, s.topk, s.n_routed, hc), L::pf_ex_gate_up_fast(R, s.topk, s.n_routed, nc), L::pf_ex_down_fast(R, s.topk, s.n_routed, hc),
                          L::trunk_xmx(R, s.q_dim() / 4), L::trunk_xmx_tile(R, s.q_dim() / 4), L::pf_q8_quant(R, s.topk, s.n_routed, std::max<uint64_t>(s.hidden, s.moe_inter)), L::pf_q8_gate_up(R, s.topk, s.n_routed, nc), L::pf_q8_down(R, s.topk, s.n_routed, hc), L::pf_q8_combine(R, hc)})
      if (r.items() > mx[r.kernel].items) mx[r.kernel] = {r.items(), r.g0, r.g1, r.groups0(), r.groups1(), "c763 tp4 prefill 64k rows"};
  }
  for (const auto &kv : mx) t.check(kv.second.items < (1ull << 50), kv.first + ": the item count fits 64 bits with room (" + commas(kv.second.items) + ")");

  // ---- the observed failure ----------------------------------------------------------------------------------------------------
  const auto wqb = L::gemm_bf16(1724, s.q_dim());
  t.check(wqb.items() == 1724ull * 32768 * 128 && wqb.items() > L::kIntMax, "model reproduces the card finding: wq_b GemmK at 1,724 rows = " + commas(wqb.items()) + " > INT_MAX");
  t.check(L::gemm_bf16(511, s.q_dim()).items() <= L::kIntMax && L::gemm_bf16(512, s.q_dim()).items() == (1ull << 31), "wq_b GemmK: 511 rows is the last that fits int (512 rows = 2^31 items)");

  // ---- table: per kernel the largest launch, and the biggest row count that fits int without the flag -------------------------------
  auto fits_rows = [&](const char *name, uint64_t idx_rows, uint64_t ratio) {
    uint64_t lo = 0, hi = 1ull << 24;  // largest rows (<= 16M) with every launch of that kernel <= INT_MAX
    auto ok = [&](uint64_t rows) {
      auto v = L::layer_launches(s, rows, idx_rows, (rows + ratio - 1) / ratio);
      for (auto &e : L::edge_launches(s, rows, std::min<uint64_t>(rows, 16))) v.push_back(e);
      for (const auto &r : v)
        if (std::string(r.kernel) == name && r.items() > L::kIntMax) return false;
      return true;
    };
    while (lo < hi) {
      const uint64_t mid = (lo + hi + 1) / 2;
      if (ok(mid)) lo = mid; else hi = mid - 1;
    }
    return lo;
  };
  std::printf("%-20s %18s %16s  %-34s %s\n", "kernel", "max items", "x INT_MAX", "worst scenario", "max rows w/o flag (ctx 1M, ratio 2)");
  std::string tsv = "kernel\tmax_items\tover_int\tworst_scenario\tmax_rows_fit_int\n";
  std::vector<std::string> over;
  for (const auto &kv : mx) {
    const double ratio = static_cast<double>(kv.second.items) / static_cast<double>(L::kIntMax);
    const uint64_t fr = fits_rows(kv.first.c_str(), M1 / 2, 2);
    const bool o = kv.second.items > L::kIntMax;
    if (o) over.push_back(kv.first);
    char fb[64];
    if (fr >= (1ull << 24)) std::snprintf(fb, sizeof fb, "any"); else std::snprintf(fb, sizeof fb, "%s", commas(fr).c_str());
    std::printf("%-20s %18s %15.3fx  %-34s %s%s\n", kv.first.c_str(), commas(kv.second.items).c_str(), ratio, kv.second.scen.c_str(), fb, o ? "   <-- needs size_t" : "");
    char line[512];
    std::snprintf(line, sizeof line, "%s\t%llu\t%d\t%s\t%s\n", kv.first.c_str(), (unsigned long long)kv.second.items, o ? 1 : 0, kv.second.scen.c_str(), fb);
    tsv += line;
  }
  std::printf("launches over INT_MAX in some scenario: %zu of %zu kernels\n", over.size(), mx.size());
  t.check(!over.empty(), "some launch does pass INT_MAX for the design shapes (so the size_t build is needed, not optional)");

  // the shipped chunk (Forward max_rows 2048): list what would fail without the flag at 2048 rows, ctx 1M ratio 2
  {
    std::set<std::string> at2048;
    for (const auto &r : L::layer_launches(s, 2048, M1 / 2, 1024))
      if (r.items() > L::kIntMax) at2048.insert(r.kernel);
    std::printf("over INT_MAX at the shipped 2048-row chunk (ctx 1M, ratio 2):");
    for (const auto &n : at2048) std::printf(" %s", n.c_str());
    std::printf("\n");
    t.check(at2048.count("GemmK") && at2048.count("GemmGK"), "2048-row chunk: GemmK (wq_b) and GemmGK (wo_a) pass INT_MAX");
  }
  // the 1M-context indexer score: the item count is tokens x rows / 128 x 128 (rows rounded up to 128)
  t.check(L::attn_idx_score(2048, M1).items() == 2048ull * M1 && L::attn_idx_score(2048, M1).items() > L::kIntMax, "indexer score, 2048 tokens x 1M key rows = 2^31: one past INT_MAX");
  t.check(L::attn_idx_score(8, M1 / 2).items() < L::kIntMax && L::attn_idx_score(40, M1).items() < L::kIntMax, "decode (8 or 8x5 tokens) indexer score at 1M fits int");
  t.check(L::gemm_bf16(16, s.vocab).items() < L::kIntMax, "head GEMM at 16 head rows fits int (129,280 x 128 x 16)");

  // ---- the source tree matches the model --------------------------------------------------------------------------------------------
  const std::string root = src_dir();
  std::vector<std::string> files;
  for (auto &e : fs::directory_iterator(root + "/src/kernels/ds41"))
    if (e.path().extension() == ".cpp") files.push_back(e.path().string());
  files.push_back(root + "/src/arch/ds41/forward_ops.cpp");
  const size_t n_guarded = files.size();
  files.push_back(root + "/tools/ds41_serve/iq/inc/iq_pf_exact.hpp");  // c763 EXACT grouped MoE: nd_range launches (no id_range_guard), but their sizes are modelled and checked
  std::set<std::string> in_src;
  const std::regex re_launch("(parallel_for|single_task)<\\s*([A-Za-z0-9_]+)");
  for (size_t fi = 0; fi < files.size(); ++fi) {
    const std::string &f = files[fi];
    const std::string txt = read_all(f);
    for (std::sregex_iterator it(txt.begin(), txt.end(), re_launch), end; it != end; ++it)
      if ((*it)[1] == "parallel_for" && (*it)[2] != "KName") in_src.insert((*it)[2]);  // KName: gemv.cpp launch<> template parameter; its instances (GemvK, SharedGUK, ...) are decode-only and tiny
    if (fi < n_guarded) t.check(txt.find("#include \"ds41/id_range_guard.hpp\"") != std::string::npos, fs::path(f).filename().string() + " includes ds41/id_range_guard.hpp");
  }
  std::set<std::string> in_model;
  for (const auto &kv : mx) in_model.insert(kv.first);
  for (const auto &n : in_src) t.check(in_model.count(n) > 0, "launch " + n + " (source) has a size function in launch_sizes.hpp");
  for (const auto &n : in_model) t.check(in_src.count(n) > 0, "launch " + n + " (launch_sizes.hpp) exists in the sources");

  // ---- the build flags ---------------------------------------------------------------------------------------------------------------
  const std::string flag = "-fsycl-id-queries-range=size_t";
  const std::string cm = read_all(root + "/src/CMakeLists.txt");
  auto line_with = [&](const std::string &txt, const std::string &needle) {
    std::istringstream in(txt);
    std::string l;
    while (std::getline(in, l))
      if (l.find(needle) != std::string::npos) return l;
    return std::string();
  };
  t.check(line_with(cm, "target_compile_options(xenithium_ds41").find(flag) != std::string::npos, "CMake: xenithium_ds41 compile options carry " + flag);
  t.check(line_with(cm, "target_link_options(xenithium_ds41").find(flag) != std::string::npos, "CMake: xenithium_ds41 INTERFACE link options carry " + flag);
  t.check(line_with(read_all(root + "/tests/ds41_e2e_build.sh"), "FP=\"").find(flag) != std::string::npos, "tests/ds41_e2e_build.sh sycl-compile carries " + flag);
  t.check(line_with(read_all(root + "/tools/ds41_m2/build.sh"), "FP=\"").find(flag) != std::string::npos, "tools/ds41_m2/build.sh carries " + flag);

  if (const char *p = std::getenv("DS41_LAUNCH_TSV")) {
    std::ofstream(p) << tsv;
    std::printf("tsv: %s\n", p);
  }
  return t.finish("ds41-launch-sizes");
}
