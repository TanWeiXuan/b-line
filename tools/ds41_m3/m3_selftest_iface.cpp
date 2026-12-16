// Xenithium · ds41 M3 whole-model runner: the device-side HALF of the build sub-task's selftest (ds-03 sub-4): the pure comparison
// math of m3_device_iface.hpp — the pci stage order (split_bdfs / stage_order), the tap comparison (rel_l2), the device-side gate
// copy (gate_for), the greedy-token verdict (greedy_row) and the golden / host-tsv readers (load_golden_top10 / load_host_tsv).
// It is a SECOND translation unit on purpose: m3_device_iface.hpp and m3_common.hpp declare the same names today (m3::TapRow,
// m3::GoldenTop), so one TU may not include both; this file includes ONLY the device header (build.sh compiles it with
// -DM3_HAVE_COMMON_HPP so the header's fallback Options is skipped and nothing is declared twice). Everything here is host-only:
// plain g++, no SYCL, no card, no queue. The mutations checked here are the device-side twins of the host ones in m3_selftest.cpp.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "m3_device_iface.hpp"  // the device sub-task's header — the ONLY m3 header this TU includes

namespace {

struct Checks {
  int ok = 0, bad = 0;
  void check(bool c, const std::string &what) {
    std::printf("  [%s] %s\n", c ? "ok" : "BAD", what.c_str());
    std::fflush(stdout);
    (c ? ok : bad)++;
  }
};

}  // namespace

namespace m3st {

void iface_checks(const std::string &dir, int &ok, int &bad) {
  Checks ck;
  using namespace m3;

  // ---- the pci stage order: --pci IN ORDER, one card per stage -----------------------------------------------------------------
  {
    const std::vector<std::string> b = split_bdfs(" 0000:8b:00.0 , 0000:8f:00.0 ,, 0000:87:00.0 ");
    ck.check(b.size() == 3 && b[0] == "0000:8b:00.0" && b[2] == "0000:87:00.0", "split_bdfs takes commas and spaces and drops empty pieces");
    ck.check(split_bdfs("").empty() && split_bdfs(" , ").empty(), "split_bdfs of an empty list is empty (the caller then refuses)");
    std::string err;
    const std::vector<StageCard> st = stage_order("0000:8b:00.0,0000:8f:00.0,0000:87:00.0,0000:83:00.0", 4, err);
    ck.check(st.size() == 4 && err.empty() && st[0].index == 0 && st[0].bdf == "0000:8b:00.0" && st[1].bdf == "0000:8f:00.0" &&
                 st[2].bdf == "0000:87:00.0" && st[3].bdf == "0000:83:00.0",
             "stage_order keeps the --pci order: stage i runs on card i (group A: 8b 8f 87 83)");
    err.clear();
    ck.check(stage_order("0000:8b:00.0,0000:8f:00.0", 3, err).empty() && err.find("does not match") != std::string::npos,
             "stage_order refuses a count mismatch: --stages 3 with 2 BDFs (pci-order mismatch, exit 3 family)");
    err.clear();
    ck.check(stage_order("", 1, err).empty() && err.find("no card") != std::string::npos, "stage_order refuses an empty --pci list");
    err.clear();
    ck.check(stage_order("0000:8b:00.0", 0, err).empty() && !err.empty(), "stage_order refuses --stages 0");
    const std::vector<StageCard> ab = stage_order("0000:8f:00.0,0000:8b:00.0", 2, err);
    const std::vector<StageCard> ba = stage_order("0000:8b:00.0,0000:8f:00.0", 2, err);
    ck.check(ab.size() == 2 && ba.size() == 2 && ab[0].bdf != ba[0].bdf,
             "the order matters: swapping --pci swaps the stage cards, so the device twin's per-stage BDF comparison (m3_device.cpp:157) "
             "would refuse the wrong card");
  }

  // ---- the tap comparison and the device-side gate copy ----------------------------------------------------------------------
  {
    const float ref[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    ck.check(rel_l2(ref, ref, 4) == 0.0, "rel_l2 of the same row is 0");
    const float zero[4] = {0, 0, 0, 0};
    const float nz[4] = {1, 0, 0, 0};
    ck.check(rel_l2(zero, zero, 4) == 0.0 && rel_l2(nz, zero, 4) == 1.0, "a zero reference row: any difference is total (1.0), no difference is exact (0)");
    const float got[4] = {2.5f, 2.0f, 2.0f, 2.0f};  // one element perturbed by 0.5 (exact in binary): sqrt(0.5^2 / 16) = 0.125
    const double r = rel_l2(got, ref, 4);
    ck.check(std::fabs(r - 0.125) < 1e-12, "rel_l2 of a perturbed row is 0.125 (the number the gate is compared against)");
    ck.check(gate_for(1e-4) == 1e-3 && std::fabs(gate_for(4e-3) - 1.2e-2) < 1e-12 && gate_for(0.0) == 1e-3,
             "gate_for (the device-side copy) = max(3 x host error, 1e-3), the same formula as the host twin's gate_of");
    const double gate = gate_for(4e-3);  // host error 4e-3 -> gate 1.2e-2
    ck.check(r > gate, "MUTATION caught (device side): the perturbed rel_l2 0.125 is ABOVE the gate 1.2e-2 -> the tap fails");
    ck.check(rel_l2(ref, ref, 4) <= gate, "the unperturbed row (0) is under the same gate -> it passes");
  }

  // ---- the greedy token verdict: margin < 0.05 WARN, above FAIL -----------------------------------------------------------------
  {
    const GreedyRow eq = greedy_row(0, 51119, 51119, 39.717, 39.707, "Paris");
    const GreedyRow warn = greedy_row(1, 671, 51119, 39.717, 39.707, "Paris");   // margin 0.01 < 0.05
    const GreedyRow fail = greedy_row(2, 671, 51119, 39.717, 39.217, "Paris");   // margin 0.5 > 0.05
    ck.check(eq.verdict == Verdict::Pass && warn.verdict == Verdict::Warn && fail.verdict == Verdict::Fail,
             "greedy_row: equal PASS, a miss at margin 0.01 WARN, a miss at margin 0.5 FAIL (the 0.05 rule of the task)");
    ck.check(std::string(verdict_name(Verdict::Pass)) == "PASS" && std::string(verdict_name(Verdict::Warn)) == "WARN" &&
                 std::string(verdict_name(Verdict::Fail)) == "FAIL",
             "verdict_name prints PASS / WARN / FAIL");
  }

  // ---- c542: balanced stage split with the side hand-off --------------------------------------------------------------------------
  {
    const std::vector<int> kv = {2, 8, 14, 20}, ix = {2, 8, 14, 20, 24, 28, 32, 36};
    auto span = [](const std::vector<std::vector<int>> &v) {
      std::string s;
      for (const auto &st : v) s += (s.empty() ? "" : "|") + std::to_string(st.front()) + "-" + std::to_string(st.back());
      return s;
    };
    ck.check(span(stage_layers_balanced(1, 40, kv, ix, 20)) == "0-39", "balanced split, 1 stage: 0-39");
    ck.check(span(stage_layers_balanced(2, 40, kv, ix, 20)) == "0-19|20-39", "balanced split, 2 stages: 0-19|20-39");
    ck.check(span(stage_layers_balanced(4, 40, kv, ix, 20)) == "0-7|8-19|20-31|32-39" || span(stage_layers_balanced(4, 40, kv, ix, 20)) == "0-7|8-19|20-27|28-39",
             "balanced split, 4 stages: a cut inside 20..39 (got " + span(stage_layers_balanced(4, 40, kv, ix, 20)) + ")");
    const auto s3 = stage_layers_balanced(3, 40, kv, ix, 20);
    bool legal3 = s3.size() == 3;
    for (size_t i = 1; i < s3.size(); ++i) {
      const int a = s3[i].front();
      const bool src = std::find(kv.begin(), kv.end(), a) != kv.end();
      legal3 = legal3 && (src || (s3[i - 1].front() <= 20 && s3[i - 1].back() >= 20));
    }
    ck.check(legal3, "balanced split, 3 stages: every cut is a kv source or follows the stage holding layer 20 (got " + span(s3) + ")");
    const auto s5 = stage_layers_balanced(5, 40, kv, ix, 20);
    ck.check(s5.size() == 5, "balanced split, 5 stages exists (" + span(s5) + ")");
    ck.check(stage_layers_balanced(10, 40, kv, ix, 20).empty(), "10 stages cannot be cut: empty");
  }

  // ---- c542: the margin rule (lead decision 10 Dec): FAIL only above BOTH the warn margin and the reference's own spread ------------
  {
    ck.check(flip_verdict(0.79, 0.05, 0.0) == Verdict::Fail, "flip_verdict: p2's margin 0.79 with no measured spread is a FAIL (the old 0.05 rule)");
    ck.check(flip_verdict(0.79, 0.05, 0.85) == Verdict::Warn, "flip_verdict: margin 0.79 inside a reference spread of 0.85 is a WARN");
    ck.check(flip_verdict(0.79, 0.05, 0.70) == Verdict::Fail, "flip_verdict: margin 0.79 above a reference spread of 0.70 is a FAIL");
    ck.check(flip_verdict(0.04, 0.05, 0.0) == Verdict::Warn && flip_verdict(0.05, 0.05, 0.0) == Verdict::Warn,
             "flip_verdict: a margin at or under 0.05 is a WARN whatever the spread (it must EXCEED both)");
    ck.check(flip_verdict(14.48, 0.05, 0.7) == Verdict::Fail, "flip_verdict: p0's decisive margin 14.48 is a FAIL even with p3's 0.7 spread");
    ck.check(flip_verdict(0.3, 0.05, 0.3) == Verdict::Warn, "flip_verdict: a margin equal to the spread does not exceed it: WARN");
    const std::string sp = dir + "/ref-spread.tsv";
    if (std::FILE *f = std::fopen(sp.c_str(), "w")) {
      std::fprintf(f, "# test\nprompt\tspread\tmax_dlogit\truns\np2\t0.85\t0.4\t2\np3\t0.70\t0.36\t3\n");
      std::fclose(f);
    }
    std::vector<std::pair<std::string, double>> spread;
    std::string err;
    ck.check(load_ref_spread(sp, spread, err) && spread.size() == 2 && std::fabs(ref_spread_of(spread, "p2", 0) - 0.85) < 1e-12 &&
                 std::fabs(ref_spread_of(spread, "p3", 0) - 0.70) < 1e-12 && ref_spread_of(spread, "p0", 0.25) == 0.25,
             "load_ref_spread reads p2 0.85 / p3 0.70; a prompt it does not list gets the floor");
    const std::string badf = dir + "/ref-spread-bad.tsv";
    if (std::FILE *f = std::fopen(badf.c_str(), "w")) {
      std::fprintf(f, "prompt\tspread\np2\t-1\n");
      std::fclose(f);
    }
    ck.check(!load_ref_spread(badf, spread, err) && !err.empty(), "load_ref_spread refuses a negative spread");
    const std::string nohdr = dir + "/ref-spread-nohdr.tsv";
    if (std::FILE *f = std::fopen(nohdr.c_str(), "w")) {
      std::fprintf(f, "p2\t0.85\n");
      std::fclose(f);
    }
    ck.check(!load_ref_spread(nohdr, spread, err) && !err.empty(), "load_ref_spread refuses a file without the header line");
    ck.check(!load_ref_spread(dir + "/no-such-spread.tsv", spread, err), "load_ref_spread: a missing file is reported, not read as empty");
  }

  // ---- the device-side readers: the golden json and the host tsv -----------------------------------------------------------------
  {
    GoldenPrompt gp;
    std::string err;
    ck.check(load_golden_top10(dir + "/full40-lo.json", "p0", gp, err) && gp.top10.size() == 3 && gp.top10[0].id == 51119 &&
                 std::fabs(gp.top10[0].logit - 39.717) < 1e-12 && gp.top10[0].text == "Paris",
             "load_golden_top10 reads the top10 (token 51119, logit 39.717, \"Paris\")");
    ck.check(!load_golden_top10(dir + "/full40-lo.json", "p9", gp, err) && !err.empty(), "load_golden_top10 refuses a prompt it cannot find");
    GoldenPrompt mut;
    ck.check(load_golden_top10(dir + "/mut/full40-lo.json", "p0", mut, err) && mut.top10.size() == 3 && mut.top10[0].id == 671,
             "MUTATION caught (device side): the perturbed golden top10 (671 first) is what the reader sees");
    std::vector<HostGateRow> rows;
    ck.check(load_host_tsv(dir + "/host-all.tsv", rows, err) && rows.size() == 4, "load_host_tsv reads the 4 data rows of host-all.tsv");
    const HostGateRow *h = find_host_row(rows, "p0/prefill/C/g1/fp4/mref", "layers.0/out_h");
    ck.check(h != nullptr && std::fabs(h->rel_l2 - 0.004) < 1e-12 && h->gate == 0.012 && h->pass == 1,
             "find_host_row finds one tap with its host rel_l2 0.004, gate 0.012, pass 1");
    ck.check(find_host_row(rows, "p0/prefill/C/g1/fp4/mref", "layers.31/out_h") == nullptr, "a tap the host run did not emit is not found");
    ck.check(!load_host_tsv(dir + "/NO-SUCH.tsv", rows, err) && !err.empty(), "load_host_tsv of a missing file fails with a message");
  }

  // ---- c537: the stage split (the last stage owns 20..39) and the golden json choice (-lo always wins) --------------------------
  {
    auto flat_ok = [](const std::vector<std::vector<int>> &v, int layers) {
      int next = 0;
      for (const auto &st : v) {
        if (st.empty()) return false;
        for (int l : st)
          if (l != next++) return false;
      }
      return next == layers;
    };
    const std::vector<int> kv = {2, 8, 14, 20};
    const auto s1 = stage_layers(1, 40, kv), s2 = stage_layers(2, 40, kv), s3 = stage_layers(3, 40, kv), s4 = stage_layers(4, 40, kv), s5 = stage_layers(5, 40, kv);
    ck.check(s1.size() == 1 && s1[0].size() == 40 && flat_ok(s1, 40), "stage_layers(1): all 40 layers on one card");
    ck.check(s2.size() == 2 && s2[0].back() == 19 && s2[1].front() == 20 && s2[1].back() == 39 && flat_ok(s2, 40), "stage_layers(2): 0..19 | 20..39");
    ck.check(s3.size() == 3 && s3[0].back() == 7 && s3[1].back() == 19 && s3[2].front() == 20 && flat_ok(s3, 40), "stage_layers(3): 0..7 | 8..19 | 20..39 (cuts only at kv sources)");
    ck.check(s4.size() == 4 && s4[0].back() == 7 && s4[1].back() == 13 && s4[2].back() == 19 && s4[3].front() == 20 && flat_ok(s4, 40),
             "stage_layers(4): 0..7 | 8..13 | 14..19 | 20..39 (layer 7 stays with its kv / top-k source 2; 20 with its readers 21..39)");
    ck.check(s5.size() == 5 && s5[0].back() == 1 && s5[1].front() == 2 && flat_ok(s5, 40), "stage_layers(5): 0..1 | 2..7 | 8..13 | 14..19 | 20..39");
    ck.check(stage_layers(6, 40, kv).empty() && stage_layers(0, 40, kv).empty(), "6 stages cannot be cut at kv sources, 0 stages: empty (the caller refuses)");
    {  // c537: the real p3 entry of full40-lo.json holds the texts "'" and "\"" (an escaped quote): the old reader lost the array
      const std::string pj = dir + "/p3.json";
      if (std::FILE *f = std::fopen(pj.c_str(), "w")) {
        std::fputs("{\n \"p3\": {\n  \"prompt\": [{\"role\": \"user\", \"content\": \"Say \\\"hi\\\" [x]\"}],\n  \"top10\": [\n   [\n    9,\n    41.8077,\n    \"'\"\n   ],\n"
                   "   [\n    4,\n    39.4826,\n    \"\\\"\"\n   ],\n   [\n    671,\n    33.11,\n    \"a]b,c\"\n   ]\n  ]\n }\n}\n", f);
        std::fclose(f);
      }
      GoldenPrompt g3;
      std::string e3;
      const bool ok3 = load_golden_top10(pj, "p3", g3, e3);
      ck.check(ok3 && g3.top10.size() == 3 && g3.top10[0].id == 9 && g3.top10[0].text == "'" && g3.top10[1].id == 4 && g3.top10[1].text == "\"" &&
                   g3.top10[2].id == 671 && g3.top10[2].text == "a]b,c" && std::fabs(g3.top10[1].logit - 39.4826) < 1e-9,
               "load_golden_top10 reads p3's shape: an escaped quote, ']' and ',' inside the texts (c537: the old reader refused it)");
    }
    const std::string gd = dir + "/gj";
    std::string err, cmd = "mkdir -p '" + gd + "'";
    (void)!std::system(cmd.c_str());
    bool wrong = false;
    ck.check(golden_json_path(gd, wrong, err).empty() && !err.empty(), "golden_json_path: neither file -> empty + a message");
    if (std::FILE *f = std::fopen((gd + "/full40-hi.json").c_str(), "w")) std::fclose(f);
    err.clear();
    ck.check(golden_json_path(gd, wrong, err) == gd + "/full40-hi.json" && wrong, "golden_json_path: -hi alone is used but flagged wrong");
    if (std::FILE *f = std::fopen((gd + "/full40-lo.json").c_str(), "w")) std::fclose(f);
    ck.check(golden_json_path(gd, wrong, err) == gd + "/full40-lo.json" && !wrong, "golden_json_path: -lo wins over -hi (c522 bug: -hi was picked first)");
  }

  ok += ck.ok;
  bad += ck.bad;
}

}  // namespace m3st
