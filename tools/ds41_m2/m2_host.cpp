// Xenithium · ds41 M2 runner: argument parsing, the dry run, the host self-test. HOST code (no SYCL, no Level Zero, never opens a device).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT, see NOTICE.
#include <sys/stat.h>

#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <set>
#include <tuple>

#include "device_weights.hpp"
#include "m2_common.hpp"
#include "m2_judge.hpp"
#include "runtime_plan.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/ds41/loader.hpp"

namespace fs = std::filesystem;
namespace d = xenithium::arch::deepseek41;
namespace ld = xenithium::arch::ds41;

namespace m2 {

std::vector<std::string> Job::files() const {
  if (run == "prefill") return {"prefill"};
  return {"prefill_part", "decode0", "decode1", "decode2"};
}

std::string usage_text() {
  return "usage: xenithium-ds41-m2 [--dry-run] [--selftest] [--pci 0000:8b:00.0] [--data DIR] [--jobs LIST | --preset window|window2|window3]\n"
         "         [--experts int4|xf4] [--xf4-dir DIR]\n"
         "         [--host-tsv FILE] [--host-tag /C/g1/int4/mref] [--out DIR] [--ctx N] [--budget-gib X] [--threads N] [--verify-sha]\n"
         "         [--fine] [--warn X] [--logits-gate X] [--host-factor 3] [--gate-floor 1e-3] [--thin-margin 0.5] [--no-pause-check] [--quiet-rows]\n"
         "  --jobs     prompt:run[@variant], comma separated: p0:prefill  p0:decode  p4:decode  pL:prefill@fq0   (default p0:prefill)\n"
         "             run prefill = one prefill call; decode = prefill_part + 3 decode steps; variant fq1 (default, fake quant on) or fq0\n"
         "  --preset window   p0:prefill,p0:decode,p4:decode,pL:prefill,pL:prefill@fq0  (the S5 / S6 steps of m2prep/WINDOW.md)\n"
         "  --preset window2  p0:prefill,p0:prefill@fq0,p0:decode,p4:decode,pL:prefill,pL:prefill@fq0  (window 2: adds p0 with fake quant off)\n"
         "  with --host-tsv: gated rows (attn/out, ffn/out, out_h, final hc_pre/norm) pass when rel_l2 <= max(host-factor x host error of the same call, gate-floor);\n"
         "             logits <= max(logits-gate, 1.5 x host); a greedy miss at a golden margin <= thin-margin is WARN, not FAIL; rows without a host row (fq0) are information only\n"
         "  --preset window3  window2's jobs + p4:decode@fq0, with --experts xf4 (DeepSeek's own fp4 experts, host tag /C/g1/fp4/mref): p0 / p4 / pL, fake quant on and off\n"
         "  --experts  expert weight format: int4 (default, converted w4g128) or xf4 (lossless mxfp4; needs the experts-xf4 files in --xf4-dir, see tools/ds41/convert.py --experts-format xf4)\n"
         "  --fine     per-op taps inside layers 0 and 2 (q_lora, kv, rope, compressor, indexer, core, wo_a; router, top-k, routed sum, shared expert): rows are information (ok / WARN at host-factor x host), the table lists the ops in execution order\n"
         "  --dry-run  everything except opening the device: file checks, plan, tap / golden coverage (opens no Level Zero / SYCL)\n"
         "GPU mode needs ZE_AFFINITY_MASK and ONEAPI_DEVICE_SELECTOR=level_zero:N set to the ONE card, sycl-ls style, and ~/octo-watch/PAUSE-DS;\n"
         "it refuses when more than one device is visible or the visible one is not --pci. One card, no peer access.\n";
}

static std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> o;
  size_t a = 0;
  while (a <= s.size()) {
    const size_t b = s.find(',', a);
    if (b != a) o.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
    if (b == std::string::npos) break;
    a = b + 1;
  }
  return o;
}

static bool parse_jobs(const std::string &s, std::vector<Job> &out, std::string &err) {
  for (const std::string &t : split(s)) {
    Job j;
    std::string x = t;
    const size_t at = x.find('@');
    if (at != std::string::npos) {
      j.variant = x.substr(at + 1);
      x.resize(at);
    }
    const size_t c = x.find(':');
    j.prompt = x.substr(0, c);
    j.run = c == std::string::npos ? "prefill" : x.substr(c + 1);
    static const std::set<std::string> prompts = {"p0", "p1", "p2", "p3", "p4", "p5", "pL"};
    if (!prompts.count(j.prompt)) { err = "bad prompt in job '" + t + "' (p0..p5, pL)"; return false; }
    if (j.run != "prefill" && j.run != "decode") { err = "bad run in job '" + t + "' (prefill|decode)"; return false; }
    if (j.variant != "fq1" && j.variant != "fq0") { err = "bad variant in job '" + t + "' (fq1|fq0)"; return false; }
    if (j.run == "decode" && j.prompt == "pL") { err = "pL has the prefill only"; return false; }
    out.push_back(j);
  }
  if (out.empty()) { err = "no jobs"; return false; }
  return true;
}

static bool valid_pci(const std::string &p) {  // dddd:bb:dd.f
  if (p.size() != 12 || p[4] != ':' || p[7] != ':' || p[10] != '.') return false;
  for (size_t i = 0; i < p.size(); ++i)
    if (i != 4 && i != 7 && i != 10 && !std::isxdigit(static_cast<unsigned char>(p[i]))) return false;
  return true;
}

std::vector<std::string> store_dirs(const Options &o) {
  std::vector<std::string> d = {o.data + "/m1", o.data + "/m2"};
  if (o.experts == "xf4") d.push_back(o.xf4_dir);
  return d;
}

int parse_args(int argc, char **argv, Options &o, std::string &err) {
  const char *h = std::getenv("HOME");
  const std::string home = h ? h : "";
  o.data = home + "/octoserver-tests/xenithium-upgrades/xen-ds41-data";
  o.pause_file = home + "/octo-watch/PAUSE-DS";
  std::string jobs = "p0:prefill";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { err = a + " needs a value"; return ""; }
      return argv[++i];
    };
    if (a == "--dry-run") o.dry_run = true;
    else if (a == "--selftest") o.selftest = true;
    else if (a == "--verify-sha") o.verify_sha = true;
    else if (a == "--no-pause-check") o.no_pause_check = true;
    else if (a == "--quiet-rows") o.quiet_rows = true;
    else if (a == "--preset") { const std::string v = val(); if (v == "window") jobs = "p0:prefill,p0:decode,p4:decode,pL:prefill,pL:prefill@fq0"; else if (v == "window2") jobs = "p0:prefill,p0:prefill@fq0,p0:decode,p4:decode,pL:prefill,pL:prefill@fq0"; else if (v == "window3") { jobs = "p0:prefill,p0:prefill@fq0,p0:decode,p4:decode,p4:decode@fq0,pL:prefill,pL:prefill@fq0"; o.preset = v; } else err = "unknown preset " + v; }
    else if (a == "--fine") o.fine = true;
    else if (a == "--jobs") jobs = val();
    else if (a == "--pci") o.pci = val();
    else if (a == "--data") o.data = val();
    else if (a == "--host-tsv") o.host_tsv = val();
    else if (a == "--host-tag") { o.host_tag = val(); o.host_tag_set = true; }
    else if (a == "--experts") { o.experts = val(); o.experts_set = true; }
    else if (a == "--xf4-dir") o.xf4_dir = val();
    else if (a == "--out") o.out_dir = val();
    else if (a == "--pause-file") o.pause_file = val();
    else if (a == "--ctx") o.max_ctx = std::atoll(val().c_str());
    else if (a == "--budget-gib") o.budget_gib = std::atof(val().c_str());
    else if (a == "--threads") o.threads = std::atoi(val().c_str());
    else if (a == "--warn") o.warn_rel_l2 = std::atof(val().c_str());
    else if (a == "--logits-gate") o.logits_gate = std::atof(val().c_str());
    else if (a == "--host-factor") o.host_factor = std::atof(val().c_str());
    else if (a == "--gate-floor") o.gate_floor = std::atof(val().c_str());
    else if (a == "--thin-margin") o.thin_margin = std::atof(val().c_str());
    else if (a == "--core-split") o.core_split = std::atoi(val().c_str());
    else if (a == "--help" || a == "-h") { err = ""; return 2; }
    else err = "unknown argument " + a;
    if (!err.empty()) return 2;
  }
  if (o.preset == "window3" && !o.experts_set) o.experts = "xf4";  // window3 is the fp4 window
  if (o.experts != "int4" && o.experts != "xf4") { err = "--experts int4|xf4"; return 2; }
  if (o.xf4_dir.empty()) o.xf4_dir = home + "/octoserver-tests/xenithium-upgrades/xen-ds41-data-xf4";
  if (o.experts == "xf4" && !o.host_tag_set) o.host_tag = "/C/g1/fp4/mref";  // the host run of the same weights
  if (!valid_pci(o.pci)) { err = "--pci must look like 0000:8b:00.0"; return 2; }
  if (o.threads < 1 || o.threads > 16) { err = "--threads 1..16 (octo rule)"; return 2; }
  if (o.max_ctx < 2 || o.max_ctx > 8192) { err = "--ctx 2..8192"; return 2; }
  if (o.budget_gib <= 0 || o.budget_gib > 29.8) { err = "--budget-gib 0..29.8"; return 2; }
  if (!parse_jobs(jobs, o.jobs, err)) return 2;
  return 0;
}

// ---- dry run ---------------------------------------------------------------------------------------------------------------------------
namespace {
struct Checks {
  int ok = 0, bad = 0;
  void check(bool c, const std::string &what) {
    std::printf("  [%s] %s\n", c ? "ok" : "BAD", what.c_str());
    (c ? ok : bad)++;
  }
};
double gib(uint64_t b) { return static_cast<double>(b) / 1073741824.0; }
uint64_t file_size(const std::string &p) {
  struct stat sb;
  return ::stat(p.c_str(), &sb) == 0 ? static_cast<uint64_t>(sb.st_size) : 0;
}
}  // namespace


// ---- m6: golden loopback of the fine taps ----------------------------------------------------------------------------------------------------
// Builds every fine tap the forward would emit for one golden file out of the golden tensors themselves and runs it through the judge: names,
// shapes, the derived goldens (rope slices, router score, routed sum), the id offsets and the prefix compare must all give rel_l2 0. No device.
namespace {
struct Loop {
  int rows = 0, bad = 0, na = 0, emitted = 0, expected = 0, missing = 0;
  double worst = 0;
  std::string worst_name, bad_names, na_names, missing_names, extra;
};
Loop fine_loopback(const Options &o, const d::Config &c, const std::vector<d::LayerRole> &roles, const std::string &path, bool prefill_expected) {
  Loop lr;
  e2e::St g = e2e::St::open(path);
  const int n = static_cast<int>(g.numel("embed/ids"));
  Options q = o;
  q.quiet_rows = true;
  q.host_tsv.clear();
  Judge j(q, c.vocab, o.layers.front());
  j.begin(std::string("loop/") + (path.find("/fq0/") != std::string::npos ? "fq0" : "fq1"), "loop", &g, n);
  for (int L : o.layers) {
    const d::LayerRole &r = roles.at(static_cast<size_t>(L));
    LayerShape sh;
    sh.kv_owner = r.kv_owner;
    sh.has_gate = r.has_gate;
    sh.index_keys = r.index_keys;
    sh.index_source = r.index_source;
    sh.prefill = n > 1;
    const std::string pre = "layers." + std::to_string(L);
    for (const FineSpec &fs : fine_specs(sh)) {
      const std::string name = pre + fs.suffix;
      ++lr.expected;
      auto emit_f = [&](const std::vector<float> &v, int64_t rows, int64_t cols, const char *dt) {
        if (std::strcmp(dt, "bf16") == 0) {
          std::vector<uint16_t> b(v.size());
          for (size_t i = 0; i < v.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            b[i] = static_cast<uint16_t>(u >> 16);  // golden values are exact bf16
          }
          j.on_tap(name, b.data(), "bf16", rows, cols);
        } else j.on_tap(name, v.data(), "f32", rows, cols);
        ++lr.emitted;
      };
      if (fs.suffix == ".ffn.gate/score") {
        if (!g.has(pre + ".ffn.gate/router_logits")) { ++lr.missing; lr.missing_names += " " + name; continue; }
        std::vector<float> v = g.f32(pre + ".ffn.gate/router_logits");
        for (float &x : v) x = static_cast<float>(std::sqrt(x > 20.0f ? static_cast<double>(x) : std::log1p(std::exp(static_cast<double>(x)))));
        emit_f(v, n, static_cast<int64_t>(v.size()) / n, "f32");
        continue;
      }
      if (fs.suffix == ".ffn/routed_sum") {
        std::vector<float> v;
        std::string why;
        if (!j.routed_golden(L, n, v, why)) { lr.na_names += " " + name + " (" + why + ")"; continue; }
        // independent of the judge's own derivation: routed + shared must give the stored ffn/out within bf16 rounding
        if (g.has(pre + ".ffn.shared_experts/out")) {
          const std::vector<float> sh_out = g.f32(pre + ".ffn.shared_experts/out"), fo = g.f32(pre + ".ffn/out");
          double sd = 0, sf = 0;
          for (size_t i = 0; i < fo.size() && i < v.size() && i < sh_out.size(); ++i) {
            const double t = static_cast<double>(round_bf16(v[i] + sh_out[i])) - fo[i];
            sd += t * t;
            sf += static_cast<double>(fo[i]) * fo[i];
          }
          char b[96];
          std::snprintf(b, sizeof b, " L%d routed+shared vs ffn/out rel_l2 %.2e;", L, sf > 0 ? std::sqrt(sd / sf) : 0.0);
          lr.extra += b;
          if (sf > 0 && std::sqrt(sd / sf) > 1e-2) { ++lr.bad; lr.bad_names += " " + name + "(routed+shared != ffn/out)"; }
        }
        emit_f(v, n, static_cast<int64_t>(v.size()) / n, "f32");
        continue;
      }
      if (!g.has(name)) {
        ++lr.missing;
        lr.missing_names += " " + name;
        continue;
      }
      if (std::strcmp(fs.dtype, "i32") == 0) {
        std::vector<int64_t> v = g.i64(name);
        const int64_t gc = static_cast<int64_t>(v.size()) / n;
        int64_t cols = gc, offset = 0;
        if (fs.suffix == ".attn.indexer/out") {  // ours: raw key rows, topk columns, -1 fill; the golden has window offset added
          const int64_t width = g.info(pre + ".attn.indexer/topk.in").shape.back();
          offset = g.info(pre + ".attn/sparse_attn.kv").shape.at(1) - width;
          cols = std::max<int64_t>(c.index_topk, gc);
          for (int64_t id : v)
            if (id >= 0 && (id - offset < 0 || id - offset >= width)) { ++lr.bad; lr.bad_names += " " + name + "(id-offset outside the key rows)"; break; }
        }
        std::vector<int32_t> ids(static_cast<size_t>(n * cols), -1);
        for (int t = 0; t < n; ++t)
          for (int64_t k = 0; k < gc; ++k) {
            const int64_t id = v[static_cast<size_t>(t * gc + k)];
            ids[static_cast<size_t>(t * cols + k)] = id < 0 ? -1 : static_cast<int32_t>(id - offset);
          }
        j.on_tap(name, ids.data(), "i32", n, cols);
        ++lr.emitted;
        continue;
      }
      std::vector<float> v = g.f32(name);
      int64_t rows = n, cols = static_cast<int64_t>(v.size()) / n;
      if (fs.suffix == ".attn/sparse_attn.kv") { cols = 512; v.resize(static_cast<size_t>(n) * 512); }
      else if (fs.suffix == ".attn.compressor.norm/out" || fs.suffix == ".attn/fakequant_fp4_b16.out") { cols = 512; rows = static_cast<int64_t>(v.size()) / 512; }
      else if (fs.suffix == ".attn.indexer/fakequant_fp4_b32.out") { cols = 128; rows = static_cast<int64_t>(v.size()) / 128; }
      emit_f(v, rows, cols, fs.dtype);
    }
  }
  for (const Row &r : j.rows()) {
    ++lr.rows;
    if (r.status == "n/a") { ++lr.na; lr.na_names += " " + r.tensor + " (" + r.note + ")"; continue; }
    if (r.s.rel_l2 > lr.worst) { lr.worst = r.s.rel_l2; lr.worst_name = r.tensor; }
    if (r.s.rel_l2 > 1e-6 || r.s.n_nonfinite_mismatch || r.status == "FAIL" || r.status == "WARN") { ++lr.bad; lr.bad_names += " " + r.tensor + (r.note.empty() ? "" : " (" + r.note + ")"); }
  }
  (void)prefill_expected;
  return lr;
}
}  // namespace

int dry_run(const Options &o) {
  Checks ck;
  std::printf("xenithium-ds41-m2 --dry-run: nothing below opens Level Zero or SYCL (device build: %s)\n", device_build() ? "linked, not used" : "no device code in this binary");
  std::printf("card      %s (one device, no peer access, no multi-card)\n", o.pci.c_str());
  std::printf("data      %s\n", o.data.c_str());
  std::printf("experts   %s%s%s, host tag %s\n", o.experts.c_str(), o.experts == "xf4" ? ", xf4 dir " : " (converted w4g128 files)", o.experts == "xf4" ? o.xf4_dir.c_str() : "", o.host_tag.c_str());
  std::printf("jobs      ");
  for (const Job &j : o.jobs) std::printf("%s ", j.text().c_str());
  std::printf("\nlayers    0 2 + head, ctx %lld, core_split %d, expert repack threads %d, sha %s\n", static_cast<long long>(o.max_ctx), o.core_split, o.threads, o.verify_sha ? "verified on load" : "not re-hashed (the loader test did)");

  std::printf("\n[1] environment (read only)\n");
  const char *am = std::getenv("ZE_AFFINITY_MASK"), *ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
  std::printf("  ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s (GPU mode refuses to start unless both pin one card)\n", am ? am : "(unset)", ds ? ds : "(unset)");
  std::printf("  PAUSE-DS %s: %s (GPU mode refuses without it: the cron watchdog restarts DeepSeek within a minute)\n", o.pause_file.c_str(), fs::exists(o.pause_file) ? "present" : "absent");
  ck.check(true, "device section skipped (dry run)");

  std::printf("\n[2] converted model files\n");
  try {
    const ld::Store st = ld::Store::open(store_dirs(o));
    const bool xf4 = o.experts == "xf4";
    const d::Config &c = st.config();
    uint64_t total = 0;
    for (int L : o.layers) {
      ck.check(st.has_layer(L) && (xf4 ? st.has_experts_xf4(L) : st.has_experts(L)), "layer " + std::to_string(L) + ": trunk and " + o.experts + " expert files in the store");
      for (const char *kind : {"trunk-L", xf4 ? "experts-xf4-L" : "experts-L"}) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "%s%02d.safetensors", kind, L);
        uint64_t sz = file_size(o.data + "/m1/" + nm);
        if (!sz) sz = file_size(o.data + "/m2/" + nm);
        if (!sz) sz = file_size(o.xf4_dir + "/" + nm);
        total += sz;
        ck.check(sz > 0, std::string(nm) + " " + std::to_string(gib(sz)).substr(0, 6) + " GiB");
      }
    }
    for (const char *t : {"embed.weight", "head.weight", "norm.weight"}) ck.check(st.find(t) != nullptr, std::string("top tensor ") + t);
    total += file_size(o.data + "/m1/top.safetensors");
    std::printf("  read from disk on a GPU run: about %.1f GiB (experts are re-packed on the host, %d threads)\n", gib(total), o.threads);
    if (xf4) {  // one real expert through the loader and the repack: shapes, dtypes, slot size, and a byte-exact spot check of the tile packing
      try {
        ld::HostAllocator ha;
        ld::Loader lo(st, ha, ld::LoadOptions{});
        const int L = o.layers.front();
        const ld::ExpertBlobXF4 e = lo.load_expert_xf4(L, 0);
        const ld::ExpertSlot slot = ld::ExpertSlot::make(c.hidden, c.moe_inter, ld::ExpertFmt::xf4);
        std::vector<uint8_t> out(static_cast<size_t>(slot.bytes), 0);
        ld::repack_expert_xf4(e.gate, e.up, e.down, c.hidden, c.moe_inter, slot, out.data());
        const int64_t ntile = 2 * c.moe_inter / 16;
        // column 17 of up (packed column inter + 17), k pair 130: group 1, kg 2 -> byte (kg / 2) * 16 + lane inside tile (1 * ntile + col / 16)
        const int64_t col = c.moe_inter + 17, kx = 130;
        const uint8_t got = out[static_cast<size_t>(slot.gu_codes + ((kx / 128) * ntile + col / 16) * 1024 + ((kx % 128) / 2) * 16 + col % 16)];
        ck.check(got == e.up.w[17 * (c.hidden / 2) + kx / 2], "xf4: expert 0 of layer " + std::to_string(L) + " loads, repacks into a " + std::to_string(slot.bytes) + " B slot, tile byte spot check");
      } catch (const std::exception &ex) {
        ck.check(false, std::string("xf4 expert 0: ") + ex.what());
      }
    }
    ck.check(c.hidden == 5120 && c.vocab == 129280 && c.hc_mult == 4, "config: hidden 5120, vocab 129280, hc_mult 4");

    int max_rows = 1;
    int64_t max_ctx_need = 1;
    // golden coverage first: it gives the row counts the plan needs
    std::printf("\n[3] golden coverage: every tap the forward emits against the golden tensors\n");
    const auto taps = expected_taps(o.layers, c.hidden, c.hc_mult, c.vocab);
    for (const Job &j : o.jobs) {
      int64_t pos = 0;
      for (const std::string &f : j.files()) {
        const std::string path = o.data + "/golden/" + j.variant + "/" + j.prompt + "/" + f + ".safetensors";
        if (!fs::exists(path)) { ck.check(false, path + " missing"); continue; }
        e2e::St g = e2e::St::open(path);
        const int n = static_cast<int>(g.numel("embed/ids"));
        max_rows = std::max(max_rows, n);
        pos += n;
        int found = 0, wrong = 0;
        std::string missing;
        for (const TapSpec &t : taps) {
          const std::string gn = golden_name(g, t.name);
          if (gn.empty()) { missing += " " + t.name; continue; }
          // rows: n for most taps; final/hc_pre, final/norm, final/logits are the last head_rows rows (the golden has 1 .. n of them)
          const bool tail = t.name.rfind("final/", 0) == 0;
          const int64_t have = g.numel(gn);
          const int64_t cols = t.name == "embed" ? t.cols / c.hc_mult : t.cols;  // the golden has the embedding once, the forward fans it out to 4 streams
          const bool okay = tail ? (have % cols == 0 && have / cols >= 1 && have / cols <= n) : have == static_cast<int64_t>(n) * cols;
          if (!okay) { ++wrong; missing += " (wrong size: " + t.name + ")"; }
          else ++found;
        }
        char what[256];
        std::snprintf(what, sizeof what, "%s/%s/%s: n=%d, %d of %zu taps match a golden tensor in size%s%s (golden has %zu tensors)", j.variant.c_str(), j.prompt.c_str(), f.c_str(), n, found, taps.size(), wrong ? ", WRONG SIZE" : "", missing.c_str(),
                      g.tensors().size());
        ck.check(found == static_cast<int>(taps.size()) && !wrong, what);
      }
      max_ctx_need = std::max(max_ctx_need, pos);
      ck.check(pos <= o.max_ctx, j.text() + ": " + std::to_string(pos) + " positions fit ctx " + std::to_string(o.max_ctx) + (pos > 2047 ? " (above 2047: untested)" : ""));
    }
    {
      std::printf("\n[4] VRAM plan (truncated model, one card, ctx %lld, %d rows per call)\n", static_cast<long long>(o.max_ctx), max_rows);
      ld::PlanOptions po = ld::truncated_plan_options();
      po.ctx = o.max_ctx;
      po.rows = max_rows;
      const ld::Plan p = ld::make_plan(c, po);
      std::fputs(ld::format_plan(p).c_str(), stdout);
      std::fputc('\n', stdout);
      ck.check(p.fits, "plan fits one card");
      if (o.experts == "xf4") {  // c220 m6prep: runtime_plan still prices an int4 blob (18.25 MB); the xf4 slot is bigger (e8m0 bytes), so check it here
        const ld::ExpertSlot xs = ld::ExpertSlot::make(c.hidden, c.moe_inter, ld::ExpertFmt::xf4);
        const double need = static_cast<double>(xs.bytes) * c.experts_of(0) * 2 / (1024.0 * 1024 * 1024);  // 2 layers (0, 2), every expert hot on the card
        const double room = p.room_gib.empty() ? 0 : p.room_gib[0];
        char w[400];
        std::snprintf(w, sizeof w, "xf4 experts: slot %lld B (int4 plan line %lld B), %.2f GiB for 2 x %d experts, room left %.2f GiB (the plan line above is int4-priced)", static_cast<long long>(xs.bytes), static_cast<long long>(p.expert_bytes), need, c.experts_of(0), room);
        ck.check(need <= room, w);
      }
      ck.check(o.budget_gib >= 0, "allocator budget " + std::to_string(o.budget_gib).substr(0, 5) + " GiB (a refusal at this line is a bug, not a driver error)");
    }
    std::printf("\n[5] untapped golden intermediates (the forward does not expose them; not compared, listed so nobody assumes they are)\n");
    {
      const Job &j = o.jobs.front();
      const std::string path = o.data + "/golden/" + j.variant + "/" + j.prompt + "/" + j.files().front() + ".safetensors";
      if (fs::exists(path)) {
        e2e::St g = e2e::St::open(path);
        std::set<std::string> tapped;
        for (const TapSpec &t : taps) tapped.insert(golden_name(g, t.name));
        size_t other = 0, experts = 0;
        for (const auto &kv : g.tensors()) {
          if (tapped.count(kv.first)) continue;
          (kv.first.find(".experts.") != std::string::npos ? experts : other)++;
        }
        std::printf("  %zu tensors not tapped (+ %zu per-expert probes): per-op rows (hc mixes, q/kv paths, rope, compressor, indexer, core, wo, router, shared expert)\n", other, experts);
        std::printf("  with --fine the forward emits about 14 (layer 0) + 24 (layer 2) of them per prefill call: see [5b]. Without it: %zu taps per call.\n", taps.size());
      }
    }
    if (o.fine) {
      std::printf("\n[5b] fine taps (--fine): golden loopback, every per-op tap built from the golden tensors and judged; each row must be exact (rel_l2 0)\n");
      const std::vector<d::LayerRole> roles = d::role_table(c);
      for (const Job &j : o.jobs)
        for (const std::string &f : j.files()) {
          const std::string path = o.data + "/golden/" + j.variant + "/" + j.prompt + "/" + f + ".safetensors";
          if (!fs::exists(path)) continue;
          const Loop lr = fine_loopback(o, c, roles, path, f.rfind("decode", 0) != 0);
          const bool prefill_call = f.rfind("decode", 0) != 0;
          char what[512];
          std::snprintf(what, sizeof what, "%s/%s/%s: %d fine taps of %d expected (%d with no golden tensor), %d rows judged, worst rel_l2 %.1e%s%s, n/a %d%s%s", j.variant.c_str(), j.prompt.c_str(), f.c_str(), lr.emitted, lr.expected, lr.missing, lr.rows,
                        lr.worst, lr.worst_name.empty() ? "" : (" at " + lr.worst_name).c_str(), lr.bad ? (", BAD:" + lr.bad_names).c_str() : "", lr.na, !lr.na_names.empty() ? (":" + lr.na_names).c_str() : "", lr.extra.empty() ? "" : (" |" + lr.extra).c_str());
          ck.check(lr.bad == 0 && (!prefill_call || lr.missing == 0), what);
          if (lr.missing) std::printf("      no golden for:%s\n", lr.missing_names.c_str());
        }
    }
    std::printf("\n[6] what a GPU run does, in order\n");
    std::printf("  S0 sanity: ZE env + PAUSE-DS, exactly one visible device, BDF == %s, local_mem_size >= attention core SLM (53,696 B = 52.4 KiB after the sub-tile change; the device build prints the exact size), VRAM\n", o.pci.c_str());
    std::printf("  S1 upload: trunk + 384 experts (%s) of layers 0, 2, embed, head, norm through the budgeted SYCL allocator (heartbeat every 15 s)\n", o.experts.c_str());
    std::printf("  S2 per job: Forward (fake quant per variant), SeqState, run, taps compared as they arrive, summary table + TSV in %s\n", o.out_dir.c_str());
    std::printf("  S3 exit: queues drained, buffers freed (leak check), device closed. Exit 0 only when every gated row and every greedy token passes.\n");
  } catch (const std::exception &e) {
    ck.check(false, std::string("exception: ") + e.what());
  }
  std::printf("\ndry-run: %d ok, %d bad -> %s\n", ck.ok, ck.bad, ck.bad ? "NOT READY" : "READY (host side)");
  return ck.bad ? 1 : 0;
}

// ---- self test -------------------------------------------------------------------------------------------------------------------------
namespace {
void write_st(const std::string &path, const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> &ts) {
  std::string hdr = "{";
  size_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    const auto &[name, dt, shape, data] = ts[i];
    hdr += (i ? "," : "") + std::string("\"") + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[";
    for (size_t k = 0; k < shape.size(); ++k) hdr += (k ? "," : "") + std::to_string(shape[k]);
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + data.size()) + "]}";
    off += data.size();
  }
  hdr += "}";
  while (hdr.size() % 8) hdr += ' ';
  FILE *f = std::fopen(path.c_str(), "wb");
  const uint64_t n = hdr.size();
  std::fwrite(&n, 8, 1, f);
  std::fwrite(hdr.data(), 1, hdr.size(), f);
  for (const auto &t : ts) std::fwrite(std::get<3>(t).data(), 1, std::get<3>(t).size(), f);
  std::fclose(f);
}
std::vector<uint8_t> bf16_bytes(const std::vector<float> &v) {
  std::vector<uint8_t> b(v.size() * 2);
  for (size_t i = 0; i < v.size(); ++i) {
    uint32_t u;
    std::memcpy(&u, &v[i], 4);
    const uint16_t h = static_cast<uint16_t>(u >> 16);  // v holds exact bf16 values
    std::memcpy(&b[i * 2], &h, 2);
  }
  return b;
}
std::vector<uint8_t> f32_bytes(const std::vector<float> &v) {
  std::vector<uint8_t> b(v.size() * 4);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}
}  // namespace

int selftest() {
  int bad = 0;
  auto t = [&](bool c, const char *w) {
    std::printf("  [%s] %s\n", c ? "ok" : "BAD", w);
    bad += !c;
  };
  std::printf("xenithium-ds41-m2 --selftest (synthetic golden, host only)\n");
  t(round_bf16(1.0f + 1.0f / 256) == 1.0f && round_bf16(1.0f + 3.0f / 256) == 1.015625f, "round_bf16 is round-to-nearest-even");
  t(bf16_to_f(0x3f80) == 1.0f, "bf16_to_f");
  const std::string dir = "/tmp/ds41-m2-selftest";
  std::filesystem::create_directories(dir);
  const int V = 16, H = 2, N = 2;
  std::vector<float> emb(N * 4 * H), out_h(N * 4 * H), attn(N * H), lg(V);
  for (size_t i = 0; i < emb.size(); ++i) emb[i] = round_bf16(0.25f * static_cast<float>(i + 1));
  out_h = emb;
  std::vector<float> ge(N * H), emb4(N * 4 * H);  // embedding once (golden) and fanned out to 4 streams (the forward's tap)
  for (size_t i = 0; i < ge.size(); ++i) ge[i] = round_bf16(0.5f * static_cast<float>(i + 1));
  for (int t = 0; t < N; ++t)
    for (int k = 0; k < 4; ++k)
      for (int i = 0; i < H; ++i) emb4[static_cast<size_t>((t * 4 + k) * H + i)] = ge[static_cast<size_t>(t * H + i)];
  for (size_t i = 0; i < attn.size(); ++i) attn[i] = round_bf16(0.5f + static_cast<float>(i));
  for (int i = 0; i < V; ++i) lg[static_cast<size_t>(i)] = static_cast<float>(i % 7) + 0.01f * static_cast<float>(i);
  lg[9] = 20.f;  // golden argmax 9
  std::vector<uint8_t> ids(16, 0);  // two int64 token ids
  write_st(dir + "/g.safetensors", {{"embed/ids", "I64", {1, N}, ids}, {"embed/out", "BF16", {1, N, H}, bf16_bytes(ge)}, {"layers.0/in_h", "BF16", {1, N, 4, H}, bf16_bytes(emb)},
                                    {"layers.0/out_h", "BF16", {1, N, 4, H}, bf16_bytes(out_h)}, {"layers.0.attn/out", "BF16", {1, N, H}, bf16_bytes(attn)}, {"final/logits", "F32", {1, 1, V}, f32_bytes(lg)}});
  e2e::St g = e2e::St::open(dir + "/g.safetensors");
  t(golden_name(g, "embed") == "embed/out" && golden_name(g, "layers.0/in_h") == "layers.0/in_h" && golden_name(g, "nope").empty(), "tap -> golden name mapping");
  t(expected_taps({0, 2}, 5120, 4, 129280).size() == 16, "16 taps for layers 0 and 2 (1 + 2 x 6 + 3)");

  Options o;
  o.quiet_rows = true;
  Judge j(o, V, 0);
  auto bf = [&](const std::vector<float> &v) { return bf16_bytes(v); };
  // run 1: everything exact, attn/out arrives as f32 with a tiny error that rounds to the golden bf16, logits equal
  j.begin("self/exact", "self/exact", &g, N);
  { auto b = bf(emb); auto e4 = bf(emb4); j.on_tap("embed", e4.data(), "bf16", N, 4 * H); j.on_tap("layers.0/in_h", b.data(), "bf16", N, 4 * H); j.on_tap("layers.0/out_h", b.data(), "bf16", N, 4 * H); }
  { std::vector<float> a = attn; for (float &x : a) x += 1e-4f * x; j.on_tap("layers.0.attn/out", a.data(), "f32", N, H); }
  j.on_tap("final/logits", lg.data(), "f32", 1, V);
  j.end();
  t(j.runs().back().ok && j.runs().back().fail == 0 && j.runs().back().pass == 5, "exact run: 3 exact + out_h + logits gates + greedy pass (5 PASS rows)");
  // run 2: out_h off by 5% in one element -> FAIL, and a wrong greedy token
  j.begin("self/bad", "self/bad", &g, N);
  { auto e4 = bf(emb4); j.on_tap("embed", e4.data(), "bf16", N, 4 * H); }
  { std::vector<float> b = out_h; b[3] = round_bf16(b[3] * 1.5f); auto q = bf(b); j.on_tap("layers.0/out_h", q.data(), "bf16", N, 4 * H); }
  { std::vector<float> l2 = lg; l2[3] = 30.f; j.on_tap("final/logits", l2.data(), "f32", 1, V); }
  j.end();
  const RunSummary &r = j.runs().back();
  t(!r.ok && r.fail >= 3 && r.ours_tok == 3 && r.gold_tok == 9 && r.first_bad == "layers.0/out_h", "bad run: out_h FAIL, logits FAIL, greedy 3 vs 9, first bad op = layers.0/out_h");
  t(!j.all_ok(), "all_ok false when a run fails");
  // run 3 (m5): host-derived gates from a synthetic host TSV: gate = max(3 x host, 1e-3); a thin greedy miss is WARN, not FAIL
  {
    const std::string tsv = dir + "/host.tsv";
    {
      std::ofstream f(tsv);
      f << "tag\ttensor\tn\tmax_abs\tmean_abs\trel_l2\tcosine\n";
      f << "h/x/C/g1/int4/mref\tlayers.0.attn/out\t1\t0\t0\t0.001\t1\n";
      f << "h/x/C/g1/int4/mref\tlayers.0/out_h\t1\t0\t0\t0\t1\n";
      f << "h/x/C/g1/int4/mref\tfinal/logits[last pos]\t1\t0\t0\t0.1\t1\n";
    }
    Options oh = o;
    oh.host_tsv = tsv;
    oh.host_tag = "/C/g1/int4/mref";
    Judge jh(oh, V, 0);
    jh.begin("self/host", "h/x", &g, N);
    { std::vector<float> a = attn; for (float &x : a) x += 0.02f * x; jh.on_tap("layers.0.attn/out", a.data(), "f32", N, H); }  // about 2e-2 rel_l2: above 3 x 1e-3
    { std::vector<float> b = out_h; b[3] = round_bf16(b[3] * 1.5f); auto q = bf(b); jh.on_tap("layers.0/out_h", q.data(), "bf16", N, 4 * H); }  // far above the 1e-3 floor
    jh.end();
    int nfail = 0;
    for (const Row &rr : jh.rows()) nfail += rr.status == "FAIL";
    t(nfail == 2 && !jh.runs().back().ok, "host mode: attn/out above 3x host and out_h above the floor both FAIL");
    Judge jg(oh, V, 0);
    jg.begin("self/hostok", "h/x", &g, N);
    { std::vector<float> a = attn; for (float &x : a) x += 0.002f * x; jg.on_tap("layers.0.attn/out", a.data(), "f32", N, H); }  // 2e-3 <= 3e-3: PASS
    jg.end();
    t(jg.rows().back().status == "PASS" && jg.rows().back().limit > 2.9e-3 && jg.rows().back().limit < 3.1e-3, "host mode: attn/out gate = 3 x host 1e-3 = 3e-3, 2e-3 passes");
    Options ot = oh;
    ot.thin_margin = 100.0;  // the synthetic golden margin is about 13: treat it as thin
    Judge jt(ot, V, 0);
    jt.begin("self/thin", "h/x", &g, N);
    { std::vector<float> l3 = lg; l3[9] = 20.f; l3[3] = 20.f; jt.on_tap("final/logits", l3.data(), "f32", 1, V); }  // wrong token (3, tie won by the lower id), golden margin about 13 <= 100
    jt.end();
    bool warn_row = false;
    for (const Row &rr : jt.rows()) warn_row |= (rr.tensor == "final/logits[greedy token]" && rr.status == "WARN");
    t(warn_row && jt.runs().back().ours_tok == 3, "thin-margin greedy miss is WARN");
  }

  // ---- m6: fine taps on a synthetic layer-0 golden (H 4, 8 experts, top-2, 2 tokens, one 512-wide head) ----------------------------------------
  {
    const int R = 2, H4 = 4, NE = 8, K = 2;
    t(op_info("layers.2.attn.indexer/out").layer == 2 && op_info("layers.2.attn.indexer/out").fine && op_info("layers.2.attn.indexer/out").op == "indexer select (top-k ids)" && !op_info("layers.0/out_h").fine &&
          op_info("layers.0.attn/out").group == "attn" && op_info("final/logits").group == "head",
      "op_info names ops, fine flag only on the per-op taps");
    LayerShape l0, l2;
    l2.kv_owner = l2.has_gate = l2.index_keys = l2.index_source = true;
    t(fine_specs(l0).size() == 14 && fine_specs(l2).size() == 24, "fine taps per call: layer 0 has 14, layer 2 has 24 (prefill)");
    l0.prefill = false;
    t(fine_specs(l0).size() == 13, "decode call: no linear kv rows (13)");
    auto bfv = [&](std::vector<float> v) { for (float &x : v) x = round_bf16(x); return v; };
    std::vector<float> kv(3 * 512), q(R * 512), rl(R * NE), o1(H4), o3(2 * H4), o5(H4), sh(R * H4), fo(R * H4);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = 0.01f * static_cast<float>(i % 97) - 0.3f;
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.02f * static_cast<float>(i % 53) - 0.5f;
    for (size_t i = 0; i < rl.size(); ++i) rl[i] = 0.3f * static_cast<float>(i) - 2.0f;
    for (size_t i = 0; i < 4; ++i) { o1[i] = 1.f + static_cast<float>(i); o5[i] = 10.f * static_cast<float>(i + 1); }
    for (size_t i = 0; i < 8; ++i) o3[i] = 0.5f * static_cast<float>(i + 1);
    for (size_t i = 0; i < sh.size(); ++i) sh[i] = 0.25f * static_cast<float>(i + 1);
    std::vector<float> y(R * H4);  // routed: token 0 = e1 + e3 row 0, token 1 = e3 row 1 + e5 (ascending ids)
    for (int d = 0; d < H4; ++d) { y[static_cast<size_t>(d)] = o1[static_cast<size_t>(d)] + o3[static_cast<size_t>(d)]; y[static_cast<size_t>(H4 + d)] = o3[static_cast<size_t>(H4 + d)] + o5[static_cast<size_t>(d)]; }
    for (size_t i = 0; i < fo.size(); ++i) fo[i] = round_bf16(y[i] + sh[i]);
    std::vector<uint8_t> gid(4 * 8), gw;  // ids [[3,1],[3,5]] as int64
    const int64_t gi[4] = {3, 1, 3, 5};
    std::memcpy(gid.data(), gi, 32);
    std::vector<float> w4 = {0.6f, 0.4f, 0.7f, 0.3f};
    std::vector<float> rope_q(R * 64), rope_kv(R * 64);
    for (int r = 0; r < R; ++r)
      for (int i = 0; i < 64; ++i) { rope_q[static_cast<size_t>(r * 64 + i)] = round_bf16(bfv(q)[static_cast<size_t>(r * 512 + 448 + i)]); rope_kv[static_cast<size_t>(r * 64 + i)] = round_bf16(bfv(kv)[static_cast<size_t>(r * 512 + 448 + i)]); }
    write_st(dir + "/f.safetensors",
             {{"embed/ids", "I64", {1, R}, std::vector<uint8_t>(16, 0)}, {"layers.0.attn/sparse_attn.q", "BF16", {1, R, 1, 512}, bf16_bytes(bfv(q))}, {"layers.0.attn/rope.out", "BF16", {1, R, 1, 64}, bf16_bytes(rope_q)},
              {"layers.0.attn/sparse_attn.kv", "BF16", {1, 3, 512}, bf16_bytes(bfv(kv))}, {"layers.0.attn/rope.out#1", "BF16", {1, R, 64}, bf16_bytes(rope_kv)},
              {"layers.0.ffn.gate/router_logits", "F32", {R, NE}, f32_bytes(rl)}, {"layers.0.ffn.gate/out.1", "I64", {R, K}, gid}, {"layers.0.ffn.gate/out.0", "F32", {R, K}, f32_bytes(w4)},
              {"layers.0.ffn.experts.1/out", "BF16", {1, H4}, bf16_bytes(o1)}, {"layers.0.ffn.experts.3/out", "BF16", {2, H4}, bf16_bytes(o3)}, {"layers.0.ffn.experts.5/out", "BF16", {1, H4}, bf16_bytes(o5)},
              {"layers.0.ffn.shared_experts/out", "BF16", {R, H4}, bf16_bytes(bfv(sh))}, {"layers.0.ffn/out", "BF16", {1, R, H4}, bf16_bytes(fo)}});
    e2e::St gf = e2e::St::open(dir + "/f.safetensors");
    Options of = o;
    of.quiet_rows = std::getenv("M2_DEBUG") == nullptr;
    Judge jf(of, V, 0);
    auto run_fine = [&](Judge &jj, bool swap_id, bool bad_q) {
      jj.begin("fine/x", "fine/x", &gf, R);
      std::vector<float> qq = bfv(q);
      if (bad_q) for (size_t i = 448; i < 512; ++i) qq[i] *= 1.5f;  // damages the rope slice of token 0 only
      auto bq = bf16_bytes(qq), bkv = bf16_bytes(bfv(std::vector<float>(kv.begin(), kv.begin() + 2 * 512)));
      jj.on_tap("layers.0.attn/sparse_attn.q", bq.data(), "bf16", R, 512);
      jj.on_tap("layers.0.attn/sparse_attn.kv", bkv.data(), "bf16", R, 512);
      std::vector<float> sc(rl.size());
      for (size_t i = 0; i < sc.size(); ++i) sc[i] = static_cast<float>(std::sqrt(std::log1p(std::exp(static_cast<double>(rl[i])))));
      jj.on_tap("layers.0.ffn.gate/score", sc.data(), "f32", R, NE);
      int32_t ids[4] = {3, 1, 3, 5};
      if (swap_id) ids[3] = 6;  // token 1 picks 6 instead of 5
      jj.on_tap("layers.0.ffn.gate/out.1", ids, "i32", R, K);
      jj.on_tap("layers.0.ffn.gate/out.0", w4.data(), "f32", R, K);
      jj.on_tap("layers.0.ffn/routed_sum", y.data(), "f32", R, H4);
      jj.on_tap("layers.0.ffn.shared_experts/out", sh.data(), "f32", R, H4);
      jj.on_tap("layers.0.attn.wkv/out", bkv.data(), "bf16", R, 512);  // no golden tensor in this file
      jj.end();
    };
    run_fine(jf, false, false);
    int nbad = 0, nrows = 0, nna = 0;
    double worst = 0;
    for (const Row &r : jf.rows()) {
      if (r.status == "n/a") { ++nna; continue; }
      ++nrows;
      nbad += r.status != "ok";
      worst = std::max(worst, r.s.rel_l2);
    }
    t(nbad == 0 && worst < 1e-6 && nrows == 9 && nna == 1, "fine taps, exact: 9 rows ok (q, rope.out, kv prefix, rope.out#1, router score, ids, weights, routed sum, shared) rel_l2 0; a tap with no golden is one n/a row");
    t(jf.runs().back().na == 1 && jf.runs().back().fail == 0 && jf.runs().back().warn == 0, "an n/a row does not fail the call");
    Judge jb(of, V, 0);
    run_fine(jb, true, true);
    std::string first;
    for (const Row &r : jb.rows())
      if (r.status == "WARN" && first.empty()) first = r.tensor;
    bool rope_warn = false;
    for (const Row &r : jb.rows()) rope_warn |= r.tensor == "layers.0.attn/rope.out" && r.status == "WARN";
    t(first == "layers.0.attn/sparse_attn.q" && rope_warn && jb.runs().back().first_bad == "layers.0.attn/sparse_attn.q" && jb.runs().back().first_bad_op == "L0 attn: q out (head norm + rope)",
      "damaged rope slice of q: the q row is the first WARN and names the op, the derived rope.out row is WARN too");
    bool ids_warn = false, w_ok = false;
    for (const Row &r : jb.rows()) {
      ids_warn |= r.tensor == "layers.0.ffn.gate/out.1" && r.status == "WARN" && r.s.n_diff == 2 && r.s.max_abs == 1;
      w_ok |= r.tensor == "layers.0.ffn.gate/out.0" && r.s.n_diff == 1;  // token 1 left out of the weight compare
    }
    t(ids_warn && w_ok, "router ids: one wrong id = 1 differing row, WARN; weights compare leaves that token out");
    // routed golden and the fine-tap id offset helper
    Judge jr(of, V, 0);
    jr.begin("fine/r", "fine/r", &gf, R);
    std::vector<float> rg;
    std::string why;
    t(jr.routed_golden(0, R, rg, why) && rg.size() == y.size() && rg[0] == y[0] && rg[5] == y[5], "routed golden = per-expert outputs added in ascending expert id");
  }
  j.print_summary(stdout);
  std::printf("selftest: %s\n", bad ? "FAILED" : "all ok");
  return bad ? 1 : 0;
}

}  // namespace m2
