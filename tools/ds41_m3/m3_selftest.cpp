// Xenithium · ds41 M3 whole-model runner: the SELFTEST translation unit of the build sub-task (ds-03 sub-4). It defines m3::selftest()
// STRONGLY and thereby overrides the WEAK one in m3_host.cpp (which stays as the fallback of a build without this file, per the note
// at m3_host.cpp "WEAK: the build sub-task may add its own selftest translation unit"). >= 25 checks, all host-only: argument errors,
// the refusals (PEER / LI_REMOTE / PAUSE-DS / ZE_AFFINITY_MASK / ONEAPI_DEVICE_SELECTOR, exit codes 2/3 end-to-end from the binary
// itself), the pci stage order, the gate math gate = max(3 x host error, 1e-3), the m3-report.tsv writer, the golden loader, and the
// mutations that must flip a verdict (a perturbed rel_l2, a perturbed golden). Nothing here opens a device, a queue or /dev/dri.
// The pure device-side comparison math of m3_device_iface.hpp (stage_order, rel_l2, gate_for, greedy_row, load_host_tsv) is checked in
// m3_selftest_iface.cpp — a SECOND translation unit on purpose: today the two headers declare the same names (m3::TapRow, m3::GoldenTop),
// so one TU may not include both (the device sub-task reconciles that; see ds-03 RESULT.md).
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT.
#include <sys/wait.h>
#include <unistd.h>

#include <fcntl.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "m3_common.hpp"  // the host sub-task's shared header — the ONLY m3 header this TU includes

namespace fs = std::filesystem;

// the device-side interface checks of m3_selftest_iface.cpp (the pair is compiled together by build.sh)
namespace m3st {
void iface_checks(const std::string &dir, int &ok, int &bad);
}

namespace m3 {
namespace {

struct Checks {
  int ok = 0, bad = 0;
  void check(bool c, const std::string &what) {
    std::printf("  [%s] %s\n", c ? "ok" : "BAD", what.c_str());
    std::fflush(stdout);
    (c ? ok : bad)++;
  }
};

void write_file(const fs::path &p, const std::string &text) {
  std::ofstream f(p, std::ios::binary);
  f << text;
}

// a golden safetensors of one forward call (the same shape the e2e gate writes): 2 tokens, taps of layers 0 and 2, the final logits.
// The payload bytes are irrelevant to the loader (it reads the header and the shapes); 'x' keeps the file small and deterministic.
void write_golden_st(const fs::path &p) {
  struct T {
    const char *name;
    const char *dt;
    long bytes;
  };
  const T ts[] = {{"embed/ids", "I64", 16}, {"layers.0/out_h", "F32", 8}, {"layers.2/out_h", "F32", 8}, {"final/logits", "F32", 8}};
  std::string hdr = "{";
  long off = 0, total = 0;
  for (const T &t : ts) {
    if (off) hdr += ",";
    hdr += std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dt + "\",\"shape\":[2],\"data_offsets\":[" + std::to_string(off) + "," +
           std::to_string(off + t.bytes) + "]}";
    off += t.bytes;
    total += t.bytes;
  }
  hdr += "}";
  const uint64_t hn = hdr.size();
  std::string file;
  char b[8];
  std::memcpy(b, &hn, 8);
  file.append(b, 8);
  file += hdr;
  file += std::string(static_cast<size_t>(total), 'x');
  std::ofstream f(p, std::ios::binary);
  f << file;
}

// run THIS binary (the host twin) with a controlled environment and capture its stderr: the end-to-end exit-code family 0/1/2/3/4/5.
// The child only ever takes paths that refuse before anything can open a card (or --help / a usage error); it never reaches run_device
// with a working device setup.
struct ExecOut {
  int rc = -1;
  std::string err;
  bool ran = false;
};
ExecOut exec_self(const std::vector<std::string> &args, const std::vector<std::string> &set_kv, const std::vector<std::string> &unset_keys,
                  const fs::path &err_path) {
  ExecOut out;
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid < 0) return out;
  if (pid == 0) {
    for (const std::string &k : unset_keys) ::unsetenv(k.c_str());
    for (const std::string &kv : set_kv) {
      const size_t eq = kv.find('=');
      if (eq != std::string::npos) ::setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
    }
    const int fd = ::open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
      ::dup2(fd, 2);
      ::close(fd);
    }
    std::vector<char *> av;
    av.push_back(const_cast<char *>("xenithium-ds41-m3"));
    for (const std::string &a : args) av.push_back(const_cast<char *>(a.c_str()));
    av.push_back(nullptr);
    ::execv("/proc/self/exe", av.data());
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return out;
  out.ran = true;
  out.rc = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  std::ifstream f(err_path);
  std::ostringstream ss;
  ss << f.rdbuf();
  out.err = ss.str();
  return out;
}

// save / restore of the four environment variables the refusals look at, so the checks work whatever the calling shell had
struct EnvSaver {
  std::vector<std::pair<std::string, std::string>> saved;
  explicit EnvSaver(std::initializer_list<const char *> keys) {
    for (const char *k : keys) {
      const char *v = std::getenv(k);
      saved.emplace_back(k, v ? v : "");
    }
  }
  void restore() {
    for (const auto &kv : saved) {
      if (kv.second.empty())
        ::unsetenv(kv.first.c_str());
      else
        ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    }
  }
};

int parse(const std::vector<std::string> &args, Options &o, std::string &err) {
  std::vector<char *> av;
  for (const std::string &a : args) av.push_back(const_cast<char *>(a.c_str()));
  return parse_args(static_cast<int>(av.size()), av.data(), o, err);
}

}  // namespace

// STRONG definition: it overrides the weak selftest() of m3_host.cpp (the fallback of a build without this file).
int selftest() {
  Checks ck;
  const fs::path tmp = fs::temp_directory_path() / ("ds41-m3-build-selftest-" + std::to_string(static_cast<unsigned>(::getpid())));
  std::error_code ec;
  fs::remove_all(tmp, ec);  // this translation unit's own scratch dir, never anything else
  fs::create_directories(tmp, ec);
  // a host-all.tsv of the shape the m5prep gate writes (rel_l2 is the 6th column)
  write_file(tmp / "host-all.tsv",
             "tag\ttensor\tn\tmax_abs\tmean_abs\trel_l2\tcosine\tn_diff\tnonfinite_mismatch\tgate\tpass\n"
             "p0/prefill/C/g1/fp4/mref\tembed/out\t10\t0\t0\t0\t1.00000000\t0\t0\t1e-09\t1\n"
             "p0/prefill/C/g1/fp4/mref\tlayers.0/out_h\t10\t0.1\t0.01\t0.004\t0.99900000\t3\t0\t0.012\t1\n"
             "p0/prefill/C/g1/fp4/mref\tlayers.2/out_h\t10\t0.5\t0.05\t0.02\t0.99000000\t9\t0\t0.06\t1\n"
             "p0/decode0/C/g1/fp4/mref\tlayers.0/out_h\t2\t0.2\t0.02\t0.01\t0.99900000\t1\t0\t0.03\t1\n");
  write_file(tmp / "full40-lo.json",
             "{\"p0\":{\"prompt\":[{\"role\":\"user\",\"content\":\"x\"}],\"top10\":[[51119,39.717,\"Paris\"],[671,25.24,\"The\"],"
             "[51725,23.8,\"France\"]]}}");
  // the mutated golden of a second dir: the same prompt, but the top10 is perturbed (671 over 51119) — the loader must read the new file
  fs::create_directories(tmp / "mut", ec);
  write_file(tmp / "mut" / "full40-lo.json",
             "{\"p0\":{\"prompt\":[{\"role\":\"user\",\"content\":\"x\"}],\"top10\":[[671,25.24,\"The\"],[51119,25.0,\"Paris\"],"
             "[51725,23.8,\"France\"]]}}");
  write_golden_st(tmp / "golden.safetensors");
  fs::create_directories(tmp / "p0", ec);
  fs::copy_file(tmp / "golden.safetensors", tmp / "p0" / "prefill.safetensors", fs::copy_options::overwrite_existing, ec);
  write_file(tmp / "PAUSE-DS", "");

  // ---- 1. parsing and the defaults -------------------------------------------------------------------------
  {
    Options o;
    std::string err;
    ck.check(parse({"m3", "--stages", "1", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv"}, o, err) == 0 && err.empty(),
             "the minimal line parses (0, no error text)");
    ck.check(o.tp == 1 && o.ctx == 2047 && o.slots == 1 && o.card_gib == 28.3 && o.prompt == "p0" && o.tokens == 8,
             "defaults: tp 1, ctx 2047, slots 1, card-gib 28.3, prompt p0, tokens 8");
    ck.check(o.cpu_experts == CpuExperts::Auto && o.cpu_threads == 24, "revision-9 defaults: --cpu-experts auto, --cpu-threads 24");
    ck.check(o.experts == "xf4" && o.host_tag == "/C/g1/fp4/mref" && !o.host_tag_set, "--experts xf4 by default, host tag /C/g1/fp4/mref");
    ck.check(o.pci.size() == 1 && o.pci[0] == "0000:8b:00.0", "the default card of stage 0 is group A's 8b");
    ck.check(under_root(o.out_dir, ds_work_root()), "the default --out is under DS_WORK");
  }
  {
    Options o;
    std::string err;
    const std::vector<std::string> win = {"m3",   "--stages", "4", "--tp", "1",
                                          "--pci", "0000:8b:00.0,0000:8f:00.0,0000:87:00.0,0000:83:00.0", "--model", "/m", "--golden", "/g",
                                          "--host-tsv", "/h.tsv", "--experts", "xf4", "--ctx", "2047", "--slots", "1", "--card-gib", "28.3",
                                          "--forbid-in-place", "--cpu-experts", "avx2", "--cpu-threads", "32", "--prompt", "p0", "--tokens", "8",
                                          "--out", "/mnt/kvssd/ds41/windows/run-x", "--dry-run"};
    ck.check(parse(win, o, err) == 0 && err.empty(), "the window script's own argument line parses (windows/ds-windows.sh:266)");
    ck.check(o.pci.size() == 4 && o.pci[0] == "0000:8b:00.0" && o.pci[3] == "0000:83:00.0", "--pci keeps the stage order (8b first, 83 last)");
    ck.check(o.forbid_in_place && o.cpu_experts == CpuExperts::Avx2 && o.cpu_threads == 32 && o.dry_run,
             "--forbid-in-place, --cpu-experts avx2, --cpu-threads 32, --dry-run all recorded");
  }
  {
    Options o;
    std::string err;
    ck.check(parse({"m3", "--experts", "int4", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv"}, o, err) == 0 &&
                 o.host_tag == "/C/g1/int4/mref",
             "--experts int4 switches the host tag to /C/g1/int4/mref");
    ck.check(parse({"m3", "--host-tag", "/X/g1/fp4/mref", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv"}, o, err) == 0 &&
                 o.host_tag == "/X/g1/fp4/mref" && o.host_tag_set,
             "--host-tag overrides the derived tag");
  }
  {
    struct Bad {
      const char *what;
      std::vector<std::string> argv;
    };
    const std::vector<Bad> bad = {
        {"an unknown flag", {"m3", "--nope"}},
        {"--stages 0", {"m3", "--stages", "0"}},
        {"--stages 9", {"m3", "--stages", "9"}},
        {"--stages with no value", {"m3", "--stages"}},
        {"--cpu-experts sse", {"m3", "--cpu-experts", "sse"}},
        {"--cpu-threads 0", {"m3", "--cpu-threads", "0"}},
        {"--cpu-threads 129", {"m3", "--cpu-threads", "129"}},
        {"--ctx 1", {"m3", "--ctx", "1"}},
        {"--tokens 0", {"m3", "--tokens", "0"}},
        {"--card-gib 0", {"m3", "--card-gib", "0"}},
        {"--card-gib 29.9 (over the 29.8 usable)", {"m3", "--card-gib", "29.9"}},
        {"a bad BDF", {"m3", "--pci", "8b"}},
        {"--stages 2 with one card", {"m3", "--stages", "2", "--pci", "0000:8b:00.0"}},
        {"--stages 2 with the same card twice", {"m3", "--stages", "2", "--pci", "0000:8b:00.0,0000:8b:00.0"}},
        {"--experts int9", {"m3", "--experts", "int9"}},
        {"a relative --out", {"m3", "--out", "out/x"}},
    };
    for (const Bad &b : bad) {
      Options o;
      std::string err;
      ck.check(parse(b.argv, o, err) == 2 && !err.empty(), std::string("usage error 2 with a message on ") + b.what);
    }
    Options o;
    std::string err;
    ck.check(parse({"m3", "--help"}, o, err) == 2 && err.empty(), "--help: exit 2 with no error text (the usage goes to stderr)");
    const std::string u = usage_text();
    ck.check(u.find("--stages") != std::string::npos && u.find("--golden") != std::string::npos && u.find("--forbid-in-place") != std::string::npos &&
                 u.find("--cpu-experts") != std::string::npos,
             "usage_text names the four flags windows/ds-windows.sh greps for");
  }

  // ---- 2. the refusals of guard_env (the host half of exit 3) -----------------------------------------------------------------
  {
    EnvSaver env({"PEER", "LI_REMOTE", "ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "DS_WORK"});
    Options o;
    std::string err;
    parse({"m3", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv", "--pause-file", (tmp / "PAUSE-DS").string()}, o, err);
    ::unsetenv("PEER");
    ::unsetenv("LI_REMOTE");
    ::setenv("ZE_AFFINITY_MASK", "6", 1);
    ::setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:*", 1);
    ck.check(guard_env(o).ok, "guard_env passes when the pause file, the ZE env and --stages all agree");
    ::setenv("PEER", "1", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("PEER") != std::string::npos, "refusal: PEER is set (never peer access)");
    ::unsetenv("PEER");
    ::setenv("LI_REMOTE", "1", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("LI_REMOTE") != std::string::npos, "refusal: LI_REMOTE is set (not this card)");
    ::unsetenv("LI_REMOTE");
    o.pause_file = (tmp / "MISSING-PAUSE-DS").string();
    ck.check(!guard_env(o).ok && guard_env(o).why.find("PAUSE-DS") != std::string::npos, "refusal: PAUSE-DS is absent");
    o.pause_file = (tmp / "PAUSE-DS").string();
    ::unsetenv("ZE_AFFINITY_MASK");
    ck.check(!guard_env(o).ok && guard_env(o).why.find("ZE_AFFINITY_MASK") != std::string::npos, "refusal: ZE_AFFINITY_MASK is not set");
    ::setenv("ZE_AFFINITY_MASK", "6", 1);
    ::unsetenv("ONEAPI_DEVICE_SELECTOR");
    ck.check(!guard_env(o).ok && guard_env(o).why.find("ONEAPI") != std::string::npos, "refusal: ONEAPI_DEVICE_SELECTOR is not set");
    ::setenv("ONEAPI_DEVICE_SELECTOR", "opencl:0", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("ONEAPI") != std::string::npos, "refusal: ONEAPI_DEVICE_SELECTOR is not level_zero:");
    ::setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:*", 1);
    ::setenv("ZE_AFFINITY_MASK", "6,7", 1);
    ck.check(!guard_env(o).ok && guard_env(o).why.find("entries") != std::string::npos,
             "refusal: the ZE mask has 2 entries but --stages 1 x --tp 1 needs 1 (pci-order / mask mismatch)");
    ::setenv("ZE_AFFINITY_MASK", "6", 1);
    ck.check(valid_pci("0000:8b:00.0") && !valid_pci("8b:00.0") && !valid_pci("0000:8b:0g.0") && !valid_pci("0000:8b:00.00"),
             "valid_pci accepts dddd:bb:dd.f and nothing else");
    env.restore();
  }

  // ---- 3. the end-to-end exit codes, from the binary itself (fork + exec of /proc/self/exe) ---------------------------------
  {
    const std::vector<std::string> base = {"--stages", "1", "--tp", "1", "--pci", "0000:8b:00.0", "--model", "/m", "--golden", "/g",
                                           "--host-tsv", "/h.tsv", "--pause-file", (tmp / "PAUSE-DS").string(),
                                           "--out", ds_work_root() + "/run-selftest"};
    const std::vector<std::string> good_env = {"ZE_AFFINITY_MASK=6", "ONEAPI_DEVICE_SELECTOR=level_zero:*"};
    const std::vector<std::string> clear = {"PEER", "LI_REMOTE"};
    ExecOut e;
    e = exec_self(base, {"PEER=1"}, clear, tmp / "e1.err");
    ck.check(e.ran && e.rc == 3 && e.err.find("REFUSED") != std::string::npos, "end-to-end: PEER set -> exit 3, REFUSED on stderr");
    e = exec_self(base, {}, {"ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR"}, tmp / "e2.err");
    ck.check(e.ran && e.rc == 3 && e.err.find("ZE_AFFINITY_MASK") != std::string::npos, "end-to-end: ZE_AFFINITY_MASK unset -> exit 3");
    e = exec_self(base, {"ZE_AFFINITY_MASK=6", "ONEAPI_DEVICE_SELECTOR=opencl:0"}, {"PEER", "LI_REMOTE"}, tmp / "e3.err");
    ck.check(e.ran && e.rc == 3 && e.err.find("ONEAPI") != std::string::npos, "end-to-end: ONEAPI_DEVICE_SELECTOR not level_zero: -> exit 3");
    const std::vector<std::string> nopause = {"--stages", "1", "--tp", "1", "--pci", "0000:8b:00.0", "--model", "/m", "--golden", "/g",
                                              "--host-tsv", "/h.tsv", "--pause-file", (tmp / "NO-SUCH-PAUSE-DS").string(),
                                              "--out", ds_work_root() + "/run-selftest"};
    e = exec_self(nopause, good_env, clear, tmp / "e4.err");
    ck.check(e.ran && e.rc == 3 && e.err.find("PAUSE-DS") != std::string::npos, "end-to-end: PAUSE-DS absent -> exit 3");
    e = exec_self({"--stages", "0"}, good_env, clear, tmp / "e5.err");
    ck.check(e.ran && e.rc == 2, "end-to-end: --stages 0 -> exit 2 (usage)");
    e = exec_self({"--help"}, good_env, clear, tmp / "e6.err");
    ck.check(e.ran && e.rc == 2 && e.err.find("xenithium-ds41-m3: ") == std::string::npos && e.err.find("usage:") != std::string::npos,
             "end-to-end: --help -> exit 2, the usage on stderr, no error prefix");
    if (!device_build()) {
      e = exec_self(base, good_env, clear, tmp / "e7.err");
      ck.check(e.ran && e.rc == 3 && e.err.find("host-only build") != std::string::npos,
               "end-to-end: a fully consistent host-only invocation still refuses (3, host-only build): no card was asked for");
    } else {
      ck.check(true, "end-to-end host-only refusal skipped: this binary carries device code (the host gate runs the host twin)");
    }
    ck.check(!device_build(), "the selftest binary has no device code (device_build() false): nothing here can open a queue");
  }

  // ---- 4. the gate math: gate = max(host_factor x host error, gate_floor) ---------------------------------------------------
  {
    ck.check(gate_of(true, 1e-4, 3.0, 1e-3) == 1e-3, "gate: the floor 1e-3 wins when 3 x host error is below it");
    ck.check(std::fabs(gate_of(true, 4e-3, 3.0, 1e-3) - 1.2e-2) < 1e-12, "gate: max(3 x 4e-3, 1e-3) = 1.2e-2");
    ck.check(std::fabs(gate_of(true, 1e-2, 3.0, 1e-3) - 3e-2) < 1e-12, "gate: max(3 x 1e-2, 1e-3) = 3e-2 (the 3x term wins)");
    ck.check(gate_of(false, 0, 3.0, 1e-3) < 0, "gate: a tap with no host row is -1 (information only, it never fails a run)");
    HostGates hg;
    std::string err;
    ck.check(load_host_gates((tmp / "host-all.tsv").string(), hg, err) && hg.rows == 4, "host-all.tsv loads: 4 data rows, header skipped");
    ck.check(hg.has("p0/prefill/C/g1/fp4/mref", "layers.0/out_h") && std::fabs(hg.at("p0/prefill/C/g1/fp4/mref", "layers.0/out_h") - 0.004) < 1e-12,
             "the host rel_l2 of one tap is read (0.004)");
    ck.check(!hg.has("p0/prefill/C/g1/fp4/mref", "layers.31/out_h"), "a tap the host run did not emit is absent");
    ck.check(!load_host_gates((tmp / "NO-SUCH.tsv").string(), hg, err) && !err.empty(), "a missing host tsv fails with a message");
    Options o;
    std::string e2;
    parse({"m3", "--model", "/m", "--golden", "/g", "--host-tsv", "/h.tsv"}, o, e2);
    ck.check(host_tag_for(o, "prefill") == "p0/prefill/C/g1/fp4/mref" && host_tag_for(o, "decode0") == "p0/decode0/C/g1/fp4/mref",
             "the host tag of a tap is <prompt>/<file><host_tag>, and it follows the run (decode0)");
  }

  // ---- 5. the report writer, and the mutations that must flip a verdict -----------------------------------------------------
  {
    std::vector<TapRow> rows = {
        {0, "layers.0/out_h", 0.004, gate_of(true, 0.004, 3.0, 1e-3), true, true, 0.004},
        {2, "layers.2/out_h", 0.07, gate_of(true, 0.02, 3.0, 1e-3), false, true, 0.02},
        {31, "layers.31/out_h", 0.5, gate_of(false, 0, 3.0, 1e-3), true, false, 0},
        {-1, "final/logits", 0.0005, gate_of(true, 1e-4, 3.0, 1e-3), true, true, 1e-4},
    };
    int pass = -1, fail = -1, info = -1;
    std::string err;
    const std::string out = (tmp / "out").string();
    ck.check(write_report(out, rows, pass, fail, info, err) == 0 && err.empty(), "write_report writes " + report_path(out));
    std::string txt;
    {
      std::ifstream f(report_path(out));
      std::ostringstream ss;
      ss << f.rdbuf();
      txt = ss.str();
    }
    ck.check(txt.rfind("layer\tname\trel_l2\tgate\tpass\n", 0) == 0, "the report header is layer, name, rel_l2, gate, pass");
    ck.check(txt.find("2\tlayers.2/out_h\t0.07\t0.06\t0\n") != std::string::npos, "the gated row of layer 2 carries its gate 0.06 and pass 0");
    ck.check(txt.find("31\tlayers.31/out_h\t0.5\t-1\t1\n") != std::string::npos, "a row with no host row keeps gate -1 and cannot fail");
    ck.check(pass == 2 && fail == 1 && info == 1, "the counts: 2 gated passes, 1 gated fail, 1 information row (got " + std::to_string(pass) +
                                                      "/" + std::to_string(fail) + "/" + std::to_string(info) + ")");
    // MUTATION (rel_l2): push final/logits from 5e-4 (under its gate 1e-3, passes) to 2e-3 (above it): the verdict must flip
    std::vector<TapRow> mut = rows;
    mut[3].rel_l2 = 0.002;
    mut[3].pass = mut[3].rel_l2 <= mut[3].gate;
    int p2 = 0, f2 = 0, i2 = 0;
    std::string e3;
    write_report((tmp / "out2").string(), mut, p2, f2, i2, e3);
    ck.check(p2 == 1 && f2 == 2 && i2 == 1, "MUTATION caught: a perturbed rel_l2 (5e-4 -> 2e-3) above the gate flips pass (now " +
                                                std::to_string(p2) + "/" + std::to_string(f2) + "/" + std::to_string(i2) + ")");
    write_file(tmp / "not-a-dir", "x");
    int p3 = 0, f3 = 0, i3 = 0;
    std::string e4;
    ck.check(write_report((tmp / "not-a-dir" / "sub").string(), rows, p3, f3, i3, e4) == 5 && !e4.empty(),
             "write_report on an unwritable path returns 5 with a message");
  }

  // ---- 6. the golden loader and the token verdict -------------------------------------------------------------------------
  {
    Options o;
    std::string err;
    parse({"m3", "--golden", tmp.string(), "--model", "/m", "--host-tsv", "/h.tsv"}, o, err);
    const Golden G = load_golden(o);
    ck.check(G.have_st && G.n_tokens == 2, std::string("the golden safetensors loads (2 tokens)") + (G.have_st ? "" : ": " + G.why_st));
    ck.check(G.layers.size() == 2 && G.layers[0] == 0 && G.layers[1] == 2,
             std::string("the golden taps carry layers 0 and 2") + (G.have_st ? "" : ": " + G.why_st));
    ck.check(G.have_json && G.top.size() == 3 && G.top[0].id == 51119, "golden-full40 gives the top10 (token 51119 first)");
    const double margin = G.top.size() >= 2 ? G.top[0].logit - G.top[1].logit : 0;
    ck.check(margin > 14 && margin < 15, "the golden margin of p0 is 14.477: a flip there is a FAIL, not a WARN");
    ck.check(token_verdict(true, margin, 0.05) == 0 && token_verdict(false, 0.01, 0.05) == 1 && token_verdict(false, margin, 0.05) == 2,
             "token verdict: equal 0, a miss inside the warn margin 0.05 is 1 (WARN), a miss above it is 2 (FAIL)");
    Options bad = o;
    bad.prompt = "p9";
    ck.check(!load_golden(bad).ok, "a prompt with no golden file is not ready");
    // MUTATION (golden): a perturbed top10 (671 over 51119) must be read, not cached from the first file
    Options mut_o = o;
    mut_o.golden = (tmp / "mut").string();
    const Golden M = load_golden(mut_o);
    ck.check(M.have_json && !M.top.empty() && M.top[0].id == 671, "MUTATION caught: the perturbed golden top10 (671 first) is what the loader reads");
  }

  // ---- 7. the output directory rule and the CPU-expert flags ----------------------------------------------------------------
  {
    ck.check(under_root("/mnt/kvssd/ds41/windows/run-x/m3a", "/mnt/kvssd/ds41/windows"), "a path under DS_WORK is allowed");
    ck.check(!under_root("/tmp/x", "/mnt/kvssd/ds41/windows") && !under_root("/", "/mnt/kvssd/ds41/windows") && !under_root("", "/mnt/kvssd/ds41/windows"),
             "the root disk, / and an empty --out are not");
    ck.check(std::string(cpu_experts_name(CpuExperts::Off)) == "off" && std::string(cpu_experts_name(CpuExperts::Auto)) == "auto" &&
                 std::string(cpu_experts_name(CpuExperts::Avx2)) == "avx2",
             "cpu_experts_name: off / auto / avx2");
    CpuExperts e = CpuExperts::Auto;
    std::string perr;
    ck.check(parse_cpu_experts("avx2", e, perr) && e == CpuExperts::Avx2 && !parse_cpu_experts("sse", e, perr) && !perr.empty(),
             "parse_cpu_experts takes off|auto|avx2 and refuses anything else with a message");
  }

  // ---- 8. the device-side pure comparison math (m3_selftest_iface.cpp, its own translation unit) ---------------------------
  {
    int iok = 0, ibad = 0;
    m3st::iface_checks(tmp.string(), iok, ibad);
    ck.ok += iok;
    ck.bad += ibad;
  }

  fs::remove_all(tmp, ec);
  std::printf("ds41-m3 host selftest: %d passed, %d failed\n", ck.ok, ck.bad);
  return ck.bad ? 1 : 0;
}

}  // namespace m3
