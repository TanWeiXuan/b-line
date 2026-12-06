// Host-only gate for q38-tap: the DFlash feature tap / shift on the server's command line and their environment
// fallbacks (XEN_DRAFTER_FEAT_TAP / XEN_DRAFTER_FEAT_SHIFT), so a staged production build's knobs.env can carry the
// choice. Defaults stay 0 / 0 (the mean of the hyper-connection streams, the completed layer: production Qwen3.8);
// the flag wins over the environment (also an explicit 0); a value other than 0 / 1 exits 2.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../tools/server/options.hpp"
#include "xenithium/serve/options.hpp"

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
int parse_line(const std::vector<const char *> &args, xenithium::serve::Options &o) {
  std::vector<char *> argv;
  for (const char *a : args) argv.push_back(const_cast<char *>(a));
  return xenithium::server_cli::parse(static_cast<int>(argv.size()), argv.data(), o);
}
}  // namespace

int main() {
  unsetenv("XEN_DRAFTER_FEAT_TAP");
  unsetenv("XEN_DRAFTER_FEAT_SHIFT");
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0 && o.drafter_feat_shift == 0,
           "defaults: tap 0 (streams' mean), shift 0 (production)");
  }
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-tap", "1", "--drafter-feat-shift", "1"}, o) == -1 &&
               o.drafter_feat_tap == 1 && o.drafter_feat_shift == 1,
           "flags: --drafter-feat-tap 1 --drafter-feat-shift 1");
  }
  setenv("XEN_DRAFTER_FEAT_TAP", "1", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 1 && o.drafter_feat_shift == 0,
           "env: XEN_DRAFTER_FEAT_TAP=1 when the flag is not given");
  }
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-tap", "0"}, o) == -1 && o.drafter_feat_tap == 0,
           "the flag wins over the environment (explicit 0)");
  }
  setenv("XEN_DRAFTER_FEAT_TAP", "0", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0, "env: XEN_DRAFTER_FEAT_TAP=0 = off");
  }
  setenv("XEN_DRAFTER_FEAT_TAP", "", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0, "env: empty = off");
  }
  setenv("XEN_DRAFTER_FEAT_TAP", "yes", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2, "env: XEN_DRAFTER_FEAT_TAP=yes exits 2");
  }
  setenv("XEN_DRAFTER_FEAT_TAP", "2", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2, "env: XEN_DRAFTER_FEAT_TAP=2 exits 2");
  }
  unsetenv("XEN_DRAFTER_FEAT_TAP");
  setenv("XEN_DRAFTER_FEAT_SHIFT", "1", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_shift == 1 && o.drafter_feat_tap == 0,
           "env: XEN_DRAFTER_FEAT_SHIFT=1 when the flag is not given");
  }
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-shift", "0"}, o) == -1 && o.drafter_feat_shift == 0,
           "the shift flag wins over the environment (explicit 0)");
  }
  unsetenv("XEN_DRAFTER_FEAT_SHIFT");
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-tap", "2"}, o) == 2, "flag: --drafter-feat-tap 2 exits 2");
  }

  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
