// Host-only gate for the c171 repetition stop (qwen4-parity): production vLLM's B70-0010 default
// (B70_DEFAULT_REPETITION_DETECTION="max=1,min=1,count=128", finish_reason "repetition"), which the Xenithium switch had
// left out. The spec parser, the request field (object / null / absent), the detector's exact trigger point, and the
// command line (--repetition-detection, XEN_REPETITION_DETECTION, the flag wins, a bad spec exits 2).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../tools/server/options.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/server/repetition.hpp"
#include "xenithium/util/json.hpp"

namespace sv = xenithium::server;
namespace json = xenithium::json;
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
bool req(const sv::RepetitionSpec &def, const std::string &body, sv::RepetitionSpec &out, std::string &err) {
  json::Value v;
  if (!json::parse(body, v, &err)) return false;
  return sv::repetition_for(def, v, out, err);
}
// the 1-based position at which the detector first fires on this token stream (0 = never)
int fires_at(const sv::RepetitionSpec &s, const std::vector<int32_t> &toks) {
  sv::RepetitionDetector d(s);
  for (size_t i = 0; i < toks.size(); ++i)
    if (d.feed(toks[i])) return static_cast<int>(i + 1);
  return 0;
}
std::vector<int32_t> rep(std::vector<int32_t> pat, int times, std::vector<int32_t> prefix = {}) {
  for (int i = 0; i < times; ++i) prefix.insert(prefix.end(), pat.begin(), pat.end());
  return prefix;
}
}  // namespace

int main() {
  std::printf("== repetition-stop gate ==\n");
  sv::RepetitionSpec s;
  std::string err;
  expect(sv::parse_repetition_spec("max=1,min=1,count=128", s, err) && s.on && s.max_pattern == 1 && s.min_pattern == 1 && s.min_count == 128,
         "production vLLM's spec parses (max=1,min=1,count=128)");
  expect(sv::parse_repetition_spec(" MAX_PATTERN_SIZE = 4 , min_count=16 ", s, err) && s.on && s.max_pattern == 4 && s.min_pattern == 1 && s.min_count == 16,
         "long key names, case and spaces; missing keys take vLLM's defaults");
  expect(sv::parse_repetition_spec("", s, err) && !s.on, "empty = off");
  expect(sv::parse_repetition_spec("off", s, err) && !s.on, "off = off");
  expect(!sv::parse_repetition_spec("max=0", s, err), "max 0 is refused");
  expect(!sv::parse_repetition_spec("min=3,max=2", s, err), "min > max is refused");
  expect(!sv::parse_repetition_spec("max=65", s, err), "max past 64 is refused");
  expect(!sv::parse_repetition_spec("max=4294967297", s, err), "max 32-bit wrap to 1 is refused");
  expect(!sv::parse_repetition_spec("max=18446744073709551617", s, err), "max 64-bit overflow (2^64+1) is refused");
  expect(!sv::parse_repetition_spec("min=4294967297", s, err), "min 32-bit wrap to 1 is refused");
  expect(!sv::parse_repetition_spec("count=-4294967168", s, err), "negative count 32-bit wrap to 128 is refused");
  expect(!sv::parse_repetition_spec("count=1", s, err), "count 1 is refused");
  expect(!sv::parse_repetition_spec("count=x", s, err), "a non-integer is refused");
  expect(!sv::parse_repetition_spec("width=3", s, err), "an unknown key is refused");
  expect(!sv::parse_repetition_spec("max", s, err), "an entry without = is refused");

  sv::RepetitionSpec def;
  sv::parse_repetition_spec("max=1,min=1,count=128", def, err);
  sv::RepetitionSpec r;
  expect(req(def, R"({"messages":[]})", r, err) && r.on && r.min_count == 128, "no field -> the server default");
  expect(req(def, R"({"repetition_detection":null})", r, err) && !r.on, "null -> off for this request");
  expect(req(def, R"({"repetition_detection":{"max_pattern_size":3,"min_count":10}})", r, err) && r.on && r.max_pattern == 3 && r.min_pattern == 1 && r.min_count == 10,
         "an object wins over the default (missing keys: vLLM's defaults)");
  expect(req(sv::RepetitionSpec{}, R"({"repetition_detection":{"min_count":5}})", r, err) && r.on && r.min_count == 5,
         "a request turns it on when the server has no default");
  expect(req(sv::RepetitionSpec{}, R"({"messages":[]})", r, err) && !r.on, "no default, no field -> off");
  expect(!req(def, R"({"repetition_detection":"yes"})", r, err), "a string is a 400");
  expect(!req(def, R"({"repetition_detection":{"min_count":1.5}})", r, err), "a fractional count is a 400");
  expect(!req(def, R"({"repetition_detection":{"min_pattern_size":0}})", r, err), "min_pattern_size 0 is a 400");

  // the detector: one token 128 times fires exactly at the 128th, not before
  std::vector<int32_t> same(200, 7);
  expect(fires_at(def, same) == 128, "max=1 count=128: 128 equal tokens fire at the 128th");
  expect(fires_at(def, std::vector<int32_t>(127, 7)) == 0, "127 equal tokens do not fire");
  std::vector<int32_t> broken(127, 7);
  broken.push_back(8);
  broken.insert(broken.end(), 127, 7);
  expect(fires_at(def, broken) == 0, "a different token resets the run");
  broken.push_back(7);
  expect(fires_at(def, broken) == static_cast<int>(broken.size()), "... and 128 after the reset fire");
  expect(fires_at(def, rep({1, 2}, 100)) == 0, "a 2-token loop is not caught with max=1");
  sv::RepetitionSpec two;
  sv::parse_repetition_spec("max=2,min=1,count=16", two, err);
  expect(fires_at(two, rep({1, 2}, 20)) == 32, "max=2 count=16: '1 2' x 16 fires at token 32");
  expect(fires_at(two, rep({1, 2}, 15)) == 0, "'1 2' x 15 does not fire");
  expect(fires_at(two, rep({1, 2}, 16, {5, 6, 7})) == 35, "a prefix before the loop does not matter");
  sv::RepetitionSpec only3;
  sv::parse_repetition_spec("min=3,max=3,count=4", only3, err);
  expect(fires_at(only3, rep({4, 5, 6}, 4)) == 12, "min=max=3 count=4: a 3-token loop x 4 fires at 12");
  expect(fires_at(only3, std::vector<int32_t>(11, 9)) == 0, "min=3: 11 equal tokens (3 x 3 + 2) do not fire");
  expect(fires_at(only3, std::vector<int32_t>(12, 9)) == 12, "min=3: 12 equal tokens are a 3-token pattern x 4");
  sv::RepetitionDetector off{sv::RepetitionSpec{}};
  bool any = false;
  for (int i = 0; i < 1000; ++i) any |= off.feed(1);
  expect(!any && !off.on(), "an off detector never fires");
  sv::RepetitionDetector d(def);
  for (int i = 0; i < 128; ++i) d.feed(3);
  expect(d.hit() && d.feed(4), "once fired it stays fired");

  // the command line
  unsetenv("XEN_REPETITION_DETECTION");
  xenithium::serve::Options o1;
  expect(parse_line({"xenithium-server", "--model", "/tmp"}, o1) == -1 && o1.repetition_detection.empty(), "options: off by default");
  xenithium::serve::Options o2;
  expect(parse_line({"xenithium-server", "--model", "/tmp", "--repetition-detection", "max=1,min=1,count=128"}, o2) == -1 &&
             o2.repetition_detection == "max=1,min=1,count=128",
         "options: --repetition-detection");
  setenv("XEN_REPETITION_DETECTION", "max=2,count=64", 1);
  xenithium::serve::Options o3;
  expect(parse_line({"xenithium-server", "--model", "/tmp"}, o3) == -1 && o3.repetition_detection == "max=2,count=64",
         "options: XEN_REPETITION_DETECTION when the flag is not given");
  xenithium::serve::Options o4;
  expect(parse_line({"xenithium-server", "--model", "/tmp", "--repetition-detection", "off"}, o4) == -1 && o4.repetition_detection == "off",
         "options: the flag wins over the environment (off)");
  unsetenv("XEN_REPETITION_DETECTION");
  xenithium::serve::Options o5;
  expect(parse_line({"xenithium-server", "--model", "/tmp", "--repetition-detection", "count=1"}, o5) == 2, "options: a bad spec exits 2");

  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
