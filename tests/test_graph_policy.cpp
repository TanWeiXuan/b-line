// c786: XEN_DS41_GRAPH parsing (false / no / off / 0 = off like the DPAS switches) and the rule "the step graph is off with the nvfp4 / host KV rows". Header only, no device.
#include <cstdio>
#include <string>

#include "xenithium/rt/graph_policy.hpp"

namespace gp = xenithium::rt::graph_policy;
static int g_fail = 0;
static void check(bool ok, const std::string &w) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", w.c_str());
  if (!ok) ++g_fail;
}

int main() {
  for (const char *off : {"", "0", "false", "FALSE", "no", "No", "off", "OFF", "Off"}) check(gp::mode_from(off) == 0, std::string("off word: [") + off + "]");
  check(gp::mode_from(nullptr) == 0, "unset = off");
  check(gp::mode_from("1") == 1, "1 = plain steps");
  check(gp::mode_from("2") == 2, "2 = plus verify windows");
  check(gp::mode_from("on") == 1, "any other word = 1");
  check(gp::mode_from("3") == 2, "3 = 2");
  std::string why;
  check(gp::resolve("2", false, false, &why) == 2 && why.empty(), "no KV switch: graph stays on");
  check(gp::resolve("2", true, false, &why) == 0 && !why.empty(), "KV_FP4: graph off, with a reason");
  why.clear();
  check(gp::resolve("1", false, true, &why) == 0 && why.find("KV_HOST") != std::string::npos, "KV_HOST: graph off, reason names it");
  why.clear();
  check(gp::resolve("off", true, true, &why) == 0 && why.empty(), "graph already off: no message");
  check(gp::kv_fp4_from("1") && gp::kv_fp4_from("on") && !gp::kv_fp4_from("0") && !gp::kv_fp4_from(nullptr) && !gp::kv_fp4_from("true"), "KV_FP4 parse = kvfp4::enabled() (1 / on only)");
  check(gp::kv_host_from("1") && !gp::kv_host_from("0") && !gp::kv_host_from("") && !gp::kv_host_from(nullptr), "KV_HOST parse (set and not 0)");
  std::printf("graph-policy: %d failed\n", g_fail);
  return g_fail ? 1 : 0;
}
