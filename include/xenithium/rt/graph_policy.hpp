// Xenithium · ds41 (c786): the XEN_DS41_GRAPH switch and its one hazard. Plain host code (no SYCL), header only, shared by rt/device.cpp, forward.cpp and the server.
// XEN_DS41_GRAPH parses like the DPAS switches: unset / "" / "0" / "false" / "no" / "off" (any case) = off; "2" = plain steps + verify windows; any other value = 1 (plain steps).
// The step graph is NOT supported with the nvfp4 / host KV rows (XEN_DS41_KV_FP4, XEN_DS41_KV_HOST): the graph's index-key write goes to a null pool and the compressor encode bakes
// record-time offsets. resolve() therefore turns the graph off when either KV switch is on (explicitly or through the server's AUTO KV policy) and says why.
#pragma once

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>

namespace xenithium::rt::graph_policy {

inline bool is_off_word(const char *e) {
  if (!e || !*e) return true;
  std::string v(e);
  for (char &ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return v == "0" || v == "false" || v == "no" || v == "off";
}
// 0 off, 1 plain steps, 2 plain steps + verify windows
inline int mode_from(const char *e) {
  if (is_off_word(e)) return 0;
  return std::atoi(e) >= 2 ? 2 : 1;
}
inline bool kv_fp4_from(const char *e) { return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0); }  // = kvfp4::enabled()
inline bool kv_host_from(const char *e) { return !is_off_word(e); }
// the graph mode after the KV rule; *why (when non-null) says what was switched off
inline int resolve(const char *graph_env, bool kv_fp4, bool kv_host, std::string *why = nullptr) {
  const int m = mode_from(graph_env);
  if (m != 0 && (kv_fp4 || kv_host)) {
    if (why) *why = std::string("XEN_DS41_GRAPH=") + graph_env + " is switched OFF: the step graph does not support the nvfp4 / host KV rows (" + (kv_fp4 ? "XEN_DS41_KV_FP4" : "XEN_DS41_KV_HOST") + " is on)";
    return 0;
  }
  return m;
}
inline int mode_from_env() { return resolve(std::getenv("XEN_DS41_GRAPH"), kv_fp4_from(std::getenv("XEN_DS41_KV_FP4")), kv_host_from(std::getenv("XEN_DS41_KV_HOST"))); }

}  // namespace xenithium::rt::graph_policy
