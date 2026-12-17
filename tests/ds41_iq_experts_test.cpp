// ds41 IQ expert upload gate (host only): synthetic experts-iq-L03.safetensors (mixed formats, odd row sizes), uploaded through HostAllocator with a tiny blob size;
// every expert's gu / dn bytes and format code read back through the pointer tables must equal the file's bytes. Also the refusals.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>
#include "iq_experts.hpp"
using namespace xenithium::arch::ds41;
namespace kd = xenithium::kernels::ds41;
static int fails = 0, checks = 0;
#define CHECK(c, ...) do { ++checks; if (!(c)) { ++fails; std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
int main() {
  const int hidden = 512, inter = 256, E = 7, layer = 3;
  std::mt19937_64 rng(5);
  char tmpl[] = "/tmp/ds41_iq_test_XXXXXX";
  const std::string dir = mkdtemp(tmpl);
  std::vector<std::vector<uint8_t>> mats;  // gate, up, down per expert
  std::string hdr = "{";
  int64_t off = 0;
  std::vector<int> gf(E), df(E);
  for (int e = 0; e < E; ++e) {
    gf[e] = e % 3 == 0 ? kd::kIqXs : (e % 3 == 1 ? kd::kIqS : kd::kIqM);
    df[e] = e % 2 ? kd::kIqXxs : kd::kIqXs;
    const char *nm[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int m = 0; m < 3; ++m) {
      const int64_t N = m == 2 ? hidden : inter, K = m == 2 ? inter : hidden, rb = K / 256 * kd::kIqBlockBytes[m == 2 ? df[e] : gf[e]];
      std::vector<uint8_t> b(static_cast<size_t>(N * rb));
      for (auto &c : b) c = static_cast<uint8_t>(rng());
      hdr += (off ? "," : "") + std::string("\"model.language_model.layers.3.mlp.experts.") + std::to_string(e) + "." + nm[m] + ".iq_blocks\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(N) + "," + std::to_string(rb) + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + N * rb) + "]}";
      off += N * rb;
      mats.push_back(std::move(b));
    }
  }
  hdr += "}";
  {
    std::ofstream o(dir + "/experts-iq-L03.safetensors", std::ios::binary);
    const uint64_t hl = hdr.size();
    o.write(reinterpret_cast<const char *>(&hl), 8); o.write(hdr.data(), hdr.size());
    for (auto &m : mats) o.write(reinterpret_cast<const char *>(m.data()), m.size());
  }
  HostAllocator host;
  IqExpertSet es = upload_iq_experts(dir, layer, E, hidden, inter, host, 40000);  // tiny blobs: forces several
  CHECK(es.count == E && es.blobs.size() > 1, "blobs %zu", es.blobs.size());
  for (int e = 0; e < E; ++e) {
    CHECK(es.table.gu_fmt[e] == gf[e] && es.table.dn_fmt[e] == df[e], "format codes of expert %d", e);
    const auto &g = mats[3 * e], &u = mats[3 * e + 1], &d = mats[3 * e + 2];
    CHECK(!std::memcmp(es.table.gu[e], g.data(), g.size()) && !std::memcmp(es.table.gu[e] + g.size(), u.data(), u.size()), "gu bytes of expert %d", e);
    CHECK(!std::memcmp(es.table.dn[e], d.data(), d.size()), "dn bytes of expert %d", e);
    CHECK(reinterpret_cast<uintptr_t>(es.table.gu[e]) % 256 == 0 && reinterpret_cast<uintptr_t>(es.table.dn[e]) % 256 == 0, "alignment of expert %d", e);
  }
  CHECK(iq_format_of_row_bytes(920, 5120) == kd::kIqXs && iq_format_of_row_bytes(594, 2304) == kd::kIqXxs && iq_format_of_row_bytes(921, 5120) < 0, "format of row bytes");
  bool threw = false;
  try { upload_iq_experts(dir, layer, E + 1, hidden, inter, host); } catch (const std::exception &) { threw = true; }
  CHECK(threw, "a missing expert tensor must throw");
  threw = false;
  try { upload_iq_experts(dir, layer, E, hidden * 2, inter, host); } catch (const std::exception &) { threw = true; }
  CHECK(threw, "wrong hidden must throw");
  std::printf("%s (%d checks)\n", fails ? "FAIL" : "PASS", checks);
  std::remove((dir + "/experts-iq-L03.safetensors").c_str()); rmdir(dir.c_str());
  return fails != 0;
}
