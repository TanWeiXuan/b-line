// Xenithium · ds41 Engram (tools/ds41, NOT a ctest gate: it needs the octo tables): the REAL 2 x 95 GiB tables through FileRows (c360 ds41-ready). Run on octo where the tables are; reads 384 rows per layer by pread (CPU / disk only, no device).
//   build: g++ -std=c++20 -O2 -Iinclude -Isrc -Isrc/arch/ds41 tools/ds41/engram_real_check.cpp src/arch/ds41/engram_rows.cpp src/model/row_reader.cpp src/util/json.cpp src/arch/deepseek41/ref_engram.cpp -pthread
//   run:   ds41-engram-real ENGRAM_JSON GOLDEN_DIR       GOLDEN_DIR holds L{1,14}_row_ids.i64 / _rows_w.u8 / _rows_s.u8 (sub-3's pre-gathered rows of the p0 golden)
// Pass = every row the table returns equals the golden's bytes: Plan::load of the converter's engram.json is right, the header offsets are right, row = 256 e4m3 + 8 e8m0.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "engram_rows.hpp"

namespace E = xenithium::ds41::engram;
static std::vector<char> slurp(const std::string &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  std::vector<char> b(f ? static_cast<size_t>(f.tellg()) : 0);
  f.seekg(0);
  f.read(b.data(), static_cast<std::streamsize>(b.size()));
  return b;
}
int main(int argc, char **argv) {
  if (argc < 3) return std::puts("usage: ds41-engram-real ENGRAM_JSON GOLDEN_DIR"), 2;
  int fail = 0, pass = 0;
  try {
    const E::Plan p = E::Plan::load(argv[1]);
    E::FileRows rows(p, E::Geometry{}, 8);
    for (int L : {1, 14}) {
      const auto ids = slurp(std::string(argv[2]) + "/L" + std::to_string(L) + "_row_ids.i64"), w = slurp(std::string(argv[2]) + "/L" + std::to_string(L) + "_rows_w.u8"),
                 s = slurp(std::string(argv[2]) + "/L" + std::to_string(L) + "_rows_s.u8");
      const size_t n = ids.size() / 8;
      std::vector<uint8_t> gw(n * 256), gs(n * 8);
      rows.gather(L, reinterpret_cast<const int64_t *>(ids.data()), n, gw.data(), gs.data());
      const bool ok = n > 0 && w.size() == gw.size() && s.size() == gs.size() && !std::memcmp(w.data(), gw.data(), gw.size()) && !std::memcmp(s.data(), gs.data(), gs.size());
      std::printf("layer %d: %zu rows of a %lld-row table: %s\n", L, n, static_cast<long long>(rows.rows(L)), ok ? "equal to the golden" : "DIFFERENT");
      ok ? ++pass : ++fail;
    }
  } catch (const std::exception &e) {
    std::printf("error: %s\n", e.what());
    ++fail;
  }
  std::printf("ds41-engram-real: %d passed, %d failed\n", pass, fail);
  return fail ? 1 : 0;
}
