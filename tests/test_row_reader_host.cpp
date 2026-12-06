// Host-only gate for q38-q4 (B4): RowReader::make_resident() and lock_resident() (XEN_PLE_RESIDENT / XEN_PLE_MLOCK).
// Verifies resident gather() is byte-for-byte identical to the pread() path across multi-segment files, enforces the
// MemAvailable reserve refusal, rejects out-of-range ids, and checks non-fatal mlock() handling.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/model/row_reader.hpp"

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
}  // namespace

int main() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("xen-row-reader-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  struct Cleanup {
    fs::path d;
    ~Cleanup() { std::error_code ec; fs::remove_all(d, ec); }
  } clean{dir};

  constexpr size_t kRowBytes = 164;  // matches Qwen3.8 int8-row PLE size (160 + 4)
  constexpr int64_t kSegRows[3] = {517, 1024, 389};
  constexpr uint64_t kHeaderPad[3] = {64, 128, 32};
  std::vector<xenithium::model::RowReader::Segment> segs;
  int64_t total_rows = 0;
  for (int s = 0; s < 3; ++s) {
    const fs::path p = dir / ("seg_" + std::to_string(s) + ".bin");
    std::vector<uint8_t> buf(kHeaderPad[s] + static_cast<size_t>(kSegRows[s]) * kRowBytes, 0xA5);
    for (int64_t r = 0; r < kSegRows[s]; ++r) {
      const int64_t gid = total_rows + r;
      uint8_t *dst = buf.data() + kHeaderPad[s] + static_cast<size_t>(r) * kRowBytes;
      for (size_t b = 0; b < kRowBytes; ++b)
        dst[b] = static_cast<uint8_t>((gid * 131 + static_cast<int64_t>(b) * 17 + s * 31) & 0xff);
    }
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    f.close();
    segs.push_back({p.string(), kHeaderPad[s], kSegRows[s]});
    total_rows += kSegRows[s];
  }

  expect(xenithium::model::RowReader::mem_available() > 0, "mem_available reads /proc/meminfo (> 0)");

  xenithium::model::RowReader disk(segs, kRowBytes, 4);
  xenithium::model::RowReader mem(segs, kRowBytes, 4);
  expect(!disk.resident() && !mem.resident(), "readers start non-resident");

  // Unreasonably large reserve must refuse without allocating
  bool refused = false;
  try {
    (void)mem.make_resident(std::numeric_limits<uint64_t>::max() / 2, 2);
  } catch (const std::runtime_error &) {
    refused = true;
  }
  expect(refused && !mem.resident(), "make_resident refuses when MemAvailable < table + reserve");

  // Resident load succeeds and returns exact table size
  const size_t expected_bytes = static_cast<size_t>(total_rows) * kRowBytes;
  const size_t got_bytes = mem.make_resident(0, 4);
  expect(got_bytes == expected_bytes && mem.resident(), "make_resident loads exact table bytes and marks resident");
  // Idempotent second call
  expect(mem.make_resident(0, 4) == expected_bytes, "second make_resident call is idempotent");

  // Compare gather() byte-for-byte over 2,000 random + boundary IDs across all 3 segments
  std::mt19937_64 rng(20261206);
  std::vector<int64_t> ids;
  ids.push_back(0);
  ids.push_back(kSegRows[0] - 1);
  ids.push_back(kSegRows[0]);
  ids.push_back(kSegRows[0] + kSegRows[1] - 1);
  ids.push_back(kSegRows[0] + kSegRows[1]);
  ids.push_back(total_rows - 1);
  for (int i = 0; i < 2000; ++i) ids.push_back(static_cast<int64_t>(rng() % static_cast<uint64_t>(total_rows)));

  std::vector<uint8_t> out_disk(ids.size() * kRowBytes, 0), out_mem(ids.size() * kRowBytes, 0);
  disk.gather(ids.data(), ids.size(), out_disk.data());
  mem.gather(ids.data(), ids.size(), out_mem.data());
  expect(out_disk == out_mem, "resident gather() is byte-identical to pread() path across 2,006 boundary+random rows");

  // Out-of-range id throws in both modes
  auto oob_throws = [](xenithium::model::RowReader &r, int64_t bad_id) {
    uint8_t tmp[kRowBytes];
    try {
      r.gather(&bad_id, 1, tmp);
    } catch (const std::runtime_error &) {
      return true;
    }
    return false;
  };
  expect(oob_throws(disk, -1) && oob_throws(disk, total_rows) && oob_throws(mem, -1) && oob_throws(mem, total_rows),
         "OOB row ids throw in both disk and resident modes");

  // Best-effort mlock: either locks cleanly or reports an error non-fatally while keeping resident data intact
  std::string merr;
  const bool locked = mem.lock_resident(&merr);
  expect(locked ? mem.locked() : (!mem.locked() && !merr.empty()), "lock_resident either locks or returns a non-fatal error string");
  std::vector<uint8_t> out_mem2(ids.size() * kRowBytes, 0);
  mem.gather(ids.data(), ids.size(), out_mem2.data());
  expect(out_mem2 == out_disk, "resident gather() stays byte-identical after lock_resident()");

  // lock_resident on non-resident reader returns false cleanly
  std::string derr;
  expect(!disk.lock_resident(&derr) && !derr.empty(), "lock_resident on non-resident reader returns false cleanly");

  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
