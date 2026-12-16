// c743: the repacked Q8_0 head layout (head_q8_layout.hpp) against the access pattern of the head_q8 kernel (src/kernels/ds41/head_q8.cpp, phase 1 / 2): host only.
// For every row, record, lane, block and byte the kernel reads, the value (int8 code, fp16 scale) must be the one of the source Q8_0 element it stands for.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41_common.hpp"
#include "ds41/head_q8_layout.hpp"

namespace K = xenithium::kernels::ds41;
using ds41test::Tally;

int main() {
  Tally t;
  const int k = 5120, n = 37, row0 = 5;
  const size_t srow = static_cast<size_t>(k / 32) * 34;
  std::mt19937 rng(743);
  std::vector<uint8_t> src(static_cast<size_t>(n + row0) * srow);
  for (auto &b : src) b = static_cast<uint8_t>(rng());
  std::vector<uint8_t> dst(static_cast<size_t>(n) * K::head_q8_row_bytes(k), 0xAA);
  K::head_q8_repack_host(src.data(), row0, n, k, dst.data());
  t.check(K::head_q8_row_bytes(k) == srow - static_cast<size_t>(k / 32) * 0 && K::head_q8_row_bytes(k) == 5440 && srow == 5440, "same bytes per row as Q8_0 (5440)");
  long bad_code = 0, bad_scale = 0, seen = 0;
  for (int j = 0; j < n; ++j) {
    const uint8_t *s = src.data() + static_cast<size_t>(row0 + j) * srow;
    for (int p = 0; p < k / 256; ++p) {
      const uint8_t *rec = dst.data() + static_cast<size_t>(j) * K::head_q8_row_bytes(k) + static_cast<size_t>(p) * K::kHeadQ8Record;
      for (int lane = 0; lane < 16; ++lane)
        for (int bi = 0; bi < 2; ++bi)
          for (int i = 0; i < 2; ++i)
            for (int b = 0; b < 4; ++b) {
              // kernel: qv = u32x4 at rec + 16 * lane; element (4 i + b) of lane's 8 in block bi is byte b of word 2 bi + i
              const int el = 256 * p + 128 * bi + 8 * lane + 4 * i + b;
              const uint8_t got = rec[16 * lane + 4 * (2 * bi + i) + b];
              const uint8_t want = s[static_cast<size_t>(el / 32) * 34 + 2 + (el % 32)];
              bad_code += got != want;
              // kernel: sc = u32 at rec + 256 + 4 * (lane >> 2); bi 0 = low half, bi 1 = high half
              const uint8_t *gs = rec + 256 + 4 * (lane >> 2) + 2 * bi;
              const uint8_t *ws = s + static_cast<size_t>(el / 32) * 34;
              bad_scale += gs[0] != ws[0] || gs[1] != ws[1];
              ++seen;
            }
    }
  }
  t.check(seen == static_cast<long>(n) * k, "every element of every row is visited once");
  t.check(bad_code == 0, "every int8 code sits where the kernel reads it");
  t.check(bad_scale == 0, "every fp16 scale sits where the kernel reads it");
  t.check(dst.size() % 16 == 0 && K::head_q8_row_bytes(k) % 16 == 0 && K::kHeadQ8Record % 16 == 0, "rows and records are 16 B multiples");
  return t.finish("ds41-head-q8-layout") ;
}
