// Xenithium · ds41 (c735 / c743): the tile-contiguous layout of the Q8_0 LM head slice (host only, no SYCL). See head_q8.hpp for the layout; tests/host/ds41_head_q8_layout.cpp checks it
// against the access pattern of the kernel (head_q8.cpp). Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace xenithium::kernels::ds41 {

constexpr int kHeadQ8Record = 272;  // bytes per 256 elements
inline size_t head_q8_row_bytes(int k) { return static_cast<size_t>(k / 256) * kHeadQ8Record; }

// src = ggml Q8_0 rows [n][k / 32 * 34] (fp16 scale little endian, then 32 int8), dst = [n][head_q8_row_bytes(k)]. k % 256 == 0. Host only, any thread.
inline void head_q8_repack_host(const uint8_t *src, int64_t row0, int64_t nrows, int k, uint8_t *dst) {
  if (k <= 0 || k % 256) throw std::invalid_argument("head_q8_repack_host: k must be a multiple of 256");
  const size_t src_row = static_cast<size_t>(k / 32) * 34, dst_row = head_q8_row_bytes(k);
  for (int64_t j = 0; j < nrows; ++j) {
    const uint8_t *s = src + static_cast<size_t>(row0 + j) * src_row;
    uint8_t *d = dst + static_cast<size_t>(j) * dst_row;
    for (int p = 0; p < k / 256; ++p) {
      uint8_t *rec = d + static_cast<size_t>(p) * kHeadQ8Record;
      for (int bi = 0; bi < 2; ++bi) {
        for (int l = 0; l < 16; ++l)
          for (int e = 0; e < 8; ++e) {
            const int el = 8 * l + e;  // element inside the 128-block
            const uint8_t *blk = s + static_cast<size_t>(4 * (2 * p + bi) + (el >> 5)) * 34;  // the 32-element Q8_0 block
            rec[16 * l + 8 * bi + e] = blk[2 + (el & 31)];
          }
        for (int g = 0; g < 4; ++g) {
          const uint8_t *blk = s + static_cast<size_t>(4 * (2 * p + bi) + g) * 34;
          rec[256 + 4 * g + 2 * bi] = blk[0];
          rec[256 + 4 * g + 2 * bi + 1] = blk[1];
        }
      }
    }
  }
}

}  // namespace xenithium::kernels::ds41
