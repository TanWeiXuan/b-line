// Xenithium · ds41 c715: bf16 compressed rows -> nvfp4 rows (XEN_DS41_KV_FP4). The arithmetic is fq_fp4_block's, so the stored
// codes + scale decode to exactly what the reference's fake-quant round trip leaves in the bf16 pool (host gate tests/host/ds41_kvfp4.cpp).
// One work-item per (row, block). Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>

#include "attn.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
class AttnKvFp4EncK;
}

// rows: [n][512] bf16 (kv = true: e4m3 scale per 16) or [n][128] bf16 (kv = false: e8m0 scale per 32); codes [n][256 | 64], scales [n][32 | 4]
sycl::event attn_kv_fp4_encode(sycl::queue &q, const uint16_t *rows, int64_t n, bool kv, uint8_t *codes, uint8_t *scales) {
  using namespace A;
  if (n < 1 || !rows || !codes || !scales) throw std::invalid_argument("attn_kv_fp4_encode: bad arguments");
  const int width = kv ? kD : kIdxDim, block = kv ? 16 : 32, nb = width / block, cbytes = width / 2;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<AttnKvFp4EncK>(sycl::range<1>(static_cast<size_t>(n) * nb), [=](sycl::id<1> id) {
      const int64_t i = static_cast<int64_t>(id[0]), r = i / nb;
      const int b = static_cast<int>(i % nb);
      float x[32];
      for (int j = 0; j < block; ++j) x[j] = bf16f(rows[r * width + b * block + j]);
      fp4_enc_block(x, block, kv, codes + r * cbytes + b * (block / 2), scales + r * nb + b);
    });
  });
}

}  // namespace xenithium::kernels::ds41
