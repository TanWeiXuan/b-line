// Xenithium · ds41 c715: the XEN_DS41_KV_FP4 switch (default OFF) and the byte sizes of the nvfp4 pool rows. The codec itself lives in
// attn_core.hpp (fp4_enc_block, fp4_dec_elem), next to the fake-quant it must reproduce bit for bit.
// With the switch on, the compressed-row pools of a SeqState hold nvfp4 (kv row 288 B, index row 68 B) instead of bf16 (1024 B, 256 B):
// 356 B instead of 1280 B per compressed row, 890 B instead of 3,200 B per token over the 2.5 rows per token.
// Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace xenithium::ds41::kvfp4 {

inline bool enabled() {
  const char *e = std::getenv("XEN_DS41_KV_FP4");
  return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
}
constexpr int64_t kKvCodeB = 256, kKvScaleB = 32, kIdxCodeB = 64, kIdxScaleB = 4;
constexpr int64_t kRowBytesFp4 = kKvCodeB + kKvScaleB + kIdxCodeB + kIdxScaleB;  // 356
constexpr int64_t kRowBytesBf16 = 1024 + 256;                                    // 1280

}  // namespace xenithium::ds41::kvfp4
