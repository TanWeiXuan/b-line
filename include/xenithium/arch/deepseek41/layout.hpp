// Xenithium · deepseek41: byte math for KV / state pools and the routed-expert blobs (host only, pure arithmetic).
// KV is shared BY SOURCE (c220 DESIGN 1.5): the compressed rows of layers 2, 8, 14 (ratio 2) and 20 (ratio 1) are read by
// every later layer of that ratio; the indexer keys likewise. Only the 128-token window ring is per layer.
#pragma once

#include <cstdint>

#include "xenithium/arch/deepseek41/config.hpp"

namespace xenithium::arch::deepseek41 {

enum class KvFormat : uint8_t { bf16, nvfp4 };  // nvfp4: fp4 e2m1 + e4m3 scale per 16 (compressed KV), e8m0 per 32 (index keys)

// Compressed KV rows held per token, summed over the kv source layers: 1 / ratio each (3 x 1/2 + 1 = 2.5).
double kv_rows_per_token(const Config &c);
// Indexer key rows per token over the key-owning layers (the same 2.5).
double index_rows_per_token(const Config &c);

// Bytes of one K = V row (head_dim wide) and of one indexer key row (index_dim wide) in a format.
double kv_row_bytes(const Config &c, KvFormat f);
double index_row_bytes(const Config &c, KvFormat f);

// Raw window ring: window x head_dim per backbone layer, bf16 (the window keeps full precision in M1-M3).
double ring_bytes(const Config &c);
// Compressor running state of the ratio-2 kv sources: ratio x head_dim x (kv + score) in fp32; ratio 1 holds none.
double compressor_state_bytes(const Config &c);

// Pool bytes per token (without the ring and the state) and for a whole sequence of `tokens`.
double kv_bytes_per_token(const Config &c, KvFormat f);
double sequence_bytes(const Config &c, int64_t tokens, KvFormat f);

// One routed expert's blob (gate, up, down) in a weight format.
//   x4: int4 g128 sym, fp16 scale per (row, 128 k): our existing X4 tile payload (no tile padding counted)
//   fp4: the released fp4 e2m1 + E8M0 per 32 k
//   mx: lossless MXFP4 tile (same payload as fp4)
enum class ExpertFormat : uint8_t { x4, fp4 };
double expert_blob_bytes(const Config &c, ExpertFormat f);
// bits per weight of that blob
double expert_bits_per_weight(const Config &c, ExpertFormat f);

}  // namespace xenithium::arch::deepseek41
