// Xenithium · ds41 (c735): LM head that stays in the checkpoint's Q8_0 on the card (repacked at load), bit-identical to the bf16 head by design (proven by the identity runs, not by this comment).
//
// HEAD. The compact (IQ) pack ships head.weight.q8_0 (ggml Q8_0: 34-byte blocks of 32 = fp16 scale + 32 int8); the engine today loads
// bf16(q8 * scale) (tools/ds41_serve/iq/mktop_bf16.py): 1.32 GB that every decode token reads once per card slice. head_q8 keeps the
// Q8_0 numbers (5440 B per row = 53 % of the bytes) and rebuilds the very same bf16 weight in registers: w = bf16_rne(float(int8) * float(fp16 scale))
// (the fp32 product is exact, 7 x 11 bits), then the SAME accumulation as gemv_bf16 (src/kernels/ds41/gemv.cpp: 16 lanes, lane l owns elements
// 128 b + 8 l .. +7, mul then add in element order, blocks ascending, xor butterfly 8 4 2 1). Output is therefore BIT IDENTICAL to gemv_bf16 / gemm_bf16
// on the bf16 head built by mktop_bf16.py, for every `rows`. Not for a bf16 checkpoint head (full-xf4 pack): that head is not Q8_0 data.
//
// Layout (tile-contiguous, built by head_q8_repack_host at load time, same total bytes as Q8_0 = 5440 B per row, 16 B aligned):
//   row j = k / 256 records of 272 B; record p covers the elements 256 p .. 256 p + 255 (two 128-element blocks b0 = 2p, b1 = 2p + 1):
//     bytes [16 l, 16 l + 16)  = int8 of block b0 elements 8 l .. 8 l + 7, then of block b1 elements 8 l .. 8 l + 7   (lane l's one 16 B load)
//     bytes [256 + 4 g, 260 + 4 g) = fp16 scales of 32-element sub-block g (0..3) of b0, then of b1; lane l reads g = l / 4 (one 4 B load)
//
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "ds41/head_q8_layout.hpp"

namespace xenithium::kernels::ds41 {


// src = ggml Q8_0 rows [n][k / 32 * 34] (fp16 scale little endian, then 32 int8), dst = [n][head_q8_row_bytes(k)]. k % 256 == 0. Host only, any thread.

// out[r][j] = sum_k x[r][k] * w[j][k], x = bf16 bits [rows][k] (16 B aligned), wq = repacked rows [n][head_q8_row_bytes(k)] (16 B aligned),
// out fp32 [rows][n] (not rounded, same as gemm_bf16<uint16_t, float>). k % 256 == 0, n >= 1, any rows (4 per pass). Throws on misalignment.
sycl::event head_q8(sycl::queue &q, const uint16_t *x, const uint8_t *wq, int rows, int n, int k, float *out);

}  // namespace xenithium::kernels::ds41
