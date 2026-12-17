// Xenithium · ds41 (c542 fp8 trunk): exact decoders of the checkpoint's fp8 weight formats, plain C++ (no SYCL) so the device kernels
// (gemv.cpp) and the host twin / test (src/arch/ds41/gemv_twin.hpp, tests/ds41_gemv_fp8_test.cpp) run the very same code. Bit for bit the
// same values as e4m3f / e8m0f in src/arch/ds41/forward_ops.cpp (the test checks all 256 codes of each against an independent copy).
// A weight is e4m3(code) * e8m0(scale) in fp32: exact (4 significant bits times a power of two), and exactly the bf16 of the same weight.
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdint>

namespace xenithium::kernels::ds41::fp8dec {

// OCP e4m3fn: sign, 4-bit exponent (bias 7), 3-bit mantissa, subnormals at e == 0 (m / 8 * 2^-6), 0x7f / 0xff = NaN (sign dropped).
inline float e4m3(uint8_t b) {
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 15u, m = static_cast<uint32_t>(b) & 7u, sg = (static_cast<uint32_t>(b) & 0x80u) << 24;
  if (e == 15u && m == 7u) return __builtin_nanf("");
  if (e == 0u) return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, static_cast<float>(m) * 0x1p-9f) | sg);  // m * 2^-9
  return __builtin_bit_cast(float, sg | ((e + 120u) << 23) | (m << 20));  // (1 + m / 8) * 2^(e - 7)
}

// OCP e8m0: 2^(b - 127); 255 = NaN; b == 0 is 2^-127, an fp32 subnormal.
inline float e8m0(uint8_t b) {
  if (b == 255u) return __builtin_nanf("");
  if (b == 0u) return __builtin_bit_cast(float, 1u << 22);
  return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 23);
}

// ---- fast chunk decode (exact, branch-light) ------------------------------------------------------------------------------------------------
// For a code c with e = c[6:3], m = c[2:0]: the fp32 bit pattern ((c & 0x7f) << 20) is the value m * 2^-129 (e == 0, fp32 subnormal) or
// (1 + m / 8) * 2^(e - 127) (e != 0); times 2^120 it is EXACTLY the e4m3 magnitude (subnormals and zero included, sign of zero kept via the sign
// bit). Folding the scale: f * 2^(s - 7) is the same real number as e4m3(c) * 2^(s - 127), and a single correctly rounded fp32 multiply of an
// exact operand pair by a power of two yields the correctly rounded real value, which is also what the old two-step product yields (its first
// step is exact), so overflow to inf / subnormal rounding agree bit for bit. 2^(s - 7) is a normal fp32 only for s <= 134 (bits (s + 120) << 23;
// s = 0 included); chunks with s >= 135 (scale >= 2^8, never in real weights) or any NaN code (0x7f / 0xff, found by a SWAR byte test) take the
// old exact path. NaN results: old path = nanf * scale or e4m3 * nan, i.e. NaN either way; the fast path is never used for them, so identical.
// Needs fp32 denormal operands preserved (the old path already relies on it for e8m0(0) and the e == 0 codes).
inline bool chunk_has_nan(uint32_t v) {
  const uint32_t x = (v & 0x7f7f7f7fu) ^ 0x7f7f7f7fu;  // bytes < 0x80, so the zero-byte test is exact
  return ((x - 0x01010101u) & ~x & 0x80808080u) != 0u;
}

// 4 codes (one uint32) times the scale folded in sf2 = bits(s + 120) << 23 as float. Caller guarantees s <= 134 and no NaN code.
inline void decode4_fast(uint32_t v, float sf2, float (&w)[4]) {
  w[0] = __builtin_bit_cast(float, ((v << 20) & 0x07f00000u) | ((v << 24) & 0x80000000u)) * sf2;
  w[1] = __builtin_bit_cast(float, ((v << 12) & 0x07f00000u) | ((v << 16) & 0x80000000u)) * sf2;
  w[2] = __builtin_bit_cast(float, ((v << 4) & 0x07f00000u) | ((v << 8) & 0x80000000u)) * sf2;
  w[3] = __builtin_bit_cast(float, ((v >> 4) & 0x07f00000u) | (v & 0x80000000u)) * sf2;
}

// 8 codes (lo = codes 0..3, hi = codes 4..7, little endian) with one e8m0 scale byte: w[i] == e4m3(code i) * e8m0(s), bitwise (NaN == NaN).
inline void decode8(uint32_t lo, uint32_t hi, uint8_t s, float (&w)[8]) {
  if (s <= 134u && !chunk_has_nan(lo) && !chunk_has_nan(hi)) {
    const float sf2 = __builtin_bit_cast(float, (static_cast<uint32_t>(s) + 120u) << 23);
    float a[4], b[4];
    decode4_fast(lo, sf2, a);
    decode4_fast(hi, sf2, b);
    for (int i = 0; i < 4; ++i) { w[i] = a[i]; w[4 + i] = b[i]; }
  } else {
    const float sf = e8m0(s);
    for (int i = 0; i < 4; ++i) {
      w[i] = e4m3(static_cast<uint8_t>((lo >> (8 * i)) & 0xffu)) * sf;
      w[4 + i] = e4m3(static_cast<uint8_t>((hi >> (8 * i)) & 0xffu)) * sf;
    }
  }
}

}  // namespace xenithium::kernels::ds41::fp8dec
