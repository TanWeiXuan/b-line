// Xenithium · ds41 MoE math, portable bodies (SYCL kernels in moe.cpp and the host emulation tests share them).
// Routed experts in weight format v1 ("ds41-w4", DESIGN D4): int4 g128 symmetric, w = (q - 8) * scale[k / 128][n], the packed
// tile layout of xenithium::kernels::pack_w4_gptq: [k / 128][n / 16][1024 bytes], byte (kg / 2) * 16 + lane holds column
// tile * 16 + lane at kg (low nibble, kg even) and kg + 1 (high nibble), kg = k % 128. Scales fp16 [k / 128][n] (raw bits here).
// Expert math (model.py Expert; DeepSeek, MIT): gate = w1 x, up = w3 x (fp32), up clamped to [-limit, limit], gate to <= limit,
// h = silu(gate) * up * route_weight, out = w2 h. Our port on Xenithium (Niluthon, Apache-2.0).
// c220 m5-ffn: the reference's rounding steps (swiglu_clamped_ref, bf16_round, kMoeRefRound) and the lossless fp4 weight format XF4
// (E2M1 nibbles in the same tiles, one e8m0 byte per 32 k; xf4_col_groups) are added below; the int4 v1 bodies are unchanged.
#pragma once

#include <cmath>
#include <bit>
#include <cstdint>
#include <cstring>

namespace xenithium::kernels::ds41 {

inline constexpr int kMoeGroup = 128;      // k per scale group
inline constexpr int kMoeTile = 16;        // columns per tile (DPAS width)
inline constexpr int kMoeBlockBytes = kMoeGroup * kMoeTile / 2;  // 1024

// IEEE half bits -> float (portable: host and device).
inline float half_bits_to_float(uint16_t h) {
  // bit assembly only: no std::nanf / std::ldexp (they are unresolved calls in device AOT).
  const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  if (e == 0) {  // zero / subnormal: m * 2^-24 is exact in fp32
    const float v = static_cast<float>(m) * 5.9604644775390625e-8f;
    return s ? -v : v;
  }
  const uint32_t bits = (s << 31) | (e == 31 ? (0xFFu << 23) | (m ? 0x400000u : 0u) : ((e + 112u) << 23) | (m << 13));
  return std::bit_cast<float>(bits);
}

// One (group, tile) block, one column: sum over the group's 128 k of (q - 8) * x[k] (x points at the group's first k).
template <class T>
inline float w4_group_dot(const uint8_t *block, int lane, const T *x) {
  float a = 0.f;
  for (int kg = 0; kg < kMoeGroup; kg += 2) {
    const uint8_t b = block[(kg >> 1) * kMoeTile + lane];
    a += static_cast<float>((b & 15) - 8) * static_cast<float>(x[kg]);
    a += static_cast<float>((b >> 4) - 8) * static_cast<float>(x[kg + 1]);
  }
  return a;
}

// Column `col` of a packed matrix with n columns: groups g = g_first, g_first + g_step, ... < g_end, each group's integer-weight
// sum times its fp16 scale, added in order. x points at the activations of group x_group0 (x[(g - x_group0) * 128 + kg]),
// so a TP slice of k passes its own slice pointer.
template <class T>
inline float w4_col_groups(const uint8_t *codes, const uint16_t *scales, int n, int col, int g_first, int g_step, int g_end, const T *x, int x_group0) {
  const int tile = col / kMoeTile, lane = col % kMoeTile, ntile = n / kMoeTile;
  float a = 0.f;
  for (int g = g_first; g < g_end; g += g_step) {
    const uint8_t *blk = codes + (static_cast<int64_t>(g) * ntile + tile) * kMoeBlockBytes;
    a += w4_group_dot(blk, lane, x + static_cast<int64_t>(g - x_group0) * kMoeGroup) * half_bits_to_float(scales[static_cast<int64_t>(g) * n + col]);
  }
  return a;
}

// fp32 -> bf16 -> fp32, round to nearest even (portable: host and device, bit ops only; NaN stays NaN).
inline float bf16_round(float f) {
  uint32_t u = std::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return std::bit_cast<float>((u | 0x00400000u) & 0xffff0000u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::bit_cast<float>(u & 0xffff0000u);
}

// c542: a portable exp for silu. The library exp of the card (OpenCL, a few ulp) and of the host (glibc) disagree in the last bits, so a
// routed expert computed on the CPU (cpu_experts.cpp) differed from the same expert on the card and the decode-vs-prefill check lost its
// bit identity. This uses only float add / sub / mul and bit assembly, so with -ffp-contract=off (host and card) both sides give the same
// bits: x = n ln2 + r (Cody-Waite, |r| <= ln2/2), e^r by a degree-7 Taylor polynomial (truncation < 0.1 ulp), times 2^n. Error ~2 ulp.
inline float exp_portable(float x) {
  if (!(x == x)) return x;
  if (x > 88.72283935546875f) return std::bit_cast<float>(0x7f800000u);
  if (x < -103.97208404541015625f) return 0.f;
  const float t = x * 1.44269502162933349609375f;
  const int n = static_cast<int>(t + (t >= 0.f ? 0.5f : -0.5f));
  const float fn = static_cast<float>(n);
  const float r = (x - fn * 0.693145751953125f) - fn * 1.428606765330187045e-06f;
  float p = 1.98412698412698413e-04f;  // 1/5040
  p = p * r + 1.38888888888888889e-03f;  // 1/720
  p = p * r + 8.33333333333333333e-03f;  // 1/120
  p = p * r + 4.16666666666666667e-02f;  // 1/24
  p = p * r + 1.66666666666666667e-01f;  // 1/6
  p = p * r + 0.5f;
  p = p * r + 1.f;
  p = p * r + 1.f;
  if (n > 127) return p * std::bit_cast<float>(static_cast<uint32_t>(254) << 23) * std::bit_cast<float>(static_cast<uint32_t>(n - 127 + 127) << 23);
  if (n < -126) return p * std::bit_cast<float>(static_cast<uint32_t>(n + 126 + 127) << 23) * std::bit_cast<float>(static_cast<uint32_t>(1) << 23);
  return p * std::bit_cast<float>(static_cast<uint32_t>(n + 127) << 23);
}
inline float silu_f(float x) { return x / (1.f + exp_portable(-x)); }

// The clamped SwiGLU of one element, times the route weight (1 for the shared expert).
inline float swiglu_clamped(float gate, float up, float limit, float weight) {
  if (limit > 0.f) {
    up = up > limit ? limit : (up < -limit ? -limit : up);
    gate = gate > limit ? limit : gate;
  }
  return silu_f(gate) * up * weight;
}

// The same with the reference's roundings: model.py Expert.forward gets gate = w1(x) and up = w3(x) as bf16 tensors (Linear output dtype)
// and only then goes to fp32 for the clamp / silu / product; the product (times the route weight) goes back to bf16 for w2's
// activation quantiser. So: round g and u to bf16 first, round the result to bf16 last (the fp8 round trip follows in the caller).
inline float swiglu_clamped_ref(float gate, float up, float limit, float weight) {
  return bf16_round(swiglu_clamped(bf16_round(gate), bf16_round(up), limit, weight));
}

// The reference loops over experts in ascending id (MoE.forward: for i in experts range: y[idx] += expert(x[idx], ...)), so the picks of one
// token are added in that order, not in top-k order. ord[0..n) = pick slots sorted by ascending expert id (idx < 0 = no pick, skipped);
// returns n. Insertion sort (topk <= 8, device-safe).
inline int moe_pick_order(const int *ids, int topk, int *ord) {
  int eid[8], n = 0;
  for (int i = 0; i < topk && i < 8; ++i) {
    const int e = ids[i];
    if (e < 0) continue;
    int p = n++;
    while (p > 0 && eid[p - 1] > e) {
      eid[p] = eid[p - 1];
      ord[p] = ord[p - 1];
      --p;
    }
    eid[p] = e;
    ord[p] = i;
  }
  return n;
}

// ---- XF4: DeepSeek's own mxfp4 experts, no re-rounding (DESIGN D5) ---------------------------------------------------------------
// Same tile as the int4 v1 format: [k / 128][n / 16][1024 bytes], byte (kg / 2) * 16 + lane = nibble kg (low, even) / kg + 1 (high) of
// column tile * 16 + lane, but the nibble is an E2M1 code (bit 3 sign, magnitudes 0 .5 1 1.5 2 3 4 6) and the scale is one e8m0 byte
// (2^(b-127)) per 32 k per column: scales8 [k / 32][n]. Dot order = the reference fp4 GEMM's: fp32 sum over one 32-block, times the
// block scale, blocks added in k order.
inline float e2m1_value(unsigned code) {
  constexpr float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float m = lut[code & 7u];
  return (code & 8u) ? -m : m;
}
// 2^(b - 127) by bit assembly (b = 0 is the subnormal 2^-127; 255 is NaN like torch's float8_e8m0fnu).
inline float e8m0_value(uint8_t b) {
  if (b == 255) return std::bit_cast<float>(0x7fc00000u);
  if (b == 0) return std::bit_cast<float>(0x00400000u);
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 23);
}
inline constexpr int kXf4Block = 32;  // k per e8m0 scale

// One 32-k sub-block (index sb = 0..3 inside the 128-k block) of one column: sum of e2m1(q) * x (x points at the sub-block's first k).
template <class T>
inline float xf4_sub_dot(const uint8_t *block, int lane, int sb, const T *x) {
  float a = 0.f;
  for (int kg = sb * kXf4Block; kg < (sb + 1) * kXf4Block; kg += 2) {
    const uint8_t b = block[(kg >> 1) * kMoeTile + lane];
    a += e2m1_value(b & 15u) * static_cast<float>(x[kg - sb * kXf4Block]);
    a += e2m1_value(b >> 4) * static_cast<float>(x[kg - sb * kXf4Block + 1]);
  }
  return a;
}

// Same contract as w4_col_groups (groups g_first, g_first + g_step, ... < g_end of 128 k; x at group x_group0), but XF4 tiles and e8m0
// scales8 [k / 32][n].
template <class T>
inline float xf4_col_groups(const uint8_t *codes, const uint8_t *scales8, int n, int col, int g_first, int g_step, int g_end, const T *x, int x_group0) {
  const int tile = col / kMoeTile, lane = col % kMoeTile, ntile = n / kMoeTile;
  float a = 0.f;
  for (int g = g_first; g < g_end; g += g_step) {
    const uint8_t *blk = codes + (static_cast<int64_t>(g) * ntile + tile) * kMoeBlockBytes;
    const T *xg = x + static_cast<int64_t>(g - x_group0) * kMoeGroup;
    for (int sb = 0; sb < kMoeGroup / kXf4Block; ++sb)
      a += xf4_sub_dot(blk, lane, sb, xg + sb * kXf4Block) * e8m0_value(scales8[(static_cast<int64_t>(g) * (kMoeGroup / kXf4Block) + sb) * n + col]);
  }
  return a;
}

// ---- XF4 fast column (XEN_DS41_MOE_FAST): same bits as xf4_col_groups, fewer instructions per weight ---------------------------------
// Branch-free decode by bit assembly with normal numbers only (no fp32 denormal input): e2m1_bits(code) == bit_cast(e2m1_value(code)) for all 16
// codes (code 8 stays -0.0); e8m0_fast(b) == e8m0_value(b) for all 256 bytes (the b = 0 subnormal is a scale, i.e. a multiplication operand
// result, exactly what e8m0_value returns; 255 is NaN).
inline uint32_t e2m1_bits(unsigned code) {
  const uint32_t m = code & 7u;
  const uint32_t big = (((m >> 1) + 126u) << 23) | ((m & 1u) << 22);  // m >= 2: 1 1.5 2 3 4 6
  const uint32_t mag = m >= 2u ? big : (m == 1u ? 0x3F000000u : 0u);  // 0.5 / 0
  return mag | ((code & 8u) << 28);
}
inline float e2m1_fast(unsigned code) { return std::bit_cast<float>(e2m1_bits(code)); }
inline float e8m0_fast(uint8_t b) {
  const uint32_t v = b == 0 ? 0x00400000u : static_cast<uint32_t>(b) << 23;
  return std::bit_cast<float>(b == 255 ? 0x7fc00000u : v);
}

// Same contract and the same addition order as xf4_col_groups (k order inside a 32-block starting from 0, blocks sb = 0..3, groups ascending),
// but: the 16 code bytes of a sub-block are loaded first, each product is an fma (e2m1 * x is exact in fp32, so fma(w, x, d) == d + w * x
// bitwise), and the four scales of a group are loaded and decoded up front. The scale product d * scale stays a separate multiply + add exactly as in the old function.
template <class T>
inline float xf4_col_groups_fast(const uint8_t *codes, const uint8_t *scales8, int n, int col, int g_first, int g_step, int g_end, const T *x, int x_group0) {
  const int tile = col / kMoeTile, lane = col % kMoeTile, ntile = n / kMoeTile;
  float a = 0.f;
  for (int g = g_first; g < g_end; g += g_step) {
    const uint8_t *blk = codes + (static_cast<int64_t>(g) * ntile + tile) * kMoeBlockBytes + lane;
    const T *xg = x + static_cast<int64_t>(g - x_group0) * kMoeGroup;
    const uint8_t *sc = scales8 + static_cast<int64_t>(g) * (kMoeGroup / kXf4Block) * n + col;
    float s[kMoeGroup / kXf4Block];
#pragma GCC unroll 32
    for (int sb = 0; sb < kMoeGroup / kXf4Block; ++sb) s[sb] = e8m0_fast(sc[static_cast<int64_t>(sb) * n]);
#pragma GCC unroll 32
    for (int sb = 0; sb < kMoeGroup / kXf4Block; ++sb) {
      uint8_t q[kXf4Block / 2];
#pragma GCC unroll 32
      for (int i = 0; i < kXf4Block / 2; ++i) q[i] = blk[(sb * (kXf4Block / 2) + i) * kMoeTile];
      const T *xs = xg + sb * kXf4Block;
      float d = 0.f;
#pragma GCC unroll 32
      for (int i = 0; i < kXf4Block / 2; ++i) {
        d = __builtin_fmaf(e2m1_fast(q[i] & 15u), static_cast<float>(xs[2 * i]), d);
        d = __builtin_fmaf(e2m1_fast(q[i] >> 4), static_cast<float>(xs[2 * i + 1]), d);
      }
      a += d * s[sb];
    }
  }
  return a;
}

// ---- XF4 V8 column (XEN_DS41_XF4_V8, c499 RESULT-TUNED.md): same bits as xf4_col_groups on re-laid scales ---------------------------------
// The scales arrive re-laid [k / 128][n / 16][lane 16][4 sub-blocks] (the same bytes as scales8 [k / 32][n], permuted), so a lane reads its four
// sub-block scales of a 128-k group as ONE aligned uint32 (byte sb = sub-block sb, little endian). The four scales are decoded up front, each
// product is an fma (e2m1 * x is exact in fp32, so fma(w, x, d) == d + w * x bitwise), the code bytes of a sub-block are read first. The e2m1
// decode uses normal numbers only (no fp32 denormal input, which a card build may flush): m >= 2 -> (m + 252) << 22 is 1 1.5 2 3 4 6, m = 1 -> 0.5,
// m = 0 -> 0; bit 3 is the sign (code 8 stays -0.0 like e2m1_value). The scale product d * scale stays a separate multiply + add.
inline uint32_t e2m1_bits_v8(uint32_t code) {
  const uint32_t m = code & 7u;
  return (m >= 2u ? ((m + 252u) << 22) : (m == 1u ? 0x3F000000u : 0u)) | ((code & 8u) << 28);
}
template <class T>
inline float xf4_col_groups_v8(const uint8_t *codes, const uint8_t *s8v8, int n, int col, int g_first, int g_step, int g_end, const T *x, int x_group0) {
  const int tile = col / kMoeTile, lane = col % kMoeTile, ntile = n / kMoeTile;
  float a = 0.f;
  for (int g = g_first; g < g_end; g += g_step) {
    const uint8_t *blk = codes + (static_cast<int64_t>(g) * ntile + tile) * kMoeBlockBytes + lane;
    const T *xg = x + static_cast<int64_t>(g - x_group0) * kMoeGroup;
    const uint32_t sw = *reinterpret_cast<const uint32_t *>(s8v8 + ((static_cast<int64_t>(g) * ntile + tile) * kMoeTile + lane) * 4);
    float s[4];
#pragma GCC unroll 4
    for (int sb = 0; sb < 4; ++sb) s[sb] = e8m0_fast(static_cast<uint8_t>(sw >> (8 * sb)));
#pragma GCC unroll 4
    for (int sb = 0; sb < 4; ++sb) {
      uint8_t q[kXf4Block / 2];
#pragma GCC unroll 16
      for (int i = 0; i < kXf4Block / 2; ++i) q[i] = blk[(sb * (kXf4Block / 2) + i) * kMoeTile];
      const T *xs = xg + sb * kXf4Block;
      float d = 0.f;
#pragma GCC unroll 16
      for (int i = 0; i < kXf4Block / 2; ++i) {
        d = __builtin_fmaf(std::bit_cast<float>(e2m1_bits_v8(q[i] & 15u)), static_cast<float>(xs[2 * i]), d);
        d = __builtin_fmaf(std::bit_cast<float>(e2m1_bits_v8(q[i] >> 4)), static_cast<float>(xs[2 * i + 1]), d);
      }
      a += d * s[sb];
    }
  }
  return a;
}

// ---- XF4 H column (XEN_DS41_XF4_H, c554): same bits as xf4_col_groups_v8, cheaper decode through fp16 ---------------------------------------
// For an E2M1 code c the fp16 pattern h = ((c & 7) << 9) | ((c & 8) << 12) is exactly e2m1_value(c) * 2^-14 (exponent-0 codes become fp16
// subnormals 0 and 0.5 * 2^-14). The half -> float conversion is exact, so w' = w * 2^-14. Then d' = fma(w', x, d') is d * 2^-14 at every step
// (a power-of-two scale commutes with round-to-nearest while nothing goes subnormal) and (d' * 2^14) * scale is bit-equal to d * scale (d' * 2^14 is
// exact). Two nibbles of one byte are expanded together. Exact while every partial product w' * x stays a normal fp32 number, i.e. for
// nonzero |x| >= ~2^-100 (real activations); x = 0 / -0 / inf / NaN behave like the V8 column. Same scales layout as V8 (re-laid).
inline uint32_t e2m1_pair_half_bits(uint32_t b) {  // low half = low nibble (even k), high half = high nibble (odd k)
  const uint32_t w = (b & 255u) | ((b & 255u) << 12);
  return ((w << 9) & 0x0E000E00u) | ((w << 12) & 0x80008000u);
}
inline float xf4_h_to_float(uint32_t h16) {
#ifdef __SYCL_DEVICE_ONLY__
  return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(h16)));
#else
  return half_bits_to_float(static_cast<uint16_t>(h16));
#endif
}
inline constexpr float kXf4HUndo = 16384.f;  // 2^14

template <class T>
inline float xf4_col_groups_h(const uint8_t *codes, const uint8_t *s8v8, int n, int col, int g_first, int g_step, int g_end, const T *x, int x_group0) {
  const int tile = col / kMoeTile, lane = col % kMoeTile, ntile = n / kMoeTile;
  float a = 0.f;
  for (int g = g_first; g < g_end; g += g_step) {
    const uint8_t *blk = codes + (static_cast<int64_t>(g) * ntile + tile) * kMoeBlockBytes + lane;
    const T *xg = x + static_cast<int64_t>(g - x_group0) * kMoeGroup;
    const uint32_t sw = *reinterpret_cast<const uint32_t *>(s8v8 + ((static_cast<int64_t>(g) * ntile + tile) * kMoeTile + lane) * 4);
    float s[4];
#pragma GCC unroll 4
    for (int sb = 0; sb < 4; ++sb) s[sb] = e8m0_fast(static_cast<uint8_t>(sw >> (8 * sb)));
#pragma GCC unroll 4
    for (int sb = 0; sb < 4; ++sb) {
      uint8_t q[kXf4Block / 2];
#pragma GCC unroll 16
      for (int i = 0; i < kXf4Block / 2; ++i) q[i] = blk[(sb * (kXf4Block / 2) + i) * kMoeTile];
      const T *xs = xg + sb * kXf4Block;
      float d = 0.f;
#pragma GCC unroll 16
      for (int i = 0; i < kXf4Block / 2; ++i) {
        const uint32_t hp = e2m1_pair_half_bits(q[i]);
        d = __builtin_fmaf(xf4_h_to_float(hp & 0xFFFFu), static_cast<float>(xs[2 * i]), d);
        d = __builtin_fmaf(xf4_h_to_float(hp >> 16), static_cast<float>(xs[2 * i + 1]), d);
      }
      a += (d * kXf4HUndo) * s[sb];
    }
  }
  return a;
}

// Two columns of the same matrix (colA, colB; gate and up) in one loop: the x loads / conversions are shared, two independent chains.
// ra = xf4_col_groups_h(.. colA ..), rb = xf4_col_groups_h(.. colB ..) bitwise.
template <class T>
inline void xf4_col2_groups_h(const uint8_t *codes, const uint8_t *s8v8, int n, int colA, int colB, int g_first, int g_step, int g_end, const T *x, int x_group0,
                              float &ra, float &rb) {
  const int ntile = n / kMoeTile;
  const int tA = colA / kMoeTile, lA = colA % kMoeTile, tB = colB / kMoeTile, lB = colB % kMoeTile;
  float a = 0.f, b = 0.f;
  for (int g = g_first; g < g_end; g += g_step) {
    const uint8_t *blkA = codes + (static_cast<int64_t>(g) * ntile + tA) * kMoeBlockBytes + lA;
    const uint8_t *blkB = codes + (static_cast<int64_t>(g) * ntile + tB) * kMoeBlockBytes + lB;
    const T *xg = x + static_cast<int64_t>(g - x_group0) * kMoeGroup;
    const uint32_t swA = *reinterpret_cast<const uint32_t *>(s8v8 + ((static_cast<int64_t>(g) * ntile + tA) * kMoeTile + lA) * 4);
    const uint32_t swB = *reinterpret_cast<const uint32_t *>(s8v8 + ((static_cast<int64_t>(g) * ntile + tB) * kMoeTile + lB) * 4);
#pragma GCC unroll 4
    for (int sb = 0; sb < 4; ++sb) {
      uint8_t qa[kXf4Block / 2], qb[kXf4Block / 2];
#pragma GCC unroll 16
      for (int i = 0; i < kXf4Block / 2; ++i) {
        qa[i] = blkA[(sb * (kXf4Block / 2) + i) * kMoeTile];
        qb[i] = blkB[(sb * (kXf4Block / 2) + i) * kMoeTile];
      }
      const T *xs = xg + sb * kXf4Block;
      float da = 0.f, db = 0.f;
#pragma GCC unroll 16
      for (int i = 0; i < kXf4Block / 2; ++i) {
        const float x0 = static_cast<float>(xs[2 * i]), x1 = static_cast<float>(xs[2 * i + 1]);
        const uint32_t ha = e2m1_pair_half_bits(qa[i]), hb = e2m1_pair_half_bits(qb[i]);
        da = __builtin_fmaf(xf4_h_to_float(ha & 0xFFFFu), x0, da);
        db = __builtin_fmaf(xf4_h_to_float(hb & 0xFFFFu), x0, db);
        da = __builtin_fmaf(xf4_h_to_float(ha >> 16), x1, da);
        db = __builtin_fmaf(xf4_h_to_float(hb >> 16), x1, db);
      }
      a += (da * kXf4HUndo) * e8m0_fast(static_cast<uint8_t>(swA >> (8 * sb)));
      b += (db * kXf4HUndo) * e8m0_fast(static_cast<uint8_t>(swB >> (8 * sb)));
    }
  }
  ra = a;
  rb = b;
}

// ---- c545 expert-grouped prefill: the column selection shared by moe_gate_up / moe_down (moe.cpp) and the grouped kernels + host test ----------
// mode: 0 = xf4_col_groups, 1 = xf4_col_groups_fast (XEN_DS41_MOE_FAST), 2 = xf4_col_groups_v8 (XEN_DS41_XF4_V8, wins over fast); xf4 = false: int4 w4.
// Exactly the branch chain of moe_gate_up / moe_down, so a grouped kernel sees the same function (same bits) as the per-row one for the same switches.
inline constexpr int kMoeColPlain = 0, kMoeColFast = 1, kMoeColV8 = 2, kMoeColH = 3;  // 3 = xf4_col_groups_h (XEN_DS41_XF4_H, re-laid scales like V8)
template <class T>
inline float moe_col_dot(bool xf4, int mode, const uint8_t *codes, const uint16_t *sc16, const uint8_t *s8, int n, int col, int g_first, int g_step, int g_end,
                         const T *x, int x_group0) {
  if (!xf4) return w4_col_groups(codes, sc16, n, col, g_first, g_step, g_end, x, x_group0);
  if (mode == kMoeColH) return xf4_col_groups_h(codes, s8, n, col, g_first, g_step, g_end, x, x_group0);
  if (mode == kMoeColV8) return xf4_col_groups_v8(codes, s8, n, col, g_first, g_step, g_end, x, x_group0);
  if (mode == kMoeColFast) return xf4_col_groups_fast(codes, s8, n, col, g_first, g_step, g_end, x, x_group0);
  return xf4_col_groups(codes, s8, n, col, g_first, g_step, g_end, x, x_group0);
}

// bf16 / fp32 row-major dense row dot (shared expert): elements i = first, first + step, ... in [k0, k0 + nk).
template <class W, class T>
inline float dense_dot(const W *w, const T *x, int64_t k0, int64_t nk, int64_t first, int64_t step) {
  float a = 0.f;
  for (int64_t i = first; i < nk; i += step) a += static_cast<float>(w[k0 + i]) * static_cast<float>(x[i]);
  return a;
}

}  // namespace xenithium::kernels::ds41
