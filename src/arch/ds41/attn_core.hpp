// Xenithium · ds41 attention: the shared "phase" code. One source for the SYCL kernels (src/kernels/ds41/attn_*.cpp)
// and the host emulation / CPU path (attn_cpu.cpp). Plain C++ only (no sycl types except the math wrappers): a work-group
// kernel is written as a list of phases, phase(p, li, ctx); the device runs "phase, barrier" per work-item, the host
// emulation runs the same phase for li = 0 .. WG-1 and then moves on. Every cross-item reduction is a fixed-order sum
// each item does itself over an SLM partials array, so host and device add in the same order.
//
// Our port on Xenithium (Niluthon, Apache-2.0). Formulas ported from the DeepSeek-V4.1 reference (model.py, kernel.py;
// DeepSeek, MIT licence), see NOTICE. Nothing copied from Larry-DS or xe-serve.
#pragma once

#include "attn_fp.hpp"

#include <cstdint>
#include <cmath>
#include <cstring>

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#endif
#include "../../kernels/ds41/attn_math.hpp"

namespace xenithium::ds41::attn {

// ---- geometry (DESIGN 1.2 / 1.5) -------------------------------------------------------------------------------------------
constexpr int kD = 512;        // the one shared K = V head
constexpr int kRope = 64;      // rotary tail (last 64 of 512), interleaved pairs
constexpr int kWindow = 128;   // raw sliding window
constexpr int kHG = 16;        // q heads per work-group (16 per card at TP4)
constexpr int kTile = 64;      // keys per tile (softmax / P V order unit)
constexpr int kSub = 32;       // keys per K buffer in SLM: a tile is two sub-tiles (SLM 64 KiB budget, M4 attn-slm)
static_assert(kTile == 2 * kSub, "a tile is two sub-tiles");
constexpr int kWG = 128;       // work-group size of the core kernels
constexpr int kSlice = 64;     // output dims per item (kD / 8 items per head)
constexpr int kItemsPerHead = kD / kSlice;  // 8
constexpr int kIdxHeads = 32, kIdxDim = 128, kTopk = 512, kCandBlocks = 2048, kCandBlock = 8;
constexpr int kMaxSplit = 10;  // 640 keys = 10 tiles
static_assert(kHG * kItemsPerHead == kWG, "one item per (head, 64-dim slice)");

// ---- math wrappers (m5 attnmath): the exp / sin / cos / rsqrt forms live in kernels/ds41/attn_math.hpp, selected by XEN_DS41_ATTN_MATH:
// 0 legacy (sycl:: on the device pass, std:: on the host; the host default, host golden gates unchanged), 1 precise forms that do not
// depend on the fast-math lowering (the device default), 2 host-only emulation of the hardware approximations (tests only).
inline float fexp(float x) {
#if XEN_DS41_ATTN_MATH == 1
  return math::pexp(x);
#elif XEN_DS41_ATTN_MATH == 2
  return math::nexp(x);
#elif defined(SYCL_LANGUAGE_VERSION)
  return sycl::exp(x);
#else
  return std::exp(x);
#endif
}
inline void fsincos(float x, float &s, float &c) {
#if XEN_DS41_ATTN_MATH == 1
  math::psincos(x, s, c);
#elif XEN_DS41_ATTN_MATH == 2
  math::nsincos(x, s, c);
#elif defined(SYCL_LANGUAGE_VERSION)
  s = sycl::sin(x);
  c = sycl::cos(x);
#else
  s = std::sin(x);
  c = std::cos(x);
#endif
}
inline float fcos(float x) { float s, c; fsincos(x, s, c); return c; }
inline float fsin(float x) { float s, c; fsincos(x, s, c); return s; }
inline float frsqrt(float x) {
#if XEN_DS41_ATTN_MATH == 1
  return math::prsqrt(x);
#elif XEN_DS41_ATTN_MATH == 2
  return math::nrsqrt(x);
#elif defined(SYCL_LANGUAGE_VERSION)
  return sycl::rsqrt(x);
#else
  return 1.0f / std::sqrt(x);
#endif
}
inline float frint(float x) {  // round half to even
#if defined(SYCL_LANGUAGE_VERSION)
  return sycl::rint(x);
#else
  return std::nearbyint(x);
#endif
}
inline float fabs_(float x) { return x < 0 ? -x : x; }
inline float fmax_(float a, float b) { return a > b ? a : b; }
constexpr float kNegInf = -__builtin_huge_valf();

// ---- bf16 storage (uint16_t) -------------------------------------------------------------------------------------------------
inline float bf16f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf(float f) {  // round to nearest even, NaN stays NaN
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float bfround(float f) { return bf16f(f2bf(f)); }

// ---- the reference's fake quantisation round trips (kernel.py act_quant inplace / fp4_act_quant inplace) ---------------------
inline float pow2i(int e) { return __builtin_bit_cast(float, static_cast<uint32_t>(e + 127) << 23); }  // e in [-126, 127]
// kernel.py fast_round_scale: 2^ceil(log2(amax * inv_max))
inline float round_scale(float amax, float inv_max) {
  const uint32_t b = __builtin_bit_cast(uint32_t, amax * inv_max);
  const int e = static_cast<int>((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFFu) != 0 ? 1 : 0);
  return pow2i(e);
}
// nearest float8 e4m3fn (ties to even), |x| <= 448 on entry
inline float q_e4m3(float x) {
  const float ax = fabs_(x);
  if (ax == 0.f) return 0.f;
  int be = static_cast<int>((__builtin_bit_cast(uint32_t, ax) >> 23) & 0xFF) - 127;
  const int ex = be < -6 ? -6 : be;  // subnormals share the 2^-6 binade
  const float inv_sp = pow2i(3 - ex), sp = pow2i(ex - 3);
  float q = frint(ax * inv_sp) * sp;
  if (q > 448.f) q = 448.f;
  return x < 0 ? -q : q;
}
// nearest e2m1 (ties to even code), |x| <= 6 on entry: {0, .5, 1, 1.5, 2, 3, 4, 6}
inline float q_e2m1(float x) {
  const float ax = fabs_(x);
  float q;
  if (ax <= 0.25f) q = 0.f;
  else if (ax < 0.75f) q = 0.5f;
  else if (ax <= 1.25f) q = 1.f;
  else if (ax < 1.75f) q = 1.5f;
  else if (ax <= 2.5f) q = 2.f;
  else if (ax < 3.5f) q = 3.f;
  else if (ax <= 5.f) q = 4.f;
  else q = 6.f;
  return x < 0 ? -q : q;
}
// in place on n values (n % block == 0), result rounded to bf16 as the reference's bf16 tensors are
inline void fq_fp8_block(float *x, int n, int block) {  // act_quant(block 32, ue8m0, inplace)
  for (int b = 0; b < n; b += block) {
    float amax = 0.f;
    for (int j = 0; j < block; ++j) amax = fmax_(amax, fabs_(x[b + j]));
    amax = fmax_(amax, 1e-4f);
    const float s = round_scale(amax, 1.0f / 448.0f);
    for (int j = 0; j < block; ++j) {
      float t = x[b + j] / s;
      t = t > 448.f ? 448.f : (t < -448.f ? -448.f : t);
      x[b + j] = bfround(q_e4m3(t) * s);
    }
  }
}
// fp4_act_quant inplace. e4m3_scale = false: E8M0 scale (indexer q / k, block 32); true: E4M3 scale (compressed KV, block 16)
inline void fq_fp4_block(float *x, int n, int block, bool e4m3_scale) {
  for (int b = 0; b < n; b += block) {
    float amax = 0.f;
    for (int j = 0; j < block; ++j) amax = fmax_(amax, fabs_(x[b + j]));
    float s;
    if (e4m3_scale) {
      amax = fmax_(amax, 6.f * (1.0f / 512.0f));  // 6 * 2^-9
      s = q_e4m3(amax / 6.f);
    } else {
      amax = fmax_(amax, 6.f * pow2i(-126));
      s = round_scale(amax, 1.0f / 6.0f);
    }
    for (int j = 0; j < block; ++j) {
      float t = x[b + j] / s;
      t = t > 6.f ? 6.f : (t < -6.f ? -6.f : t);
      x[b + j] = bfround(q_e2m1(t) * s);
    }
  }
}

// ---- c715: real nvfp4 storage of the compressed rows (XEN_DS41_KV_FP4). The reference round trip above (fq_fp4_block) leaves every stored row as
// e2m1 code x block scale, so keeping codes + scale instead of the bf16 value is LOSSLESS when fake quant is on (it is in every server) and a
// true 4-bit store when it is off. Row formats (attn_layout.hpp Fmt::nvfp4): kv row 512 = 256 B codes + 32 B e4m3 scale (block 16) = 288 B;
// index row 128 = 64 B codes + 4 B e8m0 scale (block 32) = 68 B. Code byte i holds element 2i in the low nibble, 2i+1 in the high nibble;
// nibble = sign (bit 3) | magnitude index into {0, .5, 1, 1.5, 2, 3, 4, 6}. The encoder is fq_fp4_block's arithmetic step for step, so
// decode(encode(x)) == fq_fp4_block(x) bit for bit (host gate tests/host/ds41_kvfp4.cpp).
constexpr int kKvQBytes = kD / 2, kKvSBytes = kD / 16, kIdxQBytes = kIdxDim / 2, kIdxSBytes = kIdxDim / 32;
inline uint8_t e2m1_nib(float q) {  // q is a q_e2m1 output (signed)
  const float a = fabs_(q);
  const uint8_t m = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.f ? 6 : 7;
  return static_cast<uint8_t>(m | (q < 0 ? 8 : 0));
}
inline float e2m1_val(uint8_t nib) {  // c786: arithmetic, no per-call local table (a dynamically indexed private array spills on the card); magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}, exact
  const int m = nib & 7;
  const float v = m < 4 ? 0.5f * static_cast<float>(m) : (1.0f + 0.5f * static_cast<float>(m & 1)) * (m < 6 ? 2.0f : 4.0f);
  return (nib & 8) ? -v : v;
}
inline uint8_t e4m3_byte(float s) {  // s >= 0 is a q_e4m3 output
  if (s == 0.f) return 0;
  const uint32_t b = __builtin_bit_cast(uint32_t, s);
  const int be = static_cast<int>((b >> 23) & 0xFF) - 127;
  if (be < -6) return static_cast<uint8_t>(frint(s * pow2i(9)));  // subnormal: k * 2^-9
  return static_cast<uint8_t>(((be + 7) << 3) | ((b >> 20) & 7));
}
inline float e4m3_val(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  if (e == 0) return static_cast<float>(m) * pow2i(-9);
  return (1.0f + static_cast<float>(m) * 0.125f) * pow2i(e - 7);
}
// c786 (OCP MX e8m0: code 0 = 2^-127, code 255 = NaN): fp4_enc_block's scale is round_scale(amax >= 6 * 2^-126, 1/6) = a power of two in [2^-126, 2^126], so its code is always 1..253; codes 0 and 255
// never occur (host gate graph-policy sweeps this). e8m0_val(0) would read 0.0 and e8m0_val(255) inf here, which is why the encoder must never emit them.
inline uint8_t e8m0_byte(float s) { return static_cast<uint8_t>(((__builtin_bit_cast(uint32_t, s) >> 23) & 0xFF)); }
inline float e8m0_val(uint8_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 23); }
// one block of `block` values (n % 2 == 0): exactly fq_fp4_block's scale and code choice; writes block / 2 code bytes and one scale byte
inline void fp4_enc_block(const float *x, int block, bool e4m3_scale, uint8_t *codes, uint8_t *scale_byte) {
  float amax = 0.f;
  for (int j = 0; j < block; ++j) amax = fmax_(amax, fabs_(x[j]));
  float s;
  if (e4m3_scale) {
    amax = fmax_(amax, 6.f * (1.0f / 512.0f));
    s = q_e4m3(amax / 6.f);
    *scale_byte = e4m3_byte(s);
  } else {
    amax = fmax_(amax, 6.f * pow2i(-126));
    s = round_scale(amax, 1.0f / 6.0f);
    *scale_byte = e8m0_byte(s);
  }
  for (int j = 0; j < block; j += 2) {
    uint8_t nb[2];
    for (int h = 0; h < 2; ++h) {
      float t = x[j + h] / s;
      t = t > 6.f ? 6.f : (t < -6.f ? -6.f : t);
      nb[h] = e2m1_nib(q_e2m1(t));
    }
    codes[j / 2] = static_cast<uint8_t>(nb[0] | (nb[1] << 4));
  }
}
// decode `n` (even) elements starting at element e0 of a row (e0 % block == 0 not required; the scale is picked per element) to floats
inline float fp4_dec_elem(const uint8_t *codes, const uint8_t *scales, int e, int block, bool e4m3_scale) {
  const uint8_t by = codes[e >> 1];
  const uint8_t nib = (e & 1) ? static_cast<uint8_t>(by >> 4) : static_cast<uint8_t>(by & 15);
  const float s = e4m3_scale ? e4m3_val(scales[e / block]) : e8m0_val(scales[e / block]);
  return e2m1_val(nib) * s;
}

// ---- rope: interleaved pairs on a 64-wide tail. inv[32] float inv-freqs (YaRN folded in by the host); the angle is
// float32(pos) * inv in float32 (what torch's precompute_freqs_cis does), cos / sin in float32. kF64 = the M1 refs' double angle
// (host only; B70 has no fp64).
template <bool kInverse, bool kF64 = false>
inline void rope_tail(float *x, const float *inv, int64_t pos) {
  for (int i = 0; i < kRope / 2; ++i) {
    float c, s;
#if !defined(__SYCL_DEVICE_ONLY__)
    if constexpr (kF64) {
      const double ang = static_cast<double>(pos) * static_cast<double>(inv[i]);
      c = static_cast<float>(std::cos(ang));
      s = static_cast<float>(std::sin(ang));
    } else
#endif
    {
      const float ang = static_cast<float>(pos) * inv[i];
      fsincos(ang, s, c);
    }
    if (kInverse) s = -s;
    const float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = a * c - b * s;
    x[2 * i + 1] = a * s + b * c;
  }
}

// =============================================================================================================================
// CORE ATTENTION: 16 q heads x 512, one shared K = V head, window (128 ring / linear rows) + selected compressed rows, sink.
// One work-group (128 items) = (token, head group, split). Tiles of 64 keys held as two 32-key sub-tiles in SLM (64 KiB budget); per tile: load/scores of sub 1 then sub 0, online
// softmax over all 64, P V on sub 0 (still resident), reload sub 1, P V on sub 1. Item layout: scores: 2 heads x 4 keys per item (64 items per sub-tile); P V: head li / 8, dims (li % 8) * 64 .. +64 in registers.
// Partials (unnormalised acc, m, l) go to global; the merge kernel combines the splits, adds the sink, divides, applies the
// inverse rope on the tail slice (item li % 8 == 7 owns exactly dims 448..511) and optional fp8 fake-quant of o.
// =============================================================================================================================
struct TokDesc {
  const uint16_t *win = nullptr;  // window rows base (bf16 [rows][512])
  int win_first = 0;              // row of window key 0
  int win_valid = 0;              // window keys that exist (min(pos + 1, 128))
  const uint16_t *pool = nullptr; // compressed rows of the source layer (bf16 [n][512])
  const uint8_t *poolq = nullptr, *pools = nullptr;  // c715: nvfp4 pool (codes [n][256], e4m3 scales [n][32]) instead of `pool`; exactly one of the two is set
  const int32_t *cid = nullptr;   // selected compressed row ids, ascending, valid ones first
  int ncid = 0;                   // count of valid ids
  int64_t pos = 0;                // absolute position of the token (rope of the output)
};
struct CoreSlm {
  uint16_t q[kHG * kD];
  uint16_t k[kSub * kD];  // one sub-tile of K rows (32 keys); the other half is re-read from global when needed
  float s[kHG * kTile];
  float m[kHG], l[kHG], alpha[kHG];
  int kval[kTile];
};
// item-private state
struct CoreReg {
  float acc[kSlice];
};

inline int core_win_tiles(const TokDesc &t) { return (t.win_valid + kTile - 1) / kTile; }
inline int core_cmp_tiles(const TokDesc &t) { return (t.ncid + kTile - 1) / kTile; }
inline int core_tiles(const TokDesc &t) { return core_win_tiles(t) + core_cmp_tiles(t); }
// logical tile -> first key index: window tiles 0.., then compressed tiles at key index 128 + c * 64
inline int core_tile_key0(const TokDesc &t, int lt) {
  const int nw = core_win_tiles(t);
  return lt < nw ? lt * kTile : kWindow + (lt - nw) * kTile;
}
inline const uint16_t *core_key_row(const TokDesc &t, int j) {
  if (j < kWindow) return j < t.win_valid ? t.win + static_cast<int64_t>(t.win_first + j) * kD : nullptr;
  const int c = j - kWindow;
  return c < t.ncid && t.cid[c] >= 0 && t.pool ? t.pool + static_cast<int64_t>(t.cid[c]) * kD : nullptr;
}
// c715: the compressed row of key j in an nvfp4 pool, -1 if key j is not one (a window row, empty, or a bf16 pool)
inline int64_t core_key_q(const TokDesc &t, int j) {
  if (!t.poolq || j < kWindow) return -1;
  const int c = j - kWindow;
  return c < t.ncid && t.cid[c] >= 0 ? t.cid[c] : -1;
}
inline bool core_key_valid(const TokDesc &t, int j) { return core_key_row(t, j) != nullptr || core_key_q(t, j) >= 0; }
// dst[0..n): elements e0 .. e0 + n of nvfp4 row q as bf16 (n even, e0 even)
inline void core_fp4_chunk(const TokDesc &t, int64_t q, int e0, int n, uint16_t *dst) {
  const uint8_t *cq = t.poolq + q * kKvQBytes, *cs = t.pools + q * kKvSBytes;
  for (int i = 0; i < n; ++i) dst[i] = f2bf(fp4_dec_elem(cq, cs, e0 + i, 16, true));
}

// phase 0: q (this head group's 16 x 512 bf16) to SLM, running state reset, acc cleared
inline void core_init(CoreSlm &L, CoreReg &R, int li, const uint16_t *q) {
  for (int i = li; i < kHG * kD; i += kWG) L.q[i] = q[i];
  if (li < kHG) {
    L.m[li] = kNegInf;
    L.l[li] = 0.f;
    L.alpha[li] = 1.f;
  }
  for (int d = 0; d < kSlice; ++d) R.acc[d] = 0.f;
}
// phase 1: one sub-tile (keys key0 + sub * 32 .. +32) of the K tile to SLM (invalid rows zero-filled so 0 * stale can never be NaN)
inline void core_load(CoreSlm &L, int li, const TokDesc &t, int key0, int sub) {
  const int r = li >> 2, quarter = li & 3;  // 32 rows x 4 items of 128 dims
  const int kr = sub * kSub + r;
  const uint16_t *src = core_key_row(t, key0 + kr);
  const int64_t fq = src ? -1 : core_key_q(t, key0 + kr);
  uint16_t *dst = L.k + r * kD + quarter * (kD / 4);
  if (src) {
    src += quarter * (kD / 4);
    for (int i = 0; i < kD / 4; ++i) dst[i] = src[i];
  } else if (fq >= 0) {
    core_fp4_chunk(t, fq, quarter * (kD / 4), kD / 4, dst);
  } else {
    for (int i = 0; i < kD / 4; ++i) dst[i] = 0;
  }
  if (quarter == 0) L.kval[kr] = src != nullptr || fq >= 0;
}
// phase 2: scores s[h][r] = scale * q_h . k_r for the 32 keys of sub-tile `sub` (in SLM), -inf on empty rows. 64 items (li < 64) work, the rest idle.
// Each score is the same sequential sum over d as in the 64-key tile, so the bits do not depend on the tiling.
inline void core_scores(CoreSlm &L, int li, float scale, int sub) {
  if (li >= kWG / 2) return;
  const int hp = li >> 3, kg = li & 7;  // 8 head pairs x 8 key groups of 4
  const uint16_t *q0 = L.q + (2 * hp) * kD, *q1 = q0 + kD;
  const uint16_t *k0 = L.k + (4 * kg) * kD;
  const int kb = sub * kSub + 4 * kg;  // key index inside the 64-key tile
  float a[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  for (int d = 0; d < kD; ++d) {
    const float x0 = bf16f(q0[d]), x1 = bf16f(q1[d]);
    for (int j = 0; j < 4; ++j) {
      const float kv = bf16f(k0[j * kD + d]);
      a[0][j] += x0 * kv;
      a[1][j] += x1 * kv;
    }
  }
  for (int hh = 0; hh < 2; ++hh)
    for (int j = 0; j < 4; ++j) L.s[(2 * hp + hh) * kTile + kb + j] = L.kval[kb + j] ? a[hh][j] * scale : kNegInf;
}
// phase 3: online softmax (item h < 16 owns head h): p = exp(s - m_new) in place, alpha = exp(m_old - m_new)
inline void core_softmax(CoreSlm &L, int li) {
  if (li >= kHG) return;
  float *s = L.s + li * kTile;
  float mt = kNegInf;
  for (int r = 0; r < kTile; ++r) mt = fmax_(mt, s[r]);
  const float mn = fmax_(L.m[li], mt);
  if (mn == kNegInf) {  // nothing valid yet
    L.alpha[li] = 1.f;
    for (int r = 0; r < kTile; ++r) s[r] = 0.f;
    return;
  }
  const float al = fexp(L.m[li] - mn);
  float sum = 0.f;
  for (int r = 0; r < kTile; ++r) {
    const float p = fexp(s[r] - mn);
    s[r] = p;
    sum += p;
  }
  L.alpha[li] = al;
  L.l[li] = L.l[li] * al + sum;
  L.m[li] = mn;
}
// phase 4: acc = acc * alpha + P V over the keys of sub-tile `sub` (in SLM). Call with sub 0 first (it applies alpha), then sub 1: the keys are added in
// order 0..63 exactly as before. kRoundP: the reference casts P to bf16 for this GEMM, the sum l stays fp32.
inline void core_pv(const CoreSlm &L, CoreReg &R, int li, bool round_p, int sub) {
  const int h = li >> 3, d0 = (li & 7) * kSlice;
  if (sub == 0) {
    const float al = L.alpha[h];
    for (int d = 0; d < kSlice; ++d) R.acc[d] *= al;
  }
  for (int r = 0; r < kSub; ++r) {
    float p = L.s[h * kTile + sub * kSub + r];
    if (p == 0.f) continue;
    if (round_p) p = bfround(p);
    const uint16_t *kr = L.k + r * kD + d0;
    for (int d = 0; d < kSlice; ++d) R.acc[d] += p * bf16f(kr[d]);
  }
}
// final: partial (acc, m, l) of this split to global
inline void core_store(const CoreSlm &L, const CoreReg &R, int li, float *po /*[16][512]*/, float *pm, float *pl) {
  const int h = li >> 3, d0 = (li & 7) * kSlice;
  for (int d = 0; d < kSlice; ++d) po[h * kD + d0 + d] = R.acc[d];
  if ((li & 7) == 0) {
    pm[h] = L.m[h];
    pl[h] = L.l[h];
  }
}

// the merge: one work-group (128 items) = (token, head group). parts: nsplit x ([16][512], m[16], l[16]).
// Rows without any valid key (every m = -inf) give zeros, as the reference kernel does.
// D2 (merge order). The reference holds o as a bf16 tensor: o = bf16(acc / L), inverse rope on it gives a bf16 tensor again (the 64-wide tail is
// rounded), and only then the fp8 round trip (act_quant, block 32). round_pre / round_post reproduce those two bf16 roundings; both false is the
// first draft (rope and fp8 on the fp32 value), which moves 3 to 4 % of the o values by one fp8 step (m4prep/D2D3.md).
struct MergeOpts {
  bool inverse_rope = true, fq_fp8 = false;
  bool round_pre = true;   // v = bf16(acc / L) before the inverse rope (every dim)
  bool round_post = true;  // the rotated tail (dims 448..511) rounded to bf16 before the fp8 round trip
};
inline void merge_item(int li, int nsplit, const float *po, const float *pm, const float *pl, int po_stride, const float *sink /*[16] this group*/,
                       const float *inv, int64_t pos, const MergeOpts &o, uint16_t *out /*[16][512] bf16*/) {
  const int h = li >> 3, d0 = (li & 7) * kSlice;
  float M = kNegInf;
  for (int s = 0; s < nsplit; ++s) M = fmax_(M, pm[s * kHG + h]);
  float v[kSlice];
  if (M == kNegInf) {
    for (int d = 0; d < kSlice; ++d) v[d] = 0.f;
  } else {
    float L = fexp(sink[h] - M);
    for (int d = 0; d < kSlice; ++d) v[d] = 0.f;
    for (int s = 0; s < nsplit; ++s) {
      const float ms = pm[s * kHG + h];
      if (ms == kNegInf) continue;
      const float w = fexp(ms - M);
      L += w * pl[s * kHG + h];
      const float *a = po + static_cast<int64_t>(s) * po_stride + h * kD + d0;
      for (int d = 0; d < kSlice; ++d) v[d] += w * a[d];
    }
    const float il = 1.f / L;
    for (int d = 0; d < kSlice; ++d) v[d] *= il;
  }
  if (o.round_pre)
    for (int d = 0; d < kSlice; ++d) v[d] = bfround(v[d]);
  if (o.inverse_rope && (li & 7) == 7) {
    rope_tail<true>(v, inv, pos);
    if (o.round_post)
      for (int d = 0; d < kSlice; ++d) v[d] = bfround(v[d]);
  }
  if (o.fq_fp8) fq_fp8_block(v, kSlice, 32);
  for (int d = 0; d < kSlice; ++d) out[h * kD + d0 + d] = f2bf(v[d]);
}

// =============================================================================================================================
// small prep phases (one work-group per row, 128 items)
// =============================================================================================================================
constexpr int kPrepWG = 128;

// fixed-order sum of the item partials (every item computes it itself)
inline float sum_partials(const float *p, int n) {
  float s = 0.f;
  for (int i = 0; i < n; ++i) s += p[i];
  return s;
}

// q prep: rope on the tail of each of the heads' 512 (one item per head: row-major q[head][512])
inline void q_rope_item(float *q /*[512]*/, const float *inv, int64_t pos, bool f64 = false) {
  if (f64) rope_tail<false, true>(q + kD - kRope, inv, pos);
  else rope_tail<false>(q + kD - kRope, inv, pos);
}

// kv prep, one row (work-group of 128: item li owns channels 4li .. 4li+3): x = wkv GEMM output (fp32). Phases:
//  A: bf16 round of the GEMM output (reference: bf16 Linear), partial sum of squares   -> part[li]
//  B: norm + weight (bf16 round), rope on the tail items (li >= 112; two interleaved pairs each), optional fp8 fake-quant
//     needs a block of 32 = 8 items -> done in phase C from SLM row[]
struct PrepSlm {
  float row[kD];
  float part[kPrepWG];
};
inline void prep_load_bf16(int li, const uint16_t *x, float *tmp /*[kD], SLM or private*/) {
  for (int i = 0; i < 4; ++i) tmp[li * 4 + i] = bf16f(x[li * 4 + i]);
}
inline void rmsnorm_a(PrepSlm &S, int li, const float *x, int n) {  // n % kPrepWG == 0
  const int per = n / kPrepWG;
  float ss = 0.f;
  for (int i = 0; i < per; ++i) {
    const float v = bfround(x[li * per + i]);
    S.row[li * per + i] = v;
    ss += v * v;
  }
  S.part[li] = ss;
}
inline void rmsnorm_b(PrepSlm &S, int li, const float *w, int n, float eps) {
  const int per = n / kPrepWG;
  const float r = frsqrt(sum_partials(S.part, kPrepWG) / static_cast<float>(n) + eps);
  for (int i = 0; i < per; ++i) S.row[li * per + i] = bfround(S.row[li * per + i] * r * w[li * per + i]);
}

}  // namespace xenithium::ds41::attn
