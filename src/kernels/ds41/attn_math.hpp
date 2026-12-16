// Xenithium · ds41 attention math helpers: exp, sin / cos, rsqrt, written so that the device result does not depend on how the
// compiler / IGC lowers a library call under fast-math. Our port on Xenithium (Niluthon, Apache-2.0). Formulas ported from the
// DeepSeek-V4.1 reference (model.py, kernel.py; DeepSeek, MIT licence), see src/arch/ds41/attn_NOTICE. Nothing from Larry-DS or xe-serve.
//
// WHY (m5 attnmath). icpx defaults to fast-math for device code too (-ffast-math family: -funsafe-math-optimizations -freciprocal-math,
// denormals flushed; checked with icpx -###), so every fmul / fadd / call in the attention kernels carries the SPIR-V FPFastMathMode
// decoration (0x7000C) and sycl::exp / sin / cos / rsqrt (lowered to __spirv_ocl_exp / sin / cos / rsqrt, nothing native_*) may be
// turned into the hardware approximations by IGC. The golden reference (torch / CUDA expf, CPU 1/sqrt) uses the precise forms. So:
//   pexp     exp(x) = 2^k * p(r): Cody-Waite reduction and a degree-8 Taylor polynomial, all with explicit fma, 2^k from the exponent
//            bits. No library call, no native exp2: <= 1 ulp (tests/ds41_attn_math.cpp). Same instruction sequence on host and device.
//   psincos  Cephes-style 3-part pi/2 reduction + minimax polynomials, |x| <= 8192 (above that the library call); about 1 to 2 ulp.
//   prsqrt   1 / sqrt(x) as two IEEE operations (what the host path and torch CPU do), not the rsqrt instruction.
//   division stays "/" and needs -foffload-fp32-prec-div / -prec-sqrt on the compile and the link line (xenithium_ds41 has both).
// (#pragma float_control(precise) is ignored by the SPIR target, so the fast flags stay on the surrounding arithmetic: every operation in
// pexp / psincos is an explicit fma, a product or a bit move, nothing there for reassociation or a native lowering to change.)
//
// Selection (macro XEN_DS41_ATTN_MATH): 0 legacy (sycl:: on the device pass, std:: on the host) - the host default, so the host golden
// gates are bit-identical to before; 1 the forms above - the device default; 2 host-only EMULATION of the hardware approximations
// (native exp2 of x * log2e, sin / cos without reduction, rsqrt as a 22-bit reciprocal square root), used by tests/ds41_attn_math.cpp to
// show the error to expect. Mode 1 on the host is also allowed (bit-identical to the device forms).
#pragma once

#include <cstdint>
#include <cmath>
#include <cstring>

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#endif

#ifndef XEN_DS41_ATTN_MATH
#if defined(__SYCL_DEVICE_ONLY__)
#define XEN_DS41_ATTN_MATH 1
#else
#define XEN_DS41_ATTN_MATH 0
#endif
#endif

namespace xenithium::ds41::attn::math {

inline float mfma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }  // llvm.fma: one rounding, never fmuladd
inline float mrint(float x) {  // round half to even
#if defined(__SYCL_DEVICE_ONLY__)
  return sycl::rint(x);
#else
  return std::nearbyint(x);
#endif
}
inline float msqrt(float x) {
#if defined(__SYCL_DEVICE_ONLY__)
  return sycl::sqrt(x);  // IEEE with -foffload-fp32-prec-sqrt
#else
  return std::sqrt(x);
#endif
}
inline float bits_f(uint32_t u) { return __builtin_bit_cast(float, u); }

// exp(x), x <= 88.72 finite; x < -87.3 gives 0 (the device flushes denormals anyway); NaN passes through.
inline float pexp(float x) {
  if (!(x > -87.33f)) return x != x ? x : 0.f;  // NaN, -inf, deep underflow
  if (x > 88.72f) return bits_f(0x7f800000u);    // +inf
  const float k = mrint(x * 1.44269504088896341f);
  float r = mfma(-k, 0.693145751953125f, x);     // ln2 hi (exact in 12 bits)
  r = mfma(-k, 1.4286068203e-6f, r);               // ln2 lo
  float p = 2.48015873015873016e-5f;             // 1/8!  .. Horner on 1/n!
  p = mfma(p, r, 1.98412698412698413e-4f);       // 1/7!
  p = mfma(p, r, 1.38888888888888889e-3f);       // 1/6!
  p = mfma(p, r, 8.33333333333333333e-3f);       // 1/5!
  p = mfma(p, r, 4.16666666666666667e-2f);       // 1/4!
  p = mfma(p, r, 1.66666666666666667e-1f);       // 1/3!
  p = mfma(p, r, 0.5f);
  p = mfma(p, r, 1.0f);
  p = mfma(p, r, 1.0f);                          // exp(r)
  const int ki = static_cast<int>(k);            // -126 .. 128
  // 2^ki in two steps so ki = 128 (x close to 88.7) and ki = -126 stay representable
  const int k1 = ki >> 1, k2 = ki - k1;
  return p * bits_f(static_cast<uint32_t>(k1 + 127) << 23) * bits_f(static_cast<uint32_t>(k2 + 127) << 23);
}

// sin and cos of x together. |x| <= 8192 by the reduction below, else the library call (the rope angle is position * inv-freq, below
// 2^20 only for the highest frequency; those large angles are rare and the library call is the best we have on the card).
inline void psincos(float x, float &s_out, float &c_out) {
  const float ax = x < 0 ? -x : x;
  if (!(ax <= 8192.f)) {
#if defined(__SYCL_DEVICE_ONLY__)
    s_out = sycl::sin(x);
    c_out = sycl::cos(x);
#else
    s_out = std::sin(x);
    c_out = std::cos(x);
#endif
    return;
  }
  const float k = mrint(ax * 0.636619772367581343f);
  float r = mfma(-k, 1.5703125f, ax);
  r = mfma(-k, 4.837512969970703125e-4f, r);
  r = mfma(-k, 7.54978995489188216e-8f, r);
  const float z = r * r;
  float ps = -1.9515295891e-4f;
  ps = mfma(ps, z, 8.3321608736e-3f);
  ps = mfma(ps, z, -1.6666654611e-1f);
  const float sn = mfma(ps * z, r, r);
  float pc = 2.443315711809948e-5f;
  pc = mfma(pc, z, -1.388731625493765e-3f);
  pc = mfma(pc, z, 4.166664568298827e-2f);
  const float cs = mfma(z * z, pc, mfma(-0.5f, z, 1.0f));
  const int q = static_cast<int>(k) & 3;
  float sv = (q & 1) ? cs : sn, cv = (q & 1) ? sn : cs;
  if (q == 2 || q == 3) sv = -sv;           // sin: + + - -
  if (q == 1 || q == 2) cv = -cv;           // cos: + - - +
  s_out = x < 0 ? -sv : sv;
  c_out = cv;
}

inline float prsqrt(float x) { return 1.0f / msqrt(x); }

#if XEN_DS41_ATTN_MATH == 2
// ---- host-only emulation of the approximations the hardware / fast-math lowering can produce (a MODEL, parameters below) -----------------
// exp2 unit: relative error modelled as round-to-nearest of the result to kNativeBits mantissa bits (Intel native exp2 is documented
// at a few ulp; 22 bits = 2^-22 relative is the assumption). The big term is the argument: x * log2e rounded to fp32 first, absolute
// error up to |x| * 2^-24 * 1.44 in the exponent, i.e. relative 1e-7 * |x| in the result.
constexpr int kNativeBits = 22;
inline float round_bits(double v) {
  if (v == 0 || v != v || std::isinf(v)) return static_cast<float>(v);
  int e;
  const double m = std::frexp(v, &e);
  const double sc = std::ldexp(1.0, kNativeBits);
  return static_cast<float>(std::ldexp(std::nearbyint(m * sc) / sc, e));
}
inline float nexp(float x) {
  const float t = x * 1.44269504088896341f;  // fp32 product, as the fast lowering does
  return round_bits(std::exp2(static_cast<double>(t)));
}
// sin / cos: hardware sine of the fract of x / 2pi in fp32 (no Payne-Hanek, no Cody-Waite): the angle error is |x| * 2^-24.
inline void nsincos(float x, float &s, float &c) {
  const float t = x * 0.159154943091895336f;
  const float f = t - std::nearbyint(t);
  const double a = 6.283185307179586476925 * static_cast<double>(f);
  s = round_bits(std::sin(a));
  c = round_bits(std::cos(a));
}
inline float nrsqrt(float x) { return round_bits(1.0 / std::sqrt(static_cast<double>(x))); }
#endif

}  // namespace xenithium::ds41::attn::math
