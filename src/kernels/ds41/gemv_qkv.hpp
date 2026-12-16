// Xenithium · ds41 (c730): attention-input fp8 GEMV v2 (wq_a, wq_b, wkv and the fused wq_a + wkv launch). Same results as gemv_fp8 bit for bit, a
// different memory mapping (see gemv_qkv_body.hpp). Switch XEN_DS41_QKV_V2, default OFF; the caller falls back to gemv_fp8 when gemv_qkv_ok is false.
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

#include <sycl/sycl.hpp>

namespace xenithium::kernels::ds41 {

// XEN_DS41_QKV_V2 = 1 turns the v2 kernels on (read once per process). Unset / "" / "0" = today's gemv_fp8.
inline bool gemv_qkv_enabled() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_DS41_QKV_V2");
    return e && *e && std::string(e) != "0";
  }();
  return on;
}

// true when v2 can serve (rows, n, k): k % 128 == 0, n % 4 == 0, weights 64 B aligned, scales 4 B aligned, x 32 B aligned and (k * sizeof(X)) % 32 == 0.
bool gemv_qkv_ok(const void *x, size_t x_elem_bytes, const uint8_t *w8, const uint8_t *s8, int n, int k);

// same contract as gemv_fp8<X, O> (instantiated for (u16,u16), (u16,float), (float,float)); falls back to gemv_fp8 when gemv_qkv_ok is false.
template <class X, class O>
sycl::event gemv_fp8_v2(sycl::queue &q, const X *x, const uint8_t *w8, const uint8_t *s8, int rows, int n, int k, O *out, bool round_out);

// wq_a + wkv (same x, same k) in ONE launch: out0 [rows][n0] = x . w0^T, out1 [rows][n1] = x . w1^T, bf16 in and out (what forward.cpp feeds them).
// Falls back to two gemv_fp8 launches when either matrix is not supported or n0 % 4 != 0.
sycl::event gemv_fp8_v2_pair(sycl::queue &q, const uint16_t *x, int rows, int k, const uint8_t *w0, const uint8_t *s0, int n0, uint16_t *out0,
                             const uint8_t *w1, const uint8_t *s1, int n1, uint16_t *out1);

}  // namespace xenithium::kernels::ds41
