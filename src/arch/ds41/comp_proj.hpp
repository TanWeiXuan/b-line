// Xenithium · ds41 compressor projection policy (m7). Host-only header (no SYCL), shared by forward.cpp and tests/ds41_comp_proj.cpp.
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek-V4.1 reference (MIT), see NOTICE.
#pragma once

namespace xenithium::arch::ds41 {

// Reference Compressor: ratio 1 is a bf16 Linear (wkv bf16, output bf16, then norm), so its GEMM result is rounded to bf16. Ratio > 1 promotes
// wkv / wgate to fp32 and runs x.float() through them: the projections stay fp32 (no bf16 rounding) into the softmax pooling. Rounding them, as the
// first runtime did, adds ~1.6e-3 rel_l2 (bf16 noise) on every projected row: window 2 p4 decode2 layer 2 wkv 1.58e-3 vs host 3.4e-4, and the
// pooled row then picks a different expert for 1 of 6 slots.
inline constexpr bool comp_proj_round_bf16(int ratio) { return ratio <= 1; }

}  // namespace xenithium::arch::ds41
