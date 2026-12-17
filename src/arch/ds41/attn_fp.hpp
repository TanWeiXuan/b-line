// Xenithium · ds41 attention: floating-point contraction guard. Our port on Xenithium (Niluthon, Apache-2.0).
//
// WHY (m7 attn, finding A). The attention phase code (attn_core.hpp, attn_comp.hpp, attn_args.hpp, kernels/ds41/attn*.cpp) is written to give the same bits on
// the host emulation (compiled contract-off) and on the card. icpx does NOT give that with the flags the build used: `-ffp-contract=off -fp-model=precise`
// in this order ends up as -ffp-contract=on (-fp-model=precise is applied after it; `icpx -###` shows the cc1 flag), so clang emitted llvm.fmuladd for every
// `acc += a * b` (score dot products, P V accumulation, merge, rope) and the SPIR-V carried __spirv_ocl_mad, which IGC lowers to the hardware mad. The IGC dump
// of attn_core (IGC_ShaderDumpEnable) shows 701 mad in the part kernel. Every such sum then rounds differently from the host in the last bit, which flips a bf16
// value now and then, and a flipped bf16 value moves a whole fp8 block of the core output (o) by one step: the 1e-3 .. 4e-3 attention/out errors of window 2.
//
// This header turns contraction off for the rest of the translation unit, whatever the command line says (the pragma wins over -ffp-contract). Include it
// BEFORE any attention arithmetic is defined (attn_core.hpp does, first thing). The explicit __builtin_fmaf calls in attn_math.hpp are not affected (they
// are the same fused operation on host and device by design).
// XEN_DS41_ATTN_CONTRACT (tests only, host): contract fast instead, to emulate what the device did before this fix (tests/ds41_attn_decode_emul.cpp).
#pragma once
#if defined(__clang__)
#if defined(XEN_DS41_ATTN_CONTRACT)
#pragma clang fp contract(fast)
#else
#pragma clang fp contract(off)
#endif
#endif
