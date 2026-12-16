#!/bin/bash
# Xenithium · ds41 attention ISA check (m7 attn): compile the three attention kernel TUs for bmg exactly as the CMake library does (same flag order, the one that
# turned contraction back on), run the AOT link with the IGC dump on, and count the fused multiply-adds: __spirv_ocl_mad in the SPIR-V-level IR (clang emitted
# llvm.fmuladd) and `mad` instructions in the final ISA. Expected after the fix: 0 __spirv_ocl_mad (the explicit __builtin_fmaf of attn_math.hpp stay: they are fmaf calls).
# Compile / AOT only, never opens a device. CPU rules: nice -n 19, taskset 49-63,113-127.  usage: tests/ds41_attn_isa_check.sh [outdir] [repo-root]
set -e
ROOT=${2:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${1:-/tmp/ds41_attn_isa}
RUN="nice -n 19 taskset -c 49-63,113-127"
ICPX=${ICPX:-$HOME/intel/oneapi/env/bin/icpx}
export PATH="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}:$PATH"
FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t"  # = XEN_DS41_FP in src/CMakeLists.txt
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/arch/ds41 -I$ROOT/src/kernels"
mkdir -p "$OUT"
for k in ${KERNELS:-attn_core attn_prep attn_index}; do  # KERNELS="hc moe" checks others (names under src/kernels/ds41, or arch/ds41/forward_ops)
  kn=$(basename $k); SRC=$ROOT/src/kernels/ds41/$k.cpp; case $k in arch/*) SRC=$ROOT/src/$k.cpp;; esac
  d="$OUT/$kn"; rm -rf "$d"; mkdir -p "$d/igc"
  $RUN "$ICPX" -std=c++20 -O3 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP $INC -c "$SRC" -o "$d/$kn.o" 2>&1 | grep -v "RetryManager\|^$\|Build succeeded\|Compilation from IR" || true
  IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$d/igc" $RUN "$ICPX" -fsycl -fsycl-link -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP "$d/$kn.o" -o "$d/$kn.link.o" > "$d/link.log" 2>&1 || { echo "$kn: link failed"; tail -n 5 "$d/link.log"; continue; }
  madir=$(cat "$d"/igc/*beforeUnification.ll 2>/dev/null | grep -c "__spirv_ocl_mad" || true)
  fmaf=$(cat "$d"/igc/*beforeUnification.ll 2>/dev/null | grep -c "call spir_func float @fmaf" || true)
  madisa=$(cat "$d"/igc/*.asm 2>/dev/null | grep -cE "^\s*(\(.*\)\s*)?mad\b|\smad\s|\smad\(" || true)
  printf "%-11s __spirv_ocl_mad %-4s explicit fmaf %-4s ISA mad lines %s\n" "$kn" "$madir" "$fmaf" "$madisa"
done
