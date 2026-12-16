#!/bin/bash
# c732 octo-side build (CPU only, never opens a device). Source tree = ~/c732-build/src (rsync of the worktree src) + ~/c732-build/hcn_bench.cpp
set -euo pipefail
cd ~/c732-build; mkdir -p bin
RUN="nice -n 19 taskset -c 49-63,113-127"
ICPX=$HOME/intel/oneapi/env/bin/icpx
export PATH=$HOME/octoserver-tests/xenithium-bench/bin:$PATH
FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t"
SY="-std=c++20 -O3 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen"
INC="-Isrc -Isrc/kernels -Isrc/arch/ds41 -Iinclude"
DEF="${HCN_DEF:-}"
for f in src/kernels/ds41/hc.cpp src/kernels/ds41/hc_fused.cpp src/kernels/ds41/hc_norm_fused.cpp; do $RUN $ICPX $SY "-device bmg" $FP $INC $DEF -c $f -o bin/$(basename $f .cpp).o; done
$RUN $ICPX $SY "-device bmg" $FP $INC $DEF -c hcn_bench.cpp -o bin/hcn_bench.o
$RUN $ICPX $FP -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" bin/hc.o bin/hc_fused.o bin/hc_norm_fused.o bin/hcn_bench.o -o bin/hcn_bench
ls -l bin/hcn_bench
