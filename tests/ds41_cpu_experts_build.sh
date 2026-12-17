#!/bin/sh
# Build the CPU expert kernel test. Run from the repo root (or anywhere: it cds there). Output: ./ds41_cpu_experts_test
cd "$(dirname "$0")/.." || exit 1
exec g++ -std=c++20 -O2 -mavx2 -mf16c -mfma -ffp-contract=off -fno-fast-math -pthread \
  -I include -I src -I src/kernels -I src/arch/ds41 \
  src/arch/ds41/cpu_experts.cpp tests/ds41_cpu_experts_test.cpp -o ds41_cpu_experts_test
