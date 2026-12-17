#!/bin/bash
# Host-only build + run of tests/ds41_attn_math.cpp in the three math modes. No device is opened. Run from the repo root.
# CPU rules on octo: nice -n 19, taskset -c 49-63,113-127.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-/tmp/ds41_attn_math}
mkdir -p "$OUT"
CXX=${CXX:-$HOME/intel/oneapi/env/bin/icpx}
for m in 0 1 2; do
  nice -n 19 taskset -c 49-63,113-127 $CXX -std=c++20 -O2 -fp-model=precise -ffp-contract=off -Wall -Wextra -Wno-overriding-option -DXEN_DS41_ATTN_MATH=$m \
    -I"$ROOT/src/kernels" -I"$ROOT/src/arch/ds41" -I"$ROOT/src" -I"$ROOT/include" "$ROOT/tests/ds41_attn_math.cpp" -o "$OUT/attn_math_$m"
  nice -n 19 taskset -c 49-63,113-127 "$OUT/attn_math_$m" | tee "$OUT/result_$m.txt"
  echo
done
