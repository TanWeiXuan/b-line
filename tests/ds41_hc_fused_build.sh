#!/bin/bash
# Xenithium · ds41 mHC fused launches (job ds-23 sub-2): host build + run of the bit-identity gate. Plain g++, no SYCL, never opens a device.
#   tests/ds41_hc_fused_build.sh build        build into $DS41_HC_FUSED_OUT (default ../ds41-hc-fused-build next to the checkout)
#   tests/ds41_hc_fused_build.sh run [args]   run the gate
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 threads.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_HC_FUSED_OUT:-$ROOT/../ds41-hc-fused-build}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
RUN="nice -n 19 taskset -c 49-63,113-127"
case "${1:-build}" in
  build) echo "cc ds41_hc_fused.cpp"; $RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_hc_fused.cpp" -o "$OUT/ds41-hc-fused" ;;
  run) shift; $RUN "$OUT/ds41-hc-fused" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac
