#!/bin/bash
# Xenithium · ds41 fast attention core (ds-22): host build + run. Plain g++, no SYCL, never opens a device.
#   tests/ds41_core_fast_build.sh build        build into $DS41_COREFAST_OUT (default ../ds41-corefast-build next to the checkout)
#   tests/ds41_core_fast_build.sh run          run the gate
# CPU rule: the octo set (nice -n 19, taskset -c 49-63,113-127). On omarchy that taskset fails (24 CPUs): export
#   DS41_CORE_FAST_RUN="nice -n 19" and put a fake-taskset wrapper dir first in PATH, or run the gate on octo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_COREFAST_OUT:-$ROOT/../ds41-corefast-build}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
RUN="${DS41_CORE_FAST_RUN:-nice -n 19 taskset -c 49-63,113-127}"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
SRC="$ROOT/src/arch/ds41/attn_cpu.cpp $ROOT/src/arch/ds41/attn_core_fast_cpu.cpp"
case "${1:-build}" in
  build) $RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_core_fast.cpp" $SRC -o "$OUT/ds41-core-fast" ;;
  run) shift; $RUN "$OUT/ds41-core-fast" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac