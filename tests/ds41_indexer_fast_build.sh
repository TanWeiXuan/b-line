#!/bin/bash
# Xenithium · ds41 c509 fast indexer (ds-23 sub-1): host build + run. Plain g++, no SYCL, never opens a device.
#   tests/ds41_indexer_fast_build.sh build        build into $DS41_IDXFAST_OUT (default ../ds41-idxfast-build next to the checkout)
#   tests/ds41_indexer_fast_build.sh run          run the gate
# CPU rule: the octo set (nice -n 19, taskset -c 49-63,113-127). On omarchy that taskset fails (24 CPUs): export
#   DS41_IDX_FAST_RUN="nice -n 19" and put a fake-taskset wrapper dir first in PATH, or run the gate on octo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_IDXFAST_OUT:-$ROOT/../ds41-idxfast-build}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
RUN="${DS41_IDX_FAST_RUN:-nice -n 19 taskset -c 49-63,113-127}"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
SRC="$ROOT/src/arch/ds41/attn_cpu.cpp $ROOT/src/arch/ds41/attn_index_fast_cpu.cpp $ROOT/src/arch/ds41/runtime_plan.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/arch/deepseek41/names.cpp
 $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp"
case "${1:-build}" in
  build) $RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_indexer_fast.cpp" $SRC -o "$OUT/ds41-indexer-fast" ;;
  run) shift; $RUN "$OUT/ds41-indexer-fast" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac