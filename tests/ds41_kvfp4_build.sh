#!/bin/bash
# Xenithium · ds41 c509 fast indexer (ds-23 sub-1): host build + run. Plain g++, no SYCL, never opens a device.
#   tests/ds41_kvfp4_build.sh build        build into $DS41_KVFP4_OUT (default ../ds41-kvfp4-build next to the checkout)
#   tests/ds41_kvfp4_build.sh run          run the gate
# CPU rule: the octo set (nice -n 19, taskset -c 49-63,113-127). On omarchy that taskset fails (24 CPUs): export
#   DS41_KVFP4_RUN="nice -n 19" and put a fake-taskset wrapper dir first in PATH, or run the gate on octo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_KVFP4_OUT:-$ROOT/../ds41-kvfp4-build}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
RUN="${DS41_KVFP4_RUN:-nice -n 19 taskset -c 49-63,113-127}"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-DXENITHIUM_SOURCE_DIR=\"$ROOT\" -I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
SRC="$ROOT/src/arch/ds41/attn_cpu.cpp $ROOT/src/arch/ds41/attn_index_fast_cpu.cpp $ROOT/src/arch/ds41/attn_core_fast_cpu.cpp $ROOT/src/arch/ds41/runtime_plan.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/arch/deepseek41/names.cpp
 $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp"
case "${1:-build}" in
  build) $RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_kvfp4.cpp" $SRC -o "$OUT/ds41-kvfp4" ;;
  run) shift; $RUN "$OUT/ds41-kvfp4" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac