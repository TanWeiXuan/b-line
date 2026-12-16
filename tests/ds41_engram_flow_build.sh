#!/bin/bash
# Xenithium · ds41 Engram flow (c360 ds41-ready): host build + run. Plain g++ (+ OpenMP for the golden GEMM), no SYCL, never opens a device.
#   tests/ds41_engram_flow_build.sh build        build into $DS41_ENGRAM_OUT (default ../ds41-engram-build next to the checkout)
#   tests/ds41_engram_flow_build.sh run          run the gate (nice + taskset on octo; plain on omarchy)
# Fixtures: DS41_ENGRAM_FIX (engram.json + engram_hash_ids.safetensors) and DS41_ENGRAM_GOLDEN (sub-3 golden dir); see the test's header.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_ENGRAM_OUT:-$ROOT/../ds41-engram-build}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -fopenmp -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
SRC="$ROOT/src/arch/ds41/engram_rows.cpp $ROOT/src/arch/ds41/runtime_plan.cpp $ROOT/src/model/row_reader.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/ref_engram.cpp
 $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp"
case "${1:-build}" in
  build) $CXX $FLAGS $INC "$ROOT/tests/ds41_engram_flow.cpp" $SRC -o "$OUT/ds41-engram-flow" ;;
  run) shift; "$OUT/ds41-engram-flow" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac
