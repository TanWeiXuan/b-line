#!/bin/bash
# Xenithium · ds41 candidate-block indexer flow (c319 ds41-next): host build + run. Plain g++, no SYCL, never opens a device.
#   tests/ds41_indexer_cand_build.sh build        build into $DS41_CAND_OUT (default ../ds41-cand-build next to the checkout)
#   tests/ds41_indexer_cand_build.sh run          run the gate
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_CAND_OUT:-$ROOT/../ds41-cand-build}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
SRC="$ROOT/src/arch/ds41/attn_cpu.cpp $ROOT/src/arch/ds41/runtime_plan.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/arch/deepseek41/names.cpp
 $ROOT/src/arch/deepseek41/ref_attn.cpp $ROOT/src/arch/deepseek41/ref_topk.cpp $ROOT/src/arch/deepseek41/ref_hc.cpp $ROOT/src/arch/deepseek41/ref_moe.cpp $ROOT/src/arch/deepseek41/ref_engram.cpp
 $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp"
case "${1:-build}" in
  build) $CXX $FLAGS $INC "$ROOT/tests/ds41_indexer_cand.cpp" $SRC -o "$OUT/ds41-indexer-cand" ;;
  run) shift; "$OUT/ds41-indexer-cand" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac
