#!/bin/bash
# c360 ds41-ready: host build + run of the ds41 serving-adapter gate. Plain g++, no SYCL, no device. tests/ds41_serve_skeleton_build.sh build|run
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OUT="${DS41_SERVE_OUT:-$ROOT/../ds41-serve-build}"; mkdir -p "$OUT"
FLAGS="-std=c++20 -O1 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
A="$ROOT/src/arch/ds41"
SRC="$A/serve.cpp $A/pipeline.cpp $A/stage.cpp $A/runtime_plan.cpp $A/expert_pool.cpp $A/device_weights.cpp $A/iq_experts.cpp $A/loader.cpp $A/loader_dequant.cpp $A/loader_sha256.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp
 $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp"
case "${1:-build}" in
  build) ${CXX:-g++} $FLAGS $INC -DXENITHIUM_SOURCE_DIR="\"$ROOT\"" "$ROOT/tests/ds41_serve_skeleton.cpp" $SRC -o "$OUT/ds41-serve-skeleton" ;;
  run) shift; "$OUT/ds41-serve-skeleton" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac
