#!/bin/bash
# Xenithium · ds41 pipeline (M7): host build + run of the pipeline test and the planner. Plain g++, no SYCL, never opens a device.
#   tests/ds41_pipeline_build.sh build        build ds41-pipeline-test and ds41-pipe into $DS41_PIPE_OUT (default ../xen-ds41-m7-pipeline-build)
#   tests/ds41_pipeline_build.sh test         run the test
#   tests/ds41_pipeline_build.sh plan [args]  xenithium-ds41-pipe --plan [args]
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 jobs / threads.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_PIPE_OUT:-$ROOT/../xen-ds41-m7-pipeline-build}"
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
A="$ROOT/src/arch/ds41"
LIBSRC="$A/loader.cpp $A/loader_dequant.cpp $A/loader_sha256.cpp $A/device_weights.cpp $A/iq_experts.cpp $A/runtime_plan.cpp $A/expert_pool.cpp $A/pipeline.cpp $A/stage.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp"
objs() {
  local all=""
  for f in $LIBSRC; do
    o="$OUT/$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
    if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ "$A/pipeline.hpp" -nt "$o" ] || [ "$A/stage.hpp" -nt "$o" ] || [ "$A/expert_pool.hpp" -nt "$o" ]; then echo "cc $(basename "$f")" >&2; $RUN g++ $FLAGS $INC -c "$f" -o "$o"; fi
    all="$all $o"
  done
  echo "$all"
}
DEF="-DXENITHIUM_SOURCE_DIR=\"$ROOT\""
case "${1:-build}" in
  build)
    O=$(objs)
    echo "cc pipeline_test.cpp"; $RUN g++ $FLAGS $INC $DEF "$A/pipeline_test.cpp" $O -o "$OUT/ds41-pipeline-test"
    echo "cc pipeline_main.cpp"; $RUN g++ $FLAGS $INC $DEF "$A/pipeline_main.cpp" $O -o "$OUT/ds41-pipe" ;;
  test) shift; $RUN "$OUT/ds41-pipeline-test" "$@" ;;
  plan) shift; "$OUT/ds41-pipe" --plan "$@" ;;
  *) echo "usage: $0 build|test|plan"; exit 2 ;;
esac
