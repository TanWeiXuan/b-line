#!/bin/bash
# Xenithium · ds41 trunk switch test (ds-15 sub-5): host only, plain g++, never opens a device.
#   tests/ds41_trunk_switch_build.sh run    build + run tests/ds41_trunk_switch.cpp (DS41_TRUNK env -> options -> upload -> GEMM selection)
#   tests/ds41_trunk_switch_build.sh build  build only
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 threads. On omarchy the taskset list is refused:
# run through a wrapper dir with a fake taskset (subtasks/sub-5/bin/taskset, same pattern as sub-3's) or build on octo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_TRUNK_SW_OUT:-$ROOT/../xen-ds41-trunk-switch-build}"
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
LIBSRC="$ROOT/src/arch/ds41/loader.cpp $ROOT/src/arch/ds41/loader_dequant.cpp $ROOT/src/arch/ds41/loader_sha256.cpp $ROOT/src/arch/ds41/device_weights.cpp $ROOT/src/arch/ds41/runtime_plan.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp
 $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp $ROOT/src/quant/export.cpp"
objs() {
  local o_all=""
  for f in $LIBSRC; do
    o="$OUT/tsw_$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
    if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ "$ROOT/src/arch/ds41/device_weights.hpp" -nt "$o" ]; then echo "cc $(basename "$f")" >&2; $RUN g++ $FLAGS $INC -c "$f" -o "$o"; fi
    o_all="$o_all $o"
  done
  echo "$o_all"
}
DEF="-DXENITHIUM_SOURCE_DIR=\"$ROOT\""
case "${1:-run}" in
  build) O=$(objs); echo "cc ds41_trunk_switch.cpp"; $RUN g++ $FLAGS $INC $DEF "$ROOT/tests/ds41_trunk_switch.cpp" $O -o "$OUT/ds41-trunk-switch" ;;
  run) shift || true
    O=$(objs)
    $RUN g++ $FLAGS $INC $DEF "$ROOT/tests/ds41_trunk_switch.cpp" $O -o "$OUT/ds41-trunk-switch"
    $RUN "$OUT/ds41-trunk-switch" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac