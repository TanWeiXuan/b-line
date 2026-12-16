#!/bin/bash
# Xenithium · ds41 chunked prefill (job 45 sub-6): host build + run. Plain g++, no SYCL, never opens a device.
#   tests/ds41_chunked_prefill_build.sh build        build into $DS41_CHUNKED_OUT (default ../xen-ds41-sub6-build)
#   tests/ds41_chunked_prefill_build.sh run [args]   run the test (--data DIR, --nsplit N, --full)
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 threads (XEN_E2E_THREADS).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_CHUNKED_OUT:-$ROOT/../xen-ds41-sub6-build}"
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
export XEN_E2E_THREADS="${XEN_E2E_THREADS:-16}"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
# host sources the loader / checkpoint / config need (same set as tests/ds41_e2e_build.sh)
LIBSRC="$ROOT/src/arch/ds41/attn_cpu.cpp $ROOT/src/arch/ds41/loader.cpp $ROOT/src/arch/ds41/loader_dequant.cpp $ROOT/src/arch/ds41/loader_sha256.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp"
build_objs() {
  local objs=""
  for f in $LIBSRC; do
    o="$OUT/$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
    if [ ! -f "$o" ] || [ "$f" -nt "$o" ]; then echo "cc $(basename "$f")" >&2; $RUN $CXX $FLAGS $INC -c "$f" -o "$o"; fi
    objs="$objs $o"
  done
  echo "$objs"
}
case "${1:-build}" in
  build)
    OBJS=$(build_objs)
    echo "cc ds41_chunked_prefill.cpp"
    $RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_chunked_prefill.cpp" $OBJS -o "$OUT/ds41-chunked-prefill"
    ;;
  run) shift; $RUN "$OUT/ds41-chunked-prefill" "$@" ;;
  *) echo "usage: $0 build|run [args]"; exit 2 ;;
esac
