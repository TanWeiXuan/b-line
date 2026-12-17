#!/bin/bash
# Xenithium · ds41 XF4 path test (c220 m6): host only, plain g++, never opens a device. CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 threads.
#   tests/ds41_xf4_build.sh run [args]     build + run src/arch/ds41/xf4_path_test.cpp (converter output -> Store -> upload_experts -> kernel bodies -> torch golden)
#   tests/ds41_xf4_build.sh sycl-compile   compile-only icpx check of forward.cpp (the xf4 selection) and moe.cpp with the numerics flags
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_XF4_OUT:-$ROOT/../xen-ds41-m6-xf4-build}"
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
export XEN_E2E_THREADS="${XEN_E2E_THREADS:-16}"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
LIBSRC="$ROOT/src/arch/ds41/loader.cpp $ROOT/src/arch/ds41/loader_dequant.cpp $ROOT/src/arch/ds41/loader_sha256.cpp $ROOT/src/arch/ds41/device_weights.cpp $ROOT/src/arch/ds41/iq_experts.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp"
objs() {
  local o_all=""
  for f in $LIBSRC; do
    o="$OUT/xf4_$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
    if [ ! -f "$o" ] || [ "$f" -nt "$o" ]; then echo "cc $(basename "$f")" >&2; $RUN g++ $FLAGS $INC -c "$f" -o "$o"; fi
    o_all="$o_all $o"
  done
  echo "$o_all"
}
case "${1:-run}" in
  run)
    shift
    O=$(objs)
    $RUN g++ $FLAGS $INC "$ROOT/src/arch/ds41/xf4_path_test.cpp" $O -o "$OUT/ds41-xf4-path" && $RUN "$OUT/ds41-xf4-path" "$@" ;;
  sycl-compile)
    ICPX="${ICPX:-$HOME/intel/oneapi/env/bin/icpx}"
    export PATH="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}:$PATH"
    FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t"
    for f in arch/ds41/forward kernels/ds41/moe; do
      $RUN "$ICPX" -std=c++20 -O3 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP -Wall -Wextra -Wno-unused-parameter \
        -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/src/arch/ds41" -I"$ROOT/src/kernels" -c "$ROOT/src/$f.cpp" -o "$OUT/xf4_$(basename $f).fp.o"
    done ;;
  *) echo "usage: $0 run|sycl-compile"; exit 2 ;;
esac
