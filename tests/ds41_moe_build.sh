#!/bin/bash
# Xenithium · ds41 moe / ffn tests (host only, plain g++, never opens a device). CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 threads.
#   tests/ds41_moe_build.sh unit          moe_test.cpp (kernel bodies vs the M1 host refs + the m5 rounding / XF4 unit tests), needs no data
#   tests/ds41_moe_build.sh gold [args]   build + run src/arch/ds41/moe_gold_test.cpp: DeepSeek's fp4 experts (src-1017) through the XF4 kernel bodies vs the torch golden
#   tests/ds41_moe_build.sh sycl-compile  compile-only icpx check of src/kernels/ds41/moe.cpp with the numerics flags
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_MOE_OUT:-$ROOT/../xen-ds41-m5-ffn-build}"
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
export XEN_E2E_THREADS="${XEN_E2E_THREADS:-16}"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
LIBSRC="$ROOT/src/arch/ds41/loader.cpp $ROOT/src/arch/ds41/loader_dequant.cpp $ROOT/src/arch/ds41/loader_sha256.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp"
objs() {
  local o_all=""
  for f in $LIBSRC; do
    o="$OUT/$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
    if [ ! -f "$o" ] || [ "$f" -nt "$o" ]; then echo "cc $(basename "$f")" >&2; $RUN g++ $FLAGS $INC -c "$f" -o "$o"; fi
    o_all="$o_all $o"
  done
  echo "$o_all"
}
case "${1:-unit}" in
  unit)
    O=$(objs)
    R=""
    for f in "$ROOT"/src/arch/deepseek41/ref_*.cpp; do
      o="$OUT/$(basename "$f" .cpp).o"
      if [ ! -f "$o" ] || [ "$f" -nt "$o" ]; then $RUN g++ $FLAGS $INC -c "$f" -o "$o"; fi
      R="$R $o"
    done
    $RUN g++ $FLAGS $INC "$ROOT/src/arch/ds41/moe_test.cpp" $O $R -o "$OUT/ds41-moe-unit" && $RUN "$OUT/ds41-moe-unit" ;;
  gold)
    shift
    O=$(objs)
    $RUN g++ $FLAGS $INC "$ROOT/src/arch/ds41/moe_gold_test.cpp" $O -o "$OUT/ds41-moe-gold" && $RUN "$OUT/ds41-moe-gold" "$@" ;;
  sycl-compile)
    ICPX="${ICPX:-$HOME/intel/oneapi/env/bin/icpx}"
    export PATH="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}:$PATH"
    FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt"
    $RUN "$ICPX" -std=c++20 -O3 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP -Wall -Wextra -Wno-unused-parameter \
      -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/src/arch/ds41" -I"$ROOT/src/kernels" -c "$ROOT/src/kernels/ds41/moe.cpp" -o "$OUT/moe.fp.o" ;;
  *) echo "usage: $0 unit|gold|sycl-compile"; exit 2 ;;
esac
