#!/bin/bash
# Xenithium · ds41 e2e: host build + run of the end-to-end test and the device-numerics test. Plain g++, no SYCL, never opens a device.
#   tests/ds41_e2e_build.sh build            build both binaries into $DS41_E2E_OUT (default ../xen-ds41-m3-e2e-build)
#   tests/ds41_e2e_build.sh e2e [args...]    run the e2e test (args: see --help)
#   tests/ds41_e2e_build.sh numerics         run the device-numerics checks
#   tests/ds41_e2e_build.sh gate             the gate: e2e on p0..p5 + pL (prefill and 3 decode steps, teacher forced and chained, reference-parity glue,
#                                            experts fp4 = DeepSeek weights and int4 = the converted files, reference-order merge) + numerics (about 30 min)
#   tests/ds41_e2e_build.sh sycl-compile     compile-only check (-c, no link, no run) of the ds41 kernels with the flags a CMake build would need
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 jobs / threads.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_E2E_OUT:-$ROOT/../xen-ds41-m3-e2e-build}"
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
export XEN_E2E_THREADS="${XEN_E2E_THREADS:-16}"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
# host sources the loader / checkpoint / config need (all of xenithium_model's dependencies that these use)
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
    echo "cc ds41_e2e.cpp"; $RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_e2e.cpp" $OBJS -o "$OUT/ds41-e2e"
    if [ -f "$ROOT/tests/ds41_e2e_numerics.cpp" ]; then echo "cc ds41_e2e_numerics.cpp"; $RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_e2e_numerics.cpp" $OBJS -o "$OUT/ds41-e2e-numerics"; fi
    ;;
  e2e) shift; $RUN "$OUT/ds41-e2e" "$@" ;;
  numerics) shift; $RUN "$OUT/ds41-e2e-numerics" "$@" ;;
  gate)
    shift
    GOUT="${DS41_E2E_RESULTS:-$OUT/gate}"
    mkdir -p "$GOUT"
    rc=0
    $RUN "$OUT/ds41-e2e" --prompts p0,p1,p2,p3,p4,p5 --runs prefill,decode --modes T,C --glue 1 --experts fp4,int4 --merge ref --out "$GOUT/small" "$@" | tee "$GOUT/small.log" | tail -4 || rc=1
    $RUN "$OUT/ds41-e2e" --prompts pL --runs prefill --modes T,C --glue 1 --experts fp4,int4 --merge ref --out "$GOUT/long" "$@" | tee "$GOUT/long.log" | tail -4 || rc=1
    $RUN "$OUT/ds41-e2e-numerics" | tee "$GOUT/numerics.log" | tail -2 || rc=1
    exit $rc
    ;;
  sycl-compile)
    ICPX="${ICPX:-$HOME/intel/oneapi/env/bin/icpx}"
    export PATH="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}:$PATH"
    # the flags a ds41 kernel object needs for IEEE fp32 divide / sqrt and no reassociation (see tests/ds41_e2e_numerics.cpp, finding D1)
    FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t"
    for f in "$ROOT"/src/kernels/ds41/*.cpp; do
      echo "icpx -c $(basename "$f")"
      $RUN "$ICPX" -std=c++20 -O3 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP -Wall -Wextra -Wno-unused-parameter \
        -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/src/arch/ds41" -I"$ROOT/src/kernels" -c "$f" -o "$OUT/$(basename "$f" .cpp).fp.o"
    done
    ;;
  *) echo "usage: $0 build|e2e|numerics|sycl-compile"; exit 2 ;;
esac
