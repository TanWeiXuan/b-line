#!/bin/bash
# Xenithium · ds41 numerics studies D2 / D3 (host only, plain g++, never opens a device).
#   tests/ds41_numerics_build.sh build     build tests/ds41_numerics_d3.cpp (objects shared with the e2e build dir)
#   tests/ds41_numerics_build.sh d3        run the D3 placement study on the golden files (about 1 min)
#   tests/ds41_numerics_build.sh d2u       unit test: merge_item default order vs a step-by-step model of the reference
#   tests/ds41_numerics_build.sh d2 [args] run the D2 merge-order study through ds41_e2e (--merge kernel, XEN_DS41_MERGE_ORDER = ref|legacy|pre|post)
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 jobs / threads.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_E2E_OUT:-$ROOT/../xen-ds41-m4-numerics-build}"
RUN="nice -n 19 taskset -c 49-63,113-127"
export XEN_E2E_THREADS="${XEN_E2E_THREADS:-16}"
case "${1:-build}" in
  build)
    "$ROOT/tests/ds41_e2e_build.sh" build >/dev/null
    FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
    INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
    OBJS=$(ls "$OUT"/src_arch_ds41_*.o "$OUT"/src_arch_deepseek41_config.o "$OUT"/src_model_*.o "$OUT"/src_util_json.o "$OUT"/src_kernels_pack.o)
    $RUN g++ $FLAGS $INC "$ROOT/tests/ds41_numerics_d3.cpp" $OBJS -o "$OUT/ds41-numerics-d3" ;;
  d2u) # unit test of merge_item against a step-by-step model of the reference (no data needed)
    $RUN g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -I"$ROOT/src" -I"$ROOT/src/arch/ds41" -I"$ROOT/include" "$ROOT/tests/ds41_numerics_d2.cpp" -o "$OUT/ds41-numerics-d2" && $RUN "$OUT/ds41-numerics-d2" ;;
  d3) shift; $RUN "$OUT/ds41-numerics-d3" "$@" ;;
  d2) shift
    for ord in ref legacy pre post; do
      XEN_DS41_MERGE_ORDER=$ord $RUN "$OUT/ds41-e2e" --prompts "${D2_PROMPTS:-p0,p1,p2,p3,p4,p5}" --runs prefill,decode --modes T,C --glue 1 --experts fp4 --merge kernel --out "${D2_OUT:-/tmp/ds41-d2}-$ord" "$@" | tail -3
    done ;;
  *) echo "usage: $0 build|d3|d2"; exit 2 ;;
esac
