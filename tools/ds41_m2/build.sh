#!/bin/bash
# Xenithium · ds41 M2 runner: build + host checks. Compile only: this script NEVER runs the GPU mode and nothing here opens a device.
#   tools/ds41_m2/build.sh host        host-only binary (g++, no SYCL, no Level Zero): --dry-run and --selftest run from it
#   tools/ds41_m2/build.sh selftest    build host + run --selftest
#   tools/ds41_m2/build.sh dry [args]  build host + run --dry-run [args] (defaults: --preset window)
#   tools/ds41_m2/build.sh sycl        compile the device runner (icpx, AOT bmg) and LINK it against the libraries of an existing CMake build
#                                      ($DS41_LIBS, default ../xen-ds41-m3prep-build). Linking is not running. Never executed by this script.
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 jobs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${DS41_M2_OUT:-$ROOT/../xen-ds41-m4-m2runner-build}"
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests -I$HERE"
LIBSRC="$ROOT/src/arch/ds41/loader.cpp $ROOT/src/arch/ds41/loader_dequant.cpp $ROOT/src/arch/ds41/loader_sha256.cpp $ROOT/src/arch/ds41/runtime_plan.cpp $ROOT/src/arch/ds41/device_weights.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp"
objs() {
  local o=""
  for f in $LIBSRC; do
    ob="$OUT/$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
    if [ ! -f "$ob" ] || [ "$f" -nt "$ob" ]; then echo "cc $(basename "$f")" >&2; $RUN $CXX $FLAGS $INC -c "$f" -o "$ob"; fi
    o="$o $ob"
  done
  echo "$o"
}
build_host() {
  local O; O=$(objs)
  echo "cc m2 host-only"
  $RUN $CXX $FLAGS $INC "$HERE/m2_main.cpp" "$HERE/m2_host.cpp" "$HERE/m2_nodevice.cpp" $O -o "$OUT/xenithium-ds41-m2-host"
}
case "${1:-host}" in
  host) build_host ;;
  selftest) build_host; "$OUT/xenithium-ds41-m2-host" --selftest ;;
  dry) build_host; shift; if [ $# -eq 0 ]; then set -- --preset window; fi; "$OUT/xenithium-ds41-m2-host" --dry-run "$@" ;;
  sycl)
    ICPX="${ICPX:-$HOME/intel/oneapi/env/bin/icpx}"
    export PATH="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}:$PATH"
    LIBS="${DS41_LIBS:-$ROOT/../xen-ds41-m3prep-build}"
    FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t"
    SY="-std=c++20 -O2 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen -device\ bmg"
    for f in m2_device m2_host m2_main; do
      echo "icpx -c $f"
      $RUN "$ICPX" -std=c++20 -O2 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP -Wall -Wextra -Wno-unused-parameter $INC -c "$HERE/$f.cpp" -o "$OUT/$f.sy.o"
    done
    echo "icpx link (not run)"
    $RUN "$ICPX" -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP "$OUT"/m2_{device,host,main}.sy.o \
      "$LIBS/src/libxenithium_ds41.a" "$LIBS/src/libxenithium_rt.a" "$LIBS/src/libxenithium_model.a" "$LIBS/src/libxenithium_util.a" "$LIBS/src/kernels/libxenithium_pack.a" \
      -lze_loader -lpthread -o "$OUT/xenithium-ds41-m2"
    echo "built $OUT/xenithium-ds41-m2 (not run)"
    ;;
  *) echo "usage: $0 host|selftest|dry|sycl"; exit 2 ;;
esac
