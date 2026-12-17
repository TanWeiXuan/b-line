#!/bin/bash
# Xenithium · ds41 M3 runner: build + host checks. Compile only: this script NEVER runs the GPU mode and nothing here opens a device.
#   tools/ds41_m3/build.sh host        host-only binary (g++, no SYCL, no Level Zero): --dry-run and --selftest run from it
#   tools/ds41_m3/build.sh selftest    build host + run --selftest: m3_selftest.cpp (strong m3::selftest(), overrides the weak one in
#                                      m3_host.cpp) + m3_selftest_iface.cpp (the device-side pure-math half) — >= 25 checks: arg errors,
#                                      refusals, pci order, gates, report writer, golden, mutations. Host only: g++, no device, no queue.
#   tools/ds41_m3/build.sh dry [args]  build host + run --dry-run [args] (no args = the octo data defaults of parse_args)
#   tools/ds41_m3/build.sh sycl        compile the device runner (icpx, AOT bmg) with the exact flags of the m2 sycl target and LINK it
#                                      against the libraries of an existing CMake build ($DS41_LIBS, default ../xen-ds41-m3prep-build);
#                                      when those libraries are not there it COMPILES ONLY (the .sy.o files, no link). Linking is not
#                                      running; this script never executes the device binary. icpx lives on octo: ~/intel/oneapi/env/bin/icpx
# CPU rules (octo): nice -n 19, taskset 49-63,113-127, at most 16 jobs (every compile here is one job, sequential).
#   On omarchy those cores do not exist and taskset fails. The pin is decided at start-up: when `taskset -c <cores> true` fails, a
#   fake-taskset wrapper dir ($OUT/wbin/taskset, a taskset that execs "$@" unpinned) goes on PATH, so this same script runs unchanged
#   on both machines. Overrides: DS41_PIN=0 (no pinning at all), DS41_FAKE_TASKSET=1 (force the wrapper even where taskset works),
#   DS41_PIN_CPUS=<list> (another core list).
# Env: DS41_M3_OUT (build dir, default $ROOT/../xen-ds41-m4-m3runner-build), DS41_ROOT (source tree, default ../..),
#      CXX (default g++), ICPX, OCLOC_DIR, DS41_LIBS (sycl link libraries).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${DS41_ROOT:-$(cd "$HERE/../.." && pwd)}"
OUT="${DS41_M3_OUT:-$ROOT/../xen-ds41-m4-m3runner-build}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests -I$HERE"

# ---- the pin: real taskset where the cores exist, a fake-taskset wrapper dir where they do not (omarchy) -------------------------
PIN_CPUS="${DS41_PIN_CPUS:-49-63,113-127}"
RUN="nice -n 19"
if [ "${DS41_PIN:-1}" = "1" ]; then
  use_fake=0
  if [ "${DS41_FAKE_TASKSET:-0}" = "1" ]; then
    use_fake=1  # forced (also the way to exercise the wrapper on a machine where the real pin works)
  elif ! taskset -c "$PIN_CPUS" true >/dev/null 2>&1; then
    use_fake=1  # omarchy: cores $PIN_CPUS do not exist here
  fi
  if [ "$use_fake" = "1" ]; then
    mkdir -p "$OUT/wbin"
    printf '#!/bin/sh\n# fake taskset wrapper written by tools/ds41_m3/build.sh: cores %s do not exist on this machine; drop the pin and exec the command\nif [ "$1" = "-c" ]; then shift 2; fi\nexec "$@"\n' "$PIN_CPUS" >"$OUT/wbin/taskset"
    chmod +x "$OUT/wbin/taskset"
    PATH="$OUT/wbin:$PATH"
    export PATH
    echo "build.sh: taskset cannot pin $PIN_CPUS here; using the fake-taskset wrapper $OUT/wbin (compiles run unpinned, nice -n 19)" >&2
  fi
  RUN="$RUN taskset -c $PIN_CPUS"
fi

# the library sources of the host twin: the m2 list plus the three the planner needs (tests/ds41_pipeline_build.sh LIBSRC, as sub-2 proved)
A="$ROOT/src/arch/ds41"
LIBSRC="$A/loader.cpp $A/loader_dequant.cpp $A/loader_sha256.cpp $A/device_weights.cpp $A/runtime_plan.cpp $A/expert_pool.cpp $A/pipeline.cpp $A/stage.cpp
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
  local SELF_O=""
  if [ -f "$HERE/m3_selftest.cpp" ] && [ -f "$HERE/m3_selftest_iface.cpp" ]; then
    # the build sub-task's selftest pair: m3_selftest.cpp defines the STRONG m3::selftest() (it overrides the weak one in
    # m3_host.cpp); m3_selftest_iface.cpp holds the device-side pure-math checks and includes ONLY m3_device_iface.hpp, compiled
    # with -DM3_HAVE_COMMON_HPP so neither header's duplicate names are declared twice in one TU.
    echo "cc m3 selftest"
    $RUN $CXX $FLAGS $INC -c "$HERE/m3_selftest.cpp" -o "$OUT/m3_selftest.o"
    $RUN $CXX $FLAGS $INC -DM3_HAVE_COMMON_HPP -c "$HERE/m3_selftest_iface.cpp" -o "$OUT/m3_selftest_iface.o"
    SELF_O="$OUT/m3_selftest.o $OUT/m3_selftest_iface.o"
  elif [ -f "$HERE/m3_selftest.cpp" ] || [ -f "$HERE/m3_selftest_iface.cpp" ]; then
    echo "build.sh: WARNING: the selftest pair is incomplete (m3_selftest.cpp + m3_selftest_iface.cpp must both be present); --selftest falls back to the weak one in m3_host.cpp" >&2
  else
    echo "build.sh: WARNING $HERE/m3_selftest.cpp is missing: --selftest falls back to the weak one in m3_host.cpp" >&2
  fi
  echo "cc m3 host-only"
  $RUN $CXX $FLAGS $INC "$HERE/m3_main.cpp" "$HERE/m3_host.cpp" "$HERE/m3_nodevice.cpp" $SELF_O $O -o "$OUT/xenithium-ds41-m3-host"
}
case "${1:-host}" in
  host) build_host ;;
  selftest) build_host; $RUN "$OUT/xenithium-ds41-m3-host" --selftest ;;
  dry) build_host; shift; $RUN "$OUT/xenithium-ds41-m3-host" --dry-run "$@" ;;
  sycl)
    ICPX="${ICPX:-$HOME/intel/oneapi/env/bin/icpx}"
    if [ ! -x "$ICPX" ]; then
      echo "build.sh: icpx not found at $ICPX. The device code compiles on octo only (~/intel/oneapi/env/bin/icpx there); on this machine" >&2
      echo "build.sh: run the host targets (host / selftest / dry) instead. Nothing here would have opened a device." >&2
      exit 5
    fi
    export PATH="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}:$PATH"
    LIBS="${DS41_LIBS:-$ROOT/../xen-ds41-m3prep-build}"
    FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t"
    # c542: the CPU expert kernel (AVX2 + F16C host code) with the host compiler and the same strict fp flags as its host test
    echo "g++ -c cpu_experts.cpp"
    $RUN ${CXX_HOST:-g++} -std=c++20 -O2 -mavx2 -mf16c -mfma -ffp-contract=off -fno-fast-math -pthread $INC -c "$ROOT/src/arch/ds41/cpu_experts.cpp" -o "$OUT/cpu_experts.o"
    for f in m3_device m3_host m3_main; do
      echo "icpx -c $f"
      $RUN "$ICPX" -std=c++20 -O2 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP -Wall -Wextra -Wno-unused-parameter $INC -c "$HERE/$f.cpp" -o "$OUT/$f.sy.o"
    done
    libs_ok=1
    for lib in "$LIBS/src/libxenithium_ds41.a" "$LIBS/src/libxenithium_rt.a" "$LIBS/src/libxenithium_model.a" "$LIBS/src/libxenithium_util.a" "$LIBS/src/kernels/libxenithium_pack.a"; do
      if [ ! -f "$lib" ]; then libs_ok=0; echo "build.sh: missing $lib" >&2; fi
    done
    if [ "$libs_ok" = "1" ]; then
      echo "icpx link (not run)"
      $RUN "$ICPX" -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP "$OUT"/m3_{device,host,main}.sy.o "$OUT/cpu_experts.o" \
        "$LIBS/src/libxenithium_ds41.a" "$LIBS/src/libxenithium_rt.a" "$LIBS/src/libxenithium_model.a" "$LIBS/src/libxenithium_util.a" "$LIBS/src/kernels/libxenithium_pack.a" \
        -lze_loader -lpthread -o "$OUT/xenithium-ds41-m3"
      echo "built $OUT/xenithium-ds41-m3 (not run)"
    else
      echo "build.sh: the libraries are not all there under $LIBS: compiled only (no link). The .sy.o files are in $OUT;" >&2
      echo "build.sh: point DS41_LIBS at an existing CMake build (as m2's sycl target does) to link. Linking would still not run the binary." >&2
    fi
    ;;
  *) echo "usage: $0 host|selftest|dry|sycl"; exit 2 ;;
esac
