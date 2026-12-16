#!/bin/bash
# Xenithium · ds41 fp8 trunk twin gate (ds-15 sub-6): HOST ONLY, plain g++, never opens a device.
#   tests/ds41_fp8_trunk_twin.sh build              compile tests/ds41_fp8_trunk_twin.cpp + the ds41 sources it links
#   tests/ds41_fp8_trunk_twin.sh run [layer ...]    run the gate (default layers 0 2); prints PASS/FAIL + the bit-exact totals
#   tests/ds41_fp8_trunk_twin.sh gate [layer ...]   run it TWICE, diff the two stdout captures and cmp the output binaries
#                                                   (run-to-run variation; expect 0), and prove the binary links no device runtime
# Env: DS41_TRUNK=bf16|fp8 (the switch under test, default bf16), DS41_TWIN_ROWS (default 8), DS41_TWIN_BLOCK (default 32),
#      DS41_TWIN_ACT=quant|raw|both (default quant), DS41_TWIN_OUT / DS41_TWIN_ART / DS41_TWIN_RAW (default under the build dir).
# CPU rules (octo): nice -n 19, taskset -c 49-63,113-127, at most 16 threads. On omarchy the real taskset refuses that cpu list,
# so put a wrapper dir with a fake taskset first on PATH (subtasks/sub-6/bin/taskset) or build on octo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_TWIN_OUT:-$ROOT/../xen-ds41-fp8-trunk-twin-build}"
ART="${DS41_TWIN_ART:-$OUT/twin-artifacts}"
RAW="${DS41_TWIN_RAW:-$OUT/twin-raw}"
BIN="$OUT/ds41-fp8-trunk-twin"
mkdir -p "$OUT" "$ART" "$RAW"
RUN="nice -n 19 taskset -c 49-63,113-127"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
LIBSRC="$ROOT/src/arch/ds41/loader.cpp $ROOT/src/arch/ds41/loader_dequant.cpp $ROOT/src/arch/ds41/loader_sha256.cpp $ROOT/src/arch/ds41/device_weights.cpp $ROOT/src/arch/ds41/runtime_plan.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp
 $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp $ROOT/src/quant/export.cpp"
objs() {
  local o_all=""
  for f in $LIBSRC; do
    o="$OUT/twin_$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
    if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ "$ROOT/src/arch/ds41/device_weights.hpp" -nt "$o" ]; then echo "cc $(basename "$f")" >&2; $RUN g++ $FLAGS $INC -c "$f" -o "$o"; fi
    o_all="$o_all $o"
  done
  echo "$o_all"
}
build() {
  local O; O=$(objs)
  echo "cc ds41_fp8_trunk_twin.cpp" >&2
  $RUN g++ $FLAGS $INC "-DXENITHIUM_SOURCE_DIR=\"$ROOT\"" "$ROOT/tests/ds41_fp8_trunk_twin.cpp" $O -o "$BIN"
}
case "${1:-run}" in
  build) build ;;
  run) shift || true
    build
    DS41_TWIN_ART="$ART" $RUN "$BIN" "$@"
    ;;
  gate) shift || true
    build
    echo "== device-runtime guard (the gate must never open a card) =="
    echo "    ldd lines mentioning sycl / ze / level_zero / dri: $(ldd "$BIN" 2>/dev/null | grep -ciE 'sycl|level_zero|libze|/dev/dri' || true)"
    echo "    nm undefined device symbols           : $(nm -D "$BIN" 2>/dev/null | grep -ciE 'sycl|ze_' || true)"
    RCS=""
    for pass in 1 2; do
      a="$RAW/pass$pass"; rm -rf "$a"; mkdir -p "$a"
      echo "== pass $pass =="
      set +e
      DS41_TWIN_ART="$a/artifacts" $RUN "$BIN" "$@" > "$a/stdout.txt" 2> "$a/stderr.txt"
      rc=$?
      set -e
      RCS="$RCS $rc"
      echo "    exit=$rc  stdout=$(wc -c < "$a/stdout.txt") bytes  artifacts=$(find "$a/artifacts" -type f | wc -l) files"
      tail -3 "$a/stdout.txt" | sed 's/^/    /'
    done
    echo "== run-to-run variation (expect 0) =="
    echo "    stdout diff bytes   : $(cmp -l "$RAW/pass1/stdout.txt" "$RAW/pass2/stdout.txt" 2>/dev/null | wc -l) (diff exit $(diff -q "$RAW/pass1/stdout.txt" "$RAW/pass2/stdout.txt" >/dev/null 2>&1 && echo 0 || echo nonzero))"
    echo "    artifact files differ: $(diff -rq "$RAW/pass1/artifacts" "$RAW/pass2/artifacts" 2>/dev/null | wc -l) of $(find "$RAW/pass1/artifacts" -type f | wc -l)"
    echo "    artifact sha256 (pass1):"; (cd "$RAW/pass1/artifacts" && sha256sum * | sed 's/^/      /')
    echo "    artifact sha256 (pass2):"; (cd "$RAW/pass2/artifacts" && sha256sum * | sed 's/^/      /')
    echo "    cmp every bf16 output against its fp8 twin (byte-exact, independent of the program's own counters):"
    n_ok=0; n_bad=0
    for f in "$RAW/pass1/artifacts"/*.bf16.bin; do
      b="${f%.bf16.bin}.fp8.bin"
      if cmp -s "$f" "$b"; then n_ok=$((n_ok + 1)); else n_bad=$((n_bad + 1)); echo "      DIFF ${f##*/}"; fi
    done
    echo "      identical pairs: $n_ok   differing pairs: $n_bad"
    [ "$n_bad" -eq 0 ] || exit 1
    echo "    gate exit codes: $RCS (0 = every check passed)"
    case "$RCS" in " 0 0") ;; *) exit 1 ;; esac
    ;;
  *) echo "usage: $0 build|run [layer ...]|gate [layer ...]"; exit 2 ;;
esac
