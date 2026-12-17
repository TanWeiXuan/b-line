#!/bin/bash
# Xenithium · ds41 c542 fp8-GEMV host test (plain g++, never opens a device). CPU rules (octo): nice -n 19, taskset 49-63,113-127.
#   tests/ds41_gemv_fp8_build.sh            build + run tests/ds41_gemv_fp8_test.cpp   (prints "N passed, M failed")
# On omarchy those cores do not exist: the pin falls back to plain nice. Env: CXX (default g++), DS41_GEMV_OUT (build dir).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_GEMV_OUT:-/tmp/ds41_gemv_fp8_test}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
RUN="nice -n 19"
if taskset -c 49-63,113-127 true >/dev/null 2>&1; then RUN="nice -n 19 taskset -c 49-63,113-127"; fi
$RUN $CXX -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter \
  -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/src/kernels" -I"$ROOT/src/arch/ds41" "$ROOT/tests/ds41_gemv_fp8_test.cpp" -o "$OUT/ds41_gemv_fp8_test"
$RUN "$OUT/ds41_gemv_fp8_test"
