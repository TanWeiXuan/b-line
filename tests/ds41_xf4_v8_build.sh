#!/bin/bash
# Xenithium · ds41 XF4 V8 test (XEN_DS41_XF4_V8): host only, plain g++, never opens a device. On octo set nothing (nice + taskset 49-63,113-127);
# elsewhere DS41_RUN="" (or another prefix) overrides the CPU rules.
#   tests/ds41_xf4_v8_build.sh [run]   build + run tests/ds41_xf4_v8_test.cpp (relayout, repack on/off, slicing, V8 column, CPU kernel)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_XF4_V8_OUT:-$ROOT/../xen-ds41-xf4-v8-build}"
mkdir -p "$OUT"
RUN="${DS41_RUN-nice -n 19 taskset -c 49-63,113-127}"
FLAGS="-std=c++20 -O2 -mavx2 -mf16c -mfma -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter -pthread"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41 -I$ROOT/tests"
LIBSRC="$ROOT/src/arch/ds41/loader.cpp $ROOT/src/arch/ds41/loader_dequant.cpp $ROOT/src/arch/ds41/loader_sha256.cpp $ROOT/src/arch/ds41/device_weights.cpp $ROOT/src/arch/ds41/cpu_experts.cpp
 $ROOT/src/arch/deepseek41/config.cpp $ROOT/src/arch/deepseek41/names.cpp $ROOT/src/arch/deepseek41/layout.cpp $ROOT/src/model/checkpoint.cpp $ROOT/src/model/config.cpp $ROOT/src/util/json.cpp $ROOT/src/kernels/pack.cpp"
O=""
for f in $LIBSRC; do
  o="$OUT/v8_$(echo "${f#$ROOT/}" | tr / _ | sed s/.cpp$//).o"
  if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ "$ROOT/src/arch/ds41/xf4_v8.hpp" -nt "$o" ]; then echo "cc $(basename "$f")" >&2; $RUN g++ $FLAGS $INC -c "$f" -o "$o"; fi
  O="$O $o"
done
$RUN g++ $FLAGS $INC "$ROOT/tests/ds41_xf4_v8_test.cpp" "$ROOT/src/arch/ds41/expert_pool.cpp" $O -o "$OUT/ds41-xf4-v8" && $RUN "$OUT/ds41-xf4-v8"
