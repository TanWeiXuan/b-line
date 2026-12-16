#!/bin/bash
# Xenithium · ds41 XF4 H column test (XEN_DS41_XF4_H): host only, plain g++. On omarchy run with DS41_RUN="".
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_XF4_H_OUT:-$ROOT/../xen-ds41-xf4-h-build}"
mkdir -p "$OUT"
RUN="${DS41_RUN-nice -n 19 taskset -c 49-63,113-127}"
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41"
$RUN g++ $FLAGS $INC "$ROOT/tests/ds41_xf4_h_test.cpp" -o "$OUT/ds41-xf4-h"
$RUN "$OUT/ds41-xf4-h"
