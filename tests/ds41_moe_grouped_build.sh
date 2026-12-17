#!/bin/bash
# Xenithium · ds41 expert-grouped prefill MoE gate: host build + run. Plain g++, no SYCL, never opens a device.
#   tests/ds41_moe_grouped_build.sh [run]    build into $DS41_MOEGROUPED_OUT (default ../ds41-moegrouped-build) and run
# CPU rule: the octo set (nice -n 19, taskset -c 49-63,113-127). On omarchy set DS41_MOEGROUPED_RUN="nice -n 19".
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_MOEGROUPED_OUT:-$ROOT/../ds41-moegrouped-build}"
mkdir -p "$OUT"
RUN="${DS41_MOEGROUPED_RUN:-nice -n 19 taskset -c 49-63,113-127}"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41"
$RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_moe_grouped_test.cpp" -o "$OUT/ds41-moe-grouped"
$RUN "$OUT/ds41-moe-grouped"
