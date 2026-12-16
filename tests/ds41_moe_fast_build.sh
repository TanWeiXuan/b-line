#!/bin/bash
# Xenithium · ds41 XF4 fast MoE column gate: host build + run. Plain g++, no SYCL, never opens a device.
#   tests/ds41_moe_fast_build.sh [run]    build into $DS41_MOEFAST_OUT (default ../ds41-moefast-build) and run
# CPU rule: the octo set (nice -n 19, taskset -c 49-63,113-127). On omarchy set DS41_MOEFAST_RUN="nice -n 19".
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_MOEFAST_OUT:-$ROOT/../ds41-moefast-build}"
mkdir -p "$OUT"
RUN="${DS41_MOEFAST_RUN:-nice -n 19 taskset -c 49-63,113-127}"
CXX=${CXX:-g++}
FLAGS="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter"
INC="-I$ROOT/include -I$ROOT/src -I$ROOT/src/kernels -I$ROOT/src/arch/ds41"
$RUN $CXX $FLAGS $INC "$ROOT/tests/ds41_moe_fast_test.cpp" -o "$OUT/ds41-moe-fast"
$RUN "$OUT/ds41-moe-fast"
