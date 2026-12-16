#!/usr/bin/env bash
# Build and run the ds41 structural-coverage test: host only (g++, no SYCL, no GPU). usage (any dir): tests/ds41_cover/run.sh
# CPU: nice 19, cores 49-63,113-127.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${DS41_OUT:-/tmp/ds41cover}
mkdir -p "$OUT"
RUN="nice -n 19 taskset -c 49-63,113-127"
$RUN g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off -DXENITHIUM_SOURCE_DIR="\"$ROOT\"" -I"$ROOT/include" -I"$ROOT/src" \
  "$ROOT/tests/ds41_cover/ds41_cover.cpp" "$ROOT/src/arch/deepseek41/config.cpp" "$ROOT/src/arch/deepseek41/names.cpp" "$ROOT/src/arch/deepseek41/layout.cpp" \
  "$ROOT"/src/arch/deepseek41/ref_{hc,attn,moe,engram,topk}.cpp "$ROOT/src/model/config.cpp" "$ROOT/src/util/json.cpp" -o "$OUT/ds41-cover"
$RUN "$OUT/ds41-cover"
