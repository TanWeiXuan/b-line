#!/bin/bash
# Build + run tests/ds41_sha256_ni_test.cpp with g++ (host only, no device). usage: tests/ds41_sha256_ni_build.sh [outdir]
# On octo run under: nice -n 19 taskset -c 49-55
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-/tmp/ds41_sha256_ni}
mkdir -p "$OUT"
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/src/kernels" -I"$ROOT/src/arch/ds41" \
  "$ROOT/tests/ds41_sha256_ni_test.cpp" "$ROOT/src/arch/ds41/loader_sha256.cpp" -o "$OUT/sha256_ni_test"
"$OUT/sha256_ni_test"
XEN_SHA_NO_NI=1 "$OUT/sha256_ni_test" | tail -3
