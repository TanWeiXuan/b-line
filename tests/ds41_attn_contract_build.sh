#!/bin/bash
# Build + run tests/ds41_attn_contract.cpp host only. Two builds, both with the command line the device build really had (-ffp-contract=on -fno-fast-math -march=native; icpx host defaults to fast math):
#   guard   as shipped (attn_fp.hpp turns contraction off)                       -> must PASS (0 differences)
#   canary  -DXEN_DS41_ATTN_CONTRACT (contract fast inside the attention headers) -> must report differences (the test can see the bug)
# CPU rules on octo: nice -n 19, taskset 49-63,113-127.  usage: tests/ds41_attn_contract_build.sh [outdir]
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-/tmp/ds41_attn_contract}
mkdir -p "$OUT"
CXX=${CXX:-$HOME/intel/oneapi/env/bin/icpx}
RUN="nice -n 19 taskset -c 49-63,113-127"
INC="-I$ROOT/src/arch/ds41 -I$ROOT/src/kernels -I$ROOT/src -I$ROOT/include"
$RUN $CXX -std=c++20 -O2 -march=native -fno-fast-math -ffp-contract=on -Wall -Wextra $INC "$ROOT/tests/ds41_attn_contract.cpp" -o "$OUT/guard"
$RUN $CXX -std=c++20 -O2 -march=native -fno-fast-math -ffp-contract=on -Wall -Wextra -DXEN_DS41_ATTN_CONTRACT $INC "$ROOT/tests/ds41_attn_contract.cpp" -o "$OUT/canary"
echo "== guard (must PASS)"; "$OUT/guard" | tee "$OUT/guard.txt"
echo "== canary (must show differences in softmax, rope, merge)"; rc=0; "$OUT/canary" | tee "$OUT/canary.txt" || rc=$?
if [ "$rc" = 0 ]; then echo "FAIL: the canary build did not differ, the test cannot see contraction"; exit 1; fi
echo "ds41-attn-contract: guard PASS, canary sees the difference"
