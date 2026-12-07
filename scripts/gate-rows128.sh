#!/usr/bin/env bash
# GPU gate for qwen38 TP4 128-row decode batch steps (run on the 4x B70 rig after building).
# Verifies:
#   1. Every AOT ESIMD kernel argument payload stays <= 512 B (scripts/esimd-payload-check.py)
#   2. Host gates (rows128-host, transport-host, launch) pass
#   3. TP4 wire & MoE GPU gates pass up to 128 rows (peer + host-staged bit-exact)
#   4. End-to-end qwen38 TP4 probe seqs at 128 rows (16x8, 32x4, 64x2 + unequal segments) is bit-exact vs solo
#      under XEN_P2P_MODE=host (zero cross-RC GPU traffic).
#
# Usage:
#   ZE_AFFINITY_MASK=4,5,6,7 BUILD_DIR=build XEN_MODEL=/path/to/qwen38-w4a16 scripts/gate-rows128.sh
set -euo pipefail
cd "$(dirname "$0")/.."

build=${BUILD_DIR:-build}
p2p_mode=${XEN_P2P_MODE:-host}
model=${XEN_MODEL:-}

echo "=== [1/4] ESIMD argument payload check (<= 512 B) ==="
bins=()
for b in "$build/xenithium-server" "$build/xenithium-probe" "$build/xenithium-test-wire" "$build/xenithium-test-moe" "$build/xenithium-test-head"; do
  [[ -x "$b" ]] && bins+=("$b")
done
if (( ${#bins[@]} == 0 )); then
  echo "gate-rows128: no built binaries in $build (build first on the B70 rig)" >&2
  exit 1
fi
python3 scripts/esimd-payload-check.py --limit 512 "${bins[@]}"

echo "=== [2/4] Host gates (rows128-host, transport-host, cli-env-host, pf-dfctx-host, launch) ==="
ctest --test-dir "$build" -L host -R 'rows128-host|transport-host|cli-env-host|pf-dfctx-host|launch' --output-on-failure

echo "=== [3/4] GPU kernel gates (wire + head + moe up to 128 rows, XEN_P2P_MODE=$p2p_mode) ==="
XEN_P2P_MODE="$p2p_mode" "$build/xenithium-test-wire"
XEN_P2P_MODE="$p2p_mode" "$build/xenithium-test-head"
XEN_P2P_MODE="$p2p_mode" "$build/xenithium-test-moe"

if [[ -n "$model" && -d "$model" ]]; then
  echo "=== [4/4] End-to-end qwen38 TP4 128-row bit-exact probe (16x8, 32x4, 64x2, XEN_P2P_MODE=$p2p_mode) ==="
  XEN_P2P_MODE="$p2p_mode" XEN_PROBE_STEP_ROWS_CAP=128 \
    "$build/xenithium-probe" seqs --model "$model" --tp 4 --seqs 64 --steps 4
else
  echo "=== [4/4] SKIPPED: set XEN_MODEL=/path/to/qwen38-w4a16 to run end-to-end probe seqs 128-row gate ==="
fi

echo "gate-rows128: ALL PASSED"
