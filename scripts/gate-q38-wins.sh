#!/usr/bin/env bash
# GPU gate for q38-wins (c282): run on the 4x Arc Pro B70 rig (one PCIe root complex, e.g. ZE_AFFINITY_MASK=4,5,6,7)
# after building with oneAPI icpx.
# Verifies:
#   1. Every AOT ESIMD kernel argument payload stays <= 512 B (scripts/esimd-payload-check.py --limit 512).
#   2. Host gates (q38-wins-host, cli-env-host, rows128-host, transport-host, moe-cpu-host, launch) pass.
#   3. GPU kernel gates (wire, moe, head, dflash) pass in direct P2P AND XEN_P2P_MODE=host (no cross-RC regression):
#      covers TP4 bf16 owner_reduce/owner_reduce_copy, MoeCombine bf16 (pair16/quad16/owner16/bf16_host),
#      and hc_pair_combine_norm (TP2 H=2048/2560, TP4 H=2560).
#   4. End-to-end qwen38 TP4 probe seqs when XEN_MODEL and XEN_PPL are set:
#      - Bit-exact switches: XEN_DEC_OWNER_MIN_ROWS=16 XEN_DEC_SKIP_FINAL_RES_SHARE=1 XEN_HC_PAIR_NORM=1
#      - BF16 decode wire: --dec-wire bf16 --dec-moe-wire bf16 (batch invariance + zero NaN/timeout)
#   5. DFlash2 4-bit drafter gate when XEN_MODEL, XEN_DRAFTER_MODEL, and XEN_PPL are set:
#      - probe dflash --dflash-bytes 4 --dec-wire bf16 vs --dflash-bytes 1 (greedy token parity + accept rate).
#
# Usage:
#   ZE_AFFINITY_MASK=4,5,6,7 BUILD_DIR=build XEN_MODEL=/path/to/qwen38-w4a16 \
#     XEN_DRAFTER_MODEL=/path/to/dflash2 XEN_PPL=/path/to/tokens.bin scripts/gate-q38-wins.sh
set -euo pipefail
cd "$(dirname "$0")/.."

build=${BUILD_DIR:-build}
p2p_mode=${XEN_P2P_MODE:-peer}
model=${XEN_MODEL:-}
drafter=${XEN_DRAFTER_MODEL:-}
ppl=${XEN_PPL:-}

echo "=== [1/5] ESIMD argument payload check (<= 512 B) ==="
bins=()
for b in "$build/xenithium-server" "$build/xenithium-probe" "$build/xenithium-test-wire" "$build/xenithium-test-moe" "$build/xenithium-test-head" "$build/xenithium-test-dflash"; do
  [[ -x "$b" ]] && bins+=("$b")
done
if (( ${#bins[@]} == 0 )); then
  echo "gate-q38-wins: no built binaries in $build (build first on the B70 rig)" >&2
  exit 1
fi
python3 scripts/esimd-payload-check.py --limit 512 "${bins[@]}"

echo "=== [2/5] Host gates (q38-wins-host, cli-env-host, rows128-host, transport-host, moe-cpu-host, launch) ==="
ctest --test-dir "$build" -L host -R 'q38-wins-host|cli-env-host|rows128-host|transport-host|moe-cpu-host|launch' --output-on-failure

echo "=== [3/5] GPU kernel gates (wire, moe, head, dflash) under XEN_P2P_MODE=$p2p_mode and host ==="
modes=("$p2p_mode")
if [[ "$p2p_mode" != "host" && "${SKIP_HOST_P2P_GATE:-0}" != "1" ]]; then
  modes+=("host")
fi
for m in "${modes[@]}"; do
  echo "--- GPU kernel gates: XEN_P2P_MODE=$m ---"
  XEN_P2P_MODE="$m" "$build/xenithium-test-wire"
  XEN_P2P_MODE="$m" "$build/xenithium-test-moe"
  [[ -x "$build/xenithium-test-head" ]] && XEN_P2P_MODE="$m" "$build/xenithium-test-head"
  [[ -x "$build/xenithium-test-dflash" ]] && XEN_P2P_MODE="$m" "$build/xenithium-test-dflash"
done

if [[ -n "$model" && -d "$model" && -n "$ppl" && -f "$ppl" ]]; then
  echo "=== [4/5] End-to-end qwen38 TP4 probe seqs (XEN_P2P_MODE=$p2p_mode) ==="
  echo "--- [4a] Bit-exact wins: XEN_DEC_OWNER_MIN_ROWS=16 XEN_DEC_SKIP_FINAL_RES_SHARE=1 XEN_HC_PAIR_NORM=1 ---"
  XEN_P2P_MODE="$p2p_mode" XEN_DEC_OWNER_MIN_ROWS=16 XEN_DEC_SKIP_FINAL_RES_SHARE=1 XEN_HC_PAIR_NORM=1 \
    "$build/xenithium-probe" seqs --model "$model" --ppl "$ppl" --tp 4 --seqs 8 --generate 16
  echo "--- [4b] Compact BF16 decode wire: --dec-wire bf16 --dec-moe-wire bf16 (+ bit-exact wins) ---"
  XEN_P2P_MODE="$p2p_mode" XEN_DEC_OWNER_MIN_ROWS=16 XEN_DEC_SKIP_FINAL_RES_SHARE=1 XEN_HC_PAIR_NORM=1 \
    "$build/xenithium-probe" seqs --model "$model" --ppl "$ppl" --tp 4 --seqs 8 --generate 16 --dec-wire bf16 --dec-moe-wire bf16
else
  echo "=== [4/5] SKIPPED: set XEN_MODEL and XEN_PPL to run end-to-end probe seqs ==="
fi

if [[ -n "$model" && -d "$model" && -n "$drafter" && -d "$drafter" && -n "$ppl" && -f "$ppl" ]]; then
  echo "=== [5/5] DFlash2 4-bit drafter gate (--dflash-bytes 4 vs 1, --dec-wire bf16) ==="
  XEN_P2P_MODE="$p2p_mode" "$build/xenithium-probe" dflash --model "$model" --dflash "$drafter" --ppl "$ppl" --tp 4 --dflash-bytes 1 --prompts 2 --generate 64
  XEN_P2P_MODE="$p2p_mode" "$build/xenithium-probe" dflash --model "$model" --dflash "$drafter" --ppl "$ppl" --tp 4 --dflash-bytes 4 --dec-wire bf16 --prompts 2 --generate 64
else
  echo "=== [5/5] SKIPPED: set XEN_MODEL, XEN_DRAFTER_MODEL, and XEN_PPL to run DFlash2 4-bit drafter gate ==="
fi

echo "gate-q38-wins: ALL PASSED"
