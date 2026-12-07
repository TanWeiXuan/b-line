#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# bench.sh - the bench behind our concurrency and 64K rows: xenithium-bench (Xenithium's own client; it only talks to
# an OpenAI-compatible /v1/chat/completions endpoint, so it can measure any server the same way).
#   1. concurrency: 1, 4, 8 and 16 streams at once (closed loop: a stream sends its next request when its last one
#      ends), "hard" prompts, fixed 600-800-token replies, thinking off
#   2. long-agents: a 64,000-token document per agent, 1 and 4 agents, 2,000 tokens of answers each
# Every run writes results.json (every sample), a text report and an HTML page under OUT.
# The long-context rows (64K / 128K / 192K prompt read, needles, decode at depth) come from long-context.py instead.
#
# Usage (from the repo root, server already running, e.g. in a second terminal):
#   URL=http://127.0.0.1:8000/v1 MODEL=qwen38-flash-next-w4a16-intel LEVELS=1,4,8,16,64 scripts/b70/bench.sh [name]
set -euo pipefail
URL=${URL:-http://127.0.0.1:8000/v1}
MODEL=${MODEL:-qwen38-flash-next-w4a16-intel}
LEVELS=${LEVELS:-1,4,8,16}
NAME=${1:-qwen38}
OUT=${OUT:-$PWD/bench-runs}
B=${BUILD:-build}/xenithium-bench
[ -x "$B" ] || { echo "no $B: build.sh builds it" >&2; exit 1; }
# shellcheck disable=SC1091
source scripts/oneapi-env.sh   # the tool is built with icpx: its runtime libraries
export LD_LIBRARY_PATH=$(realpath -m "${BUILD:-build}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p "$OUT"
KEY=(); if [ -n "${API_KEY:-}" ]; then KEY=(--api-key "$API_KEY"); fi

"$B" run --url "$URL" --model "$MODEL" "${KEY[@]}" --scenario concurrency --set "concurrency.levels=$LEVELS" \
  --thinking off --name "$NAME-conc" --out "$OUT"
"$B" run --url "$URL" --model "$MODEL" "${KEY[@]}" --scenario long-agents --set long-agents.agents=1,4 \
  --set long-agents.depth=64000 --set long-agents.produce_tokens=2000 --thinking off --name "$NAME-64k" --out "$OUT"
# The tool's own prompt-read + needle test, if you want it too:
#   "$B" run --url "$URL" --model "$MODEL" --scenario prefill,needle --set prefill.depths=64000,128000,192000
# All scenarios and their parameters: "$B" list
