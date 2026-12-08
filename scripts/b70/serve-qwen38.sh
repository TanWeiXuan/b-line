#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# serve-qwen38.sh - Qwen3.8-Flash-Next (W4A16 AutoRound) on 4, 2 or 1 Intel Arc Pro B70 / B65 cards.
# Runs in the foreground: use a second terminal for requests and xenithium-bench.
#
# Usage (from the repo root, after scripts/b70/build.sh):
#   # 4 cards (TP4, recommended: every expert fits in VRAM; best on one PCIe root complex):
#   CARDS=0,1,2,3 MODEL=$HOME/models/qwen38-w4a16-intel DRAFTER=$HOME/models/qwen38-flash-next-dflash2 \
#     scripts/b70/serve-qwen38.sh [extra server flags, e.g. --api-key-file FILE]
#
#   # 4 cards across multiple PCIe root complexes (safe host-staged transport; avoids EPYC cross-RC P2P resets):
#   XEN_P2P_MODE=host CARDS=0,1,2,3 MODEL=$HOME/models/qwen38-w4a16-intel DRAFTER=$HOME/models/qwen38-flash-next-dflash2 \
#     scripts/b70/serve-qwen38.sh
#
#   # 2 cards (TP2, cold experts in host RAM) or 1 card (TP1, cold experts in host RAM):
#   CARDS=0,1 MODEL=$HOME/models/qwen38-w4a16-intel DRAFTER=$HOME/models/qwen38-flash-next-dflash2 \
#     scripts/b70/serve-qwen38.sh
#   CARD=0 MODEL=$HOME/models/qwen38-w4a16-intel DRAFTER=$HOME/models/qwen38-flash-next-dflash2 \
#     scripts/b70/serve-qwen38.sh
#
#   # Without a third-party drafter (pure checkpoint only):
#   CARDS=0,1,2,3 MODEL=$HOME/models/qwen38-w4a16-intel DRAFTER= scripts/b70/serve-qwen38.sh
#
# Environment:
#   CARDS / CARD   Level Zero device indices (check with xenithium-probe devices); count selects TP=4, 2 or 1.
#   MODEL          checkpoint folder (default $HOME/models/qwen38-w4a16-intel).
#   DRAFTER        DFlash 2 drafter folder (optional; empty = no DFlash 2 drafter).
#   PORT / HOST    default 8000 / 127.0.0.1.
#   SERVED_NAME    OpenAI model name (default qwen38-flash-next-w4a16-intel).
#   XEN_*          any engine / preset setting may be overridden from the environment (see docs/qwen38.md).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -n "${CARDS:-}" ]; then
  DEV_LIST=$CARDS
elif [ -n "${CARD:-}" ]; then
  DEV_LIST=$CARD
else
  DEV_LIST=0,1,2,3
fi
IFS=, read -ra _devs <<<"$DEV_LIST"
TP=${#_devs[@]}
case $TP in
  1|2|4) ;;
  *) echo "serve-qwen38: CARDS='$DEV_LIST' has $TP card(s); Qwen3.8-Flash-Next runs on 1, 2 or 4 cards" >&2; exit 2 ;;
esac
for _d in "${_devs[@]}"; do
  [[ $_d =~ ^[0-9]+$ ]] || { echo "serve-qwen38: bad card index '$_d' in CARDS='$DEV_LIST'" >&2; exit 2; }
done
unset _devs _d

MODEL=$(realpath -m "${MODEL:-$HOME/models/qwen38-w4a16-intel}")
DRAFTER=${DRAFTER-}
if [ -n "$DRAFTER" ]; then
  DRAFTER=$(realpath -m "$DRAFTER")
  [ -f "$DRAFTER/config.json" ] || { echo "serve-qwen38: no drafter config.json at $DRAFTER (pass DRAFTER= to run without a drafter)" >&2; exit 1; }
fi
[ -x build/xenithium-server ] || { echo "serve-qwen38: run from the repo root after scripts/b70/build.sh" >&2; exit 1; }
[ -f "$MODEL/config.json" ] || { echo "serve-qwen38: no model config.json at $MODEL (download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound or set MODEL)" >&2; exit 1; }

ENV_ID=qwen38-w4a16-intel
[ -f "models/presets/$ENV_ID.env" ] || { echo "serve-qwen38: no models/presets/$ENV_ID.env in this checkout" >&2; exit 1; }

# oneAPI 2026.2 + unpacked compute-runtime 26.44 (never mix AOT 26.44 build with Ubuntu's older 26.05 runtime)
# shellcheck disable=SC1091
source scripts/oneapi-env.sh
# shellcheck disable=SC1091
source "$HERE/env-neo.sh"
export LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH

# Write a user copy pointing at MODEL and TP (start-server.sh prefers models/<id>.env over models/presets/<id>.env; git-ignored)
{ grep -vE '^(XEN_MODEL|XEN_Q38_TP|XEN_SERVED_NAME)=' "models/presets/$ENV_ID.env"
  printf 'XEN_MODEL=%q\nXEN_Q38_TP=%d\nXEN_SERVED_NAME=%q\n' "$MODEL" "$TP" "${SERVED_NAME:-qwen38-flash-next-w4a16-intel}"
} > "models/$ENV_ID.env"

export ZE_AFFINITY_MASK=$DEV_LIST ZE_FLAT_DEVICE_HIERARCHY=FLAT
export XEN_Q38_TP=$TP XEN_Q38_CARD=0
export XEN_MODEL_ENV=$ENV_ID
export XEN_HOST=${HOST:-127.0.0.1} XEN_PORT=${PORT:-8000}
export XEN_SERVED_NAME=${SERVED_NAME:-qwen38-flash-next-w4a16-intel}

if [ "$TP" = 4 ]; then
  # 4-card B-Line preset = our proven production setup (build q38final2, earlier quiet-box run 7 Dec: 298 / 760 / 936 tok/s at 1 / 16 / 64 users,
  # greedy-exact against production). Do not change these without re-running the card gate: KV int8 vs int8-v4 and
  # KV split tokens vs heads change the numerics and the 1-user speed.
  export XEN_SLOTS=${XEN_SLOTS:-64}
  export XEN_CONTEXT=${XEN_CONTEXT:-262144}
  export XEN_KV=${XEN_KV:-int8-v4}
  export XEN_KV_SPLIT=${XEN_KV_SPLIT:-heads}
  export XEN_KV_POOL_TOKENS=${XEN_KV_POOL_TOKENS:-auto}
  export XEN_RESERVE=${XEN_RESERVE:-1.6}
  export XEN_PREFILL_CHUNK=${XEN_PREFILL_CHUNK:-0}
  export XEN_PREFIX_CACHE_GIB=${XEN_PREFIX_CACHE_GIB:-24}
  export XEN_PREFIX_MARK_MIN=${XEN_PREFIX_MARK_MIN:-256}
  export XEN_MOE_CPU=${XEN_MOE_CPU:-off}
  export XEN_VISION=${XEN_VISION:-1}
  export XEN_P2P_MODE=${XEN_P2P_MODE:-peer}
elif [ "$TP" = 2 ]; then
  # 2-card mode: 29 GiB/card of experts do not all fit VRAM; cold experts stay in pinned RAM + CPU offload
  export XEN_SLOTS=${XEN_SLOTS:-16}
  export XEN_CONTEXT=${XEN_CONTEXT:-262144}
  export XEN_KV=${XEN_KV:-int8-v4}
  export XEN_KV_SPLIT=${XEN_KV_SPLIT:-heads}
  export XEN_KV_POOL_TOKENS=${XEN_KV_POOL_TOKENS:-524288}
  export XEN_PREFILL_CHUNK=${XEN_PREFILL_CHUNK:-4096}
  export XEN_PREFIX_CACHE_GIB=${XEN_PREFIX_CACHE_GIB:-8}
  export XEN_RESERVE=${XEN_RESERVE:-0.25}
  export XEN_PREFIX_MARK_MIN=${XEN_PREFIX_MARK_MIN:-256}
  export XEN_VISION=${XEN_VISION:-0}
  export XEN_MOE_CPU=${XEN_MOE_CPU:-auto}
  export XEN_KV_LEND_PRESSURE=${XEN_KV_LEND_PRESSURE:-lru}
  export XEN_KV_LEND_GRACE_S=${XEN_KV_LEND_GRACE_S:-300}
  export XEN_P2P_MODE=${XEN_P2P_MODE:-peer}
  echo "serve-qwen38: 2-card mode (TP2): cold experts stay in host RAM (XEN_MOE_CPU=$XEN_MOE_CPU); 4 cards keep all experts in VRAM" >&2
else
  # 1-card mode: 58 GiB of experts; most experts stay in pinned RAM + CPU offload
  export XEN_SLOTS=${XEN_SLOTS:-4}
  export XEN_CONTEXT=${XEN_CONTEXT:-262144}
  export XEN_KV=${XEN_KV:-int8-v4}
  export XEN_KV_SPLIT=${XEN_KV_SPLIT:-heads}
  export XEN_KV_POOL_TOKENS=${XEN_KV_POOL_TOKENS:-524288}
  export XEN_PREFILL_CHUNK=${XEN_PREFILL_CHUNK:-4096}
  export XEN_PREFIX_CACHE_GIB=${XEN_PREFIX_CACHE_GIB:-8}
  export XEN_RESERVE=${XEN_RESERVE:-0.25}
  export XEN_PREFIX_MARK_MIN=${XEN_PREFIX_MARK_MIN:-256}
  export XEN_VISION=${XEN_VISION:-0}
  export XEN_MOE_CPU=${XEN_MOE_CPU:-auto}
  export XEN_KV_LEND_PRESSURE=${XEN_KV_LEND_PRESSURE:-lru}
  export XEN_KV_LEND_GRACE_S=${XEN_KV_LEND_GRACE_S:-300}
  echo "serve-qwen38: 1-card mode (TP1): most experts stay in host RAM (XEN_MOE_CPU=$XEN_MOE_CPU); 4 cards keep all experts in VRAM" >&2
fi

if [ -n "$DRAFTER" ]; then
  export XEN_DRAFTER=${XEN_DRAFTER:-1}
  export XEN_DRAFTER_MODEL=$DRAFTER
else
  export XEN_DRAFTER_MODEL=
  [ -n "${XEN_MTP:-}" ] || export XEN_DRAFTER=${XEN_DRAFTER:-0}
fi

# Production q38final2 settings shared by every card count (same values production :8000 runs):
# the Qwen3.8 chat template with the thinking switch, the thinking budget per effort, the prefill grouping flags,
# and the engine switches production sets (merged/fused prefill on 4 cards, M-RoPE, warm-up sweep, graph room).
QWEN38_TEMPLATE=${XEN_CHAT_TEMPLATE:-$PWD/models/presets/qwen38-flash-next-chat_template.jinja}
[ -f "$QWEN38_TEMPLATE" ] || { echo "serve-qwen38: chat template $QWEN38_TEMPLATE missing (set XEN_CHAT_TEMPLATE)" >&2; exit 1; }
export XEN_CHAT_TEMPLATE=$QWEN38_TEMPLATE
export XEN_QWEN38_PF_MERGE=${XEN_QWEN38_PF_MERGE:-1} XEN_QWEN38_PF_FUSED=${XEN_QWEN38_PF_FUSED:-1}
export XEN_QWEN38_MROPE=${XEN_QWEN38_MROPE:-1} XEN_WARM_SWEEP=${XEN_WARM_SWEEP:-1}
export XEN_GRAPH_FLOOR_GIB=${XEN_GRAPH_FLOOR_GIB:-1.35} XEN_GRAPH_ROOM_MIB=${XEN_GRAPH_ROOM_MIB:-1100}
THINK_TABLE=${THINK_TABLE:-minimal=512,low=512,medium=2048,high=4096,xhigh=8192,max=12288,ultra=12288,default=8192}
Q38_FLAGS=(--thinking-budget-table "$THINK_TABLE" --prefill-burst-min 4 --prefill-burst-ms 2500 --prefill-group-ms 250)

# B-Line safety & reliability defaults (all overridable via environment or copies.env)
export XEN_UNCOMPRESSED=${XEN_UNCOMPRESSED:-peer}
export XEN_MARKUP_GUARD=${XEN_MARKUP_GUARD:-1}
export XEN_REPETITION_DETECTION=${XEN_REPETITION_DETECTION:-max=1,min=1,count=128}
export XEN_PC_MARK_LAST=${XEN_PC_MARK_LAST:-1}
export XEN_PC_SLOT_RESERVE=${XEN_PC_SLOT_RESERVE:-1}

# If Tier-2 KV spill is active, default to async batched writes so disk saves never freeze active users
_spill_on=0
[ -z "${XEN_KV_SPILL_DIR:-}" ] || _spill_on=1
for _a in "$@"; do [ "$_a" = --kv-spill-dir ] && _spill_on=1; done
if [ "$_spill_on" = 1 ]; then
  export XEN_SPILL_BATCH=${XEN_SPILL_BATCH:-1}
  export XEN_SPILL_ASYNC=${XEN_SPILL_ASYNC:-1}
fi
unset _spill_on _a

exec scripts/start-server.sh "${Q38_FLAGS[@]}" "$@"
