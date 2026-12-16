#!/bin/bash
# Xenithium · ds41 presets host gate (c360 ds41-ready): models/presets/deepseek41-flash.pp{1,2,4}.env.
# Host only: sources each preset in a subshell, checks the key set, runs 'xenithium-ds41-pipe --plan' with the preset's own values (the binary comes from
# tests/ds41_pipeline_build.sh build; DS41_PIPE_OUT names its directory), and requires: verdict FITS, the pinned pool within DS41_HOST_GIB, the pool figure
# written in the preset's comments within 1 GiB of the plan, stage count = DS41_STAGES. Negative cases: a card too small does not fit, a missing key is caught.
#   usage: tests/ds41_presets_test.sh        (CPU rules on octo: wrap in nice -n 19 taskset -c 49-63,113-127)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DS41_PIPE_OUT:-$ROOT/../xen-ds41-m7-pipeline-build}"
BIN="$OUT/ds41-pipe"
[ -x "$BIN" ] || { echo "FAIL  $BIN missing: run tests/ds41_pipeline_build.sh build first"; exit 2; }
pass=0; fail=0
ok() { pass=$((pass+1)); }
no() { fail=$((fail+1)); echo "FAIL  $1"; }
KEYS="DS41_MODEL DS41_STAGES DS41_TP DS41_EXPERTS DS41_CARD_GIB DS41_RESERVE_GIB DS41_CTX DS41_SLOTS DS41_KV DS41_HOST_GIB DS41_FORBID_IN_PLACE DS41_DATA_ROOT DS41_CPU_EXPERTS DS41_CPU_THREADS XEN_DS41_ENGRAM XEN_DS41_CAND XEN_P2P_MODE XEN_PREFILL_CHUNK XEN_CONTEXT XEN_KV XEN_SLOTS XEN_TP"
plan() { # preset-file [var=value ...] -> plan text
  local f=$1; shift
  ( set -a; . "$f"; CFG=; [ -f "$DS41_MODEL/config.json" ] && CFG=$DS41_MODEL; for kv in "$@"; do export "$kv"; done; set +a
    XEN_DS41_ENGRAM=$XEN_DS41_ENGRAM XEN_DS41_CAND=$XEN_DS41_CAND "$BIN" --plan --experts "$DS41_EXPERTS" --stages "$DS41_STAGES" --tp "$DS41_TP" --card-gib "$DS41_CARD_GIB" \
      --reserve-gib "$DS41_RESERVE_GIB" --ctx "$DS41_CTX" --slots "$DS41_SLOTS" --kv "$DS41_KV" --host-gib "$DS41_HOST_GIB" ${CFG:+--config "$CFG"} 2>&1 ) </dev/null
}
for n in 1 2 4; do
  f="$ROOT/models/presets/deepseek41-flash.pp$n.env"
  [ -f "$f" ] && ok || { no "pp$n: preset file missing"; continue; }
  miss=$( ( set -a; . "$f"; for k in $KEYS; do [ -n "${!k+x}" ] || echo -n "$k "; done ) )
  [ -z "$miss" ] && ok || no "pp$n: keys missing: $miss"
  [ "$( ( . "$f"; echo "$DS41_DATA_ROOT $DS41_CPU_EXPERTS" ) )" = "/mnt/kvssd/ds41 auto" ] && ok || no "pp$n: new data root is not /mnt/kvssd/ds41 or cpu experts not auto"
  v=$( ( . "$f"; echo "$DS41_STAGES $XEN_DS41_ENGRAM $XEN_DS41_CAND $XEN_P2P_MODE $DS41_FORBID_IN_PLACE $DS41_EXPERTS" ) )
  [ "$v" = "$n 1 1 host 1 xf4" ] && ok || no "pp$n: stages / switches / p2p / forbid-in-place / experts are '$v'"
  v=$( ( . "$f"; echo "$XEN_CONTEXT $XEN_KV $XEN_SLOTS $XEN_TP" ) ); w=$( ( . "$f"; echo "$DS41_CTX $DS41_KV $DS41_SLOTS $DS41_STAGES" ) )
  [ "$v" = "$w" ] && ok || no "pp$n: the server keys (XEN_CONTEXT XEN_KV XEN_SLOTS XEN_TP = $v) differ from the planner keys ($w)"
  # the plan reads the converted model's config when DS41_MODEL has one (octo); else the built-in production shape the pipeline test uses (omarchy)
  out=$(plan "$f")
  echo "$out" | grep -q "verdict: FITS" && ok || no "pp$n: plan verdict is not FITS: $(echo "$out" | grep -E 'verdict|cannot|error' | head -2)"
  st=$(echo "$out" | grep -c "^  stage [0-9]*: layers")
  [ "$st" = "$n" ] && ok || no "pp$n: plan shows $st stages"
  pool=$(echo "$out" | sed -n 's/.*cold expert pool \([0-9.]*\) GiB.*/\1/p' | head -1)
  want=$(grep -o "pinned host-RAM pool ([0-9.]*" "$f" | grep -o "[0-9.]*$" | head -1)
  [ -n "$pool" ] && awk -v a="$pool" -v b="$want" 'BEGIN{d=a-b; exit (d<1 && d>-1) ? 0 : 1}' && ok || no "pp$n: pool in the plan ($pool) vs the preset comment ($want)"
  hostlim=$( ( . "$f"; echo "$DS41_HOST_GIB" ) )
  awk -v a="$pool" -v b="$hostlim" 'BEGIN{exit (a<b) ? 0 : 1}' && ok || no "pp$n: pool $pool GiB is over DS41_HOST_GIB $hostlim"
  # negative: a card of 4 GiB does not fit; the speed note says link only
  neg=$(plan "$f" DS41_CARD_GIB=4)
  echo "$neg" | grep -q "verdict: DOES NOT FIT\|cannot\|negative\|refus" && ok || no "pp$n: a 4 GiB card was not refused"
  echo "$out" | grep -q "link only" && ok || no "pp$n: the plan no longer says its speed is link-only"
done
# negative: a preset with a key removed is caught by the key check
tmp=$(mktemp); grep -v "^XEN_DS41_ENGRAM" "$ROOT/models/presets/deepseek41-flash.pp2.env" > "$tmp"
miss=$( ( set -a; . "$tmp"; for k in $KEYS; do [ -n "${!k+x}" ] || echo -n "$k "; done ) ); rm -f "$tmp"
[ "$miss" = "XEN_DS41_ENGRAM " ] && ok || no "key check did not catch a removed XEN_DS41_ENGRAM ('$miss')"
echo "ds41-presets: $pass passed, $fail failed"
[ "$fail" = 0 ]
