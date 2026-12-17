#!/usr/bin/env bash
# ds41-smoke.sh - the DeepSeek-V4.1-Flash-1214 smoke test: starts the engine and the server the way a user does (XEN_MODEL_ENV=deepseek41-flash-1214-iq
# scripts/start-server.sh, on loopback ports of its own), runs scripts/ds41-smoke.py against both, then stops them. scripts/install-ds41.sh runs it last.
#   scripts/ds41-smoke.sh [--out FILE] [--md-row LABEL] [--no-mtp]          start, check, stop (about 5 to 20 minutes, most of it the load)
#   scripts/ds41-smoke.sh --attach ENGINE_PORT [SERVER_PORT] [...]           check engines that are already running; starts and stops nothing
# Env: SMOKE_PORT (the server, default 18099), XEN_DS41_PORT (the engine, default the preset's), XEN_MODEL_ENV (default deepseek41-flash-1214-iq),
#      SMOKE_RUN (log folder, default .cache/ds41-smoke), SMOKE_WAIT_S (load cap, default XEN_DS41_LOAD_TIMEOUT_S + 600).
# Stopping: SIGTERM to the exact server pid it started; start-ds41.sh's watcher then sends POST /v1/shutdown to the engine. If the engine is still there
# after 180 s: POST /v1/shutdown again, then SIGTERM to the engine's exact pid (from its pid file), and wait. Never kill -9, never by name.
# Changed in 2026 by nxtlvltech (B-Line, built on Niluthon's Xenithium; Apache-2.0). DeepSeek-V4.1 weights and reference code are MIT (DeepSeek-AI).
set -uo pipefail
cd "$(dirname "$0")/.."
attach=0 eport="" sport="" pyargs=()
while (($#)); do
  case "$1" in
    --attach) attach=1; eport=${2:?--attach needs the engine port}; shift; if [[ "${2:-}" =~ ^[0-9]+$ ]]; then sport=$2; shift; fi ;;
    --out|--md-row|--tokens|--api-key-file) pyargs+=("$1" "${2:?$1 needs a value}"); shift ;;
    --no-mtp) pyargs+=("$1") ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "ds41-smoke: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
SMOKE=(python3 -I scripts/ds41-smoke.py)
if ((attach)); then
  exec "${SMOKE[@]}" --engine-port "$eport" ${sport:+--server-port "$sport"} "${pyargs[@]}"
fi

export XEN_MODEL_ENV=${XEN_MODEL_ENV:-deepseek41-flash-1214-iq}
run=${SMOKE_RUN:-$PWD/.cache/ds41-smoke}
mkdir -p "$run"
sport=${SMOKE_PORT:-18099}
preset_port=$(sed -n 's/^XEN_DS41_PORT=\([0-9]*\).*/\1/p' "models/presets/$XEN_MODEL_ENV.env" 2>/dev/null | tail -1)
eport=${XEN_DS41_PORT:-${preset_port:-18098}}
for p in "$sport" "$eport"; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "ds41-smoke: port $p is in use (a server already running? use --attach)" >&2; exit 2; fi
done
stop_all() {
  local epid=""
  [[ -s "$run/engine.pid" ]] && epid=$(tr -dc 0-9 <"$run/engine.pid")
  [[ -z "$epid" && -s "$run/engine.launch.pid" ]] && epid=$(tr -dc 0-9 <"$run/engine.launch.pid")
  if kill -0 "$fpid" 2>/dev/null; then kill -TERM "$fpid" 2>/dev/null; fi
  for _ in $(seq 1 60); do kill -0 "$fpid" 2>/dev/null || break; sleep 1; done
  [[ -n "$epid" ]] || { echo "ds41-smoke: no engine pid file in $run (it never started)"; return 0; }
  for _ in $(seq 1 180); do kill -0 "$epid" 2>/dev/null || { echo "ds41-smoke: engine $epid stopped"; return 0; }; sleep 1; done
  echo "ds41-smoke: engine $epid still running after 180 s: POST /v1/shutdown, then SIGTERM to pid $epid"
  curl -s -m 20 -X POST "http://127.0.0.1:$eport/v1/shutdown" >/dev/null 2>&1 || true
  sleep 30
  kill -0 "$epid" 2>/dev/null && kill -TERM "$epid" 2>/dev/null
  for _ in $(seq 1 120); do kill -0 "$epid" 2>/dev/null || { echo "ds41-smoke: engine $epid stopped"; return 0; }; sleep 1; done
  echo "ds41-smoke: WARNING engine pid $epid is STILL running; it holds the cards. Stop it by hand (POST http://127.0.0.1:$eport/v1/shutdown) before anything else uses them." >&2
  return 1
}

log=$run/server.log
echo "ds41-smoke: starting the engine and the server ($XEN_MODEL_ENV, engine :$eport, server :$sport); log $log"
XEN_PORT=$sport XEN_HOST=127.0.0.1 XEN_DS41_PORT=$eport XEN_DS41_RUN_DIR=$run setsid scripts/start-server.sh >"$log" 2>&1 </dev/null &
fpid=$!
echo "$fpid" >"$run/server.pid"
trap 'echo "ds41-smoke: interrupted: stopping the server and the engine" >&2; stop_all; exit 130' INT TERM HUP
wait_s=${SMOKE_WAIT_S:-$(( ${XEN_DS41_LOAD_TIMEOUT_S:-3600} + 600 ))}
t0=$(date +%s) up=0
while kill -0 "$fpid" 2>/dev/null; do
  if curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$sport/health" 2>/dev/null | grep -q '^200$'; then up=1; break; fi
  (( $(date +%s) - t0 > wait_s )) && break
  sleep 5
done


if ((! up)); then
  echo "ds41-smoke: FAIL the server did not come up in ${wait_s}s (or it ended); last lines of $log:" >&2
  tail -n 15 "$log" >&2
  stop_all
  exit 1
fi
echo "ds41-smoke: up after $(( $(date +%s) - t0 )) s"
model=$(sed -n 's/^XEN_MODEL=//p' "models/presets/$XEN_MODEL_ENV.env" | tail -1)
model=${XEN_MODEL:-${model//\$HOME/$HOME}}
"${SMOKE[@]}" --engine-port "$eport" --server-port "$sport" --model "$model" "${pyargs[@]}"
rc=$?
stop_all || rc=1
exit $rc
