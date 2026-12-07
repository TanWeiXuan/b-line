#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# bline-ctl.sh - start, stop and watch the servers install.sh set up.
#
#   scripts/bline-ctl.sh start            start the supervisor: it starts every copy (and the router) and restarts any
#                                         that dies. Safe to run twice.
#   scripts/bline-ctl.sh stop             stop the supervisor, the router and all copies
#   scripts/bline-ctl.sh restart
#   scripts/bline-ctl.sh status           what runs, and whether each answers /health
#   scripts/bline-ctl.sh logs [NAME]      follow a log (NAME: copy1, copy2, ..., router, supervisor; default all)
#   scripts/bline-ctl.sh unit             print a systemd --user unit that runs the supervisor (optional; see docs/install.md)
#   scripts/bline-ctl.sh supervise        the supervisor loop itself (start runs this in the background)
#
# It reads $BLINE_HOME/layout (default ~/.local/share/bline/layout), written by install.sh. Pid files, logs and KV spill
# folders are under $BLINE_HOME too. Everything it starts is yours: no root, no system service.
# Every process it starts carries BLINE_TAG=<BLINE_HOME>:<name> in its environment; a pid file is only acted on when the
# process has that tag (a pid file left from before a reboot can name an unrelated process).
# The copies read $BLINE_HOME/copies.env (empty at first; XEN_* lines there override the preset settings for every
# copy) instead of the repo's server.env.
set -euo pipefail
BLINE_HOME=$(realpath -m "${BLINE_HOME:-$HOME/.local/share/bline}")
LAYOUT=$BLINE_HOME/layout
RUN=$BLINE_HOME/run
LOGS=$BLINE_HOME/logs
if [ "$(id -u)" = 0 ] && [ "${BLINE_ALLOW_ROOT:-0}" != 1 ]; then echo "bline-ctl: run it as the user that installed B-Line, not as root" >&2; exit 2; fi
cmd=${1:-status}
# stop works from the pid files alone (also after the layout is gone); everything else needs the layout
[ -f "$LAYOUT" ] || [ "$cmd" = stop ] || { echo "bline-ctl: no $LAYOUT: run scripts/install.sh first" >&2; exit 1; }

# layout: key=value lines (repo, scripts, model_kind, model, drafter, served_name, keyfile, neo_dir, ze_loader,
# xen_oneapi, xen_dnnl_root, host, copy_host, port, spill_gib, share_host, p2p_mode, slots, ple_resident)
# and "copy NAME CARDS PORT [RENDER_NODES]" / "router PORT" lines
REPO= SCRIPTS= MODEL_KIND_L=qwen4 MODEL= DRAFTER= SERVED_NAME_L= KEYFILE= NEO_DIR_L= ZE_LOADER_L= ONEAPI_L= DNNL_L=
HOST_L=127.0.0.1 COPY_HOST= PORT_L= SPILL_GIB= SHARE_L=0 P2P_MODE_L= SLOTS_L= PLE_RES_L=
COPIES=()
ROUTER_PORT=
while IFS= read -r line; do
  case $line in
    repo=*) REPO=${line#repo=} ;; scripts=*) SCRIPTS=${line#scripts=} ;; model_kind=*) MODEL_KIND_L=${line#model_kind=} ;;
    model=*) MODEL=${line#model=} ;; drafter=*) DRAFTER=${line#drafter=} ;; served_name=*) SERVED_NAME_L=${line#served_name=} ;;
    keyfile=*) KEYFILE=${line#keyfile=} ;; neo_dir=*) NEO_DIR_L=${line#neo_dir=} ;;
    ze_loader=*) ZE_LOADER_L=${line#ze_loader=} ;; host=*) HOST_L=${line#host=} ;; copy_host=*) COPY_HOST=${line#copy_host=} ;;
    xen_oneapi=*) ONEAPI_L=${line#xen_oneapi=} ;; xen_dnnl_root=*) DNNL_L=${line#xen_dnnl_root=} ;;
    port=*) PORT_L=${line#port=} ;; spill_gib=*) SPILL_GIB=${line#spill_gib=} ;; share_host=*) SHARE_L=${line#share_host=} ;;
    p2p_mode=*) P2P_MODE_L=${line#p2p_mode=} ;; slots=*) SLOTS_L=${line#slots=} ;; ple_resident=*) PLE_RES_L=${line#ple_resident=} ;;
    "copy "*) COPIES+=("${line#copy }") ;;
    "router "*) ROUTER_PORT=${line#router } ;;
  esac
done < <(cat "$LAYOUT" 2>/dev/null)
[ -n "$SCRIPTS" ] || SCRIPTS=$REPO/scripts
# behind a router the copies listen on 127.0.0.1 only; a single copy listens on the host you chose
if [ -z "$COPY_HOST" ]; then if [ -n "$ROUTER_PORT" ]; then COPY_HOST=127.0.0.1; else COPY_HOST=$HOST_L; fi; fi
reach() { case $1 in 0.0.0.0|localhost|"") echo 127.0.0.1 ;; *) echo "$1" ;; esac; }
if [ "$cmd" = stop ] && [ ! -d "$RUN" ]; then echo "bline-ctl: nothing runs"; exit 0; fi
mkdir -p "$RUN" "$LOGS"; chmod 700 "$BLINE_HOME"

env_tag() {  # env_tag PID : prints the process's BLINE_TAG (empty when it has none or is gone)
  local l; while IFS= read -r -d '' l; do case $l in BLINE_TAG=*) printf '%s' "${l#BLINE_TAG=}"; return 0 ;; esac; done 2>/dev/null < "/proc/$1/environ"
  return 0
}
tagged() {  # tagged PIDFILE NAME : the pid in the file is alive and is ours
  local p; p=$(cat "$1" 2>/dev/null) || return 1; [[ $p =~ ^[0-9]+$ ]] || return 1
  [ "$(env_tag "$p")" = "$BLINE_HOME:$2" ]
}
alive() { tagged "$RUN/$1.pid" "$1"; }
health() { curl -fsS -m 3 -o /dev/null "http://$2:$1/health" 2>/dev/null; }
others_ours() {  # 0 when every running xenithium-server was started from this BLINE_HOME
  local p
  while read -r p; do
    [ -n "$p" ] || continue
    [[ $(env_tag "$p") == "$BLINE_HOME:"* ]] || { echo "$p"; return 1; }
  done < <(pgrep -x xenithium-serve 2>/dev/null || true)
}
log() { echo "$(date '+%F %T') $*" >> "$LOGS/supervisor.log"; }
holders() {  # holders NODES : "PID COMM" of each process (not ours) that has one of the render nodes NODES (comma list) open
  local n args=() f p
  IFS=, read -ra n <<<"$1"
  for f in "${n[@]}"; do [ -n "$f" ] && [ "$f" != - ] && args+=(${args[0]+-o} -lname "$(printf '%s' "$f" | sed 's/[][*?\\]/\\&/g')"); done
  [ "${#args[@]}" -gt 0 ] || return 0
  { find /proc/[0-9]*/fd -maxdepth 1 \( "${args[@]}" \) 2>/dev/null || true; } | while IFS= read -r f; do p=${f#/proc/}; echo "${p%%/*}"; done | sort -un |
    while read -r p; do
      [[ $(env_tag "$p") == "$BLINE_HOME:"* ]] && continue
      printf '%s %s\n' "$p" "$(cat "/proc/$p/comm" 2>/dev/null || echo '?')"
    done
}

start_copy() {  # NAME CARDS PORT [RENDER_NODES]
  local name=$1 cards=$2 port=$3 nodes=${4:--} spill=$BLINE_HOME/spill/$1 script env=() foreign held
  if [ "$MODEL_KIND_L" = qwen38 ]; then
    script=$SCRIPTS/b70/serve-qwen38.sh
    env+=("CARDS=$cards")
    [ -z "$P2P_MODE_L" ] || env+=("XEN_P2P_MODE=$P2P_MODE_L")
    [ -z "$SLOTS_L" ] || env+=("XEN_SLOTS=$SLOTS_L")
    [ -z "$PLE_RES_L" ] || env+=("XEN_PLE_RESIDENT=$PLE_RES_L")
    [ -z "$SERVED_NAME_L" ] || env+=("SERVED_NAME=$SERVED_NAME_L")
  else
    case $cards in *,*) script=$SCRIPTS/b70/serve-2card.sh; env+=("CARDS=$cards") ;;
                   *)   script=$SCRIPTS/b70/serve-1card.sh; env+=("CARD=$cards") ;; esac
  fi
  local extra=(--api-key-file "$KEYFILE")
  if [ -n "$SPILL_GIB" ] && [ "$SPILL_GIB" != off ]; then mkdir -p "$spill"; extra+=(--kv-spill-dir "$spill" --kv-spill-gib "$SPILL_GIB"); fi
  # a card runs one server at a time: never start a copy while another program has one of its cards open
  held=$(holders "$nodes" | tr '\n' ' ')
  if [ -n "$held" ]; then rm -f "$RUN/$name.pid"; log "$name not started: its card(s) are open in another program (pid ${held% }; nodes $nodes)"; return 0; fi
  # start-server.sh refuses a second xenithium-server; the copies run side by side on different cards (each its own
  # ZE_AFFINITY_MASK, set by the serve scripts from CARD / CARDS), so that check is skipped for them, but only while
  # every running server is one of ours. With share_host=1 (install.sh --share-host) other servers on other cards are
  # expected: every copy skips it (the render node check above guards its own cards).
  if [ "$SHARE_L" = 1 ]; then env+=(XEN_OTHER_SERVER_OK=1); fi
  if [ "${#COPIES[@]}" -gt 1 ]; then
    if [ "$SHARE_L" = 1 ]; then :
    elif foreign=$(others_ours); then env+=(XEN_OTHER_SERVER_OK=1)
    else log "a xenithium-server that B-Line did not start is running (pid $foreign): $name will not start beside it"; fi
    # the expert ranking each server saves (start-server.sh: .cache/experts/<model>/hot-rank.xrc by default) is one
    # file per copy here, so copies of the same model never write the same file
    mkdir -p "$BLINE_HOME/experts"; env+=("XEN_HOT_RANK=$BLINE_HOME/experts/$name.xrc")
  fi
  [ -f "$BLINE_HOME/copies.env" ] || ( umask 077; : > "$BLINE_HOME/copies.env" )
  ( cd "$REPO"
    [ -z "$NEO_DIR_L" ] || export NEO_DIR=$NEO_DIR_L
    [ -z "$ZE_LOADER_L" ] || export ZE_LOADER_DIR=$ZE_LOADER_L
    [ -z "$ONEAPI_L" ] || export XEN_ONEAPI=$ONEAPI_L
    [ -z "$DNNL_L" ] || export XEN_DNNL_ROOT=$DNNL_L
    export BLINE_TAG="$BLINE_HOME:$name" SERVE_ENV="$BLINE_HOME/copies.env"
    env "${env[@]}" MODEL="$MODEL" DRAFTER="$DRAFTER" PORT="$port" HOST="$COPY_HOST" \
      setsid "$script" "${extra[@]}" >> "$LOGS/$name.log" 2>&1 < /dev/null &
    echo $! > "$RUN/$name.pid" )
  log "started $name (cards $cards, port $port)"
}

start_router() {
  local backends=() c rargs=()
  for c in "${COPIES[@]}"; do read -r _ _ p _ <<<"$c"; backends+=(--backend "http://127.0.0.1:$p"); done
  [ -z "$SLOTS_L" ] || rargs+=(--max-inflight "$SLOTS_L")
  ( cd "$REPO"
    export BLINE_TAG="$BLINE_HOME:router"
    setsid python3 -I "$REPO/scripts/bline-router.py" --listen "$HOST_L:$ROUTER_PORT" --key-file "$KEYFILE" \
      "${rargs[@]}" "${backends[@]}" >> "$LOGS/router.log" 2>&1 < /dev/null &
    echo $! > "$RUN/router.pid" )
  log "started router (port $ROUTER_PORT)"
}

supervise() {
  # carry our tag (under systemd the unit starts this without it); exec keeps the pid
  [ "${BLINE_TAG:-}" = "$BLINE_HOME:supervisor" ] || exec env BLINE_TAG="$BLINE_HOME:supervisor" "$0" supervise
  echo $$ > "$RUN/supervisor.pid"
  trap 'exit 0' TERM INT
  local stagger=${BLINE_STAGGER:-8} tick=${BLINE_TICK:-5} quick=${BLINE_QUICK_DEATH:-120} retry_min=${BLINE_RETRY_MIN:-0} c name cards port nodes now d f why last=0 w
  [[ $retry_min =~ ^[0-9]+$ ]] || retry_min=0
  declare -A started=() fails=() next=()
  log "supervisor up (pid $$)"
  while :; do
    for c in "${COPIES[@]}"; do
      read -r name cards port nodes <<<"$c"
      alive "$name" && continue
      now=$(date +%s)
      if [ -n "${started[$name]:-}" ] && [ -z "${next[$name]:-}" ]; then
        # it died: right after its start counts as a failure in a row, and the next try waits longer (up to 5 min)
        if [ $((now - started[$name])) -lt "$quick" ]; then fails[$name]=$(( ${fails[$name]:-0} + 1 )); else fails[$name]=0; fi
        d=0; f=${fails[$name]}; [ "$f" -le 6 ] || f=6; [ "$f" = 0 ] || { d=$(( 15 << (f - 1) )); [ "$d" -le 300 ] || d=300; }
        # BLINE_RETRY_MIN=S: never start a copy again sooner than S seconds after it died (default 0: a copy that ran
        # for a while is started again at once). For machines that want a pause between one engine's stop and the next start.
        if [ "$d" -lt "$retry_min" ]; then d=$retry_min; why=" (next try in ${d}s: BLINE_RETRY_MIN; see $LOGS/$name.log)"; else why=; fi
        [ "$f" = 0 ] || why=" (died within ${quick}s of its start, ${fails[$name]} time(s) in a row; next try in ${d}s; see $LOGS/$name.log)"
        next[$name]=$((now + d))
        log "$name is down$why"
      fi
      [ "${next[$name]:-0}" -le "$now" ] || continue
      # BLINE_STAGGER seconds between two starts (the serve scripts all write models/<id>.env at their start).
      # Only before the next start, not after the last one: the router below is not held back by it.
      w=$(( last + stagger - $(date +%s) )); [ "$w" -le 0 ] || sleep "$w"
      now=$(date +%s)
      next[$name]=
      started[$name]=$now
      start_copy "$name" "$cards" "$port" "$nodes"
      last=$now
    done
    if [ -n "$ROUTER_PORT" ] && ! alive router; then start_router; fi
    sleep "$tick"
  done
}

pid_live() { kill -0 "$1" 2>/dev/null && ! grep -q '^State:[[:space:]]*Z' "/proc/$1/status" 2>/dev/null; }
stop_pid() {  # PIDFILE NAME : only a process that carries our tag is signalled; a stale file is just removed
  # BLINE_STOP_WAIT seconds after SIGTERM (default 30), then SIGKILL; BLINE_STOP_KILL=0: never SIGKILL (the pid file stays
  # and stop exits 1 when one is still running)
  local f=$1 p
  tagged "$f" "$2" || { rm -f "$f"; return 0; }
  p=$(cat "$f"); kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true
  for _ in $(seq 1 "${BLINE_STOP_WAIT:-30}"); do pid_live "$p" || break; sleep 1; done
  if pid_live "$p"; then
    if [ "${BLINE_STOP_KILL:-1}" = 0 ]; then echo "bline-ctl: $2 (pid $p) still runs ${BLINE_STOP_WAIT:-30} s after SIGTERM; not killed (BLINE_STOP_KILL=0)" >&2; return 1; fi
    kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true
  fi
  rm -f "$f"
}

# the servers never start without the key: an empty --api-key-file would mean no key check at all
need_key() { [ -n "$KEYFILE" ] && [ -s "$KEYFILE" ] || { echo "bline-ctl: the API key file ${KEYFILE:-(none in $LAYOUT)} is missing or empty; run scripts/install.sh again" >&2; exit 1; }; }
case $cmd in
  supervise) need_key; supervise ;;
  start)
    need_key
    exec 9>"$RUN/start.lock"; flock -n 9 || { echo "bline-ctl: another start is running"; exit 0; }   # two starts at once: one supervisor
    if alive supervisor; then echo "bline-ctl: already running (supervisor pid $(cat "$RUN/supervisor.pid"))"; exit 0; fi
    ( export BLINE_TAG="$BLINE_HOME:supervisor"; nohup setsid "$0" supervise >> "$LOGS/supervisor.log" 2>&1 < /dev/null 9>&- &
      echo $! > "$RUN/supervisor.pid" )
    echo "bline-ctl: started. Copies take about 30-90 s each to load; check with: scripts/bline-ctl.sh status"
    ;;
  stop)
    rc=0
    stop_pid "$RUN/supervisor.pid" supervisor || { echo "bline-ctl: the supervisor still runs: not stopping the copies (it would restart them)" >&2; exit 1; }   # first, so nothing is restarted
    # every pid file, also of copies an older layout had
    for f in "$RUN"/*.pid; do [ -e "$f" ] || continue; n=$(basename "$f" .pid); stop_pid "$f" "$n" || rc=1; done
    [ $rc = 0 ] && echo "bline-ctl: stopped" || echo "bline-ctl: not everything stopped (see above)" >&2
    exit $rc
    ;;
  restart) "$0" stop; "$0" start ;;
  status)
    rc=0
    if alive supervisor; then echo "supervisor: running (pid $(cat "$RUN/supervisor.pid"))"; else echo "supervisor: not running"; rc=1; fi
    for c in "${COPIES[@]}"; do
      read -r name cards port _ <<<"$c"
      st=down; alive "$name" && st=process-up
      health "$port" "$(reach "$COPY_HOST")" && st=healthy
      printf '%-8s cards %-7s port %-5s %s\n' "$name" "$cards" "$port" "$st"
      [ "$st" = healthy ] || rc=1
    done
    if [ -n "$ROUTER_PORT" ]; then
      st=down; alive router && st=process-up; health "$ROUTER_PORT" "$(reach "$HOST_L")" && st=healthy
      printf '%-8s port %-7s %s   <- the one to use\n' router "$ROUTER_PORT" "$st"
      [ "$st" = healthy ] || rc=1
    fi
    exit $rc
    ;;
  logs)
    if [ -n "${2:-}" ]; then
      case $2 in */*|*..*) echo "bline-ctl: bad name" >&2; exit 1 ;; esac
      exec tail -n 50 -F "$LOGS/$2.log"
    fi
    exec tail -n 20 -F "$LOGS"/*.log
    ;;
  unit)
    cat <<EOF
# ~/.config/systemd/user/bline.service  (then: systemctl --user daemon-reload && systemctl --user enable --now bline)
# 'loginctl enable-linger \$USER' (root) keeps it running when you are logged out.
[Unit]
Description=B-Line servers (supervisor)

[Service]
Environment="BLINE_HOME=$BLINE_HOME"
ExecStart="$REPO/scripts/bline-ctl.sh" supervise
ExecStop="$REPO/scripts/bline-ctl.sh" stop
Restart=on-failure
KillMode=process

[Install]
WantedBy=default.target
EOF
    ;;
  *) echo "usage: bline-ctl.sh start|stop|restart|status|logs [NAME]|unit" >&2; exit 2 ;;
esac
