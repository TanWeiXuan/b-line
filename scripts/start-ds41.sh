#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 on 4 cards: starts the engine process (xenithium-ds41-1214-iq) and waits until it is loaded, then returns to
# scripts/start-server.sh, which runs B-Line's server in front of it (XEN_DS41_ENGINE=127.0.0.1:PORT; src/core/remote_gen_engine.cpp).
# SOURCED by start-server.sh when the model's settings say XEN_ENGINE=ds41 (models/presets/deepseek41-flash-1214-iq.env); not run on its own.
# Settings (XEN_DS41_*, docs/deepseek.md): STAGES (cards, default 4), PCI (comma list of BDFs; default the first STAGES Arc Pro B70 / B65 found, or 4 of
# them on one PCIe root complex), ZE_MASK (default: their positions among all Intel cards), BIN (default build/xenithium-ds41-1214-iq), PORT, SLOTS,
# MAX_ROWS, CARD_GIB, FILL_THREADS, IDX_TILE, PLAN_CTX, KV_RESERVE_GIB, MTP_K, POOL_GIB (engine flags, passed only when set), ENGRAM_DIR, RAM_GIB (the
# floor checked), LOAD_TIMEOUT_S (default 3600), RUN_DIR (default .cache/ds41), SKIP_CHECKS=1 (host tests only), HEAD_Q8_FILE (auto = top.safetensors of the quant folder named in <model>/PLACEMENT.json).
# Card exchange (XEN_DS41_P2P = auto | peer | host; with XEN_DS41_TP4=1 the default is auto): the 4 cards exchange directly (peer) only when they share ONE
# PCIe root complex (scripts/b70/check-pcie-topo.py, the rule the engine checks again: tools/ds41_serve/iq/ds41_1214_iq_server.cpp). auto picks 4 cards on
# one root complex when the box has them and REFUSES otherwise; peer across root complexes is always refused (it caused the PCIe CTO resets of 2-5 Dec).
# host = every exchange through pinned host RAM: runs, but much slower and not measured with this build. The value goes to the engine only; the server in
# front opens no card and keeps XEN_P2P_MODE=host.
# Reads BLINE_SYSFS / BLINE_MEMINFO like scripts/install.sh (fake trees for the host tests). Never opens a card itself.
# Changed in 2026 by nxtlvltech (B-Line, built on Niluthon's Xenithium; Apache-2.0). DeepSeek-V4.1 weights and reference code are MIT.

ds41_die() { echo "start-ds41: $*" >&2; exit 1; }

ds41_cards() {  # BDFs of the compute cards that can hold this model (Arc Pro B70 e223 / B65 e222: 32 GB), sorted; all Intel cards sorted on the second list
  local sys=${BLINE_SYSFS:-/sys} d v c id
  DS41_ALL=() DS41_BIG=()
  for d in "$sys"/bus/pci/devices/*; do
    [[ -r "$d/vendor" && -r "$d/class" && -r "$d/device" ]] || continue
    v=$(<"$d/vendor"); c=$(<"$d/class"); id=$(<"$d/device")
    id=${id,,}; id=${id#0x}
    [[ "$v" == 0x8086 && "$c" == 0x03* ]] || continue
    case "$id" in e223|e222|e211|e212|e20b|e20c) ;; *) continue ;; esac   # the iGPU is no compute card
    DS41_ALL+=("$(basename "$d")")
    case "$id" in e223|e222) DS41_BIG+=("$(basename "$d")") ;; esac
  done
  mapfile -t DS41_ALL < <(printf '%s\n' "${DS41_ALL[@]}" | sed '/^$/d' | sort)
  mapfile -t DS41_BIG < <(printf '%s\n' "${DS41_BIG[@]}" | sed '/^$/d' | sort)
}

# ds41_topo [BDF,...]: runs check-pcie-topo.py --json; sets DS41_TOPO_STATUS (same-root-complex | shared-switch | cross-root-complex | unknown | single),
# DS41_TOPO_QUAD (4 cards on one root complex among the checked ones, comma list, or empty), DS41_TOPO_RCS (root-complex count), DS41_TOPO_CHIPSET
ds41_topo() {
  local sys=${BLINE_SYSFS:-/sys} args=() js
  args=(--json --sysfs "$sys")
  [[ -n "${1:-}" ]] && args+=(--pci "$1")
  [[ -n "${BLINE_SYSFS:-}" && -z "${BLINE_LSPCI_CMD:-}" ]] && args+=(--no-lspci)   # a fake tree (host tests): never ask the real machine's lspci
  js=$(python3 -I "$(dirname "${BASH_SOURCE[0]}")/b70/check-pcie-topo.py" "${args[@]}" 2>/dev/null) || true
  read -r DS41_TOPO_STATUS DS41_TOPO_RCS DS41_TOPO_QUAD DS41_TOPO_CHIPSET < <(printf '%s' "$js" | python3 -I -c '
import json, sys
try:
    d = json.load(sys.stdin)
except ValueError:
    print("unknown 0 - -"); sys.exit(0)
print(d.get("status", "unknown"), d.get("counts", {}).get("root_complexes", 0), ",".join(d.get("same_rc_quad") or []) or "-", ",".join(d.get("chipset_cards") or []) or "-")')
  [[ "$DS41_TOPO_QUAD" == - ]] && DS41_TOPO_QUAD=""
  [[ "$DS41_TOPO_CHIPSET" == - ]] && DS41_TOPO_CHIPSET=""
  DS41_TOPO_STATUS=${DS41_TOPO_STATUS:-unknown}
}

ds41_mask_of() {  # ZE_AFFINITY_MASK for a comma list of BDFs: their positions among all Intel compute cards
  local want=$1 b j m=""
  IFS=, read -ra _w <<<"$want"
  for b in "${_w[@]}"; do
    b=${b,,}; [[ "$b" =~ ^[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]] && b=0000:$b   # a short address (c3:00.0) is domain 0000
    for ((j = 0; j < ${#DS41_ALL[@]}; j++)); do [[ "${DS41_ALL[j]}" == "$b" ]] && m+="${m:+,}$j"; done
  done
  printf '%s' "$m"
}

ds41_prepare() {
  local stages=${XEN_DS41_STAGES:-4} port=${XEN_DS41_PORT:-18098}
  local bin=${XEN_DS41_BIN:-build/xenithium-ds41-1214-iq}
  local model=${XEN_MODEL/#\~/$HOME} engram=${XEN_DS41_ENGRAM_DIR:-$HOME/models/deepseek41-flash-1214-engram}
  engram=${engram/#\~/$HOME}
  local run_dir=${XEN_DS41_RUN_DIR:-$PWD/.cache/ds41}
  [[ "$stages" =~ ^[0-9]+$ ]] && (( stages >= 1 && stages <= 6 )) || ds41_die "XEN_DS41_STAGES=$stages: 1..6 (the compact quant needs 4)"
  [[ "$port" =~ ^[0-9]+$ ]] && (( port >= 1024 && port <= 65535 )) || ds41_die "XEN_DS41_PORT=$port: 1024..65535"
  local tp4=${XEN_DS41_TP4:-0}
  [[ "$tp4" == 1 && "$stages" != 4 ]] && ds41_die "XEN_DS41_TP4=1 runs exactly 4 cards (XEN_DS41_STAGES=$stages)"
  [[ -n "${XEN_DS41_TP4_PEER_PROBE:-}" && "${XEN_DS41_TP4_PEER_PROBE}" != 0 ]] && ds41_die "XEN_DS41_TP4_PEER_PROBE=${XEN_DS41_TP4_PEER_PROBE} is a timing probe that gives wrong answers; unset it"

  # the exchange mode the user asked for: XEN_DS41_P2P, else an XEN_P2P_MODE from the environment, else auto (TP4) / host (pipeline)
  local want=${XEN_DS41_P2P:-${XEN_P2P_MODE:-}}
  [[ -z "$want" ]] && { [[ "$tp4" == 1 ]] && want=auto || want=host; }
  [[ "$want" == topo ]] && want=auto   # start-server.sh's "topo" (decide from the layout) is this launcher's auto
  case "$want" in auto|peer|host) ;; *) ds41_die "XEN_DS41_P2P=$want: auto, peer or host" ;; esac
  [[ "$tp4" != 1 && "$want" != host ]] && ds41_die "XEN_DS41_P2P=$want needs XEN_DS41_TP4=1 (the pipeline layout exchanges through host RAM only)"

  local pci by_hand=0 i
  ds41_cards
  if [[ -n "${XEN_DS41_PCI:-}" ]]; then
    pci=${XEN_DS41_PCI}; by_hand=1
  else
    if (( ${#DS41_BIG[@]} < stages )); then
      ds41_die "needs $stages Intel Arc Pro B70 / B65 cards (32 GB each); found ${#DS41_BIG[@]}. Other cards do not hold this quant. (XEN_DS41_PCI lists the cards by hand.)"
    fi
    pci=""
    for ((i = 0; i < stages; i++)); do pci+="${pci:+,}${DS41_BIG[i]}"; done
  fi

  DS41_P2P=host
  if [[ "$want" != host ]]; then
    ds41_topo "$pci"
    if [[ ! "$DS41_TOPO_STATUS" =~ ^(same-root-complex|shared-switch)$ && $by_hand == 0 && ${#DS41_BIG[@]} -gt $stages ]]; then
      local first=$pci status0=$DS41_TOPO_STATUS
      ds41_topo ""   # all the box's B70 / B65: 4 of them on one root complex?
      if [[ -n "$DS41_TOPO_QUAD" ]]; then
        pci=$(printf '%s\n' ${DS41_TOPO_QUAD//,/ } | sort | paste -sd,)
        echo "start-ds41: the first $stages cards ($first) are $status0; using $pci, which share one PCIe root complex" >&2
        ds41_topo "$pci"
      else
        ds41_topo "$first"
      fi
    fi
    if [[ "$DS41_TOPO_STATUS" =~ ^(same-root-complex|shared-switch)$ && -z "$DS41_TOPO_CHIPSET" ]]; then
      DS41_P2P=peer
    else
      local why="they are $DS41_TOPO_STATUS"
      [[ "$DS41_TOPO_STATUS" == cross-root-complex ]] && why="they span $DS41_TOPO_RCS PCIe root complexes"
      [[ "$DS41_TOPO_STATUS" == unknown ]] && why="their PCIe root complex could not be read"
      [[ -n "$DS41_TOPO_CHIPSET" ]] && why="card(s) $DS41_TOPO_CHIPSET hang off the chipset"
      ds41_die "the cards $pci cannot exchange directly: $why. Direct card-to-card exchange (peer) is refused there (across root complexes it caused PCIe timeouts and resets). Put the 4 cards on one root complex (scripts/b70/check-pcie-topo.py shows the layout), or set XEN_DS41_P2P=host (every exchange through host RAM: it runs, much slower, not measured with this build)."
    fi
  elif [[ "$tp4" == 1 ]]; then
    echo "start-ds41: XEN_DS41_P2P=host: the 4 cards exchange through host RAM (much slower than peer; not measured with this build)" >&2
  fi
  local ze_mask n_pci
  IFS=, read -ra _p <<<"$pci"; n_pci=${#_p[@]}
  (( n_pci == stages )) || ds41_die "XEN_DS41_PCI names $n_pci card(s); XEN_DS41_STAGES is $stages"
  ze_mask=${XEN_DS41_ZE_MASK:-$(ds41_mask_of "$pci")}
  IFS=, read -ra _m <<<"$ze_mask"
  # the mask must name exactly these cards: a guessed 0..N-1 could put the engine on someone else's cards
  (( ${#_m[@]} == stages )) || ds41_die "could not find the cards $pci among this machine's Intel cards to set ZE_AFFINITY_MASK; set XEN_DS41_ZE_MASK by hand"

  local head_q8=${XEN_DS41_HEAD_Q8_FILE:-}
  local head_err=""
  if [[ "$head_q8" == auto ]]; then   # the quant's own top.safetensors (head Q8_0); never a copy inside the engine folder (the loader refuses duplicate tensors)
    head_q8=$(python3 -I -c 'import json,os,sys; print(os.path.join(json.load(open(sys.argv[1]))["quant"], "top.safetensors"))' "$model/PLACEMENT.json" 2>/dev/null) \
      || { head_q8=""; head_err="XEN_DS41_HEAD_Q8_FILE=auto: no PLACEMENT.json in $model (the installer writes it); set XEN_DS41_HEAD_Q8_FILE to the quant's top.safetensors"; }
  fi
  head_q8=${head_q8/#\~/$HOME}
  local mtp_k=${XEN_DS41_MTP_K:-0}
  [[ "$mtp_k" =~ ^[0-9]+$ ]] && (( mtp_k <= 8 )) || ds41_die "XEN_DS41_MTP_K=$mtp_k: 0..8 (0 = no drafter)"

  if [[ "${XEN_DS41_SKIP_CHECKS:-0}" != 1 ]]; then
    local meminfo=${BLINE_MEMINFO:-/proc/meminfo} total need=${XEN_DS41_RAM_GIB:-206}
    total=$(awk '$1=="MemTotal:" {printf "%d", $2/1048576}' "$meminfo" 2>/dev/null || echo 0)
    (( total >= need )) || ds41_die "needs about $need GiB of RAM (the Engram tables are 190 GiB and are read from RAM, plus the engine's own working set); this machine has $total GiB. See docs/deepseek.md."
    [[ -f "$model/config.json" ]] || ds41_die "no model at $model (config.json missing): put it in place with scripts/install-ds41.sh --quant-from DIR (docs/deepseek.md)"
    [[ -f "$engram/engram.json" ]] || ds41_die "no engram.json in $engram: the installer writes it next to DeepSeek's two Engram shards (scripts/install-ds41.sh)"
    local f
    for f in model-00047-of-00048.safetensors model-00048-of-00048.safetensors; do
      [[ -s "$engram/$f" ]] || ds41_die "the Engram shard $engram/$f is missing: the installer places DeepSeek's two Engram files (about 190 GiB)"
    done
    [[ -z "$head_err" ]] || ds41_die "$head_err"
    if [[ -n "$head_q8" ]]; then [[ -s "$head_q8" ]] || ds41_die "the Q8 head $head_q8 is missing (XEN_DS41_HEAD_Q8_FILE: the quant folder's top.safetensors)"; fi
    if [[ -n "$head_q8" && "$(readlink -f "$(dirname "$head_q8")")" == "$(readlink -f "$model")" ]] || [[ -e "$model/head-q8.safetensors" ]]; then
      ds41_die "the Q8 head file must not sit in the engine folder $model (the engine reads every *.safetensors there and refuses the head's tensors twice); use the quant folder's top.safetensors"
    fi
    if (( mtp_k > 0 )); then
      for i in 0 1 2; do
        for f in "trunk-mtp$i.safetensors" "experts-xf4-mtp$i.safetensors"; do
          [[ -e "$model/$f" ]] || ds41_die "XEN_DS41_MTP_K=$mtp_k needs the DSpark drafter layers; $model/$f is missing (scripts/install-ds41.sh --mtp-from DIR)"
        done
      done
    fi
  fi
  [[ -z "$head_err" ]] || ds41_die "$head_err"
  DS41_CMD=("$bin" --model "$model" --pci "$pci" --stages "$stages" --slots "${XEN_DS41_SLOTS:-4}" --ctx "${XEN_CONTEXT:-2047}" --max-rows "${XEN_DS41_MAX_ROWS:-2048}"
            --hold-stub off --card-gib "${XEN_DS41_CARD_GIB:-30.0}" --fill-threads "${XEN_DS41_FILL_THREADS:-12}" --cpu-experts off --port "$port" --pid-file "$run_dir/engine.pid")
  [[ -n "${XEN_DS41_IDX_TILE:-}" ]] && DS41_CMD+=(--idx-tile "$XEN_DS41_IDX_TILE")
  [[ -n "${XEN_DS41_PLAN_CTX:-}" ]] && DS41_CMD+=(--plan-ctx "$XEN_DS41_PLAN_CTX")
  [[ -n "${XEN_DS41_KV_RESERVE_GIB:-}" ]] && DS41_CMD+=(--kv-reserve-gib "$XEN_DS41_KV_RESERVE_GIB")
  [[ -n "${XEN_DS41_POOL_GIB:-}" ]] && DS41_CMD+=(--pool-gib "$XEN_DS41_POOL_GIB")
  (( mtp_k > 0 )) && DS41_CMD+=(--mtp-k "$mtp_k")
  [[ -n "${XEN_DS41_LOOKUP_SPAN:-}" ]] && (( mtp_k > 0 )) && DS41_CMD+=(--lookup-span "$XEN_DS41_LOOKUP_SPAN")
  DS41_ENV=(ZE_AFFINITY_MASK="$ze_mask" ONEAPI_DEVICE_SELECTOR='level_zero:*' XEN_DS41_ENGRAM="${XEN_DS41_ENGRAM:-1}" XEN_DS41_CAND="${XEN_DS41_CAND:-1}"
            XEN_P2P_MODE="$DS41_P2P" C676_ENGRAM_DIR="$engram" HF_HUB_OFFLINE=1)
  [[ -n "$head_q8" ]] && DS41_ENV+=(XEN_DS41_HEAD_Q8_FILE="$head_q8")
  # the Qwen-style exchange and prompt chunks over the direct path exist only on the peer exchange (the engine refuses TP4_QWEN otherwise): off for host exchange
  [[ "$DS41_P2P" == host ]] && DS41_ENV+=(XEN_DS41_TP4_QWEN=0 XEN_DS41_TP4_PEER_BIG=0)
  DS41_PORT=$port DS41_RUN=$run_dir DS41_BIN=$bin DS41_PCI=$pci
  export XEN_P2P_MODE=host   # the server in front opens no card (src/arch/ds41/serve.cpp RemoteBackend); the exchange mode is the engine's alone
}

ds41_print() { printf '%s ' env "${DS41_ENV[@]}" "${DS41_CMD[@]}"; echo; }

ds41_start() {
  [[ -x "$DS41_BIN" ]] || ds41_die "$DS41_BIN is missing: build it with  cmake --build build --target xenithium-ds41-1214-iq  (or scripts/build-host.sh), see docs/deepseek.md"
  if (exec 3<>"/dev/tcp/127.0.0.1/$DS41_PORT") 2>/dev/null; then ds41_die "port $DS41_PORT (the engine process) is in use"; fi
  mkdir -p "$DS41_RUN"
  local log="$DS41_RUN/engine.log" t0 timeout=${XEN_DS41_LOAD_TIMEOUT_S:-3600}
  : >"$log"
  echo "start-ds41: loading the engine on cards $DS41_PCI (exchange: $DS41_P2P; about 5 to 20 minutes the first time: the quant is read from disk into the cards); log $log" >&2
  ( cd "$PWD" && exec env "${DS41_ENV[@]}" setsid "${DS41_CMD[@]}" >>"$log" 2>&1 </dev/null ) &
  DS41_PID=$!
  echo "$DS41_PID" >"$DS41_RUN/engine.launch.pid"
  t0=$(date +%s)
  until grep -aq '^READY listening' "$log" 2>/dev/null; do
    kill -0 "$DS41_PID" 2>/dev/null || { tail -n 12 "$log" >&2; ds41_die "the engine process ended while loading (log: $log)"; }
    (( $(date +%s) - t0 > timeout )) && { kill -TERM "$DS41_PID" 2>/dev/null; ds41_die "the engine did not finish loading in ${timeout}s (XEN_DS41_LOAD_TIMEOUT_S); stopped it"; }
    sleep 3
  done
  echo "start-ds41: engine ready after $(( $(date +%s) - t0 )) s" >&2
  # the server execs from here with this shell's pid: when it ends, shut the engine down (POST /v1/shutdown, then SIGTERM on its pid; never kill -9).
  # The engine itself exits within XEN_DS41_DRAIN_S (45 s) of a stop request, also after a card fault.
  local server_pid=$$ eng=$DS41_PID port=$DS41_PORT
  ( while kill -0 "$server_pid" 2>/dev/null; do sleep 2; done
    curl -s -m 20 -X POST "http://127.0.0.1:$port/v1/shutdown" >/dev/null 2>&1 || true
    for _ in $(seq 1 90); do kill -0 "$eng" 2>/dev/null || exit 0; sleep 1; done
    kill -TERM "$eng" 2>/dev/null || true ) >/dev/null 2>&1 </dev/null &
  disown 2>/dev/null || true
  # the server's prompt limit (src/arch/ds41/serve.cpp reads it as XEN_DS41_MAX_ROWS): the engine reads a prompt in chunks of --max-rows and takes up to its
  # --ctx tokens (tools/ds41_serve/iq/ds41_1214_iq_server.cpp parse_gen_req), so the limit is the context unless XEN_DS41_PROMPT_LIMIT says less
  export XEN_DS41_ENGINE="127.0.0.1:$DS41_PORT" XEN_DS41_MAX_ROWS="${XEN_DS41_PROMPT_LIMIT:-${XEN_CONTEXT:-2047}}"
}
