#!/usr/bin/env bash
# Installs DeepSeek-V4.1-Flash-1214 (our compact quant) on 4 Arc Pro B70 / B65 cards on one PCIe root complex: checks the box (cards, their PCIe layout,
# RAM, disk), puts the quant in place from a folder you already have (download it first from Hugging Face: nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ), places DeepSeek's two Engram
# shards (a local folder, or a download from DeepSeek-AI's own repository, revision-pinned, sha256 per file), builds the engine when needed, and runs the
# smoke test (scripts/ds41-smoke.sh: starts engine + server, checks answers, tool calls and drafting, stops them).
#   scripts/install-ds41.sh --quant-from DIR [--mtp-from DIR] [--engram-from DIR | --download-engram] [--yes] [--dry-run] [--no-smoke] [--sha]
#                           [--allow-host-exchange] [--models-dir DIR] [--mirror NAME]
#   (through the model menu: scripts/bline-ctl.sh models install deepseek41-flash-1214-iq --model-dir DIR [--model-dir DIR] ...: each folder is looked at
#   for the quant, the MTP layers and the Engram shards)
# --dry-run prints the checks and the plan and changes nothing. --no-smoke (or --no-serve) skips the smoke test. --sha hashes the quant against its SHA256SUMS.
# --allow-host-exchange installs on cards that are not on one root complex (the engine then runs with XEN_DS41_P2P=host: much slower, not measured).
# Env hooks of the host tests: BLINE_SYSFS, BLINE_FAKE_RAM_GB, BLINE_FAKE_DISK_GB, BLINE_MEMINFO (the names scripts/install.sh uses), BLINE_DS41_SKIP_BUILD=1.
# Changed in 2026 by nxtlvltech (B-Line, built on Niluthon's Xenithium; Apache-2.0). DeepSeek-V4.1 weights and reference code are MIT (DeepSeek-AI).
set -euo pipefail
cd "$(dirname "$0")/.."

# what this model needs: one place (the catalog's ram_gib_by_tp / disk_need_gib, docs/ds41/release.json and models/presets/deepseek41-flash-1214-iq.env are drift-checked against these)
DS41_CARDS=4                 # every card works on every layer (TP4 trunk + 4-way experts); one 32 GB card each (Arc Pro B70 / B65)
DS41_ENGRAM_GIB=190          # DeepSeek's two Engram shards, 2 x 95 GiB, read in place (page cache)
DS41_RAM_MARGIN_GIB=16       # the engine's working set (ASSUMED until a card check measures it)
DS41_RAM_GIB=206             # ENGRAM + MARGIN
DS41_QUANT_GIB=113           # our quant folder with the MTP layers (measured on the release pack: 112.8 GiB); linked in place, not copied
DS41_ENGINE_GIB=10           # the engine folder made from it (split trunk, bf16 head and engram-small; measured 9.5 GiB)
DS41_DISK_NEED_GIB=328       # QUANT + ENGINE + ENGRAM + 15 GiB of room (everything on one disk)
DS41_PRESET=deepseek41-flash-1214-iq
# Engram shards: DeepSeek-V4.1-Flash-1214 at revision 8108c1f477ea07125394e8be834696f6f9b13cfe (14 Dec 2026), pinned in scripts/data/mirrors.json (target deepseek41-flash-1214-engram)
ENGRAM_TARGET=deepseek41-flash-1214-engram
# Our quant: nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ on Hugging Face (scripts/data/mirrors.json target deepseek41-flash-1214-iq; sha256 + sizes of every file in scripts/data/deepseek41-flash-1214-iq.sha256*; revision "main" until the upload pins one). Download it, then --quant-from.
ENGRAM_FILES=(model-00047-of-00048.safetensors model-00048-of-00048.safetensors)

yes=0 dry=0 smoke=1 sha=0 hostx=0 dl_engram=0 mirror="" models_dir="" quant_from="" mtp_from="" engram_from=""
look=()
while (($#)); do
  case "$1" in
    --yes) yes=1 ;;
    --dry-run) dry=1 ;;
    --no-smoke|--no-serve) smoke=0 ;;
    --sha) sha=1 ;;
    --allow-host-exchange) hostx=1 ;;
    --download-engram) dl_engram=1 ;;
    --quant-from) quant_from=${2:?--quant-from needs a folder}; shift ;;
    --mtp-from) mtp_from=${2:?--mtp-from needs a folder}; shift ;;
    --engram-from) engram_from=${2:?--engram-from needs a folder}; shift ;;
    --model-dir|--import-dir) look+=("${2:?$1 needs a folder}"); shift ;;
    --models-dir) models_dir=${2:?--models-dir needs a folder}; shift ;;
    --mirror) mirror=${2:?--mirror needs a name}; shift ;;
    --downloader) shift ;;   # a shared flag of the other installer; nothing to choose here
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) echo "install-ds41: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
say() { printf '  %-6s %s\n' "$1" "$2"; }
stop() { say STOP "$1"; exit 1; }
xp() { local p=${1/#\~/$HOME}; [[ "$p" == /* ]] || p=$PWD/$p; printf '%s' "$p"; }

MODELS=${models_dir:-${MODELS_DIR:-${XEN_MODELS_DIR:-$HOME/models}}}
MODELS=$(xp "$MODELS")
ENGINE_DIR=$MODELS/deepseek41-flash-1214-iq
ENGRAM_DIR=$MODELS/deepseek41-flash-1214-engram

# --model-dir / --import-dir folders: which one holds what
for d in "${look[@]}"; do
  d=$(xp "$d")
  [[ -z "$quant_from" && -f "$d/config.json" && -f "$d/experts-iq-L00.safetensors" ]] && quant_from=$d
  [[ -z "$mtp_from" && -e "$d/trunk-mtp0.safetensors" && -e "$d/experts-xf4-mtp0.safetensors" ]] && mtp_from=$d
  [[ -z "$engram_from" && -e "$d/${ENGRAM_FILES[0]}" ]] && engram_from=$d
done
[[ -n "$quant_from" ]] && quant_from=$(xp "$quant_from")
[[ -n "$mtp_from" ]] && mtp_from=$(xp "$mtp_from")
[[ -n "$engram_from" ]] && engram_from=$(xp "$engram_from")

echo "DeepSeek-V4.1-Flash-1214, our compact quant, on $DS41_CARDS cards"
say info "needs: $DS41_CARDS cards of 32 GB (Arc Pro B70 or B65) on one PCIe root complex, about $DS41_RAM_GIB GiB of RAM (the Engram tables, $DS41_ENGRAM_GIB GiB, are read in place and kept in RAM by the page cache; plus $DS41_RAM_MARGIN_GIB GiB for the engine), about $DS41_DISK_NEED_GIB GiB of disk"

# ---- the box --------------------------------------------------------------------------------------------------------------------------
sysfs=${BLINE_SYSFS:-/sys}
bdfs=()
for d in "$sysfs"/bus/pci/devices/*; do
  [[ -r "$d/vendor" && -r "$d/class" && -r "$d/device" ]] || continue
  [[ "$(<"$d/vendor")" == 0x8086 && "$(<"$d/class")" == 0x03* ]] || continue
  case "$(<"$d/device")" in e223|e222|0xe223|0xe222) bdfs+=("$(basename "$d")") ;; esac
done
cards=${#bdfs[@]}
(( cards >= DS41_CARDS )) || stop "found $cards Arc Pro B70 / B65 card(s); this model needs $DS41_CARDS (every card holds a quarter of every layer). It does not run on fewer or smaller cards: scripts/bline-ctl.sh models list shows what fits this box."
say ok "$cards Arc Pro B70 / B65 cards"
topo_args=(--json --sysfs "$sysfs")
[[ -n "${BLINE_SYSFS:-}" && -z "${BLINE_LSPCI_CMD:-}" ]] && topo_args+=(--no-lspci)
topo=$(python3 -I scripts/b70/check-pcie-topo.py "${topo_args[@]}" 2>/dev/null || true)
read -r tstatus trcs tquad tchip < <(printf '%s' "$topo" | python3 -I -c '
import json, sys
try:
    d = json.load(sys.stdin)
except ValueError:
    print("unknown 0 - -"); sys.exit(0)
print(d.get("status", "unknown"), d.get("counts", {}).get("root_complexes", 0), ",".join(d.get("same_rc_quad") or []) or "-", ",".join(d.get("chipset_cards") or []) or "-")')
p2p=peer
if [[ "$tstatus" =~ ^(same-root-complex|shared-switch)$ && "$tchip" == - ]]; then
  say ok "PCIe: the cards share one root complex: they exchange directly (peer)"
elif [[ "$tquad" != - && "$tchip" == - ]]; then
  say ok "PCIe: $cards cards on $trcs root complexes; 4 of them share one ($tquad): the launcher uses those, exchanging directly (peer)"
else
  case "$tstatus" in
    cross-root-complex) why="the cards span $trcs PCIe root complexes and no 4 of them share one" ;;
    unknown) why="the PCIe root complex of the cards could not be read (scripts/b70/check-pcie-topo.py)" ;;
    *) why="PCIe layout: $tstatus" ;;
  esac
  [[ "$tchip" != - ]] && why="card(s) $tchip hang off the chipset"
  if ((hostx)); then
    p2p=host
    say warn "$why. Direct exchange (peer) is refused there; --allow-host-exchange: the engine will exchange through host RAM (XEN_DS41_P2P=host: much slower, not measured with this build)"
  else
    stop "$why. Every layer exchanges data between the 4 cards, and direct exchange across root complexes caused PCIe timeouts and resets, so it is refused. Move 4 cards onto one root complex (scripts/b70/check-pcie-topo.py shows the layout), or install with --allow-host-exchange (much slower, not measured)."
  fi
fi
ram=${BLINE_FAKE_RAM_GB:-$(awk '$1=="MemTotal:" {printf "%d", $2/1048576}' "${BLINE_MEMINFO:-/proc/meminfo}" 2>/dev/null || echo 0)}
(( ram >= DS41_RAM_GIB )) || stop "needs about $DS41_RAM_GIB GiB of RAM (DeepSeek's Engram tables are $DS41_ENGRAM_GIB GiB and are read from RAM, plus $DS41_RAM_MARGIN_GIB GiB for the engine); this machine has $ram GiB."
say ok "RAM $ram GiB (needs $DS41_RAM_GIB)"
mkdir -p "$MODELS" 2>/dev/null || true
if [[ -n "${BLINE_FAKE_DISK_GB:-}" ]]; then disk=$BLINE_FAKE_DISK_GB
else disk=$(df -Pk "$MODELS" 2>/dev/null | awk 'NR==2 {printf "%d", $4/1048576}'); fi
disk=${disk:-0}
engram_here=1
for f in "${ENGRAM_FILES[@]}"; do [[ -s "$ENGRAM_DIR/$f" || ( -n "$engram_from" && -s "$engram_from/$f" ) ]] || engram_here=0; done
need_disk=$((DS41_ENGINE_GIB + 15))                       # the quant and local Engram shards are linked in place, not copied
((engram_here)) || need_disk=$((need_disk + DS41_ENGRAM_GIB))
[[ -f "$ENGINE_DIR/PLACEMENT.json" ]] && need_disk=$((need_disk - DS41_ENGINE_GIB))
(( disk >= need_disk )) || stop "needs about $need_disk GiB of free disk in $MODELS; $disk GiB free."
say ok "disk $disk GiB free in $MODELS (needs about $need_disk here; $DS41_DISK_NEED_GIB when everything sits on this disk)"
echo
say info "licence: DeepSeek-V4.1-Flash-1214 is DeepSeek-AI's (MIT). The quant files are a derivative of DeepSeek's weights and are MIT too (DeepSeek-AI's notice kept); B-Line's own code is Apache-2.0. The two Engram shards are DeepSeek-AI's own files, never re-hosted by us."

# ---- what goes where ------------------------------------------------------------------------------------------------------------------
if [[ -z "$quant_from" ]]; then
  if [[ -f "$ENGINE_DIR/PLACEMENT.json" ]]; then
    read -r quant_from pl_mtp < <(python3 -I -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["quant"], p.get("mtp") or p["quant"])' "$ENGINE_DIR/PLACEMENT.json" 2>/dev/null || true)
    [[ -n "$quant_from" ]] && say ok "already placed from $quant_from ($ENGINE_DIR/PLACEMENT.json); checking it again"
    [[ -z "$mtp_from" && -n "${pl_mtp:-}" ]] && mtp_from=$pl_mtp   # the MTP folder of that placement, unless given now
  fi
  [[ -n "$quant_from" ]] || stop "this installer does not download our quant: get it first (hf download nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ --local-dir DIR) and name the folder: --quant-from DIR (the folder with config.json, experts-iq-L00..L39, trunk-fp8-L00..L39, top.safetensors, SHA256SUMS). Nothing was changed."
fi
mtp_from=${mtp_from:-$quant_from}
fetch=(python3 -I scripts/bline-fetch.py)
mir=(); [[ -n "$mirror" ]] && mir=(--mirror "$mirror")
say plan "1. quant      <- $quant_from   (used in place; checked file by file$([[ $sha == 1 ]] && echo ", sha256 against its SHA256SUMS"))"
say plan "2. MTP layers <- $mtp_from   (trunk-mtp0..2, experts-xf4-mtp0..2: the DSpark drafter)"
if [[ -n "$engram_from" && "$engram_from" != "$ENGRAM_DIR" ]]; then
  say plan "3. Engram     -> $ENGRAM_DIR   (links to ${ENGRAM_FILES[*]} in $engram_from)"
elif ((engram_here)); then
  say plan "3. Engram     -> $ENGRAM_DIR   (already there)"
else
  say plan "3. Engram     -> $ENGRAM_DIR   (download from DeepSeek-AI, revision-pinned: python3 scripts/bline-fetch.py download --target $ENGRAM_TARGET, $DS41_ENGRAM_GIB GiB; or --engram-from DIR)"
fi
say plan "4. engine folder -> $ENGINE_DIR   (scripts/ds41-place.py: split trunk, bf16 head and engram-small, links; engram.json moved to $ENGRAM_DIR)"
say plan "5. engine     -> build/xenithium-ds41-1214-iq (cmake --build build --target xenithium-ds41-1214-iq xenithium-server; skipped when it is there)"
say plan "6. smoke test -> scripts/ds41-smoke.sh$( ((smoke)) || echo " (skipped: --no-smoke)")   (cards exchange: $p2p)"
say plan "start it with: $([[ $p2p == host ]] && echo "XEN_DS41_P2P=host ")XEN_MODEL_ENV=$DS41_PRESET scripts/start-server.sh"
[[ -d "$quant_from" ]] || stop "--quant-from $quant_from: no such folder"
place=(python3 -P scripts/ds41-place.py)   # -P, not -I: numpy may live in the user site
if ((dry)); then
  "${place[@]}" check --quant "$quant_from" --mtp "$mtp_from" || stop "the quant / MTP folders are not complete (above); nothing was changed"
  say ok "dry run: nothing was downloaded or changed"
  exit 0
fi

if ((! yes)); then
  [[ -t 0 ]] || { echo "install-ds41: no terminal to ask on: run again with --yes" >&2; exit 2; }
  read -r -p "put DeepSeek-V4.1-Flash-1214 in place$( ((engram_here)) || [[ -n "$engram_from" ]] || echo " and download $DS41_ENGRAM_GIB GiB") and install? [y/N] " a
  [[ "$a" == y || "$a" == Y || "$a" == yes ]] || { say STOP "not confirmed: nothing was changed"; exit 2; }
  dl_engram=1
fi

# ---- 1-2. the quant and the MTP layers: checked before anything is written -------------------------------------------------------------
shaflag=(); ((sha)) && shaflag=(--sha --cache "$MODELS/.deepseek41-flash-1214-iq.verified.json")   # place reuses the sums check made
"${place[@]}" check --quant "$quant_from" --mtp "$mtp_from" "${shaflag[@]}" || stop "the quant / MTP folders are not complete or do not match their checksums (above); nothing was changed"
say ok "quant and MTP layers checked"

# ---- 3. DeepSeek's Engram shards ------------------------------------------------------------------------------------------------------
mkdir -p "$ENGRAM_DIR"
if [[ -n "$engram_from" && "$engram_from" != "$ENGRAM_DIR" ]]; then
  for f in "${ENGRAM_FILES[@]}"; do
    [[ -s "$engram_from/$f" ]] || stop "$engram_from/$f is missing (DeepSeek's Engram shard, about 95 GiB)"
    if [[ -L "$ENGRAM_DIR/$f" || ! -e "$ENGRAM_DIR/$f" ]]; then ln -sfn "$engram_from/$f" "$ENGRAM_DIR/$f"
    else say info "$ENGRAM_DIR/$f is a file already: kept"; fi
  done
  say ok "Engram shards linked into $ENGRAM_DIR"
elif ((! engram_here)); then
  ((dl_engram)) || stop "DeepSeek's two Engram shards are not on this machine: --engram-from DIR (a folder that has them) or --download-engram ($DS41_ENGRAM_GIB GiB from DeepSeek-AI's repository). Nothing else was changed."
  "${fetch[@]}" download --target "$ENGRAM_TARGET" --dest "$ENGRAM_DIR" "${mir[@]}" || stop "the Engram download failed; run the same command again to resume"
  say ok "Engram shards in $ENGRAM_DIR"
fi

# ---- 4. the engine folder -------------------------------------------------------------------------------------------------------------
"${place[@]}" place --quant "$quant_from" --mtp "$mtp_from" --engram "$ENGRAM_DIR" --dest "$ENGINE_DIR" "${shaflag[@]}" || stop "putting the engine folder in place failed (above)"
say ok "engine folder $ENGINE_DIR"
# start-server.sh applies a settings file only to the checkpoint it names: the preset names ~/models/...; another models folder (or host exchange)
# gets your own settings file models/<id>.env (git ignores it; it replaces the preset), written from the preset with the paths changed
settings_dir=${BLINE_DS41_SETTINGS_DIR:-models}
own=$settings_dir/$DS41_PRESET.env
if [[ "$ENGINE_DIR" != "$HOME/models/deepseek41-flash-1214-iq" || "$ENGRAM_DIR" != "$HOME/models/deepseek41-flash-1214-engram" || $p2p == host ]]; then
  if [[ -f "$own" ]] && ! grep -q '^# written by scripts/install-ds41.sh' "$own"; then
    say warn "$own is your own settings file: kept as it is; make sure its XEN_MODEL is $ENGINE_DIR and XEN_DS41_ENGRAM_DIR is $ENGRAM_DIR"
  else
    { echo "# written by scripts/install-ds41.sh on $(date '+%Y-%m-%d %H:%M %Z'): models/presets/$DS41_PRESET.env with this machine's folders$([[ $p2p == host ]] && echo " and host exchange")."
      echo "# It replaces the preset (scripts/start-server.sh); a later update of the preset does not reach it: run the installer again, or delete this file to use the preset."
      sed -e "s|^XEN_MODEL=.*|XEN_MODEL=$ENGINE_DIR|" -e "s|^XEN_DS41_ENGRAM_DIR=.*|XEN_DS41_ENGRAM_DIR=$ENGRAM_DIR|" -e "$([[ $p2p == host ]] && echo 's|^XEN_DS41_P2P=.*|XEN_DS41_P2P=host|' || echo 's|^$||')" "models/presets/$DS41_PRESET.env"
    } >"$own.tmp" && mv "$own.tmp" "$own"
    say ok "settings for this machine's folders: $own (it replaces the preset)"
  fi
fi

# ---- 5. the engine --------------------------------------------------------------------------------------------------------------------
if [[ -x build/xenithium-ds41-1214-iq && -x build/xenithium-server ]]; then
  say ok "engine already built (build/xenithium-ds41-1214-iq, build/xenithium-server)"
elif [[ "${BLINE_DS41_SKIP_BUILD:-0}" == 1 ]]; then
  say warn "engine build skipped (BLINE_DS41_SKIP_BUILD=1)"
elif command -v cmake >/dev/null 2>&1 && [[ -d build && -f build/CMakeCache.txt ]]; then
  say plan "building the engine: cmake --build build --target xenithium-ds41-1214-iq xenithium-server"
  cmake --build build --target xenithium-ds41-1214-iq xenithium-server || stop "the engine build failed (docs/deepseek.md)"
else
  say warn "build/xenithium-ds41-1214-iq is missing and there is no configured build tree: build it as docs/deepseek.md says (a prebuilt engine for this model is not published yet)"
  smoke=0
fi

# ---- 6. the smoke test ----------------------------------------------------------------------------------------------------------------
if ((smoke)); then
  say plan "smoke test: scripts/ds41-smoke.sh (loads the model on the cards: 5 to 20 minutes)"
  XEN_MODELS_DIR=$MODELS XEN_MODEL=$ENGINE_DIR XEN_DS41_ENGRAM_DIR=$ENGRAM_DIR XEN_DS41_P2P=$p2p scripts/ds41-smoke.sh --out "$ENGINE_DIR/SMOKE.json" \
    || stop "the smoke test failed (above; $ENGINE_DIR/SMOKE.json, .cache/ds41-smoke/server.log). The files are in place; nothing was removed."
  say ok "smoke test passed ($ENGINE_DIR/SMOKE.json)"
fi
echo
say ok "install-ds41.sh finished"
say plan "start it with: $([[ $p2p == host ]] && echo "XEN_DS41_P2P=host ")XEN_MODEL_ENV=$DS41_PRESET scripts/start-server.sh"
