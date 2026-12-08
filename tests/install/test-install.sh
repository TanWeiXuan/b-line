#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# Tests for scripts/install.sh on fake machines (fake PCI tree, fake docker / hf / build / bake / serve; no GPU, no
# downloads, no sudo). Host only.   tests/install/test-install.sh WORKDIR
set -uo pipefail
export no_proxy=127.0.0.1,127.0.0.2,localhost NO_PROXY=127.0.0.1,127.0.0.2,localhost
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
W=$(realpath -m "${1:?WORKDIR}"); [ -n "$W" ] && [ "$W" != / ] || exit 2; mkdir -p "$W"
# whatever this run started (fake servers, supervisors) is stopped on any exit; only processes that name this WORKDIR
cleanup() { pkill -f -- "--key-file $W/" 2>/dev/null; pkill -f -- "$W/repo/scripts/bline-" 2>/dev/null; [ ! -f "$W/busy.pid" ] || kill "$(cat "$W/busy.pid")" 2>/dev/null
  [ ! -f "$W/holders.pid" ] || kill $(cat "$W/holders.pid") 2>/dev/null; true; }
trap cleanup EXIT INT TERM
PASS=0 FAIL=0
# the installer runs from a scratch copy of the repo's scripts (it writes models/*.env and reads server.env in its repo)
RR=$W/repo; rm -rf "$RR"; mkdir -p "$RR/models"; cp -r "$REPO/scripts" "$RR/"
chk() { local n=$1; shift; if "$@" >/dev/null 2>&1; then PASS=$((PASS+1)); echo "PASS  $n"; else FAIL=$((FAIL+1)); echo "FAIL  $n"; fi; }
has() { grep -qF -- "$1" <<<"$OUT"; }           # OUT contains
hasnt() { ! grep -qF -- "$1" <<<"$OUT"; }
machine() {  # machine NAME N [RAM]  -> sets D
  D=$("$HERE/make-fake-machine.sh" "$W/$1" "$2" "${3:-256}")
  # sha manifests that match what the fake hf writes
  ( cd "$D/data" && mkdir t && cd t
    for i in 1 2; do head -c 4096 /dev/zero | tr '\0' "$i" > "model-0000$i-of-00002.safetensors"; done
    sha256sum model-0000*.safetensors > ../qwen4-35b-a3b.sha256; head -c 20000000 /dev/zero > model.safetensors
    sha256sum model.safetensors > ../qwen4-35b-a3b-dflash2.sha256; cd .. && rm -rf t )
}
inst() {  # inst ARGS...   (runs install.sh on machine $D; output in OUT, status in RC)
  OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/.bline" BLINE_SYSFS="$D/sys" BLINE_OS_RELEASE="$D/os-release" BLINE_MEMINFO="$D/meminfo" \
    BLINE_KERNEL="${KERNEL:-7.0.0-44-generic}" BLINE_SCRIPTS="$D/scripts" BLINE_DATA="$D/data" PATH="$D/bin:$PATH" ONEAPI_ROOT="${ONEAPI:-$D/oneapi}" \
    XEN_ONEAPI=/nonexistent FAKE_CALLS="$D/calls.log" BLINE_BUILD="$D/build" BUILD=/wrong/inherited/build BLINE_FAKE_LIBS="${LIBS-libze_loader.so.1 level_zero/ze_api.h}" \
    BLINE_FAKE_DISK_GB="${DISK:-500}" BLINE_STAGGER=0 BLINE_TICK=1 BLINE_QUICK_DEATH=2 BLINE_WAIT="${WAIT:-60}" FAKE_FAIL_BUILD="${FAILB:-}" FAKE_CRASH="$D/crash" \
    FAKE_HF_FAIL="$D/hf-fail" FAKE_HF_BAD="$D/hf-bad" BLINE_BAKED_REV="${BREV-PLACEHOLDER}" BLINE_BAKED8_REV="${BREV8-PLACEHOLDER}" \
    BLINE_Q38_REV="${Q38REV-UNPINNED}" BLINE_Q38_DRAFT_REV="${Q38DREV-UNPINNED}" FAKE_LSPCI_FILE="${LSPCI_FILE:-}" BLINE_LSPCI_FILE="${BLSPCI_FILE:-}" BLINE_NO_LSPCI="${NOLSPCI:-0}" \
    BLINE_PROBE_CMD="${BLINE_PROBE_CMD:-}" BLINE_SPILL_GIB="${SPILLG-}" BLINE_DEV_DRI="$D/dev/dri" \
    XEN_ONEAPI="${XONE:-/nonexistent}" XEN_DNNL_ROOT="${XDNNL:-}" "$RR/scripts/install.sh" "$@" 2>&1 </dev/null); RC=$?
}
calls() { [ -f "$D/calls.log" ] || { echo 0; return; }; grep -c "^$1" "$D/calls.log" || true; }
authfile() { ( umask 077; printf 'Authorization: Bearer %s\n' "$(cat "$D/home/.bline/api-key")" > "$W/auth" ); echo "$W/auth"; }   # for the checks below
probe_out() {  # probe_out "BDF..." : what xenithium-probe devices prints for these PCI addresses, in this order
  local i=0 a; echo "Level Zero API 1.13, $# device(s) after ZE_AFFINITY_MASK"; printf '%-4s %-34s %-13s %9s %5s %10s\n' dev name pci "VRAM GiB" EUs "clock MHz"
  for a in "$@"; do printf '%-4s %-34s %-13s %9.2f %5u %10u\n' $i "Intel(R) Graphics [0xe223]" "$a" 31.9 256 2800; i=$((i+1)); done
  i=0; for a in "$@"; do echo "card $i: pci id 0xe223: Arc Pro B70"; i=$((i+1)); done
  local j; for ((i = 0; i < $#; i++)); do for ((j = 0; j < $#; j++)); do [ $i = $j ] || echo "peer $i -> $j: ${PEER:-yes} (driver answer)"; done; done
}
probe_mask() {  # probe_mask BDF... : xenithium-probe devices for a machine whose Level Zero devices are BDF... in order,
  # honouring ZE_AFFINITY_MASK (the masked devices, renumbered from 0); each call's mask is logged to $PROBE_LOG
  local all=("$@") sel=() m x; echo "${ZE_AFFINITY_MASK:-all}" >> "$PROBE_LOG"
  if [ -n "${ZE_AFFINITY_MASK:-}" ]; then IFS=, read -ra m <<<"$ZE_AFFINITY_MASK"; for x in $(printf '%s\n' "${m[@]}" | sort -n); do sel+=("${all[$x]}"); done
  else sel=("${all[@]}"); fi
  probe_out "${sel[@]}"
}
hold() {  # hold FILE [TAG] : a process that keeps FILE open (as a program keeps a card's render node open); pid in HP
  if [ -n "${2:-}" ]; then ( export BLINE_TAG=$2; exec 3<"$1"; exec sleep 300 ) & else ( exec 3<"$1"; exec sleep 300 ) & fi
  HP=$!; echo "$HP" >> "$W/holders.pid"; for _ in $(seq 1 30); do [ -e "/proc/$HP/fd/3" ] && break; sleep 0.1; done
}
BP=${BLINE_TEST_PORT:-28300}

echo "== syntax"
for f in scripts/install.sh scripts/bline-ctl.sh scripts/b70/serve-qwen38.sh tests/install/make-fake-machine.sh tests/install/test-install.sh; do chk "bash -n $f" bash -n "$REPO/$f"; done
if command -v shellcheck >/dev/null 2>&1; then chk "shellcheck -S error install.sh bline-ctl.sh" shellcheck -S error "$REPO/scripts/install.sh" "$REPO/scripts/bline-ctl.sh"; fi
chk "py_compile router" python3 -I -c "import ast,sys; ast.parse(open('$REPO/scripts/bline-router.py').read())"
chk "py_compile check-pcie-topo" python3 -I -c "import ast; ast.parse(open('$REPO/scripts/b70/check-pcie-topo.py').read())"

echo "== dry-run plans (nothing may be written)"
for n in 1 2 3 5 8; do
  machine "dry$n" "$n"; inst --dry-run --port $BP
  chk "dry-run $n cards: exit 0" test $RC = 0
  chk "dry-run $n cards: $n card(s) listed" has "cards: $n found"
  chk "dry-run $n cards: writes nothing (home, build folder, repo models/)" test -z "$(find "$D/home" "$D/build" "$RR/models" -mindepth 1 2>/dev/null)"
  echo "$OUT" > "$W/plan-$n.txt"
done
machine dry1 1; inst --dry-run --port $BP
chk "1 card: one copy on card 0, port $BP, no router" bash -c "grep -q 'copy1: card(s) 0  port $BP' <<<\"\$1\" && ! grep -q 'router: port' <<<\"\$1\"" _ "$OUT"
chk "1 card: serve-1card plan" has "serve-1card.sh --api-key-file KEY"
chk "1 card: measured speed shown (334)" has "1 user 334 tok/s"
machine dry2 2; inst --dry-run --port $BP
chk "2 cards: one 2-card copy 0,1, no router" bash -c "grep -q 'copy1: card(s) 0,1  port $BP' <<<\"\$1\" && ! grep -q 'router: port' <<<\"\$1\"" _ "$OUT"
chk "2 cards: serve-2card plan" has "serve-2card.sh --api-key-file KEY"
machine dry3 3; inst --dry-run --port $BP
chk "3 cards: copy1 0,1 + copy2 card 2, router on $BP" bash -c "grep -q 'copy1: card(s) 0,1  port $((BP+1))' <<<\"\$1\" && grep -q 'copy2: card(s) 2  port $((BP+2))' <<<\"\$1\" && grep -q 'router: port $BP' <<<\"\$1\"" _ "$OUT"
chk "3 cards: each copy has its own log and KV spill folder" bash -c "grep -q 'copy1: .*logs/copy1.log  KV spill .*spill/copy1' <<<\"\$1\" && grep -q 'copy2: .*logs/copy2.log  KV spill .*spill/copy2' <<<\"\$1\"" _ "$OUT"
chk "3 cards: estimate marked unmeasured" has "ESTIMATE ONLY, not measured"
chk "3 cards: router command lists both copies" has "--backend http://127.0.0.1:$((BP+1)) --backend http://127.0.0.1:$((BP+2))"
machine dry5 5; inst --dry-run --port $BP
chk "5 cards: 2+2+1 copies" bash -c "for l in 'copy1: card(s) 0,1' 'copy2: card(s) 2,3' 'copy3: card(s) 4  '; do grep -q \"\$l\" <<<\"\$1\" || exit 1; done" _ "$OUT"
machine dry8 8; inst --dry-run --port $BP
chk "8 cards: four 2-card copies" bash -c "for l in 'copy1: card(s) 0,1' 'copy2: card(s) 2,3' 'copy3: card(s) 4,5' 'copy4: card(s) 6,7'; do grep -q \"\$l\" <<<\"\$1\" || exit 1; done; ! grep -q 'copy5' <<<\"\$1\"" _ "$OUT"
chk "8 cards: 4 x 2 estimate about 4,488" has "about 4488 tok/s"
inst --dry-run --port $BP --copies-of 1
singles() { local i; for i in 0 1 2 3 4 5 6 7; do grep -q "copy$((i+1)): card(s) $i  port $((BP+i+1))" <<<"$OUT" || return 1; done; }
chk "8 cards --copies-of 1: eight 1-card copies" singles
chk "8 cards --copies-of 1: estimate about 6,184" has "about 6184 tok/s"
machine dry3 3; inst --dry-run --port $BP --copies-of 1
chk "3 cards --copies-of 1: three 1-card copies" bash -c "grep -q 'copy3: card(s) 2  port $((BP+3))' <<<\"\$1\"" _ "$OUT"
machine dry8 8; inst --dry-run --port $BP --cards 4
chk "--cards 4 of 8: two copies" bash -c "grep -q 'copy2: card(s) 2,3' <<<\"\$1\" && ! grep -q 'copy3' <<<\"\$1\"" _ "$OUT"
machine dry12 12; inst --dry-run --port $BP
chk "12 cards: default uses the first 8, says so" bash -c "grep -q 'using the first 8' <<<\"\$1\" && grep -q 'copy4: card(s) 6,7' <<<\"\$1\" && ! grep -q 'copy5' <<<\"\$1\"" _ "$OUT"
inst --dry-run --port $BP --cards 12
chk "12 cards with --cards 12: six 2-card copies" bash -c "grep -q 'copy6: card(s) 10,11' <<<\"\$1\"" _ "$OUT"
machine dry8ram 8 70; inst --dry-run --port $BP
chk "8 cards, 70 GiB RAM: only 2 copies fit (21 GB table each), warned" bash -c "grep -q 'room for 2 server copies' <<<\"\$1\" && grep -q 'RAM allows only 2 copies' <<<\"\$1\"" _ "$OUT"
chk "dry-run explains the downloads (model, drafter licence note)" bash -c "grep -q 'publishes no licence' <<<\"\$1\" && grep -q '849378c8db0d' <<<\"\$1\" && grep -q 'cb9d9b218715' <<<\"\$1\"" _ "$OUT"

echo "== checks that stop with a plain message"
machine bad "1"; KERNEL=6.8.0-31-generic inst --dry-run
chk "old kernel stops" bash -c "[ $RC != 0 ] && grep -q 'kernel 6.8.0-31-generic is too old' <<<\"\$1\"" _ "$OUT"
machine bad0 0; inst --dry-run
chk "no card stops, names the PCI id to look for" bash -c "[ $RC != 0 ] && grep -q 'no Arc Pro B70' <<<\"\$1\"" _ "$OUT"
machine badram 2 24; inst --dry-run
chk "too little RAM stops (needs 29 GiB)" bash -c "[ $RC != 0 ] && grep -q 'at least 29 GiB' <<<\"\$1\"" _ "$OUT"
machine baddisk 2; DISK=50 inst --dry-run
chk "too little disk stops with the numbers" bash -c "[ $RC != 0 ] && grep -q 'GiB are needed' <<<\"\$1\"" _ "$OUT"
CUR_W=4 machine badw 2; inst --dry-run
chk "slot x4 is explained" has "runs at x4"
SWITCHED=1 machine sw 2; inst --dry-run --port $BP
chk "card behind its own switch: slot link read at the root port (x8 16 GT/s), no false x1 warning" bash -c "grep -q 'slot link x8 (up to x8, 16.0 GT/s PCIe)' <<<\"\$1\" && ! grep -q 'runs at x1' <<<\"\$1\"" _ "$OUT"
EXTRA_B60=1 machine bad60 1; inst --dry-run --port $BP
chk "a 24 GB Arc Pro B60 is found, named and not used" bash -c "grep -q 'cards: 1 found' <<<\"\$1\" && grep -q 'Arc Pro B60 (24 GB)' <<<\"\$1\"" _ "$OUT"
machine busy 1; ( python3 -I -m http.server $BP --bind 127.0.0.1 >/dev/null 2>&1 & echo $! > "$W/busy.pid" )
for _ in $(seq 1 50); do (exec 3<>"/dev/tcp/127.0.0.1/$BP") 2>/dev/null && break; sleep 0.1; done; inst --dry-run --port $BP
chk "busy port stops" bash -c "[ $RC != 0 ] && grep -q \"port $BP is already in use\" <<<\"\$1\"" _ "$OUT"; kill "$(cat "$W/busy.pid")" 2>/dev/null; rm -f "$W/busy.pid"
machine noone 1; ONEAPI=$W/empty-oneapi inst --dry-run --port $BP
chk "oneAPI missing: explains the official apt route and asks before sudo" bash -c "grep -q 'oneAPI 2026.2 (Intel' <<<\"\$1\" && grep -q 'apt.repos.intel.com/oneapi' <<<\"\$1\" && grep -q 'intel-oneapi-compiler-dpcpp-cpp-2026.2' <<<\"\$1\" && grep -q 'would ask before sudo' <<<\"\$1\"" _ "$OUT"
ONEAPI=$W/empty-oneapi inst --yes --port $BP
chk "oneAPI missing, no terminal, no --sudo: stops before any sudo" bash -c "[ $RC != 0 ] && grep -q 'No terminal to ask on' <<<\"\$1\" && grep -q 'resumes here' <<<\"\$1\" && [ '$(calls sudo)' = 0 ]" _ "$OUT"
chk "oneAPI missing: the finished runtime steps are remembered" grep -qx 'done:checks' "$D/home/.bline/state"
machine noloader 1; LIBS="" inst --dry-run --port $BP
chk "no Level Zero loader: plans a build from source, no sudo" bash -c "grep -q 'builds Intel' <<<\"\$1\" && grep -q 'build-ze-loader.sh' <<<\"\$1\" && ! grep -q 'would ask before sudo' <<<\"\$1\"" _ "$OUT"

echo "== files already on disk (--model-dir, found by content)"
machine md 2
mkdir -p "$D/home/my/files/foo" "$D/home/my/files/bar" "$D/home/my/files/junk" "$D/home/my/files/half"
( cd "$D/home/my/files"
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir foo; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir bar
  echo '{"architectures":["LlamaForCausalLM"]}' > junk/config.json
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir half; rm half/model-00002-of-00002.safetensors )
inst --dry-run --port $BP --model-dir "$D/home/my/files"
chk "finds the BF16 source and the drafter by content, in any folder name" bash -c "grep -q 'BF16 source found: .*/foo' <<<\"\$1\" && grep -q 'drafter: found .*/bar' <<<\"\$1\" && ! grep -q 'will download' <<<\"\$1\"" _ "$OUT"
chk "an incomplete copy is reported and not used" has "half: looks like a partial-bf16"
chk "no download planned when files are given" hasnt "plan: hf"
chk "--model-dir: checksums compared (warns, not stops, on other revisions)" has "sha256"
# a baked folder as xenithium-bake assemble writes it: no index file; experts-LNN, trunk-NN, ple-int8-*
mkdir -p "$D/home/my/baked"; ( cd "$D/home/my/baked"; OUT=$PWD FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" )
inst --dry-run --port $BP --model-dir "$D/home/my/baked"
chk "a baked folder (the real bake layout, no index file): no download, no bake" bash -c "grep -q 'baked 4-bit model found' <<<\"\$1\" && grep -q 'baked model ready' <<<\"\$1\"" _ "$OUT"
rm "$D/home/my/baked/experts-L01.safetensors"; inst --dry-run --port $BP --model-dir "$D/home/my/baked"
chk "a baked folder missing a layer's experts: reported as partial, not used" bash -c "grep -q 'looks like a partial-baked' <<<\"\$1\" && ! grep -q 'baked 4-bit model found' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/my/aq"; printf '{"architectures":["Qwen4MoeForConditionalGeneration"],"quantization_config":{"quant_method":"auto-round","bits":4}}' > "$D/home/my/aq/config.json"
inst --dry-run --port $BP --model-dir "$D/home/my/aq"
chk "someone else's AutoRound quant is not taken for this port's bake" has "not this port's baked format"

echo "== real run on a fake 3-card machine: resume, restart, stop, uninstall"
machine e2e 3; K=$D/home/.bline/api-key; FAILB=$D/fail-once; touch "$FAILB"
inst --yes --port $((BP+10))
chk "first run fails in the build step and says how to resume" bash -c "[ $RC != 0 ] && grep -q 'the build failed' <<<\"\$1\" && grep -q 'stopped in step' <<<\"\$1\"" _ "$OUT"
chk "driver was fetched once before the failure" test "$(calls get-neo)" = 1
inst --yes --port $((BP+10)); echo "$OUT" > "$W/e2e-run2.txt"
chk "second run completes" test $RC = 0
chk "resume: driver not fetched again" test "$(calls get-neo)" = 1
chk "resume: 'driver already unpacked' shown" has "driver already unpacked"
chk "build ran twice in all (failed once, then ok)" test "$(calls build)" = 2
chk "build was called with --test" grep -q "^build --test" "$D/calls.log"
chk "model downloaded at the pinned revisions (one call each)" bash -c "grep -c '^hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 ' '$D/calls.log' | grep -qx 1 && grep -c '^hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7' '$D/calls.log' | grep -qx 1"
chk "bake ran once, on the downloaded files" test "$(calls bake)" = 1
chk "copy1 on cards 0,1 (serve-2card) port $((BP+11)), key file and spill dir passed" grep -q "^serve-2card CARDS=0,1 PORT=$((BP+11)) .*--api-key-file $K --kv-spill-dir $D/home/.bline/spill/copy1" "$D/calls.log"
chk "copy2 on card 2 (serve-1card) port $((BP+12))" grep -q "^serve-1card CARD=2 PORT=$((BP+12)) " "$D/calls.log"
chk "the copies got the baked model and the drafter" grep -q "MODEL=$D/home/models/qwen4-35b-a3b-w4 DRAFTER=$D/home/models-src/Qwen4-35B-A3B-Dflash2" "$D/calls.log"
chk "several copies: each gets XEN_OTHER_SERVER_OK=1 (start-server.sh refuses a second server otherwise)" bash -c "grep '^serve-2card CARDS=0,1 ' '$D/calls.log' | grep -q ' OK=1 ' && grep '^serve-1card CARD=2 ' '$D/calls.log' | grep -q ' OK=1 '"
chk "several copies: each saves its expert ranking to its own file" bash -c "grep -q '^serve-2card CARDS=0,1 .* HOT=$D/home/.bline/experts/copy1.xrc ' '$D/calls.log' && grep -q '^serve-1card CARD=2 .* HOT=$D/home/.bline/experts/copy2.xrc ' '$D/calls.log'"
chk "the copies read BLINE_HOME/copies.env, not the repo's server.env" grep -q "SERVE_ENV=$D/home/.bline/copies.env " "$D/calls.log"
chk "behind the router the copies listen on 127.0.0.1" bash -c "! grep '^serve-' '$D/calls.log' | grep -qv ' HOST=127.0.0.1 '"
chk "NEO_DIR is exported to the copies" grep -q "NEO_DIR=$D/home/neo-26.44.40734.8 " "$D/calls.log"
chk "build and bake use the repo build folder, not an inherited BUILD" grep -q "^bake .* BUILD=$D/build$" "$D/calls.log"
chk "KV spill is capped per copy" grep -q -- "--kv-spill-dir $D/home/.bline/spill/copy1 --kv-spill-gib 64" "$D/calls.log"
chk "key file is mode 600" test "$(stat -c %a "$K")" = 600
chk "the key is never printed" hasnt "$(cat "$K")"
chk "final text: URL, key path, stop/start" bash -c "grep -q 'http://127.0.0.1:$((BP+10))/v1' <<<\"\$1\" && grep -q 'in the file $K' <<<\"\$1\" && grep -q 'bline-ctl.sh stop' <<<\"\$1\" && grep -q 'bline-ctl.sh start' <<<\"\$1\"" _ "$OUT"
chk "smoke test answered through the router" has "smoke test: the model answered"
chk "no key -> refused at the router" has "no key -> refused (401)"
chk "no key -> 401, checked here too" bash -c "[ \$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$((BP+10))/v1/models) = 401 ]"
chk "no sudo used on a run that needs none" test "$(calls sudo)" = 0
chk "the header file with the key is not left behind" test ! -e "$D/home/.bline/hdr"
chk "BLINE_HOME is private (700)" test "$(stat -c %a "$D/home/.bline")" = 700
A=$(authfile)
chk "router serves /v1/models with the key" bash -c "curl -fsS -m 5 -H @'$A' http://127.0.0.1:$((BP+10))/v1/models | grep -q qwen4-35b-a3b"
CTL="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=0 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
chk "ctl status: all healthy" $CTL status
# kill copy2 hard: the supervisor must bring it back
pid=$(cat "$D/home/.bline/run/copy2.pid"); kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid"; sleep 0.5
chk "copy2 is down after kill" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health"
for _ in $(seq 1 15); do curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health >/dev/null 2>&1 && break; sleep 1; done
chk "supervisor restarted copy2" curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health
chk "router still answers after the restart" bash -c "curl -fsS -m 5 -H @'$A' http://127.0.0.1:$((BP+10))/v1/models"
# a copy that dies right at its start: retried after a growing pause, not in a tight loop
touch "$D/crash"; pid=$(cat "$D/home/.bline/run/copy2.pid"); kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid"
for _ in $(seq 1 10); do grep -q 'copy2 is down (died within' "$D/home/.bline/logs/supervisor.log" && break; sleep 1; done
chk "a copy that dies at its start is retried after a pause (15 s, growing), not in a loop" grep -q "copy2 is down (died within 2s of its start, 1 time(s) in a row; next try in 15s" "$D/home/.bline/logs/supervisor.log"
rm -f "$D/crash"
inst --yes --port $((BP+10))
chk "third run is idempotent: nothing fetched, built, baked again" bash -c "[ $RC = 0 ] && [ '$(calls get-neo)' = 1 ] && [ '$(calls bake)' = 1 ] && [ '$(calls build)' = 2 ] && [ \$(grep -c '^hf ' '$D/calls.log') = 2 ]"
chk "third run: copies kept answering (restarted with the same layout)" curl -fsS -m 2 http://127.0.0.1:$((BP+11))/health
$CTL stop >/dev/null 2>&1
chk "ctl stop: ports closed" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+10))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+11))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health"
$CTL start >/dev/null 2>&1; for _ in $(seq 1 20); do $CTL status >/dev/null 2>&1 && break; sleep 1; done
chk "ctl start brings everything back" $CTL status
n0=$(calls serve-); inst --yes --port $((BP+10))
chk "rerun with nothing changed and every copy healthy: nothing restarted" bash -c "[ $RC = 0 ] && grep -q 'not restarted' <<<\"\$1\" && [ '$(calls serve-)' = '$n0' ]" _ "$OUT"
# a new layout on a rerun: the old copies and router are stopped first
inst --yes --port $((BP+10)) --copies-of 1
chk "rerun with --copies-of 1: three 1-card copies run" bash -c "[ $RC = 0 ] && tail -n 3 '$D/calls.log' | grep -q '^serve-1card CARD=2 PORT=$((BP+13)) ' && curl -fsS -m 2 http://127.0.0.1:$((BP+13))/health"
WAIT=5 inst --yes --port $((BP+10)) --cards 1
chk "rerun with --cards 1: the old router is stopped and the single copy takes the port" bash -c "[ $RC = 0 ] && tail -n 1 '$D/calls.log' | grep -q '^serve-1card CARD=0 PORT=$((BP+10)) ' && curl -fsS -m 2 http://127.0.0.1:$((BP+10))/health"
chk "rerun with --cards 1: copies of the old layout are gone" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+13))/health && [ ! -e '$D/home/.bline/run/router.pid' ]"
chk "a single copy gets no XEN_OTHER_SERVER_OK" bash -c "tail -n 1 '$D/calls.log' | grep -q ' OK= '"
inst --yes --port $((BP+10))
inst --uninstall --dry-run
chk "uninstall --dry-run lists what goes and keeps the models" bash -c "grep -q 'keep model files' <<<\"\$1\" && grep -q 'remove $D/neo-26.44.40734.8\|remove $D/home/neo-26.44.40734.8' <<<\"\$1\"" _ "$OUT"
chk "uninstall --dry-run changed nothing" bash -c "test -e '$D/home/.bline/layout' && test -e '$D/home/neo-26.44.40734.8'"
sup=$(cat "$D/home/.bline/run/supervisor.pid")
inst --uninstall --yes
chk "uninstall: servers stopped (router, both copies, supervisor)" bash -c "! curl -fsS -m 2 http://127.0.0.1:$((BP+10))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+11))/health && ! curl -fsS -m 2 http://127.0.0.1:$((BP+12))/health && (! kill -0 $sup 2>/dev/null || grep -q '^State:[[:space:]]*Z' /proc/$sup/status 2>/dev/null)"
chk "uninstall: added driver folder, build dir, state, key removed" bash -c "[ ! -e '$D/home/neo-26.44.40734.8' ] && [ ! -e '$D/build' ] && [ ! -e '$D/home/.bline' ]"
chk "uninstall: model files kept (baked, source, drafter)" bash -c "[ -f '$D/home/models/qwen4-35b-a3b-w4/config.json' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B/config.json' ] && [ -f '$D/home/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors' ]"

machine pr 2; BLINE_PROBE_CMD="printf 'card 0: x\n'" inst --yes --port $((BP+50))
chk "probe without PCI addresses: warned, PCI order used, still serves" bash -c "[ $RC = 0 ] && grep -q 'xenithium-probe gave no PCI addresses (it shows 1 device(s))' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
echo "== sha mismatch stops; --purge-models; existing files are not removed"
machine sha 1; echo "0000000000000000000000000000000000000000000000000000000000000000  model-00001-of-00002.safetensors" > "$D/data/qwen4-35b-a3b.sha256"
inst --yes --port $((BP+20))
chk "wrong sha256 stops with what to do" bash -c "[ $RC != 0 ] && grep -q 'does not match its sha256\|do(es)\? not match\|a file does not match its sha256' <<<\"\$1\"" _ "$OUT"
machine one 1; inst --yes --port $((BP+30))
chk "1-card real run: single copy, no router, smoke test ok" bash -c "[ $RC = 0 ] && grep -q 'one copy: no router needed' <<<\"\$1\" && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "1-card run: serve-1card CARD=0 on the port itself" grep -q "^serve-1card CARD=0 PORT=$((BP+30)) " "$D/calls.log"
mkdir -p "$D/home/keepme"; : > "$D/home/keepme/mine"
inst --uninstall --yes --purge-models
chk "purge: downloaded and baked model files removed" bash -c "[ ! -e '$D/home/models-src/Qwen4-35B-A3B' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ] && [ ! -e '$D/home/models-src/Qwen4-35B-A3B-Dflash2' ]"
chk "purge: nothing else of the user's touched" test -e "$D/home/keepme/mine"
machine own 1; mkdir -p "$D/home/my"; ( cd "$D/home/my"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
inst --yes --port $((BP+40)) --model-dir "$D/home/my"; inst --uninstall --yes --purge-models
chk "files given with --model-dir are never deleted, even with --purge-models" bash -c "[ -f '$D/home/my/bf/config.json' ] && [ -f '$D/home/my/dr/model.safetensors' ]"
chk "own files: the BF16 source was baked, not downloaded" bash -c "[ \$(grep -c '^hf ' '$D/calls.log') = 0 ] && grep -q '^bake SRC=$D/home/my/bf ' '$D/calls.log'"
machine sha2 1; echo "0000000000000000000000000000000000000000000000000000000000000000  model-00001-of-00002.safetensors" > "$D/data/qwen4-35b-a3b.sha256"
inst --yes --port $((BP+20)); inst --yes --port $((BP+20))
chk "wrong sha256, run again without fixing: stops again, nothing baked" bash -c "[ $RC != 0 ] && grep -q 'does not match its sha256' <<<\"\$1\" && [ '$(calls bake)' = 0 ]" _ "$OUT"

echo "== card numbers, hosts, pid files, clocks, disk, guards"
# another Intel GPU first in Level Zero order: the copies must get the Level Zero numbers of the B70s
machine igpu 3
BLINE_PROBE_CMD="$(declare -f probe_out); probe_out 0000:00:02.0 0000:03:00.0 0000:04:00.0 0000:05:00.0" inst --yes --port $((BP+60))
chk "iGPU seen by Level Zero first: copies use Level Zero numbers 1,2 and 3 (matched by PCI address)" bash -c "[ $RC = 0 ] && grep -q '^serve-2card CARDS=1,2 PORT=$((BP+61)) ' '$D/calls.log' && grep -q '^serve-1card CARD=3 PORT=$((BP+62)) ' '$D/calls.log' && grep -q 'numbers the cards differently' <<<\"\$1\"" _ "$OUT"
chk "cards with peer access: no warning" hasnt "cannot reach each other"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine nopeer 2
BLINE_PROBE_CMD="PEER=no; $(declare -f probe_out); probe_out 0000:03:00.0 0000:04:00.0" inst --yes --port $((BP+66))
chk "a 2-card copy whose cards have no peer access: warned, with the way out" bash -c "grep -q 'copy1: cards 0,1 cannot reach each other' <<<\"\$1\" && grep -q -- '--copies-of 1 avoids it' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine nol0 2
BLINE_PROBE_CMD="$(declare -f probe_out); probe_out 0000:03:00.0" WAIT=5 inst --yes --port $((BP+64))
chk "a card Level Zero does not see: stops before serving, names its PCI address" bash -c "[ $RC != 0 ] && grep -q 'Level Zero does not see the card(s) at 0000:04:00.0' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
# --host: behind a router the copies stay on 127.0.0.1; a single copy listens on the host itself
machine host3 3; inst --yes --port $((BP+70)) --host 127.0.0.2
chk "--host 127.0.0.2, 3 cards: router on 127.0.0.2, copies on 127.0.0.1, smoke test ok" bash -c "[ $RC = 0 ] && curl -fsS -m 2 http://127.0.0.2:$((BP+70))/health && ! grep '^serve-' '$D/calls.log' | grep -qv ' HOST=127.0.0.1 ' && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine host1 1; inst --yes --port $((BP+74)) --host 127.0.0.2
chk "--host 127.0.0.2, 1 card: the copy listens there and is checked there" bash -c "[ $RC = 0 ] && grep -q '^serve-1card CARD=0 PORT=$((BP+74)) HOST=127.0.0.2 ' '$D/calls.log'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# pid files that name someone else's process (after a reboot pids are reused): never signalled
machine stale 1; inst --yes --port $((BP+76)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
setsid sleep 300 </dev/null >/dev/null 2>&1 & other=$!; sleep 0.3
echo "$other" > "$D/home/.bline/run/supervisor.pid"; echo "$other" > "$D/home/.bline/run/copy1.pid"
BLINE_HOME=$D/home/.bline BLINE_STOP_WAIT=2 "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
chk "bline-ctl stop never signals a process that is not ours (stale pid files)" kill -0 "$other"
echo "$other" > "$D/home/.bline/run/supervisor.pid"
chk "a stale supervisor pid file does not count as running" bash -c "env BLINE_HOME='$D/home/.bline' '$RR/scripts/bline-ctl.sh' status | grep -q 'supervisor: not running'"
inst --yes --port $((BP+76))
chk "install with a stale pid file: not mistaken for running, the unrelated process lives" bash -c "[ $RC = 0 ] && kill -0 $other"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1; kill "$other" 2>/dev/null
# card clocks: only the cards in use (drm numbers do not follow PCI order)
CLOCKS=1 machine clk 3; inst --dry-run --port $BP --cards 2
chk "clocks: planned for the 2 cards in use only (4 clock folders), not all 3" has "in 4 clock folder(s) of the 2 card(s)"
mkdir -p "$D/home/.bline"; echo "done:checks" > "$D/home/.bline/state"
printf '%s\n' "$D/sys/class/drm/card1/device/tile0/gt0/freq0/min_freq 1200" '/tmp/evil/min_freq 1200' "$D/sys/a/min_freq 12;reboot" "$D/sys/../etc/x/min_freq 1" > "$D/home/.bline/clocks.saved"
echo powersave > "$D/home/.bline/aspm.saved"
inst --uninstall --dry-run
chk "uninstall: clocks restored only from valid lines (sysfs min_freq, a number), via sudo tee" bash -c "grep -q 'restore $D/sys/class/drm/card1/device/tile0/gt0/freq0/min_freq to 1200' <<<\"\$1\" && [ \$(grep -c 'skipped a bad line' <<<\"\$1\") = 3 ] && grep -q 'restore the PCIe power policy to powersave' <<<\"\$1\"" _ "$OUT"
# disk: a download that stopped half way counts what it already has
machine dsk 2; DISK=193 inst --dry-run --port $BP
chk "disk: 193 GiB free and nothing downloaded yet: stops (needs about 194)" bash -c "[ $RC != 0 ] && grep -q 'GiB are needed' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/models-src/Qwen4-35B-A3B"; fallocate -l 1G "$D/home/models-src/Qwen4-35B-A3B/model-00001-of-00033.safetensors" 2>/dev/null || head -c 1073741824 /dev/zero > "$D/home/models-src/Qwen4-35B-A3B/model-00001-of-00033.safetensors"
DISK=193 inst --dry-run --port $BP
chk "disk: the same with 1 GiB already downloaded: resumes (the part on disk is counted)" bash -c "[ $RC = 0 ] && grep -q 'disk: enough room' <<<\"\$1\"" _ "$OUT"
rm -rf "$D/home/models-src"
# the bake never writes into a folder that holds another model
machine mo 1; mkdir -p "$D/home/models/qwen4-35b-a3b-w4"; echo '{"architectures":["LlamaForCausalLM"]}' > "$D/home/models/qwen4-35b-a3b-w4/config.json"
inst --dry-run --port $BP
chk "the bake target holds another model: stops before anything" bash -c "[ $RC != 0 ] && grep -q 'holds another model' <<<\"\$1\"" _ "$OUT"
# a download cut half way is still removed by --uninstall --purge-models
machine part 1; touch "$D/hf-fail"; inst --yes --port $((BP+78))
chk "a download cut half way stops the run" bash -c "[ $RC != 0 ] && [ -e '$D/home/models-src/Qwen4-35B-A3B/part.incomplete' ]"
inst --uninstall --yes --purge-models
chk "...and --uninstall --purge-models removes the half-done download too" test ! -e "$D/home/models-src/Qwen4-35B-A3B"
# your own models/qwen4-35b-a3b.env: kept before the first start, put back by --uninstall
machine envb 1; echo "MINE=1" > "$RR/models/qwen4-35b-a3b.env"; inst --yes --port $((BP+80))
chk "your models/qwen4-35b-a3b.env is kept as .before-bline" bash -c "[ $RC = 0 ] && grep -qx MINE=1 '$RR/models/qwen4-35b-a3b.env.before-bline'"
echo "SERVE=1" > "$RR/models/qwen4-35b-a3b.env"   # what a serve script writes
inst --uninstall --yes
chk "--uninstall puts your models/qwen4-35b-a3b.env back" bash -c "grep -qx MINE=1 '$RR/models/qwen4-35b-a3b.env' && [ ! -e '$RR/models/qwen4-35b-a3b.env.before-bline' ]"
rm -f "$RR/models/qwen4-35b-a3b.env"
# guards
machine root 1; printf '#!/bin/sh\n[ "$1" = -u ] && echo 0 || /usr/bin/id "$@"\n' > "$D/bin/id"; chmod +x "$D/bin/id"; inst --dry-run --port $BP
chk "run as root: refused (it asks for sudo itself)" bash -c "[ $RC = 2 ] && grep -q 'not as root' <<<\"\$1\"" _ "$OUT"
rm -f "$D/bin/id"
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home" "$RR/scripts/install.sh" --dry-run 2>&1 </dev/null); RC=$?
chk "BLINE_HOME=\$HOME: refused" bash -c "[ $RC = 2 ] && grep -q 'use a folder of its own' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/notours/logs"; : > "$D/home/notours/logs/keep"
OUT=$(env HOME="$D/home" BLINE_HOME="$D/home/notours" "$RR/scripts/install.sh" --uninstall --yes 2>&1 </dev/null); RC=$?
chk "uninstall with a BLINE_HOME that holds no B-Line state: removes nothing" bash -c "[ $RC = 0 ] && [ -e '$D/home/notours/logs/keep' ]"
machine srvenv 1; echo "XEN_PORT=1" > "$RR/server.env"; inst --dry-run --port $BP; rm -f "$RR/server.env"
chk "a server.env in the repo: said that the copies do not use it" has "server.env is not used by the B-Line copies"
SPILLG=off machine sp 1; SPILLG=off inst --dry-run --port $BP
chk "BLINE_SPILL_GIB=off: no KV spill flags" bash -c "grep -q 'KV spill: off' <<<\"\$1\" && ! grep -q -- '--kv-spill-dir' <<<\"\$1\"" _ "$OUT"
machine nohdr 1; LIBS="libze_loader.so.1" inst --dry-run --port $BP
chk "system Level Zero loader without its headers (no libze-dev): the loader is built" has "build-ze-loader.sh"
# clocks for real on the fake sysfs (the fake sudo carries out "tee" into the fake machine only)
CLOCKS=1 machine clk2 2; inst --yes --sudo --port $((BP+84))
mins() { cat "$D"/sys/bus/pci/devices/*/tile0/gt*/freq0/min_freq | sort -u | tr '\n' ' '; }
chk "--sudo: min clock = max clock on both cards, old values kept, PCIe policy performance" bash -c "[ $RC = 0 ] && [ '$(mins)' = '2800 ' ] && [ \$(wc -l < '$D/home/.bline/clocks.saved') = 4 ] && ! grep -qv ' 1200$' '$D/home/.bline/clocks.saved' && grep -qx performance '$D/sys/module/pcie_aspm/parameters/policy' && grep -qx default '$D/home/.bline/aspm.saved'"
inst --yes --sudo --port $((BP+84))
chk "rerun: clocks already at maximum, nothing written" bash -c "grep -q 'already at their maximum' <<<\"\$1\" && [ \$(grep -c '^sudo tee' '$D/calls.log') = 5 ]" _ "$OUT"
for f in "$D"/sys/bus/pci/devices/*/tile0/gt*/freq0/min_freq; do echo 1200 > "$f"; done   # a reboot
inst --yes --sudo --port $((BP+84))
chk "after a reboot: clocks set again, the saved old values not overwritten" bash -c "[ '$(mins)' = '2800 ' ] && [ \$(wc -l < '$D/home/.bline/clocks.saved') = 4 ] && ! grep -qv ' 1200$' '$D/home/.bline/clocks.saved'"
inst --uninstall --yes --sudo
chk "uninstall --sudo: clocks and PCIe policy back to the old values" bash -c "[ '$(mins)' = '1200 ' ] && grep -qx default '$D/sys/module/pcie_aspm/parameters/policy'"
# --model-dir files of another revision: a warning, the install goes on
machine rev 1; mkdir -p "$D/home/my"; ( cd "$D/home/my"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
echo "x" >> "$D/home/my/bf/model-00002-of-00002.safetensors"
inst --yes --port $((BP+86)) --model-dir "$D/home/my"
chk "--model-dir files that differ from the pinned revision: warned, the install goes on" bash -c "[ $RC = 0 ] && grep -q 'differ from revision 849378c8db0d' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# bline-ctl refuses to start a server without its key; stop works without a layout
machine nokey 1; inst --yes --port $((BP+88)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
: > "$D/home/.bline/api-key"; OUT=$(BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" start 2>&1); RC=$?
chk "bline-ctl start with an empty key file: refused (a server must never run without the key)" bash -c "[ $RC != 0 ] && grep -q 'missing or empty' <<<\"\$1\"" _ "$OUT"
rm -f "$D/home/.bline/layout"; OUT=$(BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop 2>&1); RC=$?
chk "bline-ctl stop without a layout: works from the pid files" bash -c "[ $RC = 0 ] && grep -q stopped <<<\"\$1\"" _ "$OUT"
chk "the fake sudo was never asked for anything but tee into a fake machine" bash -c "! grep -rh '^sudo ' '$W'/*/calls.log 2>/dev/null | grep -qv '^sudo tee '"

echo "== --pci, busy cards, --share-host, --no-serve, several --model-dir"
machine pci4 4; inst --dry-run --port $BP --pci 05:00.0,0000:03:00.0
chk "--pci: exactly the cards given, in that order (PCI places 2,0: one 2-card copy)" bash -c "grep -q 'using 2 of the 4 cards (--pci, in this order): 0000:05:00.0 0000:03:00.0' <<<\"\$1\" && grep -q 'copy1: card(s) 2,0  port $BP' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\"" _ "$OUT"
inst --dry-run --port $BP --pci 06:00.0,04:00.0 --copies-of 1
chk "--pci --copies-of 1: two 1-card copies on the given cards behind the router" bash -c "grep -q 'copy1: card(s) 3  port $((BP+1))' <<<\"\$1\" && grep -q 'copy2: card(s) 1  port $((BP+2))' <<<\"\$1\" && grep -q 'router: port $BP' <<<\"\$1\"" _ "$OUT"
inst --dry-run --port $BP --pci 09:00.0
chk "--pci with an address that is not a B70 / B65: stops, names it" bash -c "[ $RC != 0 ] && grep -q -- '--pci 0000:09:00.0: no Arc Pro B70 / B65 at that address' <<<\"\$1\"" _ "$OUT"
inst --dry-run --pci c3
chk "--pci with something that is not a PCI address: refused" bash -c "[ $RC = 2 ] && grep -q 'is not a PCI address' <<<\"\$1\"" _ "$OUT"
inst --dry-run --pci 03:00.0,03:00.0
chk "--pci with a card twice: refused" bash -c "[ $RC = 2 ] && grep -q 'listed twice' <<<\"\$1\"" _ "$OUT"
inst --dry-run --pci 03:00.0 --cards 1
chk "--pci with --cards: refused" bash -c "[ $RC = 2 ] && grep -q 'not both' <<<\"\$1\"" _ "$OUT"
# render nodes (reverse PCI order): 03 -> renderD131, 04 -> 130, 05 -> 129, 06 -> 128
# with --pci / --share-host the card numbers must come from the probe (never guessed): a fake probe of this machine
BLINE_PROBE_CMD="PROBE_LOG=/dev/null; $(declare -f probe_out probe_mask); probe_mask 0000:03:00.0 0000:04:00.0 0000:05:00.0 0000:06:00.0"
RENDER=1 machine busy4 4; hold "$D/dev/dri/renderD130"; H1=$HP
inst --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "a card another program has open: stops in the checks, names the card and the pid, nothing fetched" bash -c "[ $RC != 0 ] && grep -q 'card(s) in use by another program: 0000:04:00.0 (pid $H1 sleep)' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
inst --yes --port $((BP+90)) --pci 04:00.0,05:00.0 --no-serve
chk "--no-serve: a busy card is only warned about; steps 1-5 run; nothing is started" bash -c "[ $RC = 0 ] && grep -q 'it has to be sorted out before you serve' <<<\"\$1\" && grep -q 'Stopped before serving (--no-serve)' <<<\"\$1\" && grep -qx done:bake '$D/home/.bline/state' && ! grep -q '^serve-' '$D/calls.log' && [ ! -e '$D/home/.bline/layout' ]" _ "$OUT"
chk "--no-serve: built, model found or fetched, baked (one call each)" bash -c "[ '$(calls build)' = 1 ] && [ '$(calls bake)' = 1 ] && [ '$(calls get-neo)' = 1 ]"
inst --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "serving while the card is still busy: stops again" bash -c "[ $RC != 0 ] && grep -q 'in use by another program' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
kill "$H1"; wait "$H1" 2>/dev/null
inst --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "card free again: serves on the given cards, nothing built or baked again" bash -c "[ $RC = 0 ] && grep -q '^serve-2card CARDS=1,2 PORT=$((BP+90)) ' '$D/calls.log' && [ '$(calls build)' = 1 ] && [ '$(calls bake)' = 1 ] && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "the layout names each copy's render nodes" grep -qxF "copy copy1 1,2 $((BP+90)) $D/dev/dri/renderD130,$D/dev/dri/renderD129" "$D/home/.bline/layout"
hold "$D/dev/dri/renderD130" "$D/home/.bline:copy1"; inst --yes --port $((BP+90)) --pci 04:00.0,05:00.0
chk "a card open in one of our own copies is not 'busy' (rerun with the copies up)" bash -c "[ $RC = 0 ] && ! grep -q 'in use by another program' <<<\"\$1\"" _ "$OUT"
kill "$HP"; BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# another program on another card: needs --share-host
hold "$D/dev/dri/renderD128"; H2=$HP
inst --yes --port $((BP+92)) --pci 04:00.0,05:00.0
chk "another program on another card, no --share-host: stops and points to --share-host" bash -c "[ $RC != 0 ] && grep -q 'other GPU programs run on this machine (pid $H2 (sleep))' <<<\"\$1\" && grep -q 'pass --share-host' <<<\"\$1\"" _ "$OUT"
inst --yes --port $((BP+92)) --pci 04:00.0,05:00.0 --share-host
chk "--share-host: warned (what is shared, what can happen), serves on its own cards" bash -c "[ $RC = 0 ] && grep -q -- '--share-host: other GPU programs run on this machine (pid $H2 (sleep))' <<<\"\$1\" && grep -q 'a card or PCIe fault can stop every program' <<<\"\$1\" && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "--share-host: the single copy starts with XEN_OTHER_SERVER_OK=1, the layout says share_host=1" bash -c "tail -n 1 '$D/calls.log' | grep -q '^serve-2card CARDS=1,2 PORT=$((BP+92)) .* OK=1 ' && grep -qx share_host=1 '$D/home/.bline/layout'"
CTLB="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=0 BLINE_QUICK_DEATH=2 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
$CTLB stop >/dev/null 2>&1; hold "$D/dev/dri/renderD129"; H3=$HP; $CTLB start >/dev/null 2>&1
for _ in $(seq 1 10); do grep -q 'copy1 not started' "$D/home/.bline/logs/supervisor.log" 2>/dev/null && break; sleep 0.5; done
chk "bline-ctl: a copy is not started while another program has its card open (supervisor log names the pid)" bash -c "grep -q 'copy1 not started: its card(s) are open in another program (pid $H3 sleep' '$D/home/.bline/logs/supervisor.log' && ! curl -fsS -m 2 http://127.0.0.1:$((BP+92))/health"
$CTLB stop >/dev/null 2>&1; kill "$H2" "$H3" 2>/dev/null
# a xenithium-server B-Line did not start (a process named xenithium-serve)
RENDER=1 machine xs 3; mkdir -p "$W/xs-bin"; cp "$(command -v sleep)" "$W/xs-bin/xenithium-serve"; "$W/xs-bin/xenithium-serve" 300 & XS=$!; echo "$XS" >> "$W/holders.pid"; sleep 0.3
inst --yes --port $((BP+94))
chk "another xenithium-server, no --share-host: stops before anything" bash -c "[ $RC != 0 ] && grep -q 'other GPU programs run on this machine (pid $XS (xenithium-serve))' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
BLINE_PROBE_CMD="PROBE_LOG=/dev/null; $(declare -f probe_out probe_mask); probe_mask 0000:03:00.0 0000:04:00.0 0000:05:00.0" inst --yes --port $((BP+94)) --share-host
chk "another xenithium-server with --share-host: both copies start with XEN_OTHER_SERVER_OK=1" bash -c "[ $RC = 0 ] && grep '^serve-2card CARDS=0,1 ' '$D/calls.log' | grep -q ' OK=1 ' && grep '^serve-1card CARD=2 ' '$D/calls.log' | grep -q ' OK=1 '" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1; kill "$XS" 2>/dev/null
# --no-serve: a busy port is a warning
unset BLINE_PROBE_CMD
machine nsp 1; ( python3 -I -m http.server $BP --bind 127.0.0.1 >/dev/null 2>&1 & echo $! > "$W/busy.pid" )
for _ in $(seq 1 50); do (exec 3<>"/dev/tcp/127.0.0.1/$BP") 2>/dev/null && break; sleep 0.1; done; inst --yes --no-serve --port $BP
chk "--no-serve: a busy port is only warned about" bash -c "[ $RC = 0 ] && grep -q 'port(s) $BP already in use' <<<\"\$1\" && grep -q 'Stopped before serving' <<<\"\$1\"" _ "$OUT"
kill "$(cat "$W/busy.pid")" 2>/dev/null; rm -f "$W/busy.pid"
# --model-dir more than once
machine md2 2; mkdir -p "$D/home/a" "$D/home/b"
( cd "$D/home/a"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf ); ( cd "$D/home/b"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
inst --dry-run --port $BP --model-dir "$D/home/a" --model-dir "$D/home/b"
chk "--model-dir twice: the source in one folder, the drafter in the other, no download" bash -c "grep -q 'BF16 source found: $D/home/a/bf' <<<\"\$1\" && grep -q 'drafter: found $D/home/b/dr' <<<\"\$1\" && ! grep -q 'will download' <<<\"\$1\"" _ "$OUT"
# --pci: the probe looks at the chosen cards only when the PCI order guess holds; else at every card
machine pm 4; PROBE_LOG=$D/probe.log
BLINE_PROBE_CMD="PROBE_LOG=$PROBE_LOG; $(declare -f probe_out probe_mask); probe_mask 0000:03:00.0 0000:04:00.0 0000:05:00.0 0000:06:00.0" inst --yes --port $((BP+96)) --pci 06:00.0,04:00.0
chk "--pci: probe run with ZE_AFFINITY_MASK=1,3 only (the other cards not opened), copy on Level Zero 3,1" bash -c "[ $RC = 0 ] && [ \"\$(cat '$PROBE_LOG')\" = 1,3 ] && grep -q '^serve-2card CARDS=3,1 PORT=$((BP+96)) ' '$D/calls.log' && grep -q 'the other cards were not opened' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine pm2 4; PROBE_LOG=$D/probe.log
BLINE_PROBE_CMD="PROBE_LOG=$PROBE_LOG; $(declare -f probe_out probe_mask); probe_mask 0000:00:02.0 0000:03:00.0 0000:04:00.0 0000:05:00.0 0000:06:00.0" inst --yes --port $((BP+96)) --pci 06:00.0,04:00.0
chk "--pci with an iGPU first in Level Zero: the masked guess is caught, every card asked, copy on 4,2" bash -c "[ $RC = 0 ] && [ \"\$(paste -sd' ' '$PROBE_LOG')\" = '1,3 all' ] && grep -q '^serve-2card CARDS=4,2 PORT=$((BP+96)) ' '$D/calls.log' && grep -q 'asking about every card' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# a oneAPI in a conda environment (bin/icpx, lib/libdnnl.so, no oneDNN headers): XEN_ONEAPI finds it, XEN_DNNL_ROOT the headers
machine cond 1; mkdir -p "$D/conda/bin" "$D/conda/lib" "$D/dnnl/lib" "$D/dnnl/include/oneapi/dnnl"
cp "$D/oneapi/compiler/2026.2.0/bin/icpx" "$D/conda/bin/icpx"; : > "$D/conda/lib/libdnnl.so"; : > "$D/dnnl/lib/libdnnl.so"; : > "$D/dnnl/include/oneapi/dnnl/dnnl.hpp"
ONEAPI=$W/empty-oneapi XONE=$D/conda inst --yes --port $((BP+98))
chk "oneAPI via XEN_ONEAPI=<conda env>: found; oneDNN without headers stops before the build, names XEN_DNNL_ROOT" bash -c "[ $RC != 0 ] && grep -q 'oneAPI 2026.2 found' <<<\"\$1\" && grep -q 'has libdnnl.so but not its headers' <<<\"\$1\" && grep -q XEN_DNNL_ROOT <<<\"\$1\" && [ '$(calls build)' = 0 ]" _ "$OUT"
ONEAPI=$W/empty-oneapi XONE=$D/conda XDNNL=$D/dnnl inst --yes --port $((BP+98))
chk "...with XEN_DNNL_ROOT: builds and serves; the layout keeps both for later starts" bash -c "[ $RC = 0 ] && grep -q 'oneDNN found ($D/dnnl/lib' <<<\"\$1\" && grep -qxF 'xen_oneapi=$D/conda' '$D/home/.bline/layout' && grep -qxF 'xen_dnnl_root=$D/dnnl' '$D/home/.bline/layout'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# bline-ctl stop with BLINE_STOP_KILL=0: a copy that ignores SIGTERM is reported, never killed
machine nk 1; inst --yes --port $((BP+99)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
( export BLINE_TAG="$D/home/.bline:copy1"; trap '' TERM; exec setsid sleep 300 ) & TP=$!; echo "$TP" >> "$W/holders.pid"; echo "$TP" > "$D/home/.bline/run/copy1.pid"; sleep 0.3
OUT=$(BLINE_HOME=$D/home/.bline BLINE_STOP_WAIT=2 BLINE_STOP_KILL=0 "$RR/scripts/bline-ctl.sh" stop 2>&1); RC=$?
chk "bline-ctl stop, BLINE_STOP_KILL=0: a copy that outlives SIGTERM is named, not killed, exit 1" bash -c "[ $RC = 1 ] && grep -q 'copy1 (pid $TP) still runs 2 s after SIGTERM; not killed' <<<\"\$1\" && kill -0 $TP" _ "$OUT"
kill -9 "$TP" 2>/dev/null; wait "$TP" 2>/dev/null
# BLINE_RETRY_MIN: a copy that ran a while and died is started again only after that many seconds
CTLR="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=0 BLINE_QUICK_DEATH=2 BLINE_RETRY_MIN=4 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
rm -f "$D/home/.bline/logs/supervisor.log"; $CTLR start >/dev/null 2>&1
for _ in $(seq 1 20); do curl -fsS -m 2 http://127.0.0.1:$((BP+99))/health >/dev/null 2>&1 && break; sleep 0.5; done; sleep 3
pid=$(cat "$D/home/.bline/run/copy1.pid"); kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid"; t0=$(date +%s)
for _ in $(seq 1 30); do [ "$(grep -c 'started copy1' "$D/home/.bline/logs/supervisor.log")" = 2 ] && break; sleep 0.5; done; t1=$(date +%s)
chk "BLINE_RETRY_MIN=4: a copy that died after running is started again only after 4 s, and says why" bash -c "grep -q 'copy1 is down (next try in 4s: BLINE_RETRY_MIN' '$D/home/.bline/logs/supervisor.log' && [ $((t1 - t0)) -ge 3 ] && [ \$(grep -c 'started copy1' '$D/home/.bline/logs/supervisor.log') = 2 ]"
$CTLR stop >/dev/null 2>&1
# BLINE_STAGGER: a pause between two copy starts, none after the last one (the router starts right after it; it used to
# wait one more stagger, and the installer's 30 s wait for the router ran out with BLINE_STAGGER=60)
machine stg 2; inst --yes --port $((BP+100)) --copies-of 1
chk "first run: no 'stop what an earlier run started' (nothing ran before)" bash -c "[ $RC = 0 ] && ! grep -q 'stop what an earlier run started' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
CTLS="env BLINE_HOME=$D/home/.bline BLINE_TICK=1 BLINE_STAGGER=3 BLINE_STOP_WAIT=3 $RR/scripts/bline-ctl.sh"
rm -f "$D/home/.bline/logs/supervisor.log"; $CTLS start >/dev/null 2>&1
for _ in $(seq 1 30); do grep -q 'started router' "$D/home/.bline/logs/supervisor.log" 2>/dev/null && break; sleep 0.5; done
st() { local l; l=$(grep -m1 "started $1" "$D/home/.bline/logs/supervisor.log" 2>/dev/null | cut -c1-19); [ -n "$l" ] && date -d "$l" +%s || echo 0; }
t1=$(st copy1); t2=$(st copy2); t3=$(st router)
chk "BLINE_STAGGER=3: copy2 starts >= 3 s after copy1, the router at once after copy2" bash -c "[ $t1 -gt 0 ] && [ $((t2 - t1)) -ge 3 ] && [ $t3 -gt 0 ] && [ $((t3 - t2)) -le 1 ]"
inst --yes --port $((BP+100)) --copies-of 1
chk "rerun while serving: not restarted, router smoke test passes" bash -c "[ $RC = 0 ] && grep -q 'already serving with this layout' <<<\"\$1\" && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
$CTLS stop >/dev/null 2>&1

echo "== review fixes: card numbers never guessed with --pci / --share-host, --model-dir never written, stop that fails"
# --pci or --share-host: a probe that cannot tell the card numbers stops (a guess could pick another program's card)
machine prs 4; BLINE_PROBE_CMD="printf 'card 0: x\n'" inst --yes --port $((BP+102)) --pci 05:00.0,06:00.0
chk "--pci, probe without PCI addresses: stops before serving (numbers never guessed)" bash -c "[ $RC != 0 ] && grep -q 'never guessed' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
RENDER=1 machine prs2 2; BLINE_PROBE_CMD="printf 'card 0: x\n'" inst --yes --port $((BP+102)) --share-host
chk "--share-host, probe without PCI addresses: stops before serving" bash -c "[ $RC != 0 ] && grep -q 'never guessed' <<<\"\$1\" && ! grep -q '^serve-' '$D/calls.log'" _ "$OUT"
# a probe that ignores ZE_AFFINITY_MASK (prints every card): the masked check must not pass by chance
machine pig 4; PROBE_LOG=$D/probe.log
BLINE_PROBE_CMD="PROBE_LOG=$PROBE_LOG; $(declare -f probe_out); echo \${ZE_AFFINITY_MASK:-all} >> $PROBE_LOG; probe_out 0000:05:00.0 0000:06:00.0 0000:03:00.0 0000:04:00.0" inst --yes --port $((BP+102)) --pci 05:00.0,06:00.0
chk "--pci, probe that ignores the mask: not taken as checked, every card asked, copy on Level Zero 0,1" bash -c "[ $RC = 0 ] && [ \"\$(paste -sd' ' '$PROBE_LOG')\" = '2,3 all' ] && grep -q '^serve-2card CARDS=0,1 PORT=$((BP+102)) ' '$D/calls.log'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# --share-host needs each card's render node (the only guard of B-Line's cards beside other programs)
machine nrn 2; inst --dry-run --port $BP --share-host
chk "--share-host, a card with no render node: named (a stop in a real run)" bash -c "grep -q 'no render node found for card(s) 0000:03:00.0 0000:04:00.0' <<<\"\$1\"" _ "$OUT"
inst --yes --port $BP --share-host
chk "...real run: stops before anything is fetched" bash -c "[ $RC != 0 ] && grep -q 'no render node found' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
# --model-dir is only read: the bake never redoes a partial bake inside it, a download never resumes inside it
machine mdw 1; MO=$D/home/models/qwen4-35b-a3b-w4; mkdir -p "$MO" "$D/home/a"
( cd "$MO"; OUT=$PWD FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" ); rm "$MO/experts-L01.safetensors"
( cd "$D/home/a"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-Dflash2 --local-dir dr )
before=$(cd "$MO" && find . -type f -printf '%p %s %T@\n' | sort | sha256sum)
inst --yes --port $((BP+104)) --model-dir "$MO" --model-dir "$D/home/a"
after=$(cd "$MO" && find . -type f -printf '%p %s %T@\n' | sort | sha256sum)
chk "--model-dir = the bake target with a partial bake in it: stops, nothing baked, its files unchanged" bash -c "[ $RC != 0 ] && grep -q -- '--model-dir $MO is only read, but the installer would write $MO' <<<\"\$1\" && [ '$(calls bake)' = 0 ] && [ '$before' = '$after' ]" _ "$OUT"
inst --dry-run --port $((BP+104)) --model-dir "$D/home"
chk "--model-dir above the bake target, a partial bake of yours in it: named (not redone in place)" bash -c "grep -q -- '--model-dir $D/home is only read, but the installer would write $MO' <<<\"\$1\"" _ "$OUT"
rm -rf "$MO" "$MO.work"; inst --dry-run --port $((BP+104)) --model-dir "$D/home"
chk "--model-dir above a new bake target: allowed (a new folder of the installer's own; your files untouched)" bash -c "[ $RC = 0 ] && ! grep -q 'is only read' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/src/Qwen4-35B-A3B"; : > "$D/home/src/Qwen4-35B-A3B/part.incomplete"
inst --dry-run --port $((BP+104)) --model-dir "$D/home/src" --models-dir "$D/home"
chk "--model-dir with a half download where the installer would download: named, not resumed into" bash -c "grep -q -- '--model-dir $D/home/src is only read, but the installer would write $D/home/src/Qwen4-35B-A3B' <<<\"\$1\"" _ "$OUT"
# a copy that outlives SIGTERM with BLINE_STOP_KILL=0: --uninstall and a rerun stop and remove nothing
machine unk 1; inst --yes --port $((BP+106)); BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
( export BLINE_TAG="$D/home/.bline:copy1"; trap '' TERM; exec setsid sleep 300 ) & TP=$!; echo "$TP" >> "$W/holders.pid"; echo "$TP" > "$D/home/.bline/run/copy1.pid"; sleep 0.3
BLINE_STOP_KILL=0 BLINE_STOP_WAIT=2 inst --yes --port $((BP+106))
chk "rerun, an earlier copy does not stop (BLINE_STOP_KILL=0): stops, the layout is not replaced, nothing started" bash -c "[ $RC != 0 ] && grep -q 'did not all stop' <<<\"\$1\" && [ -e '$D/home/.bline/layout.new' ] && kill -0 $TP && [ \$(grep -c '^serve-' '$D/calls.log') = 1 ]" _ "$OUT"
BLINE_STOP_KILL=0 BLINE_STOP_WAIT=2 inst --uninstall --yes
chk "--uninstall, a copy does not stop (BLINE_STOP_KILL=0): stops, removes nothing (pid file, key, driver kept)" bash -c "[ $RC != 0 ] && grep -q 'nothing was removed' <<<\"\$1\" && [ -f '$D/home/.bline/run/copy1.pid' ] && [ -f '$D/home/.bline/api-key' ] && [ -e '$D/home/neo-26.44.40734.8' ] && kill -0 $TP" _ "$OUT"
kill -9 "$TP" 2>/dev/null; wait "$TP" 2>/dev/null
inst --uninstall --yes
chk "...once it is gone: --uninstall removes everything it added" bash -c "[ $RC = 0 ] && [ ! -e '$D/home/.bline' ] && [ ! -e '$D/home/neo-26.44.40734.8' ]" _ "$OUT"
# the one multi-copy layout we measured is labelled measured, the others stay estimates
machine m21 2; inst --dry-run --port $BP --copies-of 1
chk "2 cards as 2 x 1: the measured total, not an estimate" bash -c "grep -q '1,557-1,570 tok/s at 16 users per copy (measured' <<<\"\$1\" && ! grep -q 'ESTIMATE ONLY' <<<\"\$1\"" _ "$OUT"

echo "== pre-baked download (default once a revision is pinned), --from-source"
REV=0123456789abcdef0123456789abcdef01234567
machine pb0 2; inst --yes --no-serve --port $((BP+120))
chk "placeholder revision: plain message, falls back to the from-source path (Qwen download + bake)" bash -c "[ $RC = 0 ] && grep -q 'pre-baked model download is not available in this version yet' <<<\"\$1\" && grep -q 'hf download Qwen/Qwen4-35B-A3B --revision' '$D/calls.log' && ! grep -q 'B-Line-int4' '$D/calls.log' && [ '$(calls bake)' = 1 ]" _ "$OUT"
machine pb1 2; BREV=not-a-commit inst --dry-run --port $((BP+120))
chk "a revision that is not 40 hex digits counts as not set (falls back)" has "not available in this version yet"
machine pb2 2; BREV=$REV inst --dry-run --port $((BP+120))
chk "dry-run with a revision: plans the pre-baked download, no BF16 download, no bake, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'will download the pre-baked 4-bit model nxtlvltech/Qwen4-35B-A3B-B-Line-int4' <<<\"\$1\" && grep -q 'revision 0123456789ab' <<<\"\$1\" && grep -q 'hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int4 --revision $REV --local-dir .*qwen4-35b-a3b-w4.part' <<<\"\$1\" && ! grep -q 'download Qwen4-35B-A3B' <<<\"\$1\" && ! grep -q 'plan.*bake\|+ bake' <<<\"\$1\" && [ -z \"\$(find '$D/home' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
chk "dry-run with a revision: the checks are announced (sha256, listed files only, rename)" bash -c "grep -q 'check sha256 of the pre-baked model files against qwen4-35b-a3b-bline-int4.sha256' <<<\"\$1\" || grep -q 'sha256 of every file' <<<\"\$1\"" _ "$OUT"
DISK=65 BREV=$REV inst --dry-run --port $((BP+120))
chk "disk, pre-baked: 65 GiB free is too little (60 for the model + 1 drafter + 5 spare), numbers named" bash -c "[ $RC != 0 ] && grep -q 'about 61 GiB are needed (pre-baked model 60 GiB, drafter 1 GiB)' <<<\"\$1\"" _ "$OUT"
DISK=66 BREV=$REV inst --dry-run --port $((BP+120))
chk "disk, pre-baked: 66 GiB free is enough (not the 194 of the from-source path)" bash -c "[ $RC = 0 ] && grep -q 'disk: enough room (need about 1 GiB for downloads and 60 GiB for the pre-baked model' <<<\"\$1\"" _ "$OUT"
DISK=193 BREV=$REV inst --dry-run --port $((BP+120)) --from-source
chk "disk, --from-source: unchanged (193 GiB is too little)" bash -c "[ $RC != 0 ] && grep -q 'BF16 source 109 GiB, baking 80 GiB' <<<\"\$1\"" _ "$OUT"
BREV=$REV inst --yes --no-serve --port $((BP+120))
chk "pre-baked: model downloaded at the pinned revision, checked, in place; no BF16 download, no bake" bash -c "[ $RC = 0 ] && grep -q 'hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int4 --revision $REV --local-dir $D/home/models/qwen4-35b-a3b-w4.part' '$D/calls.log' && ! grep -q 'hf download Qwen/' '$D/calls.log' && [ '$(calls bake)' = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/experts-L01.safetensors' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4.part' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4/.cache' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4/.gitattributes' ] && grep -qx done:bake '$D/home/.bline/state'" _ "$OUT"
chk "pre-baked: the drafter still comes from RadixArk at its pinned revision" grep -q 'hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7' "$D/calls.log"
chk "pre-baked: step 5 is skipped" has "baked model ready"
n0=$(calls "hf download nxtlvltech"); BREV=$REV inst --yes --no-serve --port $((BP+120)); n1=$(calls "hf download nxtlvltech")
chk "pre-baked: a rerun finds the model and downloads nothing" bash -c "[ $RC = 0 ] && [ '$n0' = 1 ] && [ '$n1' = 1 ]"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# files that must stop the install: nothing is renamed into place, nothing is baked, and a fixed rerun finishes
for mode in bad:"does not match its sha256" extra:"files that are not in the checksum list: evil.safetensors" link:"not a plain file: link.safetensors" sums:"differs from the one shipped" format:"not this installer's 4-bit format"; do
  k=${mode%%:*}; want=${mode#*:}
  machine "pbx$k" 2; echo "$k" > "$D/hf-bad"
  BREV=$REV inst --yes --no-serve --port $((BP+121))
  chk "pre-baked, $k: stops with the reason ($want); nothing in place, no bake, the part folder kept" bash -c "[ $RC != 0 ] && grep -qF -- \"\$2\" <<<\"\$1\" && grep -q 'Nothing was used' <<<\"\$1\" && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ] && [ -d '$D/home/models/qwen4-35b-a3b-w4.part' ] && [ '$(calls bake)' = 0 ] && ! grep -qx done:bake '$D/home/.bline/state'" _ "$OUT" "$want"
  rm -f "$D/hf-bad"; case $k in extra|link) rm -rf "$D/home/models/qwen4-35b-a3b-w4.part" ;; esac   # a stray file stays until you delete the part folder, as the message says
  BREV=$REV inst --yes --no-serve --port $((BP+121))
  chk "pre-baked, $k: after the cause is gone, the same command finishes (resumes in the part folder)" bash -c "[ $RC = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4.part' ]" _ "$OUT"
done
# ...and a stray file left in the part folder keeps stopping the install (it is never deleted for you)
machine pbstray 2; echo extra > "$D/hf-bad"; BREV=$REV inst --yes --no-serve --port $((BP+121)); rm -f "$D/hf-bad"; BREV=$REV inst --yes --no-serve --port $((BP+121))
chk "pre-baked, a stray file in the part folder: still stops after the cause is gone (delete the folder, as told)" bash -c "[ $RC != 0 ] && grep -q 'evil.safetensors' <<<\"\$1\" && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ]" _ "$OUT"
machine pbcut 2; touch "$D/hf-fail"; BREV=$REV inst --yes --no-serve --port $((BP+122))
chk "pre-baked, connection cut half way: stops, the half download is not taken for a model" bash -c "[ $RC != 0 ] && [ ! -e '$D/home/models/qwen4-35b-a3b-w4' ] && [ -d '$D/home/models/qwen4-35b-a3b-w4.part' ]" _ "$OUT"
BREV=$REV inst --dry-run --port $((BP+122))
chk "...a dry run then still plans the download (the part folder is not a model)" has "will download the pre-baked 4-bit model"
BREV=$REV inst --yes --no-serve --port $((BP+122))
chk "...the rerun finishes it (hf resumes)" bash -c "[ $RC = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/.bline-baked' ]" _ "$OUT"
machine pbfs 2; BREV=$REV inst --yes --no-serve --port $((BP+123)) --from-source
chk "--from-source with a revision pinned: today's path (Qwen BF16 download + bake), no pre-baked download" bash -c "[ $RC = 0 ] && grep -q 'hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920' '$D/calls.log' && ! grep -q 'B-Line-int4' '$D/calls.log' && [ '$(calls bake)' = 1 ] && ! grep -q 'pre-baked model download is not available' <<<\"\$1\"" _ "$OUT"
machine pbmine 2; mkdir -p "$D/home/a"; ( cd "$D/home/a"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B --local-dir bf )
BREV=$REV inst --yes --no-serve --port $((BP+124)) --model-dir "$D/home/a"
chk "pre-baked default, BF16 files already on disk: baked from them, nothing downloaded for the model" bash -c "[ $RC = 0 ] && [ '$(calls bake)' = 1 ] && ! grep -q 'B-Line-int4' '$D/calls.log' && ! grep -q 'hf download Qwen/' '$D/calls.log'" _ "$OUT"
machine pbown 2; mkdir -p "$D/home/models/qwen4-35b-a3b-w4"; echo x > "$D/home/models/qwen4-35b-a3b-w4/mine.txt"
BREV=$REV inst --yes --no-serve --port $((BP+125))
chk "pre-baked, a folder of yours at the target: stops, nothing deleted or downloaded" bash -c "[ $RC != 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w4/mine.txt' ] && ! grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
machine pbhave 2; mkdir -p "$D/home/b"; ( cd "$D/home/b"; PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download x/Qwen4-35B-A3B-B-Line-int4 --local-dir m; cd m && rm -rf .cache .gitattributes && : )
BREV=$REV inst --yes --no-serve --port $((BP+126)) --model-dir "$D/home/b"
chk "a baked model given with --model-dir is used as before: no download, no bake" bash -c "[ $RC = 0 ] && ! grep -q 'B-Line-int4' '$D/calls.log' && [ '$(calls bake)' = 0 ]" _ "$OUT"
# the checkout must contain the commit that added the format (a git checkout is asked; the fake git answers for the test)
machine pbgit 2; mkdir -p "$RR/.git"; printf '#!/bin/sh\n[ "$3" = cat-file ] && exit 1\nexit 0\n' > "$D/bin/git"; chmod +x "$D/bin/git"
BREV=$REV inst --yes --no-serve --port $((BP+127))
chk "pre-baked, a checkout without the format's commit: stops before any download, names --from-source" bash -c "[ $RC != 0 ] && grep -q 'does not contain commit 8c9e28b' <<<\"\$1\" && grep -q -- '--from-source' <<<\"\$1\" && ! grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
printf '#!/bin/sh\nexit 0\n' > "$D/bin/git"; BREV=$REV inst --yes --no-serve --port $((BP+127)); rmdir "$RR/.git"
chk "pre-baked, a checkout that has the commit: goes on" bash -c "[ $RC = 0 ] && grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
# an unfinished bake of ours at the target is removed only after the yes to the download
machine pbstale 2; MO=$D/home/models/qwen4-35b-a3b-w4; mkdir -p "$D/home/.bline"; ( cd "$D/home" && mkdir -p models && cd models && OUT=$MO FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" ); rm -f "$MO/experts-L01.safetensors"
printf 'model\t%s\n' "$MO" > "$D/home/.bline/added.list"
BREV=$REV inst --port $((BP+128))
chk "pre-baked, our unfinished bake at the target, no yes given (no terminal, no --yes): stops, the bake is kept" bash -c "[ $RC != 0 ] && [ -f '$MO/config.json' ] && ! grep -q 'B-Line-int4' '$D/calls.log'" _ "$OUT"
BREV=$REV inst --yes --no-serve --port $((BP+128))
chk "pre-baked, our unfinished bake at the target, with the yes: replaced by the download" bash -c "[ $RC = 0 ] && [ -f '$MO/.bline-baked' ] && [ -f '$MO/SHA256SUMS' ] && [ ! -e '$MO.work' ]" _ "$OUT"
chk "--help lists --from-source" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--from-source'"
if [ -f "$REPO/scripts/data/qwen4-35b-a3b-bline-int4.sha256" ]; then
  chk "the shipped checksum list has 63 entries and no path with .. or a leading /" bash -c "[ \$(wc -l < '$REPO/scripts/data/qwen4-35b-a3b-bline-int4.sha256') = 63 ] && ! awk '{print \$2}' '$REPO/scripts/data/qwen4-35b-a3b-bline-int4.sha256' | grep -E '(^/|\.\.)'"
fi

echo "== 8-bit experts (--bits 8)"
chk "--help lists --bits" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--bits 4|8'"
if [ -f "$REPO/scripts/data/qwen4-35b-a3b-bline-int8.sha256" ]; then
  chk "the shipped int8 checksum list has 60 entries and no path with .. or a leading /" bash -c "[ \$(wc -l < '$REPO/scripts/data/qwen4-35b-a3b-bline-int8.sha256') = 60 ] && ! awk '{print \$2}' '$REPO/scripts/data/qwen4-35b-a3b-bline-int8.sha256' | grep -E '(^/|\.\.)'"
fi
chk "install.sh pins both pre-baked models to a 40-hex revision" bash -c "grep -Eq '^BAKED_REV=\\\$\\{BLINE_BAKED_REV:-[0-9a-f]{40}\\}$' '$REPO/scripts/install.sh' && grep -Eq '^BAKED8_REV=\\\$\\{BLINE_BAKED8_REV:-[0-9a-f]{40}\\}$' '$REPO/scripts/install.sh'"
machine b8bad 2
inst --dry-run --bits 16
chk "--bits 16: refused (exit 2)" bash -c "[ $RC = 2 ] && grep -q -- '--bits must be 4 or 8' <<<\"\$1\"" _ "$OUT"
machine b8c1x 2; inst --dry-run --bits 8 --copies-of 1 --port $BP
chk "--bits 8 --copies-of 1 on 2 cards: two 1-card copies (cards 0 and 1), serve-1card, the measured one-card speeds in a warning, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && grep -q 'copy2: card(s) 1 ' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\" && ! grep -q 'serve-2card.sh' <<<\"\$1\" && grep -q 'warn.*8-bit on one card per copy: about 142 tok/s' <<<\"\$1\" && grep -q '183 tok/s together for 4 users' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
# --bits 4 is byte-for-byte unchanged from the default (1, 2 and 3 cards; both placeholder and pinned revision)
for n in 1 2 3; do
  machine "b4cmp$n" "$n"
  inst --dry-run --port $BP; out_def=$OUT; rc_def=$RC
  inst --dry-run --port $BP --bits 4; out_b4=$OUT; rc_b4=$RC
  chk "--bits 4 dry-run ($n cards, fallback): byte-for-byte identical to default" bash -c "[ '$rc_def' = 0 ] && [ '$rc_b4' = 0 ] && [ \"\$1\" = \"\$2\" ]" _ "$out_def" "$out_b4"
  BREV=$REV inst --dry-run --port $BP; out_def=$OUT; rc_def=$RC
  BREV=$REV inst --dry-run --port $BP --bits 4; out_b4=$OUT; rc_b4=$RC
  chk "--bits 4 dry-run ($n cards, pre-baked): byte-for-byte identical to default" bash -c "[ '$rc_def' = 0 ] && [ '$rc_b4' = 0 ] && [ \"\$1\" = \"\$2\" ]" _ "$out_def" "$out_b4"
done
machine b4run 2; inst --yes --no-serve --bits 4 --port $((BP+130))
chk "--bits 4 run: bakes into -w4 without BITS=8" bash -c "[ $RC = 0 ] && grep -q '^bake SRC=$D/home/models-src/Qwen4-35B-A3B OUT=$D/home/models/qwen4-35b-a3b-w4 BUILD=$D/build$' '$D/calls.log'"
# --bits 8 on one card: allowed, one 1-card copy with XEN_W8_ONE_CARD=1 and the -w8 name
machine b8one 1; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 1 card (dry-run): plans one 1-card copy, warns with the measured speeds (142 / 183, 16 users not measured), writes nothing" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'about 142 tok/s for one user' <<<\"\$1\" && grep -q '16 users not measured' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
inst --yes --bits 8 --port $((BP+136))
chk "--bits 8 on 1 card (real run): serve-1card with XEN_W8_ONE_CARD=1 on the w8 model, the smoke test and summary use qwen4-35b-a3b-w8" bash -c "[ $RC = 0 ] && grep -q '^serve-1card CARD=0 PORT=$((BP+136)) .* MODEL=$D/home/models/qwen4-35b-a3b-w8 .*W8ONE=1 ' '$D/calls.log' && ! grep -q '^serve-2card' '$D/calls.log' && grep -q 'smoke test: the model answered: \"hello from 1c-0-' <<<\"\$1\" && grep -q 'model name: qwen4-35b-a3b-w8;' <<<\"\$1\" && grep -q 'models/qwen4-35b-a3b-w8.env' '$D/home/.bline/added.list'" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
machine b8c1 2; inst --dry-run --bits 8 --cards 1 --port $BP
chk "--bits 8 --cards 1 on a 2-card machine: one 1-card copy" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\"" _ "$OUT"
inst --dry-run --bits 8 --pci 03:00.0 --port $BP
chk "--bits 8 --pci with 1 card: one 1-card copy" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\"" _ "$OUT"
# the RAM check for a 1-card 8-bit copy: 30 GB of experts + the 21 GB table + 8 GiB spare = 59 GiB
machine b8ram1 1 58; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 1 card with 58 GiB RAM: refused, plain message (about 30 GB of experts in RAM + 21 GB table, needs 59 GiB)" bash -c "[ $RC != 0 ] && grep -q 'keeps about 30 GB of experts in RAM' <<<\"\$1\" && grep -q 'at least 59 GiB free' <<<\"\$1\" && grep -q 'use 2 cards per copy' <<<\"\$1\"" _ "$OUT"
machine b8ram2 1 59; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 1 card with 59 GiB RAM: enough" bash -c "[ $RC = 0 ] && grep -q 'enough for a 1-card 8-bit copy' <<<\"\$1\"" _ "$OUT"
machine b8ram3 2 58; inst --dry-run --bits 8 --copies-of 1 --port $BP
chk "--bits 8 --copies-of 1 on 2 cards with 58 GiB RAM: refused (each 1-card copy needs the experts in RAM)" bash -c "[ $RC != 0 ] && grep -q 'at least 59 GiB free' <<<\"\$1\"" _ "$OUT"
machine b8ram4 2 100; inst --dry-run --bits 8 --copies-of 1 --port $BP
chk "--bits 8 --copies-of 1 on 2 cards with 100 GiB RAM: only one 1-card copy fits (59 + 51 = 110 needed for two), the rest said plainly" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0 ' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'RAM allows only 1 of 2 copies' <<<\"\$1\"" _ "$OUT"
machine b8ram5 2 30; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 2 cards with 30 GiB RAM: the 2-card copy needs only the table (21 + 8 = 29 GiB): enough" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1' <<<\"\$1\"" _ "$OUT"
# --bits 8 dry-run writes nothing (2, 3 and 4 cards)
for n in 2 3 4; do
  machine "b8dry$n" "$n"; inst --dry-run --bits 8 --port $BP
  chk "--bits 8 dry-run $n cards: exit 0, writes nothing" bash -c "[ $RC = 0 ] && [ -z \"\$(find '$D/home' '$D/build' '$RR/models' -mindepth 1 2>/dev/null)\" ]"
done
machine b8dry2check 2; inst --dry-run --bits 8 --port $BP
chk "--bits 8 dry-run: shows BITS=8 bake into qwen4-35b-a3b-w8 and 8-bit measured speeds (364 / 801)" bash -c "grep -q 'BITS=8 SRC=.* OUT=.*/qwen4-35b-a3b-w8 .*bake.sh' <<<\"\$1\" && grep -q '1 user 364 tok/s' <<<\"\$1\" && grep -q '801 tok/s' <<<\"\$1\"" _ "$OUT"
machine b8dry3check 3; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 3 cards: a 2-card copy (cards 0,1) plus a 1-card copy (card 2), one router, both speeds shown" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1' <<<\"\$1\" && grep -q 'copy2: card(s) 2 ' <<<\"\$1\" && grep -q 'router: port' <<<\"\$1\" && grep -q 'serve-2card.sh' <<<\"\$1\" && grep -q 'serve-1card.sh' <<<\"\$1\" && grep -q 'one user 364 tok/s' <<<\"\$1\" && grep -q 'about 142 tok/s' <<<\"\$1\"" _ "$OUT"
machine b8ram6 3 79; inst --dry-run --bits 8 --port $BP
chk "--bits 8 on 3 cards with 79 GiB RAM: the 2-card copy fits, the 1-card copy (needs 51 more) does not: said plainly" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'RAM allows only 1 of 2 copies' <<<\"\$1\"" _ "$OUT"
# --bits 8 with a placeholder BAKED8_REV (BREV8 unset in these tests) falls back to from-source with BITS=8
machine b8fb 2; inst --yes --bits 8 --port $((BP+132))
chk "--bits 8 with placeholder BAKED8_REV: plain message, falls back to from-source with BITS=8, serves -w8" bash -c "[ $RC = 0 ] && grep -q 'pre-baked model download is not available in this version yet' <<<\"\$1\" && grep -q 'hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920' '$D/calls.log' && ! grep -q 'B-Line-int8' '$D/calls.log' && grep -q '^bake BITS=8 SRC=$D/home/models-src/Qwen4-35B-A3B OUT=$D/home/models/qwen4-35b-a3b-w8 BUILD=$D/build$' '$D/calls.log' && grep -q '^serve-2card CARDS=0,1 PORT=$((BP+132)) .* MODEL=$D/home/models/qwen4-35b-a3b-w8 ' '$D/calls.log' && grep -q 'smoke test: the model answered' <<<\"\$1\"" _ "$OUT"
chk "--bits 8: the smoke test and the summary use the -w8 preset's served name (qwen4-35b-a3b-w8)" bash -c "grep -q 'smoke test: the model answered: \"hello from 2c-0,1-' <<<\"\$1\" && grep -q 'model name: qwen4-35b-a3b-w8;' <<<\"\$1\" && grep -q 'models/qwen4-35b-a3b-w8.env' '$D/home/.bline/added.list'" _ "$OUT"
inst --yes --bits 8 --port $((BP+132))
chk "--bits 8 rerun: idempotent (no second download or bake, server kept running)" bash -c "[ $RC = 0 ] && [ '$(calls bake)' = 1 ] && [ \$(grep -c '^hf ' '$D/calls.log') = 2 ] && grep -q 'already serving with this layout' <<<\"\$1\"" _ "$OUT"
BLINE_HOME=$D/home/.bline "$RR/scripts/bline-ctl.sh" stop >/dev/null 2>&1
# disk checks for --bits 8: ~65 GB pre-baked, ~215 GB from source
machine b8dsk 2
DISK=220 inst --dry-run --bits 8 --from-source --port $BP
chk "--bits 8 --from-source disk: 220 GiB free is too little (109 + 107 + 5 spare)" bash -c "[ $RC != 0 ] && grep -q 'about 216 GiB are needed (BF16 source 109 GiB, baking 107 GiB)' <<<\"\$1\"" _ "$OUT"
DISK=221 inst --dry-run --bits 8 --from-source --port $BP
chk "--bits 8 --from-source disk: 221 GiB free is enough" bash -c "[ $RC = 0 ] && grep -q 'disk: enough room' <<<\"\$1\"" _ "$OUT"
DISK=70 BREV8=$REV inst --dry-run --bits 8 --port $BP
chk "--bits 8 pre-baked disk: 70 GiB free is too little (~65 GB + 1 drafter + 5 spare)" bash -c "[ $RC != 0 ] && grep -q 'about 66 GiB are needed (pre-baked model 65 GiB, drafter 1 GiB)' <<<\"\$1\"" _ "$OUT"
DISK=71 BREV8=$REV inst --dry-run --bits 8 --port $BP
chk "--bits 8 pre-baked disk: 71 GiB free is enough, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'will download the pre-baked 8-bit model nxtlvltech/Qwen4-35B-A3B-B-Line-int8' <<<\"\$1\" && [ -z \"\$(find '$D/home' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
# with BAKED8_REV pinned: an empty list is refused; the download is checked as the 4-bit one; --from-source bakes BITS=8
machine b8emp 2; : > "$D/data/qwen4-35b-a3b-bline-int8.sha256"
BREV8=$REV inst --dry-run --bits 8 --port $BP
chk "--bits 8 with pinned rev but empty int8 manifest: stops cleanly and suggests --from-source" bash -c "[ $RC != 0 ] && grep -q 'qwen4-35b-a3b-bline-int8.sha256 is empty' <<<\"\$1\" && grep -q -- '--from-source' <<<\"\$1\"" _ "$OUT"
machine b8pb 2; BREV8=$REV inst --yes --no-serve --bits 8 --port $((BP+134))
chk "--bits 8 with pinned rev: downloads B-Line-int8, verifies sha256 + rtn8 format, skips bake" bash -c "[ $RC = 0 ] && grep -q 'hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int8 --revision $REV --local-dir $D/home/models/qwen4-35b-a3b-w8.part' '$D/calls.log' && [ '$(calls bake)' = 0 ] && [ -f '$D/home/models/qwen4-35b-a3b-w8/.bline-baked' ]" _ "$OUT"
for mode in bad:"does not match its sha256" sums:"differs from the one shipped" format:"not this installer's 8-bit format"; do
  k=${mode%%:*}; want=${mode#*:}
  machine "b8x$k" 2; echo "$k" > "$D/hf-bad"
  BREV8=$REV inst --yes --no-serve --bits 8 --port $((BP+134))
  chk "--bits 8 pre-baked, $k: stops with the reason ($want); nothing in place, no bake" bash -c "[ $RC != 0 ] && grep -qF -- \"\$2\" <<<\"\$1\" && grep -q 'Nothing was used' <<<\"\$1\" && [ ! -e '$D/home/models/qwen4-35b-a3b-w8' ] && [ '$(calls bake)' = 0 ]" _ "$OUT" "$want"
done
machine b8git 2; mkdir -p "$RR/.git"; printf '#!/bin/sh\n[ "$3" = cat-file ] && exit 1\nexit 0\n' > "$D/bin/git"; chmod +x "$D/bin/git"
BREV8=$REV inst --yes --no-serve --bits 8 --port $((BP+134)); rmdir "$RR/.git"
chk "--bits 8 pre-baked, a checkout without the int8 commit: stops before any download, names 7cf0ed9" bash -c "[ $RC != 0 ] && grep -q 'does not contain commit 7cf0ed9' <<<\"\$1\" && ! grep -q 'B-Line-int8' '$D/calls.log'" _ "$OUT"
machine b8fs 2; BREV8=$REV inst --yes --no-serve --from-source --bits 8 --port $((BP+135))
chk "--from-source --bits 8 with pinned rev: runs BITS=8 bake.sh, no pre-baked download" bash -c "[ $RC = 0 ] && ! grep -q 'B-Line-int8' '$D/calls.log' && grep -q '^bake BITS=8 SRC=$D/home/models-src/Qwen4-35B-A3B OUT=$D/home/models/qwen4-35b-a3b-w8 BUILD=$D/build$' '$D/calls.log'" _ "$OUT"
# --model-dir with a 4-bit baked model is not mistaken for an 8-bit model under --bits 8
machine b8mix 2; mkdir -p "$D/home/m4"; ( cd "$D/home/m4"; OUT=$PWD FAKE_CALLS=/dev/null "$D/scripts/b70/bake.sh" )
inst --dry-run --bits 8 --model-dir "$D/home/m4" --port $BP
chk "--bits 8 with a 4-bit model in --model-dir: skips the 4-bit model and plans an 8-bit build" bash -c "[ $RC = 0 ] && grep -q '4-bit baked model; not used with --bits 8' <<<\"\$1\" && ! grep -q 'baked 8-bit model found' <<<\"\$1\"" _ "$OUT"

echo "== Qwen3.8-Flash-Next (--model qwen38, 4-card preset, PCIe root-complex safety checks, 2/1-card RAM modes)"
chk "--help lists --model qwen38 and --p2p" bash -c "'$RR/scripts/install.sh' --help | grep -q -- '--model qwen4|qwen38' && '$RR/scripts/install.sh' --help | grep -q -- '--p2p MODE'"
# 1) 4 cards on ONE PCIe root complex (shared switch) -> direct P2P safe, 1 x 4-card copy, 64 slots, no router, measured numbers shown
PCI_RCS=00,00,00,00 SHARED_SW=1 machine q38_same 4
inst --model qwen38 --dry-run --port $BP
chk "qwen38 4 cards same RC: exit 0, peer P2P, 64 slots, no router, writes nothing" bash -c "[ $RC = 0 ] && grep -q 'all 4 cards share one root complex (pci0000:00; shared-switch) -> direct P2P safe' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer XEN_SLOTS=64' <<<\"\$1\" && grep -q 'serve-qwen38.sh' <<<\"\$1\" && ! grep -q 'router: port' <<<\"\$1\" && [ -z \"\$(find '$D/home' '$D/build' '$RR/models' -mindepth 1 2>/dev/null)\" ]" _ "$OUT"
chk "qwen38 4 cards same RC: measured ~250/746/935 speeds + Intel AutoRound + third-party drafter credit" bash -c "grep -q '1 user ~250 tok/s on normal answers (busy box, 8 Dec; 298 on a quiet box, earlier build, 7 Dec); 16 users together 746 tok/s; 64 users together 935 tok/s' <<<\"\$1\" && grep -q 'Intel/Qwen3.8-Flash-Next-W4A16-AutoRound' <<<\"\$1\" && grep -q 'NEVER re-hosted by B-Line' <<<\"\$1\"" _ "$OUT"
# direct check-pcie-topo.py exit codes: 0 (same-RC), 3 (cross-RC), 4 (unknown), 2 (bad arg)
chk "check-pcie-topo.py exit 0 on same-RC 4 cards" python3 -I "$REPO/scripts/b70/check-pcie-topo.py" --sysfs "$D/sys" --no-lspci --pci 03:00.0,04:00.0,05:00.0,06:00.0
chk "check-pcie-topo.py exit 2 on invalid PCI address" bash -c "python3 -I '$REPO/scripts/b70/check-pcie-topo.py' --pci not-a-bdf >/dev/null 2>&1; [ \$? = 2 ]"

# 2) 4 cards across TWO PCIe root complexes -> auto selects host-staged mode + XEN_PLE_RESIDENT=1 (when >= 96 GiB RAM)
PCI_RCS=00,00,40,40 machine q38_cross 4 256
chk "check-pcie-topo.py exit 3 on cross-RC 4 cards" bash -c "python3 -I '$REPO/scripts/b70/check-pcie-topo.py' --sysfs '$D/sys' --no-lspci --pci 03:00.0,04:00.0,05:00.0,06:00.0 >/dev/null 2>&1; [ \$? = 3 ]"
inst --model qwen38 --dry-run --port $BP
chk "qwen38 4 cards cross-RC (--p2p auto): warns, auto-selects XEN_P2P_MODE=host and XEN_PLE_RESIDENT=1" bash -c "[ $RC = 0 ] && grep -q 'cards span multiple PCIe root complexes (pci0000:00,pci0000:40)' <<<\"\$1\" && grep -q 'auto-selecting host-staged transport (XEN_P2P_MODE=host)' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=host XEN_SLOTS=64 XEN_PLE_RESIDENT=1' <<<\"\$1\"" _ "$OUT"
# 64 GiB RAM in host-staged mode -> XEN_PLE_RESIDENT=0 (needs >= 96 GiB)
PCI_RCS=00,00,40,40 machine q38_cross64 4 64
inst --model qwen38 --dry-run --port $BP
chk "qwen38 4 cards cross-RC with 64 GiB RAM: XEN_PLE_RESIDENT=0 (page cache)" bash -c "[ $RC = 0 ] && grep -q 'XEN_P2P_MODE=host XEN_SLOTS=64 XEN_PLE_RESIDENT=0' <<<\"\$1\"" _ "$OUT"

# 3) --p2p peer across root complexes: refused in real run, warned in dry-run; --unsafe-cross-rc overrides
PCI_RCS=00,00,40,40 machine q38_peer_x 4 256
inst --model qwen38 --dry-run --p2p peer --port $BP
chk "qwen38 cross-RC --p2p peer (dry-run): warns refusal" bash -c "[ $RC = 0 ] && grep -q -- '--p2p peer refused because cards span multiple PCIe root complexes' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --yes --no-serve --p2p peer --port $BP
chk "qwen38 cross-RC --p2p peer (real run): STOPs before fetching anything" bash -c "[ $RC != 0 ] && grep -q -- '--p2p peer refused because cards span multiple PCIe root complexes' <<<\"\$1\" && [ '$(calls get-neo)' = 0 ]" _ "$OUT"
inst --model qwen38 --dry-run --p2p peer --unsafe-cross-rc --port $BP
chk "qwen38 cross-RC --p2p peer --unsafe-cross-rc: allowed with reset-risk warning" bash -c "[ $RC = 0 ] && grep -q -- '--p2p peer forced across multiple root complexes' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer XEN_SLOTS=64' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --dry-run --p2p topo --port $BP
chk "qwen38 cross-RC --p2p topo: sets XEN_P2P_MODE=topo" bash -c "[ $RC = 0 ] && grep -q 'XEN_P2P_MODE=topo XEN_SLOTS=64' <<<\"\$1\"" _ "$OUT"

# 4) lspci -Dtv fallback (no sysfs pciDDDD:BB path) + unknown topology fallback
machine q38_lspci 4 256
chk "check-pcie-topo.py exit 4 on unknown topology (no sysfs RC, no lspci)" bash -c "python3 -I '$REPO/scripts/b70/check-pcie-topo.py' --sysfs '$D/sys' --no-lspci --pci 03:00.0,04:00.0,05:00.0,06:00.0 >/dev/null 2>&1; [ \$? = 4 ]"
inst --model qwen38 --dry-run --port $BP
chk "qwen38 unknown topology (no sysfs RC, empty lspci): safely defaults to XEN_P2P_MODE=host" bash -c "[ $RC = 0 ] && grep -q 'defaulting safely to host-staged transport (XEN_P2P_MODE=host)' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=host XEN_SLOTS=64' <<<\"\$1\"" _ "$OUT"
cat > "$D/lspci-cross.txt" <<'LT'
+-[0000:00]-+-01.1-[03]----00.0  Intel Corporation Device e223
|           \-01.2-[04]----00.0  Intel Corporation Device e223
\-[0000:40]-+-01.1-[05]----00.0  Intel Corporation Device e223
            \-01.2-[06]----00.0  Intel Corporation Device e223
LT
LSPCI_FILE=$D/lspci-cross.txt inst --model qwen38 --dry-run --port $BP
chk "qwen38 lspci -Dtv fallback (cross-RC): detects pci0000:00,pci0000:40 via lspci and picks host mode" bash -c "[ $RC = 0 ] && grep -q '(pci0000:00, lspci)' <<<\"\$1\" && grep -q 'cards span multiple PCIe root complexes (pci0000:00,pci0000:40)' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=host' <<<\"\$1\"" _ "$OUT"
cat > "$D/lspci-same.txt" <<'LT'
+-[0000:80]-+-01.1-[03]----00.0  Intel Corporation Device e223
            +-01.2-[04]----00.0  Intel Corporation Device e223
            +-01.3-[05]----00.0  Intel Corporation Device e223
            \-01.4-[06]----00.0  Intel Corporation Device e223
LT
LSPCI_FILE=$D/lspci-same.txt inst --model qwen38 --dry-run --port $BP
chk "qwen38 lspci -Dtv fallback (same-RC): detects pci0000:80 via lspci and enables direct P2P" bash -c "[ $RC = 0 ] && grep -q '(pci0000:80, lspci)' <<<\"\$1\" && grep -q 'all 4 cards share one root complex (pci0000:80; same-root-complex) -> direct P2P safe' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer' <<<\"\$1\"" _ "$OUT"

# 5) 8 cards (2 x 4-card copies on 2 separate RCs -> both copies same-RC -> peer + router --max-inflight 64) & interleaved --pci tip
PCI_RCS=00,00,00,00,40,40,40,40 machine q38_8same 8 256
inst --model qwen38 --dry-run --port $BP
chk "qwen38 8 cards (4 on RC 00, 4 on RC 40): 2 x 4-card copies, both direct-P2P, router --max-inflight 64, ESTIMATE ONLY" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1,2,3' <<<\"\$1\" && grep -q 'copy2: card(s) 4,5,6,7' <<<\"\$1\" && grep -q 'XEN_P2P_MODE=peer' <<<\"\$1\" && grep -q -- '--max-inflight 64' <<<\"\$1\" && grep -q 'ESTIMATE ONLY' <<<\"\$1\"" _ "$OUT"
PCI_RCS=00,40,00,40,00,40,00,40 machine q38_8mix 8 256
inst --model qwen38 --dry-run --port $BP
chk "qwen38 8 cards interleaved across RCs: auto host mode + --pci tip naming 4 same-RC cards" bash -c "[ $RC = 0 ] && grep -q 'XEN_P2P_MODE=host' <<<\"\$1\" && grep -q -- 'tip: 4 cards on this machine share one PCIe root complex; for full direct-P2P speed use: --pci 0000:03:00.0,0000:05:00.0,0000:07:00.0,0000:09:00.0' <<<\"\$1\"" _ "$OUT"

# 6) 5 cards -> 1 x 4-card copy + leftover warning; 2-card & 1-card RAM-expert modes + RAM refusals
PCI_RCS=00,00,00,00,00 machine q38_5 5 256
inst --model qwen38 --dry-run --port $BP
chk "qwen38 5 cards: 1 x 4-card copy, warns 1 leftover card unused" bash -c "[ $RC = 0 ] && grep -q 'copy1: card(s) 0,1,2,3' <<<\"\$1\" && ! grep -q 'copy2' <<<\"\$1\" && grep -q 'leaves 1 leftover card(s) unused' <<<\"\$1\"" _ "$OUT"
PCI_RCS=00,00 machine q38_2 2 64
inst --model qwen38 --dry-run --port $BP
chk "qwen38 2 cards (64 GiB RAM): TP2, 16 slots, warns cold experts in RAM, upstream 145/214 reference" bash -c "[ $RC = 0 ] && grep -q 'Qwen3.8-Flash-Next on 2 cards per copy (TP2)' <<<\"\$1\" && grep -q 'XEN_SLOTS=16' <<<\"\$1\" && grep -q '145 tok/s (1 user) / ~214 tok/s (16 users)' <<<\"\$1\"" _ "$OUT"
PCI_RCS=00,00 machine q38_2low 2 40
inst --model qwen38 --dry-run --port $BP
chk "qwen38 2 cards with 40 GiB RAM: stops (needs at least 48 GiB)" bash -c "[ $RC != 0 ] && grep -q 'needs at least 48 GiB free host RAM' <<<\"\$1\"" _ "$OUT"
machine q38_1 1 80
inst --model qwen38 --dry-run --port $BP
chk "qwen38 1 card (80 GiB RAM): TP1, 4 slots, warns experts in RAM, no inter-card P2P" bash -c "[ $RC = 0 ] && grep -q 'Qwen3.8-Flash-Next on 1 card per copy (TP1)' <<<\"\$1\" && grep -q 'XEN_SLOTS=4' <<<\"\$1\" && grep -q '1-card mode (TP1), no inter-card P2P' <<<\"\$1\"" _ "$OUT"
machine q38_1low 1 56
inst --model qwen38 --dry-run --port $BP
chk "qwen38 1 card with 56 GiB RAM: stops (needs at least 64 GiB)" bash -c "[ $RC != 0 ] && grep -q 'needs at least 64 GiB free host RAM' <<<\"\$1\"" _ "$OUT"

# 7) Flag guards, --no-drafter, and --model-dir content matching (incl. rejecting Qwen4 2048-hidden drafter)
PCI_RCS=00,00,00,00 machine q38_flags 4 256
inst --model qwen38 --bits 8 --dry-run --port $BP
chk "qwen38 --bits 8: refused (exit 2)" bash -c "[ $RC = 2 ] && grep -q -- '--bits 8 is for --model qwen4' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --copies-of 2 --slots 32 --dry-run --port $BP
chk "qwen38 TP2 --slots 32: stops (16-slot cap on <4 cards)" bash -c "[ $RC != 0 ] && grep -q 'exceeds the 16-slot limit' <<<\"\$1\"" _ "$OUT"
inst --model qwen38 --no-drafter --dry-run --port $BP
chk "qwen38 --no-drafter: skips drafter download" bash -c "[ $RC = 0 ] && grep -q 'drafter: disabled (--no-drafter)' <<<\"\$1\" && grep -q 'drafter skipped (--no-drafter)' <<<\"\$1\" && ! grep -q 'DFlash2' <<<\"\$1\"" _ "$OUT"
mkdir -p "$D/home/existing/m" "$D/home/existing/d38" "$D/home/existing/d4"
( cd "$D/home/existing"
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local-dir m
  PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null hf download incoai/Qwen3.8-Flash-Next-DFlash2 --local-dir d38
  printf '{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048}' > d4/config.json
  head -c 20000000 /dev/zero > d4/model.safetensors )
inst --model qwen38 --dry-run --model-dir "$D/home/existing" --port $BP
chk "qwen38 --model-dir: finds q38-int4 + 2560-hidden drafter by content, rejects 2048-hidden Qwen4 drafter, no download" bash -c "[ $RC = 0 ] && grep -q 'Qwen3.8-Flash-Next int4 found: .*/m' <<<\"\$1\" && grep -q 'drafter: found .*/d38' <<<\"\$1\" && grep -q 'd4: a DFlash 2 drafter for another model size' <<<\"\$1\" && ! grep -q 'will download' <<<\"\$1\"" _ "$OUT"

# 8) End-to-end real run on 4 same-RC cards: download Intel AutoRound + drafter, sha256 check, no bake, serve-qwen38,
#    smoke test, 401 check, idempotent rerun, models/qwen38-w4a16-intel.env backup/restore, --uninstall & --purge-models
QREV=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
QDREV=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
PCI_RCS=00,00,00,00 SHARED_SW=1 machine q38_e2e 4 256
echo "USER_Q38=1" > "$RR/models/qwen38-w4a16-intel.env"
Q38REV=$QREV Q38DREV=$QDREV inst --model qwen38 --yes --port $((BP+150))
chk "qwen38 e2e 4-card real run: exit 0, downloads at pinned rev, no bake, serves on 4 cards" bash -c "[ $RC = 0 ] && grep -q 'hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --revision $QREV --local-dir $D/home/models/qwen38-w4a16-intel.part' '$D/calls.log' && grep -q 'hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision $QDREV --local-dir $D/home/models/qwen38-flash-next-dflash2' '$D/calls.log' && [ '$(calls bake)' = 0 ] && grep -q '^serve-qwen38 CARDS=0,1,2,3 P2P=peer SLOTS=64 .* PORT=$((BP+150)) .* MODEL=$D/home/models/qwen38-w4a16-intel DRAFTER=$D/home/models/qwen38-flash-next-dflash2 ' '$D/calls.log'" _ "$OUT"
chk "qwen38 e2e: .part renamed, .cache cleaned, smoke test + 401 pass, served name qwen38-flash-next-w4a16-intel" bash -c "[ -f '$D/home/models/qwen38-w4a16-intel/config.json' ] && [ ! -e '$D/home/models/qwen38-w4a16-intel.part' ] && [ ! -e '$D/home/models/qwen38-w4a16-intel/.cache' ] && grep -q 'smoke test: the model answered: \"hello from q38-0,1,2,3-' <<<\"\$1\" && grep -q 'no key -> refused (401)' <<<\"\$1\" && grep -q 'model name: qwen38-flash-next-w4a16-intel;' <<<\"\$1\"" _ "$OUT"
chk "qwen38 e2e: layout records model_kind=qwen38, p2p_mode=peer, slots=64, and user models/qwen38-w4a16-intel.env backed up" bash -c "grep -qx 'model_kind=qwen38' '$D/home/.bline/layout' && grep -qx 'p2p_mode=peer' '$D/home/.bline/layout' && grep -qx 'slots=64' '$D/home/.bline/layout' && grep -qx 'USER_Q38=1' '$RR/models/qwen38-w4a16-intel.env.before-bline'"
n0=$(calls serve-qwen38)
Q38REV=$QREV Q38DREV=$QDREV inst --model qwen38 --yes --port $((BP+150))
chk "qwen38 e2e rerun: idempotent (already serving, no second download/serve)" bash -c "[ $RC = 0 ] && grep -q 'already serving with this layout' <<<\"\$1\" && [ '$(calls serve-qwen38)' = '$n0' ] && [ \$(grep -c '^hf ' '$D/calls.log') = 2 ]" _ "$OUT"
echo "SERVE_WROTE=1" > "$RR/models/qwen38-w4a16-intel.env"
inst --uninstall --yes
chk "qwen38 uninstall: stops server, restores user env file, keeps downloaded models" bash -c "[ $RC = 0 ] && ! curl -fsS -m 2 http://127.0.0.1:$((BP+150))/health && grep -qx 'USER_Q38=1' '$RR/models/qwen38-w4a16-intel.env' && [ ! -e '$RR/models/qwen38-w4a16-intel.env.before-bline' ] && [ -f '$D/home/models/qwen38-w4a16-intel/config.json' ] && [ -f '$D/home/models/qwen38-flash-next-dflash2/model.safetensors' ]"
rm -f "$RR/models/qwen38-w4a16-intel.env"
# bad sha256 on Qwen3.8 download stops and never renames .part into place
PCI_RCS=00,00,00,00 machine q38_badsha 4 256; echo bad > "$D/hf-bad"
Q38REV=$QREV Q38DREV=$QDREV inst --model qwen38 --yes --no-serve --port $((BP+152))
chk "qwen38 bad sha256: stops, .part never renamed into place" bash -c "[ $RC != 0 ] && grep -q 'does not match its sha256' <<<\"\$1\" && [ ! -e '$D/home/models/qwen38-w4a16-intel' ] && [ -d '$D/home/models/qwen38-w4a16-intel.part' ]" _ "$OUT"
# --purge-models deletes Qwen3.8 downloaded model + drafter
rm -f "$D/hf-bad"
Q38REV=$QREV Q38DREV=$QDREV inst --model qwen38 --yes --no-serve --port $((BP+152))
inst --uninstall --yes --purge-models
chk "qwen38 --uninstall --purge-models: removes downloaded Qwen3.8 checkpoint and drafter" bash -c "[ $RC = 0 ] && [ ! -e '$D/home/models/qwen38-w4a16-intel' ] && [ ! -e '$D/home/models/qwen38-flash-next-dflash2' ]"

# the pinned checksum lists: shipped lists are well formed; an older checkout's list name still works; no list = refused
chk "shipped qwen38 checksum lists: 19 + 2 sha256sum lines, 64 hex, no path with .. or a leading /" bash -c "[ \$(grep -vc '^#' '$REPO/scripts/data/qwen38-model.sha256') = 19 ] && [ \$(grep -vc '^#' '$REPO/scripts/data/qwen38-drafter.sha256') = 2 ] && ! grep -v '^#' '$REPO/scripts/data/qwen38-model.sha256' '$REPO/scripts/data/qwen38-drafter.sha256' | grep -Evq ':[0-9a-f]{64}  [A-Za-z0-9_./-]+\$' && ! grep -v '^#' '$REPO/scripts/data/qwen38-model.sha256' | awk '{print \$2}' | grep -E '(^/|\.\.)'"
chk "shipped qwen38 installer pins both revisions to the 40-hex commits of this release" bash -c "grep -q '^Q38_REV=\\\${BLINE_Q38_REV:-4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897}\$' '$REPO/scripts/install.sh' && grep -q '^Q38_DRAFT_REV=\\\${BLINE_Q38_DRAFT_REV:-a22a1744e85c17364dcc54a6a420af7135d4c7f6}\$' '$REPO/scripts/install.sh'"
PCI_RCS=00,00,00,00 machine q38_oldname 4 256; mv "$D/data/qwen38-model.sha256" "$D/data/qwen38-w4a16-intel.sha256"; mv "$D/data/qwen38-drafter.sha256" "$D/data/qwen38-flash-next-dflash2.sha256"
Q38REV=$QREV Q38DREV=$QDREV inst --model qwen38 --yes --no-serve --port $((BP+154))
chk "qwen38 list under the old file names: still checked, install completes" bash -c "[ $RC = 0 ] && grep -q 'matches its sha256' <<<\"\$1\" && [ -f '$D/home/models/qwen38-w4a16-intel/config.json' ]" _ "$OUT"
PCI_RCS=00,00,00,00 machine q38_nolist 4 256; rm -f "$D/data/qwen38-model.sha256" "$D/data/qwen38-drafter.sha256"
Q38REV=$QREV Q38DREV=$QDREV inst --model qwen38 --yes --no-serve --port $((BP+156))
chk "qwen38 pinned revision without a checksum list: refused before any download" bash -c "[ $RC != 0 ] && grep -q 'no checksum list for Intel/Qwen3.8-Flash-Next-W4A16-AutoRound' <<<\"\$1\" && ! grep -q '^hf ' '$D/calls.log'" _ "$OUT"

echo
echo "$PASS passed, $FAIL failed"
[ $FAIL = 0 ]
