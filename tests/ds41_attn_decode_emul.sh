#!/bin/bash
# Xenithium · ds41 attention, card emulation on the host (m7 attn, finding A). Host only, no device, never opens a card.
# Runs the e2e harness (host emulation of our kernels vs the torch golden) twice, both with the same phase code:
#   strict  the phase code as shipped now (attn_fp.hpp: contract off)               = what the card does after the fix
#   device  -DXEN_DS41_ATTN_CONTRACT: contract fast inside the attention headers    = what the card did in window 2 (icpx -fp-model=precise turned -ffp-contract=off back on)
# and prints layer-0 attn/out (the number the m2 runner gates) per call. Window-2 card values for comparison: p0 prefill fq1 1.19e-3, fq0 8.77e-4,
# p0 decode0 4.18e-3, p4 decode0 fq0 8.91e-4, p4 decode2 fq0 2.12e-3, p4 prefill_part fq0 9.79e-4.
#   usage: tests/ds41_attn_decode_emul.sh [outdir]       CPU rules (octo): nice -n 19, taskset 49-63,113-127, 16 threads.
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-/tmp/ds41_attn_emul}
ICPX=${ICPX:-$HOME/intel/oneapi/env/bin/icpx}
DATA=${DS41_DATA:-$HOME/octoserver-tests/xenithium-upgrades/xen-ds41-data}
RUN="nice -n 19 taskset -c 49-63,113-127"
export XEN_E2E_THREADS=16
for v in strict device; do
  D=$OUT/$v; mkdir -p "$D"; X=""; [ $v = device ] && X="-DXEN_DS41_ATTN_CONTRACT"
  DS41_E2E_OUT=$D CXX="$ICPX -march=native $X -Wno-unknown-pragmas" bash "$ROOT/tests/ds41_e2e_build.sh" build > "$D/build.log" 2>&1
  for spec in "p0 prefill fq1" "p0 prefill fq0" "p0 decode fq1" "p4 decode fq1" "p4 decode fq0"; do
    set -- $spec
    $RUN "$D/ds41-e2e" --data "$DATA" --prompts $1 --runs $2 --modes C --glue 1 --experts int4 --merge ref --variant $3 --out "$D/o-$1-$2-$3" --no-probe > "$D/o-$1-$2-$3.log" 2>&1
  done
done
rows() { cat "$OUT/$1"/o-*/e2e-report.tsv | awk -F'\t' '$2=="layers.0.attn/out"{print $1, $6}'; }
rows strict > "$OUT/strict.txt"
rows device > "$OUT/device.txt"
printf "%-46s %-12s %-12s\n" "call (layer 0 attn/out rel_l2 vs torch golden)" "strict" "device-before"
join <(sort "$OUT/strict.txt") <(sort "$OUT/device.txt") | awk '{printf "%-46s %-12.3e %-12.3e\n", $1, $2, $3}'
