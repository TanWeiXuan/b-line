#!/bin/bash
# c732 octo-side runner: ONE card only (the first per-card lock that is free, polled up to 90 min; never broken). Lock, holder check, guards before/after, NEO 26.44 env. Adapted from c510 run-octo.sh.
# usage: run-octo.sh [probe|bench]   (default both, sequentially)
H=$HOME; W=$H/c732-build; OUT=$W/out-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"; ln -sfn "$OUT" $W/out-latest
NEO=$H/neo-26.44.40734.8/root; PAUSE_DS=$H/octo-watch/PAUSE-DS
PCIS=(0000:03:00.0 0000:07:00.0 0000:44:00.0 0000:48:00.0 0000:83:00.0 0000:87:00.0 0000:8b:00.0 0000:8f:00.0 0000:c3:00.0 0000:c7:00.0 0000:cb:00.0 0000:cf:00.0)  # L0 index 0..11
MODEL=$H/models-deepseek/iq-4card-8x1m-1214
xefault() { echo "xe $PCI.*([Rr]eset|wedged|[Ff]ault|[Hh]ang|[Tt]imed ?out|GuC.*([Ff]ail|[Ee]rr)|\*ERROR\*|lost|[Cc]atastrophic)"; }
AERRE='PCIe Bus Error|AER: |[Uu]ncorrect|SERR|PERR|DPC: |soft lockup|hung_task|blocked for more than|rcu.*(stall|self-detected)|Kernel panic|BUG: |Oops'
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
guard() { local s e x a b
  s=$(timeout -s TERM 30 ipmitool sel elist 2>/dev/null | wc -l); e=$(journalctl -b -t errsrc --no-pager -q 2>/dev/null | wc -l)
  x=$(journalctl -b -k --no-pager -q 2>/dev/null | grep -cE "$(xefault)" || true); a=$(journalctl -b -k --no-pager -q 2>/dev/null | grep -Ec "$AERRE" || true)
  b=$(stat -c %Y /sys/firmware/acpi/tables/data/BERT 2>/dev/null || echo 0)
  echo "$1 SEL=$s errsrc=$e xecb=$x aer=$a bert=$b pause_ds=$([ -e $PAUSE_DS ] && echo present || echo GONE)" | tee -a "$OUT/guards.txt"; }
[ -e "$PAUSE_DS" ] || { say "ABORT: PAUSE-DS missing"; exit 3; }
# pick ONE free card: flock -n on /tmp/octo-cardN.lock, polled every 20 s up to 90 min; the lock fd stays open until this script exits
GOT=-1; T0=$(date +%s)
while [ $GOT -lt 0 ]; do
  for n in 0 1 2 3 4 5 6 7 8 9 10 11; do
    exec 200>"/tmp/octo-card$n.lock"; if flock -n 200; then GOT=$n; break; fi; exec 200>&-
  done
  [ $GOT -ge 0 ] && break
  [ $(( $(date +%s) - T0 )) -gt 5400 ] && { say "ABORT: no free card in 90 min"; exit 3; }
  sleep 20
done
ZEM=$GOT; PCI=${PCIS[$GOT]}; LOCK=/tmp/octo-card$GOT.lock
RN=""; for r in /sys/class/drm/renderD*; do [ "$(basename "$(readlink -f $r/device)")" = "$PCI" ] && RN=$(basename $r); done
[ -n "$RN" ] || { say "ABORT: no renderD for $PCI"; exit 3; }
say "lock taken ($LOCK) = L0 $GOT = PCI $PCI = $RN"
holders() { local hold="" p r; for p in /proc/[0-9]*; do p=${p##*/}; r=$(readlink /proc/$p/fd/* 2>/dev/null | grep -c "$RN"); [ "${r:-0}" -gt 0 ] && hold+="$p($(cat /proc/$p/comm)) "; done; echo "$hold"; }
hold=$(holders); fu=$(fuser /dev/dri/$RN 2>/dev/null | tr -s ' ')
[ -z "$hold$fu" ] || { say "ABORT: $RN holders: $hold $fu"; exit 4; }
say "$RN free (fuser + /proc scan)"
guard before
BASE=$(head -1 "$OUT/guards.txt" | cut -d' ' -f2-)
LDP="$H/neo-26.44/loader/lib:$H/intel/oneapi/env/lib:$NEO/usr/lib/x86_64-linux-gnu:$NEO/usr/local/lib"
run() { local tag=$1; shift
  hold=$(holders); [ -z "$hold" ] || { say "ABORT before $tag: $RN holders $hold"; return 9; }
  say "run $tag: hcn_bench $*"
  ( exec env -i HOME="$H" PATH=/usr/local/bin:/usr/bin:/bin LD_LIBRARY_PATH="$LDP" ZE_AFFINITY_MASK=$ZEM ONEAPI_DEVICE_SELECTOR='level_zero:*' \
      ZE_ENABLE_ALT_DRIVERS="$NEO/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1" OCL_ICD_FILENAMES="$NEO/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so" \
      OMP_NUM_THREADS=8 TMPDIR=/tmp nice -n 19 taskset -c 49-63,113-127 timeout -s TERM 900 "$W/bin/hcn_bench" "$@" ) > "$OUT/$tag.log" 2>&1 6>&- 7>&- 8>&- 9>&- 200>&- < /dev/null
  rc=$?; say "run $tag rc=$rc"; sleep 20; guard "after_$tag"
  cur=$(tail -1 "$OUT/guards.txt" | cut -d' ' -f2-); [ "$cur" = "$BASE" ] || { say "GUARD TRIP: $BASE -> $cur"; exit 5; }; }
WHAT=${1:-all}
[ "$WHAT" = bench ] || run probe --probe
[ "$WHAT" = probe ] || run bench --model "$MODEL" --rows 1,3 --layers 40 --reps 5 --wgs 256,512,1024
guard after_all
say "done"
