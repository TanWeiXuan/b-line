#!/usr/bin/env bash
# build_c108x_cpu.sh — c108x sub-8: CPU-first build of the composed Xenithium (c96's Arm B source) in the c108x SIDE tree.
#
# Adapted from the proven c94-sub1 recipe (ref-build_c94_composed.sh in this tree). Same pinned userspace toolchain,
# same safety rails, three changes:
#   1. BASE is the c108x side folder; nothing here ever reads-writes c94-composed or xenithium-bench (build path guard).
#   2. `free -g` is printed and enforced BEFORE configure: the build refuses to start under 20 GiB available RAM.
#   3. JOBS is hard-clamped to 8.
#
# No GPU is touched: only targets ctest labels `host` (plus the two host gate binaries) are built or run; the `gpu`
# label is never requested; no model is loaded (the negative-budget check exits 2 before any device init, per c94).
#
# Usage (on octoserver):  bash ~/octoserver-tests/xenithium-upgrades/c108x/scripts/build_c108x_cpu.sh [--test]
set -u -o pipefail

BASE="$HOME/octoserver-tests/xenithium-upgrades/c108x"
REPO="$BASE/repo"
BUILD="$BASE/build"
BIN="$BASE/bin"
LOGS="$BASE/logs"
MANIFESTS="$BASE/manifests"
JOBS=8

ONEAPI="$HOME/intel/oneapi/env"
NEO_ROOT="$HOME/neo-26.44.40734.8"
L0_ROOT="$HOME/neo-26.44/loader"
DNNL_ROOT="$HOME/octoserver-tests/xenithium-bench/dnnl-root"   # READ ONLY (a 165 GB build once took the host down; GOOD.md)
OCLOC_REAL="$NEO_ROOT/root/usr/bin/ocloc-26.44.1"
NEO_LIB_DIR="$NEO_ROOT/root/usr/lib/x86_64-linux-gnu"
NEO_IGC_DIR="$NEO_ROOT/root/usr/local/lib"

run_tests=0
[ "${1:-}" = "--test" ] && run_tests=1

die() { echo "build_c108x_cpu: ERROR: $*" >&2; exit 1; }

# ---- preconditions (read-only checks, same set the c94 reference passed) ----------------------------------------
[ -d "$ONEAPI" ] || die "oneAPI env not found at $ONEAPI"
[ -x "$ONEAPI/bin/icpx" ] || die "no icpx at $ONEAPI/bin/icpx"
[ -f "$L0_ROOT/include/level_zero/ze_api.h" ] || die "no level_zero/ze_api.h in $L0_ROOT/include"
[ -e "$L0_ROOT/lib/libze_loader.so" ] || die "no libze_loader.so in $L0_ROOT/lib"
[ -f "$DNNL_ROOT/lib/libdnnl.so" ] || die "no libdnnl.so under $DNNL_ROOT (bench tree present, read-only)"
[ -f "$DNNL_ROOT/include/oneapi/dnnl/dnnl_version.h" ] || die "no dnnl_version.h under $DNNL_ROOT/include (bench tree present, read-only)"
[ -f "$NEO_IGC_DIR/libigc.so.2" ] || die "libigc.so.2 not found at $NEO_IGC_DIR"
[ -x "$OCLOC_REAL" ] || die "ocloc not found at $OCLOC_REAL"
[ -f "$REPO/CMakeLists.txt" ] || die "composed source tree not found at $REPO"
# The composed change-set must be present (the c94 markers), else we built the wrong tree.
grep -q "thinking_budget" "$REPO/include/xenithium/core/batch_engine.hpp" || die "$REPO has no thinking-budget changes"
grep -q "dir_syncs" "$REPO/include/xenithium/model/kv_spill.hpp" || die "$REPO has no spill dir-fsync polish"

# Build-tree guard: never build inside the bench tree or the c94-composed tree.
case "$BUILD" in
  *xenithium-bench*|*c94-composed*) die "the build tree $BUILD names xenithium-bench/c94-composed: refusing to build there" ;;
esac
if [ -e "$REPO/build" ]; then
  echo "build_c108x_cpu: NOTE  $REPO/build exists ($(readlink -f "$REPO/build" 2>/dev/null || echo 'a directory')); it is never written."
  echo "build_c108x_cpu: NOTE  building into $BUILD instead."
fi

# ---- CPU-first gate: free -g printed and enforced BEFORE anything is compiled ------------------------------------
echo "== free -g (before build) =="
free -g
free_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
[ -n "$free_kb" ] || free_kb=0
echo "build_c108x_cpu: host memory available: $((free_kb / 1048576)) GiB (build uses -j$JOBS)"
[ "$free_kb" -gt 20971520 ] || die "less than 20 GiB available: not starting a build (GOOD.md)"
if [ "$JOBS" -gt 8 ]; then echo "build_c108x_cpu: clamping JOBS=$JOBS to 8"; JOBS=8; fi

mkdir -p "$BIN" "$LOGS" "$MANIFESTS" "$BUILD"

echo "== toolchain =="
echo "icpx      : $("$ONEAPI/bin/icpx" --version | head -1)"
echo "dnnl      : $DNNL_ROOT (read-only)"
echo "L0        : $L0_ROOT"
echo "ocloc     : $OCLOC_REAL"

# ---- the ocloc wrapper, inside this job's own bin/ --------------------------------------------------------------
# Both Neo dirs must be in front of the system ones: libocloc.so dlopen's its matching IGC, and with only the first on
# LD_LIBRARY_PATH it loads the system libigc and every AOT compile dies ("Incompatible interface in IGC").
cat > "$BIN/ocloc" <<WRAP
#!/bin/sh
# ocloc wrapper (c108x-sub8): the compute-runtime package ships ocloc-26.44.1; icpx's AOT step calls \`ocloc\`.
export LD_LIBRARY_PATH="$NEO_LIB_DIR:$NEO_IGC_DIR:\${LD_LIBRARY_PATH:-}"
exec "$OCLOC_REAL" "\$@"
WRAP
chmod 0755 "$BIN/ocloc"

export PATH="$ONEAPI/bin:$BIN:$PATH"
export DNNLROOT="$DNNL_ROOT"
export LD_LIBRARY_PATH="$DNNL_ROOT/lib:$L0_ROOT/lib:$ONEAPI/lib:$NEO_LIB_DIR:$NEO_IGC_DIR:${LD_LIBRARY_PATH:-}"
export CPATH="$DNNL_ROOT/include:$L0_ROOT/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$L0_ROOT/lib:$ONEAPI/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"

stamp=$(date -u +%Y%m%dT%H%M%SZ)
blog="$LOGS/build-$stamp.log"

# ---- configure + build ------------------------------------------------------------------------------------------
echo "== configure ($BUILD) =="
cmake -S "$REPO" -B "$BUILD" -G Ninja \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXE_LINKER_FLAGS="-L$L0_ROOT/lib -L$ONEAPI/lib -L$DNNL_ROOT/lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$L0_ROOT/lib -L$ONEAPI/lib -L$DNNL_ROOT/lib" 2>&1 | tee "$blog"

# The server binary, the two gates this job owns, and every gate ctest labels host. The `gpu` gates are never
# configured into the build command: this is a CPU-only job.
TARGETS=(xenithium-server xenithium-test-thinking-budget-host xenithium-test-kv-spill-host)
while read -r t; do [ -n "$t" ] && TARGETS+=("xenithium-test-$t"); done < <(
  ctest --test-dir "$BUILD" -N -L host 2>/dev/null | sed -n 's/^ *Test *#[0-9]*: *\(.*\)$/\1/p')
echo "== build (${#TARGETS[@]} targets, -j$JOBS) -> $blog =="
for t in "${TARGETS[@]}"; do cmake --build "$BUILD" --target "$t" -j "$JOBS" 2>&1 | tee -a "$blog"; done

# ---- the clean-build proof --------------------------------------------------------------------------------------
# The C++ sources are warning-free under -Wall -Wextra (cmake/Xenithium.cmake); the device compiler's per-loop remarks
# are dropped at link time by scripts/quiet-device-link.sh, so a clean log has neither line type.
errs=$(grep -c "error:" "$blog" || true)
warns=$(grep -c "warning:" "$blog" || true)
echo "== build log $blog =="
echo "build_c108x_cpu: errors: $errs  warnings: $warns  (lines: $(wc -l < "$blog"))"
[ -x "$BUILD/xenithium-server" ] || die "xenithium-server was not produced"
ls -la "$BUILD/xenithium-server" "$BUILD/xenithium-test-thinking-budget-host" "$BUILD/xenithium-test-kv-spill-host"
if [ "$errs" != 0 ] || [ "$warns" != 0 ]; then
  echo "build_c108x_cpu: NOT clean - the lines:"
  grep -n -E "error:|warning:" "$blog" | head -40
  exit 1
fi
echo "build_c108x_cpu: CLEAN BUILD (0 errors, 0 warnings)"

# ---- the gates ----------------------------------------------------------------------------------------------------
if [ "$run_tests" = 1 ]; then
  rc=0
  tlog="$LOGS/ctest-host-$stamp.log"
  echo "== ctest -L host -> $tlog =="
  # Every host gate, from the repository root as scripts/test.sh does (ctest sets WORKING_DIRECTORY per test).
  # The `gpu` label is never requested.
  ctest --test-dir "$BUILD" -L host --output-on-failure 2>&1 | tee "$tlog" || rc=$?
  thlog="$LOGS/thinking-budget-gate-$stamp.log"
  echo "== thinking-budget gate -> $thlog =="
  (cd "$REPO" && "$BUILD/xenithium-test-thinking-budget-host") 2>&1 | tee "$thlog" || rc=$?
  slog="$LOGS/kv-spill-gate-$stamp.log"
  echo "== Tier-2 spill gate -> $slog =="
  (cd "$REPO" && "$BUILD/xenithium-test-kv-spill-host") 2>&1 | tee "$slog" || rc=$?
  # The real binary rejects a negative --thinking-budget with exit 2, before any tokenizer, device or model load.
  nblog="$LOGS/negative-budget-$stamp.log"
  echo "== negative --thinking-budget on the real binary -> $nblog =="
  set +e
  "$BUILD/xenithium-server" --model /nonexistent-c108x-gate-dir --thinking-budget -1 > "$nblog" 2>&1
  nbrc=$?
  set -e
  echo "exit code: $nbrc" | tee -a "$nblog"
  [ "$nbrc" = 2 ] || { echo "build_c108x_cpu: negative --thinking-budget did not exit 2"; rc=1; }
  echo "== gate summary =="
  tail -3 "$tlog"
  tail -2 "$thlog"
  tail -2 "$slog"
  tail -3 "$nblog"
  echo "build_c108x_cpu: ctest log $tlog ; thinking gate $thlog ; spill gate $slog ; negative budget $nblog ; overall rc $rc"
  exit "$rc"
fi
