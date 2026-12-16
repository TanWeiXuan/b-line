#!/usr/bin/env bash
# Xenithium / B-Line: build the DeepSeek-V4.1-Flash-1214 engine process (token ids in and out over loopback HTTP; B-Line's server fronts it, see
# include/xenithium/core/remote_gen_engine.hpp and scripts/start-ds41.sh). Compile and link only: this script never runs the server and never opens a card.
#   tools/ds41_serve/build.sh selftest    host-only core selftest (g++, any machine, no SYCL, no device)
#   tools/ds41_serve/build.sh xf4         xenithium-ds41-1214     (DeepSeek's own fp4 experts: RAM pool + per-card slab + CPU experts; the exact-copy path)
#   tools/ds41_serve/build.sh iq          xenithium-ds41-1214-iq  (compact IQ quant: every expert resident in VRAM; needs the 4 cards' memory)
# The device build needs oneAPI (icpx, AOT bmg) and the libraries of a CMake build of this tree: DS41_LIBS=<build dir> (default ../build) holding
# src/libxenithium_ds41.a, src/libxenithium_rt.a, src/libxenithium_model.a, src/libxenithium_util.a, src/kernels/libxenithium_pack.a.
# Without them it compiles only (the .sy.o files). Env: ICPX, OCLOC_DIR, DS41_OUT (output dir, default <repo>/../build-ds41-serve), PIN_CPUS (taskset list).
# CPU rules on octo: nice -n 19 and a taskset (default 48-55,112-119); on a machine without those cores the pin is dropped.
set -euo pipefail
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-99}   # no card is opened by a build
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${DS41_OUT:-$ROOT/../build-ds41-serve}"
LIBS="${DS41_LIBS:-$ROOT/../build}"
mkdir -p "$OUT"
MODE="${1:-selftest}"

RUN=(nice -n 19)
PIN="${PIN_CPUS:-48-55,112-119}"
taskset -c "$PIN" true >/dev/null 2>&1 && RUN+=(taskset -c "$PIN")

if [ "$MODE" = selftest ]; then
  "${RUN[@]}" g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread "$HERE/ds41_1214_selftest.cpp" -o "$OUT/ds41_1214_selftest"
  "$OUT/ds41_1214_selftest"
  exit 0
fi
[ "$MODE" = xf4 ] || [ "$MODE" = iq ] || { echo "usage: $0 selftest|xf4|iq" >&2; exit 2; }

ICPX="${ICPX:-$HOME/intel/oneapi/env/bin/icpx}"
OCLOC_DIR="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}"
[ -x "$ICPX" ] || { echo "ERROR: icpx not found at $ICPX (set ICPX)" >&2; exit 2; }
export PATH="$(dirname "$ICPX"):$OCLOC_DIR:/usr/local/bin:/usr/bin:/bin"
FP=(-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t)
INC=(-I"$HERE" -I"$HERE/iq/inc" -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/src/kernels" -I"$ROOT/src/arch/ds41" -I"$ROOT/tools/ds41_m3")
SRC="$HERE/ds41_1214_server.cpp"; BIN=xenithium-ds41-1214; DEFS=()
if [ "$MODE" = iq ]; then SRC="$HERE/iq/ds41_1214_iq_server.cpp"; BIN=xenithium-ds41-1214-iq; DEFS=(-DXEN_DS41_IQ=1); fi

echo "[ds41_serve] selftest (host)"
"${RUN[@]}" g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread "$HERE/ds41_1214_selftest.cpp" -o "$OUT/ds41_1214_selftest"
"$OUT/ds41_1214_selftest"

echo "[ds41_serve] cpu_experts.o (AVX2 host kernel)"
"${RUN[@]}" g++ -std=c++20 -O2 -mavx2 -mf16c -mfma -ffp-contract=off -fno-fast-math -pthread "${INC[@]}" -c "$ROOT/src/arch/ds41/cpu_experts.cpp" -o "$OUT/cpu_experts.o"

echo "[ds41_serve] compiling $(basename "$SRC") with icpx (AOT bmg)"
"${RUN[@]}" "$ICPX" -std=c++20 -O2 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" "${FP[@]}" "${DEFS[@]}" \
  -Wall -Wextra -Wno-unused-parameter "${INC[@]}" -c "$SRC" -o "$OUT/$BIN.sy.o"

LIBARGS=("$LIBS/src/libxenithium_ds41.a" "$LIBS/src/libxenithium_rt.a" "$LIBS/src/libxenithium_model.a" "$LIBS/src/libxenithium_text.a" "$LIBS/src/libxenithium_util.a" "$LIBS/src/kernels/libxenithium_pack.a")  # text: c762 constraints
for l in "${LIBARGS[@]}"; do
  [ -f "$l" ] || { echo "[ds41_serve] $l missing: compiled only (set DS41_LIBS to a CMake build dir of this tree to link)"; echo DS41_SERVE_COMPILE_DONE; exit 0; }
done
echo "[ds41_serve] linking $BIN (not run)"
"${RUN[@]}" "$ICPX" -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" "${FP[@]}" \
  "$OUT/$BIN.sy.o" "$OUT/cpu_experts.o" "${LIBARGS[@]}" -lze_loader -lpthread -o "$OUT/$BIN"
ZE_AFFINITY_MASK=99 "$OUT/$BIN" --help | head -3
sha256sum "$OUT/$BIN" | tee "$OUT/$BIN.sha256"
echo DS41_SERVE_BUILD_DONE
