#!/usr/bin/env bash
# Build xenithium-muse-gpu: the B70 (SYCL) forward of Muse-Glimmer-1.5-30B from the B-Line dense W4
# `muse-text-w4g32` pack. icpx + AOT bmg; no card is opened by the build.
#
#   scripts/build-muse-gpu.sh [--out PATH] [--clean]
# Env: ICPX (default icpx), OCLOC_DIR (dir with ocloc; default the octo bench dir when present),
#      MUSE_GPU_ARCH (default bmg).
# On octo the oneAPI env lives in ~/intel/oneapi/env; this script puts it on PATH when icpx is not found.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
out=${MUSE_GPU_OUT:-$ROOT/build/xenithium-muse-gpu}
clean=0
while (($#)); do
  case $1 in
    --clean) clean=1; shift ;;
    --out) [[ $# -ge 2 ]] || { echo "build-muse-gpu: --out needs a path" >&2; exit 2; }; out=$2; shift 2 ;;
    -h|--help) echo "usage: $(basename "$0") [--out PATH] [--clean]"; exit 0 ;;
    *) echo "build-muse-gpu: unknown argument: $1" >&2; exit 2 ;;
  esac
done
if ! command -v icpx >/dev/null 2>&1 && [[ -x $HOME/intel/oneapi/env/bin/icpx ]]; then
  export PATH="$HOME/intel/oneapi/env/bin:$PATH"
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$HOME/intel/oneapi/env/lib"
fi
icpx=${ICPX:-icpx}
command -v "$icpx" >/dev/null 2>&1 || { echo "build-muse-gpu: icpx not found (set ICPX or the oneAPI env)" >&2; exit 1; }
if [[ -z ${OCLOC_DIR:-} && -d $HOME/octoserver-tests/xenithium-bench/bin ]]; then
  export PATH="$HOME/octoserver-tests/xenithium-bench/bin:$PATH"
elif [[ -n ${OCLOC_DIR:-} ]]; then
  export PATH="$OCLOC_DIR:$PATH"
fi
arch=${MUSE_GPU_ARCH:-bmg}
srcs=(
  tools/muse-gpu/main.cpp
  src/arch/muse/gpu_model.cpp src/arch/muse/gpu_kernels.cpp
  src/arch/muse/config.cpp
  src/model/checkpoint.cpp src/model/config.cpp src/util/json.cpp
  src/text/tokenizer.cpp src/text/unicode.cpp src/text/jinja.cpp
)
for f in "${srcs[@]}"; do [[ -f $f ]] || { echo "build-muse-gpu: missing $f" >&2; exit 1; }; done
mkdir -p "$(dirname "$out")"
[[ $clean == 1 ]] && rm -f "$out"
# device code: strict IEEE (the F32 reference numerics need the plain divisions/sqrts and no reassociation)
fp="-fno-fast-math -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt"
echo "cc+link xenithium-muse-gpu ($arch)"
"$icpx" -std=c++20 -O2 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device $arch" $fp \
  -I include -I src -I src/arch/muse \
  "${srcs[@]}" -lpthread -o "$out"
echo "built $out"
