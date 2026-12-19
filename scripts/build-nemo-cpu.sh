#!/usr/bin/env bash
# Build the NemoChonk CPU preview (xenithium-nemo-forward) with a plain C++20 compiler.
# No oneAPI, icpx, SYCL or GPU: the host forward is portable C++ (the same code the M1 port's
# reference run used). The result is $NEMO_BUILD_DIR/xenithium-nemo-forward (default build/).
#
#   scripts/build-nemo-cpu.sh              # g++ -O3 -march=native
#   scripts/build-nemo-cpu.sh --clean      # rebuild from scratch
#   CXX=clang++ scripts/build-nemo-cpu.sh  # another compiler
#   NEMO_CPU_ARCH= scripts/build-nemo-cpu.sh   # no -march=native (portable binary)
#
# See docs/nemo-cpu-preview.md for the user path (scripts/nemo-cpu.sh builds when needed).
set -euo pipefail
cd "$(dirname "$0")/.."

cxx=${CXX:-g++}
out=${NEMO_BUILD_DIR:-build}
clean=0
while (($#)); do
  case $1 in
    --clean) clean=1; shift ;;
    --out)
      [[ $# -ge 2 ]] || { echo "build-nemo-cpu: --out needs a directory" >&2; exit 2; }
      out=$2; shift 2 ;;
    -h | --help)
      echo "usage: $(basename "$0") [--clean] [--out DIR]   (CXX=, NEMO_CPU_ARCH=; default: build/xenithium-nemo-forward)"
      exit 0 ;;
    *)
      echo "build-nemo-cpu: unknown argument: $1" >&2
      exit 2 ;;
  esac
done
if ! command -v "$cxx" >/dev/null 2>&1; then
  echo "build-nemo-cpu: compiler '$cxx' not found; set CXX (g++ or clang++ with C++20)" >&2
  exit 1
fi

# The CPU preview's sources: the nemo arch (config, checkpoint weights, the host forward, the
# Tekken tokenizer), the shared checkpoint/config/json readers, and the tool.
readonly srcs=(
  src/arch/nemo/config.cpp
  src/arch/nemo/weights.cpp
  src/arch/nemo/model.cpp
  src/arch/nemo/tekken.cpp
  src/model/checkpoint.cpp
  src/model/config.cpp
  src/util/json.cpp
  tools/nemo-forward/main.cpp
)
for f in "${srcs[@]}"; do
  [[ -f $f ]] || { echo "build-nemo-cpu: missing source $f (run from a full checkout)" >&2; exit 1; }
done

# -march=native when the compiler supports it (the default); NEMO_CPU_ARCH= or another value
# overrides it (e.g. NEMO_CPU_ARCH=x86-64-v3 for a binary to copy to another machine).
arch=${NEMO_CPU_ARCH-native}
declare -a cxxflags=(-O3 -std=c++20 -pthread -I include -I src)
[[ -n $arch ]] && cxxflags+=("-march=$arch")

mkdir -p "$out"
if ((clean)); then rm -f "$out/xenithium-nemo-forward"; fi
echo "build-nemo-cpu: $cxx ${cxxflags[*]} ${srcs[*]} -> $out/xenithium-nemo-forward" >&2
t0=$SECONDS
"$cxx" "${cxxflags[@]}" "${srcs[@]}" -o "$out/xenithium-nemo-forward"
echo "build-nemo-cpu: built $out/xenithium-nemo-forward in $((SECONDS - t0)) s" >&2
