#!/bin/bash
# ds41 IQ kernels: build + run.  host:   tests/ds41_iq_build.sh host vectors.bin      (g++, any machine)
#                                device: tests/ds41_iq_build.sh dev   (on octo; compile only, icpx AOT bmg) -> $OUT/iq_dev_test
# Run the device test on ONE free card only after a qwen-audit APPROVE:  ZE_AFFINITY_MASK=<n> $OUT/iq_dev_test vectors.bin [--bench]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OUT="${IQ_OUT:-$ROOT/../build}"; mkdir -p "$OUT"
case "${1:-host}" in
  host) g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -I"$ROOT/src/kernels" "$ROOT/tests/ds41_iq_host_test.cpp" -o "$OUT/iq_host_test" && "$OUT/iq_host_test" "${2:?vectors.bin}" ;;
  experts) g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -I"$ROOT/include" -I"$ROOT/src" -I"$ROOT/src/kernels" -I"$ROOT/src/arch/ds41" "$ROOT/tests/ds41_iq_experts_test.cpp" "$ROOT/src/arch/ds41/iq_experts.cpp" "$ROOT/src/arch/ds41/loader.cpp" "$ROOT/src/arch/ds41/loader_dequant.cpp" "$ROOT/src/arch/ds41/loader_sha256.cpp" "$ROOT/src/model/checkpoint.cpp" "$ROOT/src/model/config.cpp" "$ROOT/src/util/json.cpp" "$ROOT/src/arch/deepseek41/config.cpp" "$ROOT/src/arch/deepseek41/names.cpp" "$ROOT/src/arch/deepseek41/layout.cpp" -pthread -o "$OUT/iq_experts_test" && "$OUT/iq_experts_test" ;;
  dev)
    ICPX="${ICPX:-$HOME/intel/oneapi/env/bin/icpx}"; export PATH="${OCLOC_DIR:-$HOME/octoserver-tests/xenithium-bench/bin}:$PATH"
    FP="-fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-id-queries-range=size_t"
    nice -n 19 taskset -c 49-63,113-127 "$ICPX" -std=c++20 -O3 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" $FP -Wall -Wextra -Wno-unused-parameter \
      -I"$ROOT/src/kernels" "$ROOT/src/kernels/ds41/iqk.cpp" "$ROOT/tests/ds41_iq_dev_test.cpp" -o "$OUT/iq_dev_test" ;;
esac
