#!/bin/bash
# Host-only run: nice 19, 16 CPUs of the allowed set, 16 threads. No GPU: nothing here opens a device.
# usage: run.sh OUTDIR [ds41_golden.py args...]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$1"; shift
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= ONEAPI_DEVICE_SELECTOR=opencl:cpu ZE_AFFINITY_MASK=
exec nice -n 19 taskset -c 49-56,113-120 "${PYTHON:-$HOME/qwen4-ref/venv/bin/python}" "$HERE/ds41_golden.py" --out "$OUT" "$@"
