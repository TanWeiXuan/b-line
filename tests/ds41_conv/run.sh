#!/bin/sh
# usage: tests/ds41_conv/run.sh [python]   host only (no GPU, no torch); nice 19.  Runs the converter fixture + manifest tests, then the tools/ds41/tests suite.
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${1:-}
if [ -z "$PY" ]; then
  for c in "$DS41_PY" "$HOME/qwen4-ref/venv/bin/python" python3; do
    if [ -n "$c" ] && "$c" -c "import numpy" 2>/dev/null; then PY=$c; break; fi
  done
fi
[ -n "$PY" ] || { echo "no python with numpy found (set DS41_PY)" >&2; exit 2; }
cd "$HERE" && nice -n 19 "$PY" -W error::ResourceWarning -m unittest discover -v -s . -p "test_conv*.py" || exit 1
exec "$HERE/../../tools/ds41/tests/run_tests.sh" "$PY"
