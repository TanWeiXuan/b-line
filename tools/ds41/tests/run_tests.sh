#!/bin/sh
# usage: tools/ds41/tests/run_tests.sh [python]   (host only; pure unittest; torch only in a CPU subprocess)
# Default python: $DS41_PY, then the torch venv, then python3 - the first that can import numpy (the system python3 on octo has none).
PY=${1:-}
if [ -z "$PY" ]; then
  for c in "$DS41_PY" "$HOME/qwen4-ref/venv/bin/python" python3; do
    if [ -n "$c" ] && "$c" -c "import numpy" 2>/dev/null; then PY=$c; break; fi
  done
fi
[ -n "$PY" ] || { echo "no python with numpy found (set DS41_PY)" >&2; exit 2; }
cd "$(dirname "$0")" && exec nice -n 19 "$PY" -W error::ResourceWarning -I -m unittest discover -v -s . -p "test_*.py" -t .
