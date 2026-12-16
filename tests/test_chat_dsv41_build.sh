#!/bin/bash
# c360 ds41-ready: host build + run of the DeepSeek-V4.1 chat gate. Plain g++, no SYCL, no device. tests/test_chat_dsv41_build.sh build|run
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OUT="${DS41_CHAT_OUT:-$ROOT/../ds41-chat-build}"; mkdir -p "$OUT"
FLAGS="-std=c++20 -O1 -Wall -Wextra -Wno-unused-parameter -pthread"
SRC="$ROOT/src/text/tokenizer.cpp $ROOT/src/text/unicode.cpp $ROOT/src/text/json_constraint.cpp $ROOT/src/text/jinja.cpp $ROOT/src/text/chat_registry.cpp $ROOT/src/text/json_regex.cpp $ROOT/src/text/chat/*.cpp $ROOT/src/util/json.cpp"
case "${1:-build}" in
  build) ${CXX:-g++} $FLAGS -I"$ROOT/include" -I"$ROOT/src" -DXENITHIUM_SOURCE_DIR="\"$ROOT\"" "$ROOT/tests/test_chat_dsv41.cpp" $SRC -o "$OUT/ds41-chat-dsv41" ;;
  run) shift; "$OUT/ds41-chat-dsv41" "$@" ;;
  *) echo "usage: $0 build|run"; exit 2 ;;
esac
