#!/usr/bin/env bash
# NemoChonk-Nano-95B-A7B-Preview on the CPU: the user-facing one-command path.
#
#   scripts/nemo-cpu.sh --download          # fetch the weights (~60 GB) into ~/models/nemochonk
#   scripts/nemo-cpu.sh                     # demo: "The capital of France is", 24 greedy tokens
#   scripts/nemo-cpu.sh --prompt "..." --max-new 48
#   scripts/nemo-cpu.sh --prompt-file prompt.txt --max-new 48 --threads 64
#   scripts/nemo-cpu.sh --model /path/to/weights --prompt "..."   # weights elsewhere
#
# It builds build/xenithium-nemo-forward with scripts/build-nemo-cpu.sh when the binary is
# missing or older than the sources (no oneAPI needed), defaults --model to
# ${NEMO_MODEL:-~/models/nemochonk}, and passes every other argument to the tool
# (--threads, --prompt-file, --out, --bf16-dense, --no-preload-experts, ...). --help lists the
# tool's options. The weights are the original Mistral checkpoint (safetensors + params.json +
# tekken.json), not a GGUF; docs/nemo-cpu-preview.md has the details, speed and limits.
set -euo pipefail
cd "$(dirname "$0")/.."

readonly REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
readonly REV=9cd610c3f4de49ebdaed5ca745acee74757713d6   # the revision the parity run used
model=${NEMO_MODEL:-$HOME/models/nemochonk}
model=${model/#\~/$HOME}
binary=${NEMO_BUILD_DIR:-build}/xenithium-nemo-forward
download=0
rebuild=0
have_prompt=0
declare -a pass=()

usage() {
  cat <<EOF
usage: $(basename "$0") [--model DIR] [--prompt TEXT | --prompt-file FILE] [--max-new N]
                        [--threads N] [--download] [--rebuild] [tool options...]

  (no prompt)            demo: "The capital of France is", 24 tokens
  --download             download the weights (~60 GB) from Hugging Face into --model / \$NEMO_MODEL,
                         pinned to revision ${REV:0:12}; resumes when interrupted
  --model DIR            checkpoint folder (default \${NEMO_MODEL:-\$HOME/models/nemochonk})
  --prompt TEXT          raw text prompt (completed, not chat-formatted)
  --prompt-file FILE     prompt from a file (trailing newlines stripped)
  --max-new N            tokens to generate (default 32 for a text prompt, 24 for the demo)
  --threads N            CPU threads (default: all hardware threads)
  --rebuild              rebuild the CPU tool first
  --encode               print the prompt's token ids only (no weights read)
  --validate             check the checkpoint's tensors/shapes (no weights loaded)
  --bf16-dense           use the original BF16 dense weights (default: Q8_0, the reference format)
  --no-preload-experts   read each token's experts from disk instead of preloading them (default:
                         preload when MemAvailable >= 80 GB)
  --out FILE             also write the reference-shaped JSON + logits dump
  --help                 this text; 'xenithium-nemo-forward --help' lists every tool option

  NEMO_MODEL=~/models/nemochonk  default checkpoint folder
  NEMO_BUILD_DIR=build           where the binary lives
  CXX=g++                        compiler for the standalone build (scripts/build-nemo-cpu.sh)
EOF
}

while (($#)); do
  case $1 in
    --download) download=1; shift ;;
    --rebuild) rebuild=1; shift ;;
    --model)
      [[ $# -ge 2 ]] || { echo "nemo-cpu: --model needs a directory" >&2; exit 2; }
      model=$2
      model=${model/#\~/$HOME}
      shift 2 ;;
    --prompt | --prompt-file | --tokens | --batch)
      [[ $# -ge 2 ]] || { echo "nemo-cpu: $1 needs a value" >&2; exit 2; }
      have_prompt=1
      pass+=("$1" "$2")
      shift 2 ;;
    --validate | --encode)
      have_prompt=1
      pass+=("$1")
      shift ;;
    -h | --help) usage; exit 0 ;;
    *) pass+=("$1"); shift ;;
  esac
done

# --download: the original Mistral checkpoint (4 safetensors shards ~60 GB, params.json,
# tekken.json, index). A stopped download resumes in the same folder.
if ((download)); then
  have_shards=$(find "$model" -maxdepth 1 -name 'consolidated-0*.safetensors' 2>/dev/null | wc -l | tr -d ' ')
  if [[ $have_shards -ge 4 && -f $model/params.json && -f $model/tekken.json ]]; then
    echo "nemo-cpu: weights already in $model ($have_shards shards); not downloading again" >&2
  else
    mkdir -p "$model"
    echo "nemo-cpu: downloading $REPO @ ${REV:0:12} -> $model (~60 GB)" >&2
    export HF_HUB_DISABLE_TELEMETRY=1
    export HF_XET_HIGH_PERFORMANCE=${HF_XET_HIGH_PERFORMANCE:-1}
    if command -v hf >/dev/null 2>&1; then
      hf download "$REPO" --revision "$REV" --local-dir "$model" --max-workers "${BLINE_HF_WORKERS:-16}"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "$REPO" --revision "$REV" --local-dir "$model" --max-workers "${BLINE_HF_WORKERS:-16}"
    else
      # download-model.sh uses hf/huggingface-cli or a git clone; it warns about config.json /
      # tokenizer.json, which this checkpoint does not ship (it has params.json + tekken.json).
      HF_REVISION=$REV MODELS_DIR=$(dirname "$model") scripts/download-model.sh "$REPO" "$(basename "$model")" || {
        echo "nemo-cpu: download failed; install huggingface_hub (the 'hf' command) and retry" >&2
        exit 1
      }
    fi
    echo "nemo-cpu: downloaded $model" >&2
  fi
  if ((have_prompt == 0)); then
    echo "nemo-cpu: run it with:  scripts/nemo-cpu.sh --prompt \"The capital of France is\" --max-new 32" >&2
    exit 0
  fi
fi

# Build the standalone CPU tool when it is missing, --rebuild was given, or a source is newer.
stale=0
if ((rebuild)) || [[ ! -x $binary ]]; then
  stale=1
elif [[ -n $(find src/arch/nemo include/xenithium/arch/nemo tools/nemo-forward src/model src/util \
  -newer "$binary" -type f \( -name '*.cpp' -o -name '*.hpp' \) -print -quit 2>/dev/null) ]]; then
  stale=1
fi
if ((stale)); then
  scripts/build-nemo-cpu.sh --out "${NEMO_BUILD_DIR:-build}"
fi

# Nothing asks the tool to do anything: run the demo.
if ((have_prompt == 0)); then
  pass=(--prompt "The capital of France is" --max-new 24)
fi

exec "$binary" --model "$model" "${pass[@]}"
