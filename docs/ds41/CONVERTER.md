# ds41 converter (M1 part A)

Files: `tools/ds41/{convert,dequant,gguf_small,verify,size}.py`, `tools/ds41/tensor_manifest.json` (generated), `tools/ds41/tests/`. Python 3.12, numpy only
(torch is imported only by tests, in a CPU-only subprocess with devices hidden). Never opens a GPU. Format: `FORMAT.md`.

## Run (octo; nice, pinned cores, at most 16 processes)
```
cd ~/octoserver-tests/xenithium-upgrades/xen-ds41          # branch xen-ds41-m1
PY=~/qwen4-ref/venv/bin/python                              # numpy 2.5 (system python3 has no numpy)
nice -n 19 taskset -c 49-63,113-127 $PY -I tools/ds41/convert.py --layers 0,1 --procs 12 --out ~/octoserver-tests/xenithium-upgrades/xen-ds41-data/m1
  options: --layers 0,1 | 0-3   --mtp 0   --top embed,norm[,head]   --no-experts   --resume   --max-gb 40   --src --gguf --engram-dir
$PY -I tools/ds41/verify.py OUT --pilot ~/models-ds41-pilot/w4g128 --per-layer 8       # exit 0 = all checks pass
$PY -I tools/ds41/size.py --measured OUT                                               # size table + projection
$PY -I tools/ds41/convert.py --emit-tensor-manifest tools/ds41/tensor_manifest.json   # headers only
tools/ds41/tests/run_tests.sh $PY                                                      # 26 tests, about 35 s
```
## Behaviour
- Streams: one expert (about 18 MB of reads) per worker task, one tensor at a time for the trunk; a layer's expert file is written as results arrive (peak RAM a few GB).
  Header is built from source shapes first, so no second pass. Output goes to `*.tmp` then renamed; `--resume` skips finished files (`.parts/`).
- Refuses: more than 16 processes, estimate above `--max-gb`, free disk below 2x the estimate, existing output files without `--resume`.
- Hashes: sha256 of every tensor and file while writing (`manifest.json`, `SHA256SUMS`); `verify.py` re-reads everything and recomputes them.
- Speed measured here: one expert layer (6.6 GiB output) about 80-90 s with 12 processes; trunk layer 3 s. Full 40 layers + MTP about 1 hour (estimate).
- Licence/credit: our own code, seeded from our c220 pilot; no Larry-DS / xe-serve code copied. Xenithium is Niluthon's (Apache-2.0); this is our port on it.

## verify.py checks
header audit; sha256 re-hash; round-trip dequant (re-read output, unpack, dequant) vs a fresh dequant of the source for 8 random experts per layer: relative error and SQNR,
mean must be <= 1.01 x 0.0705; trunk FP8 tensors equal the exact f32 dequant bit for bit and verbatim tensors equal source bytes; engram-small equals the GGUF;
optional bit comparison with the pilot output (per tensor and per file sha256).
