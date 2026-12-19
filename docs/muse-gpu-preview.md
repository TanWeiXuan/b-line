# Muse-Glimmer 1.5 on the Arc GPU — GPU preview

Meta's **Muse-Glimmer-1.5-30B** (`muse` arch, dense 27.85B text model) on **one Intel Arc Pro B70**, served through the
B-Line engine: every projection and the head on the **existing XMX W4-g32 kernels**, a new XMX attention path for
Muse's gated GQA with the `[Local, Local, Local, Global] × 13` pattern, and bf16 KV. This is the GPU preview that
follows the CPU preview ([muse-glimmer.md](muse-glimmer.md)) — the same weights, on the card.

The fast path uses our **`muse-text-w4g32` pack** (16.11 GB, B-Line's dense W4 `ct_zp` g32 layout, decode verified
2e-16 against the layout reference; weight error: 4-bit RTN from BF16 — head-to-head in
`MUSE-QUANT-REPORT.md`, best top-1/task accuracy of the 4-bit arms). The official INT4 checkpoint (14.37 GB, group 256)
still needs a new dense W4 layout/kernel; IQ4_XS (14.8 GB) is the closest-to-BF16 pack but needs a new decode kernel.

## Requirements

- Linux, the Intel oneAPI/SYCL toolchain (`icpx`, AOT `bmg`), OpenMP. Build: `scripts/build-muse-gpu.sh` (or the full
  engine build; `xenithium-muse-gpu` is the standalone forward, `xenithium-muse-engine` the engine-path parity/timing
  tool, `xenithium-server` the server).
- **One Arc Pro B70 (32 GB)** in this preview (no TP2 yet). Driver: compute-runtime 26.44.40734.8 as for the other Arc
  previews.
- The pack: `/mnt/nas/muse/packs/muse-text-w4g32` (16.11 GB) — **not yet on Hugging Face**; it is staged on octo, or
  build it from the BF16 checkpoint with `tools/muse-quant`.
- Text only; one sequence/slot; no vision, no DFlash-2 drafter, no Muse tool parser (chat renders the checkpoint's
  `chat_template.jinja`, but the reply lands in the reasoning field under the generic ChatML parser).

## Build and run

```bash
scripts/build-muse-gpu.sh                       # xenithium-muse-gpu (standalone SYCL forward)
# engine path (server + parity/timing tool) is part of the normal build:
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target xenithium-server xenithium-muse-engine -j8
```

Standalone: `build/xenithium-muse-gpu --model <muse-text-w4g32 pack> --prompt "..."` (or `--chat`, `--batch`).
Server (1 card):

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0 OMP_NUM_THREADS=8
build/xenithium-server --model <muse-text-w4g32 pack> --tp 1 --card 0 --kv bf16 --slots 1 \
  --context 8192 --port 8131 --served-model-name muse --warmup 1
```

`/v1/models` lists `muse`; `/v1/completions` and chat work (chat via the checkpoint's template; see the parser limit).
The engine tool: `build/xenithium-muse-engine --model <pack> --batch <tokens.tsv> --max-new N --context C --prefill-chunk 256`
(tokens in a file — a `--tokens` string over ~128 KiB hits the argv limit).

## Measured on 1 × Arc Pro B70 (octo, 19 Dec 2026)

| | 4K prompt | 32K prompt |
|---|---|---|
| prefill (chunk 256) | **1,370–1,410 tok/s** (2.90–2.99 s) | **1,302 tok/s** (25.16 s) |
| decode | 23.7–25.3 tok/s (0.040–0.042 s/tok) | 23.8 tok/s |
| short context decode | 28–29 tok/s | |

Roofline floor: 16.1 GB read per token at ~600 GB/s → ~27 ms/token; measured ~40 ms/token (≈1.5× the floor).
Parity against the CPU w4g32 reference (`tests/muse_ref.py --report`): **greedy 24/24 tokens identical**, teacher-forced
top-1 **66/66** (14/14, 37/37, 15/15), mean |Δlogit| **0.027**, max 0.305 — the W4A16 XMX numerics floor (the F32
minimal runner is at 5.6e-6). Minimal F32 runner (not the deliverable): 20.4 tok/s decode.

Tests: `xenithium-test-muse-host` (54 checks with the INT4 checkpoint), `model`, `tokenizer`, `test-docs`; the engine
parity/timing runs are the numbers above. A 300-token prompt at chunk 1 vs 256 gave the same 4 greedy tokens
(argmax level; full-row chunk comparison not run).

## Limits and notes

- **One card only** (no TP2); **bf16 KV only** — the int8 KV and 1M context are not in this preview (16.1 GB weights +
  14 GB bf16 KV at 1M is tight on 32 GB; int8 KV 7 GB fits).
- **w4g32 is a plain RTN pack** (no calibration): the "capital of…" prompt answers "Italy" — that is the pack's own
  output, identical between the GPU and the CPU reference (not a runtime bug). Quality: `MUSE-QUANT-REPORT.md`
  (W4-g32: KL 0.0267 vs official INT4 0.0352 as run in W4A16; task accuracy 57 % vs 22 %).
- Raw-completion needle: 853-token prompt **PASS** (`4821-ORCHID-77`); a 5,533-token raw prompt **FAILS** (format drift
  / quality of the uncalibrated pack without the chat template) — chat-template needles and the cage bars are not in
  this preview.
- Fixed in this branch: the windowed layers of the new `gqa_attn_fa_muse` (G=16/D=128 wrapper of the XMX `gqa` fa
  body) ran whole groups and left the tail partial unset, so windowed attention produced NaN; now windowed layers run
  `attn_fa<FL>` directly and full layers keep the tail split + merge.
- No vision, no DFlash-2, no MTP; no Muse tool parser; no 1M context yet.
- Licence: Apache-2.0 (Meta Superintelligence Labs); weights not re-hosted. B-Line is our modified fork of Niluthon's
  Xenithium.

Next: int8 KV + 1M on one B70, TP2, the tool parser, the official-INT4 / IQ4_XS kernels, the HF pack.
