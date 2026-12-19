# B-Line — NemoChonk-Nano-95B-A7B-Preview on the CPU (preview)

B-Line is our modified fork of Niluthon's Xenithium. This preview adds Mistral 5 Nano
(**NemoChonk-Nano-95B-A7B-Preview**: 95.2B total / 6.7B active, MXFP4 routed experts, 32 Gated-DeltaNet
blocks + 8 dense MQA attention blocks, 28 MoE + 4 dense FFN blocks, 3 wide-residual streams) as a
**CPU-only** path: the validated host forward packaged as a one-command tool. It is a compatibility
preview — no B70 kernels are included and no GPU speeds are claimed; the GPU fast path (packed
experts at 1.6–1.8 bpw + B-Line kernels) is the next step.

## What you can run

```
scripts/nemo-cpu.sh --download          # the original Mistral checkpoint (~60 GB) into ~/models/nemochonk
scripts/nemo-cpu.sh                     # demo prompt, 24 tokens
scripts/nemo-cpu.sh --prompt "The capital of France is" --max-new 48 --threads 64
scripts/nemo-cpu.sh --prompt-file prompt.txt --max-new 48 --threads 64
```

No oneAPI or GPU: `scripts/nemo-cpu.sh` builds `build/xenithium-nemo-forward` with the system C++
compiler when needed (g++ 16.2: 10 s; g++ 15.2: 20 s), then runs the host forward from a text prompt
(Tekken tokenizer from the checkpoint's `tekken.json`, BOS added, greedy, EOS stop, detokenized
output). Raw completion only: no chat template, sampling, batching or server. `--bf16-dense` runs the
original BF16 dense weights through the F32 path; the default is the reference GGUF's Q8_0 dense
format. `--encode` prints prompt token ids only; `--validate` checks the checkpoint's tensors/shapes.

**What a user needs:** the [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
checkpoint at revision `9cd610c3f4de49ebdaed5ca745acee74757713d6` (~60 GB: four `consolidated-*.safetensors`
shards + `params.json` + `tekken.json` + the index; public, not gated), ~68 GB RAM with experts preloaded
(observed peak RSS; the default when `MemAvailable ≥ 80 GB`; otherwise ~20 GB and on-demand expert reads,
~0.9 GB/token from disk), and an x86-64 Linux box with a C++20 compiler. Full guide: [docs/nemo-cpu-preview.md](docs/nemo-cpu-preview.md).

## Measured (18 Dec 2026)

| run | open | prompt | decode |
|---|---:|---:|---:|
| p01-capital, 48 tokens, **64 threads, experts preloaded** (octo: 128 cores, 499 GB RAM, weights on NFS) | 275.8 s | 6 tokens 1.95 s (0.33 s/tok) | **0.32 s/tok** (48 tokens in 15.42 s) |
| 8-prompt batch, 64 threads, preloaded | 275.8 s | 0.32–0.33 s/tok (p08: 186 tokens, 60.75 s) | 0.32–0.33 s/tok for all 8 (whole batch 8m22) |
| p01, 8 tokens, 24 threads, no preload (PC; MemAvailable 46 GB; weights on NFS) | 220.8 s | 121 s (20.2 s/tok) | 19.8 s/tok — NFS-bound on-demand reads |

All 8 slow prompts are in [docs/nemo-cpu-preview.md](docs/nemo-cpu-preview.md); the per-prompt lines
are in the evidence below. Decode is memory-bound on the CPU: the forward is the reference
implementation (scalar per-row loops), not a tuned kernel.

## Parity

Same reference build and dumps as the M1 port (`llama.cpp` PR #35028 @ `56489a5`, CUDA, 3× RTX,
`-c 2048 -b 2048`, F16 KV, greedy; the model's checkpoint is the original BF16/MXFP4 one, dense
quantised to the reference GGUF's Q8_0 in memory). 8 prompts × greedy 48 tokens, full 262144-vocab
logits:

| prompt | prompt toks | greedy match (48) | first diff | step-0 mean/max | matched-prefix mean/max |
|---|---:|---:|---:|---:|---:|
| p01-capital | 6 | **48/48** | – | 0.052 / 0.39 | 0.044 / 1.64 |
| p02-fib | 15 | **48/48** | – | 0.126 / 0.90 | 0.083 / 2.22 |
| p03-math | 11 | 8/48 | 3 | 0.107 / 0.86 | 0.074 / 0.86 |
| p04-gold | 7 | 47/48 | 30 | 0.051 / 0.51 | 0.111 / 4.78 |
| p05-moon | 11 | 5/48 | 4 | 0.037 / 0.22 | 0.041 / 0.34 |
| p06-spanish | 16 | 27/48 | 27 | 0.042 / 0.34 | 0.069 / 1.48 |
| p07-quicksort | 31 | **48/48** | – | 0.067 / 0.41 | 0.128 / 3.21 |
| p08-long | 186 | **48/48** | – | 0.044 / 0.41 | 0.048 / 0.77 |

- **4/8 prompts are 48/48 greedy identical.** The other 4 diverge only at reference top-2 near-ties:
  gaps **0.004, 0.019, 0.042, 0.094** logits (our top-1 is the reference's rank-2 and vice versa);
  no prompt diverges on a clear margin.
- Matched-prefix **mean |Δlogit| 0.037–0.128**; prompt-prefill row mean 0.037–0.126.
- **Baseline noise:** the same GGUF on `llama.cpp` CPU vs CUDA differs by mean |Δ| 0.040, max 0.283 on
  p01 — our Δ to the CUDA dump is at that precision floor.
- The preview's text-prompt path produced the reference prompt token ids for all 8 prompts, and its
  p01 logits reproduced the M1 host run (mean 0.0438, max 1.64).

This is parity with the reference implementation, not an evaluation of the model: no quality
benchmarks (KL, task accuracy, head-to-head) are claimed in this preview.

## Not in this preview

- **No B70 / Arc GPU kernels, no packed weights, no server**: the model runs on the CPU only. The GPU
  fast path (routed experts packed at 1.6–1.8 bpw + dense Q8_0, GDN / attention / MoE kernels, TP1
  then TP2) is the M2 follow-up.
- Sparse DSA attention above 2048 tokens (the reference llama.cpp build does not implement it either;
  dense causal attention is capped at `--max-context 2048`), FP8 KV, MTP layers, the vision tower,
  chat templating, sampling, batching, KV paging.
- No quantisation of the checkpoint on disk: the tool reads the original checkpoint and quantises the
  dense matrices to Q8_0 in memory.

## Licence

The model is **Mistral 5 Nano Preview** by Mistral AI, under the **Mistral 5 Ecosystem Open-Weight
License** (a modified MIT licence; see the checkpoint's `LICENSE.md`, also at
<https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md>). In short:
attribution; a separate commercial licence with Mistral is required if you operate the model as a
service business or your aggregate revenue exceeds US$1 billion over 12 months; the model is
provided “as is”. Weights are **not re-hosted**: `scripts/nemo-cpu.sh --download` fetches the original
checkpoint from Hugging Face, pinned to a revision. B-Line / Xenithium itself is Apache-2.0 (`LICENSE`,
`NOTICE`); no model weights are in this repository. This is an unofficial port, not a Mistral or
NVIDIA product.

## Evidence

- `NEMOPORT-REPORT.md` (M1 host reference: architecture, weight map, parity, sizing) — in the porting
  workspace.
- `nemo-cpu-evidence/`: tokenizer oracle (213/213 corpus lines; 8/8 reference prompts), the 8-prompt
  parity summary (`parity-8prompt.txt`), the per-prompt dumps (JSON; full logits on the NAS), the
  tests log (`test-nemo-host-with-model.log`: 69 passed, 0 failed), and the p01/preview run logs.
- Commands: `scripts/nemo-cpu.sh --help`, `xenithium-nemo-forward --help`; tests: the `nemo-host`
  target in `tests/CMakeLists.txt` (tokenizer gate: tiny fixture always, the model's `tekken.json`
  when `XEN_NEMO_MODEL` is set).
