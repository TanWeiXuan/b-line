# B-Line preview — CPU compatibility for two new models (Muse-Glimmer 1.5, NemoChonk 95B)

B-Line is our modified fork of Niluthon's Xenithium. This is a **preview**: it adds CPU-only runners so two new models can be tried today on any x86-64 machine — **no Intel GPU needed**. The Arc Pro B70 kernels for these models are the next step and are **not** in this preview. Everything for DeepSeek-V4.1-Flash-1214 (the v1.1.3 model) is unchanged; the pretrained weights are **not** re-hosted here — download them from the model cards linked below.

## What is in this preview

### 1. Muse-Glimmer-1.5-30B (Meta) — CPU preview, text only

A new dense architecture: 52 layers, hidden 6656, gated GQA (32 Q / 2 KV heads, head dim 128) with a `[Local, Local, Local, Global]` pattern × 13 (sliding window 2048; RoPE on the local layers only, global layers NoPE), SwiGLU 19,968, vocab 202,048, 1M+ context. Meta releases INT4 (`fractional_q4`, group 256, fp16 scale/offset) and BF16 checkpoints; this preview reads **both directly** (no conversion).

- Build (plain g++, no oneAPI): `tools/muse-forward/build-standalone.sh` → `build/xenithium-muse-forward` (also a CMake target `xenithium-muse-forward`).
- Run: `xenithium-muse-forward --model <Muse-Glimmer-1.5-30B-INT4 dir> --prompt "..."` (also `--chat`, with the checkpoint's chat template and `--effort`; `--tokens`, `--batch`, `--validate`, `--out`).
- Speed (CPU, octo EPYC 7713): **0.30–0.32 s/token** on 64 threads; 0.43 s/token on 24 threads. INT4 resident **14.37 GB**; BF16 55.7 GB.
- Parity: **BF16 vs HF transformers F32 — 480/480 greedy tokens identical (10/10 prompts)**, mean |Δlogit| 7.6e-6. **INT4 vs llama.cpp on the official Q4_K GGUF — 6/10 prompts 48/48**; the other four diverge only at top-2 near-ties (gaps 0.043–0.090); teacher-forced mean |Δ| 0.097, top-1 633/640.
- Limits: text only (vision/video not in this preview), no B70 kernels, no DFlash-2 drafter, raw output (no `to=...` chat parser), no server/UI path.
- Docs: `docs/muse-glimmer.md`. License: Apache-2.0 (Meta Superintelligence Labs); weights not re-hosted.

### 2. NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) — CPU preview

Hybrid Gated Delta Net + dense MQA attention MoE: 95.2B total / 6.7B active, 512 routed experts top-10 (`sigmoid` router), wide residual, 1M context, MXFP4 experts + Q8_0 dense. This preview packages the validated host forward as a one-command CPU tool.

- Run: `scripts/nemo-cpu.sh --download` (the official safetensors checkpoint, ~60 GB, pinned HF revision) → `scripts/nemo-cpu.sh` (demo) or `scripts/nemo-cpu.sh --prompt "..." --max-new 48 --threads 64`. Standalone g++ build: `scripts/build-nemo-cpu.sh` (no oneAPI; ~10–20 s).
- Speed: **0.32–0.33 s/token** on 64 threads (octo); ~68 GB RAM when preloaded (auto when MemAvailable ≥ 72 GB), ~20 GB without.
- Parity: 4/8 prompts 48/48 greedy identical with the reference dumps; the other four diverge only at reference top-2 near-ties (matched-prefix mean |Δlogit| 0.037–0.128 — the same order as a llama.cpp CPU-vs-CUDA check, 0.040). Prompt ids equal the reference for all 8.
- Limits: text only; no B70 kernels; no MTP, no sparse DSA indexer (>2048 ctx), no vision; raw greedy completion (no chat template).
- Docs: `docs/nemo-cpu-preview.md`, `RELEASE-NOTES-nemo-preview.md`. License: **Mistral 5 Ecosystem Open-Weight License** (modified MIT; operating a Model-as-a-Service business or use by organisations with annual revenue above $1B requires a separate agreement with Mistral) — read it before deploying.

## Not in this preview, and next steps

- **Arc Pro B70 kernels** for both models (the fast path; they need new kernels) — next.
- Quant packs for B-Line: NemoChonk IQ experts (~1.75 bpw, ~25 GB) and Muse IQ packs (4-bit ~14.8 GB, 3-bit, 2-bit) — in progress.
- Vision input, drafter heads (DFlash-2), NemoChonk MTP and sparse indexer, sampling/batching, server/UI integration.
- No quality evaluations (KL/head-to-head) are claimed here; parity above is correctness against the reference implementations. Evaluations follow.

## Credits and licenses

- **B-Line is our modified fork of Niluthon's Xenithium.**
- Muse-Glimmer 1.5: Meta Superintelligence Labs, Apache-2.0 (the model card and usage policy apply; weights not re-hosted).
- NemoChonk-Nano-95B-A7B-Preview: Mistral AI, Mistral 5 Ecosystem Open-Weight License (weights not re-hosted).
- DeepSeek-V4.1-Flash-1214: DeepSeek-AI, MIT; our quant, B-Line.
- See `NOTICE`, `CREDITS.md` and `docs/models.md`.
