# Muse-Glimmer-1.5-30B on B-Line — CPU preview (`muse` architecture)

**Status: preview (M1).** Muse-Glimmer-1.5-30B runs in B-Line as a **text-only CPU/host forward**: a plain C++
binary that loads Meta's checkpoint folder, tokenizes a prompt with the checkpoint's own tokenizer, and
greedy-decodes in F32 over the trained weights. There are **no Intel Arc kernels for this model yet**; the
server, the web UI, the DFlash-2 drafter and images/video are not wired. This is the compatibility path that
lets you try the model on a CPU-only box or any Linux host until the GPU fast path lands.

The model card, config, tokenizer, license and the reference implementations are Meta's; B-Line only adds the
loader, tokenizer mode and forward below. See [NOTICE](../NOTICE) and [Apache-2.0](../LICENSE).

## What you need

- The **INT4** checkpoint folder, [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
  (Apache-2.0; ~16 GB of safetensors + `config.json`, `tokenizer.json`, `tokenizer_config.json`,
  `chat_template.jinja`). This is the trained 4-bit checkpoint; its weights dequantize to the exact trained
  BF16 values. A stock `huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-INT4` folder works as-is.
- The **BF16** checkpoint ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B),
  ~60 GB) also loads, for a full-precision run (55.7 GB RAM, slower; not what the preview is sized for).
- No card, no oneAPI, no Python at run time.

The NVFP4 checkpoint is NVIDIA-Blackwell-specific and is not read. The `-assistant` (DFlash-2) drafters and
`mmproj` vision files are not read either (the model runs text-only).

## Build and run (standalone, no oneAPI)

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line      # or your existing checkout
tools/muse-forward/build-standalone.sh                          # -> build/xenithium-muse-forward
./build/xenithium-muse-forward --model ~/models/Muse-Glimmer-1.5-30B-INT4 --validate
./build/xenithium-muse-forward --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
    --prompt "The capital of France is" --max-new 32
./build/xenithium-muse-forward --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
    --chat "What is 17 * 23? Answer with just the number." --max-new 32
```

On a full B-Line build tree the same tool is the CMake target `xenithium-muse-forward`
(`cmake --build build --target xenithium-muse-forward`).

`--chat` renders the checkpoint's own `chat_template.jinja` through B-Line's Jinja interpreter (default
`reasoning_effort` = `xhigh`; `--effort low|medium|high|xhigh`). `--prompt` is raw text tokenized with the
BOS post-processor (200000). `--tokens 200000,954,...` bypasses the tokenizer. `--batch FILE` runs one model
load over `name<TAB>tok,tok,...` lines, and `--ref-dir DIR` teacher-forces each `DIR/<name>.json` dump's
prompt + generated tokens (the parity harness).

| flag | meaning |
|---|---|
| `--model DIR` | checkpoint folder (INT4 or BF16) |
| `--validate` | check the folder has every language-model tensor of the expected shape/dtype |
| `--prompt TEXT` / `--chat TEXT [--system S] [--effort E]` / `--tokens 1,2` | the prompt |
| `--max-new N` | greedy tokens to generate |
| `--threads N` | worker threads (default: hardware concurrency) |
| `--max-context N` | KV rows for the 13 global layers (default 8192) |
| `--out FILE` / `--out-dir DIR` | write a logit dump (`FILE.json` + `FILE.json.logits.f32`; same schema as the reference dumps: `prompt`, `generated`, `steps[].top`, full f32 rows) |
| `--quiet`, `--top K` | less output; top-K ids in the dump (default 64) |

Expected speed on CPU (INT4 checkpoint, from page cache, `--threads` = physical cores): **~0.3 s/token** on a
64-core EPYC 7713 (AVX2, 64 threads), **~0.4 s/token** on a 24-thread desktop; the AVX2/FMA kernels are
runtime-dispatched with a scalar fallback. The first load reads ~16 GB from disk (SSD: tens of seconds; NFS:
1–2 min) and needs ~25 GB RAM for the INT4 checkpoint. That is ~3–4 tokens/s, for testing and integration, not
for production chat. `--max-context` above 8192 is untested for now; the local layers are a 2048-token ring
and the 13 global layers hold `--max-context` rows (F32; ~0.4 GB at 8192, ~48 GB at 1M — the M2 design below
moves them to int4).

## What the architecture is (weight map)

Dense causal transformer, 52 layers, hidden 6656; attention pattern `[Local, Local, Local, Global] × 13`
(39 sliding-window-2048 layers, 13 full-causal layers); **gated** GQA attention (32 Q / 2 KV heads, head_dim
128, GQA 16:1); RoPE (θ = 500000) on the **local layers only** (the 13 global layers are NoPE); SwiGLU FFN
19968; vocab 202048; context 1M+. The vision encoder (ViT-G/14, 50 layers, ~1.8B) is not part of this path.

Per layer: `h = CenteredRMSNorm(x, 1e-5, input_layernorm)` (the norm is `x·rsqrt(mean(x²)+eps)·(1+w)`);
Q/K/V/gate = linear(h); Q = per-head scaleless RMSNorm(Q)·3.87, K = per-head scaleless RMSNorm(K); RoPE on
local layers; causal GQA; `attn = sigmoid(gate) ⊙ attn`; `o = o_proj(attn)`;
`x = x + CenteredRMSNorm(o, 1e-8, post_attention_layernorm)`; FFN = `down(silu(gate)·up)` on a
`CenteredRMSNorm(x, 1e-5, pre_feedforward_layernorm)`; `x = x + CenteredRMSNorm(ffn, 1e-8,
post_feedforward_layernorm)`. Embedding: a weight-less RMSNorm on the lookup. Final: `RMSNorm(1e-5)` then
`lm_head`, `logits = 20·tanh(logits·0.196116135 / 20)`.

Checkpoint tensor map (HF `model.language_model.*` → role): `embed_tokens` / `lm_head` (both
`fractional_q4` in the INT4 checkpoint, not tied), `layers.N.{input,post_attention,pre_feedforward,post_feedforward}_layernorm.weight`
(BF16; the four layer norms are **centered**: the loader adds 1), `layers.N.self_attn.{q,k,v,o,gate}_proj`
(INT4), `layers.N.mlp.{gate,up,down}_proj` (INT4), `norm.weight` (final, plain gain). INT4 layout:
`weight_packed` U8 `[N,K/2]` (low nibble = even column), `weight_scale`/`weight_offset` F16 `[N,K/256]`;
`w = (q + offset) · scale` rounded to BF16. The vision tensors are ignored.

Muse-Glimmer 1.5's tokenizer is a **GPT-4o/o200k-style byte-level BPE**: 200,000 BPE tokens + 2,048 added
special tokens (ids 200000–202047), vocabulary-whole-word pre-tokens (`ignore_merges`), the
`[^\r\n\p{L}\p{N}]?…` word pattern with `\p{N}{1,3}` digit groups and ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
punctuation runs. B-Line's tokenizer gained a `tekken` pre-tokenizer mode for exactly this pattern
(`src/text/tokenizer.cpp`); ids equal the Hugging Face tokenizer's on the golden corpus
(`tests/data/tokenizer_golden_muse.json`: 859 cases, 64,793 tokens, 0 mismatches; decode both modes).

## Parity (measured 18 Dec 2026)

Two comparisons; all prompts greedy, 48 new tokens, full 202,048-vocab logits every row, 10 prompts
(`tools/muse-forward/prompts.tsv`):

| comparison | result |
|---|---|
| **BF16 checkpoint vs Hugging Face transformers F32** (the vendored `modeling_muse_glimmer.py`; same weights) | **480/480 greedy tokens identical** (10/10 prompts); all-row mean \|Δlogit\| **7.6e-6**, max 8.9e-4; top-1 704/704 rows. The graph is at F32 round-off. |
| **INT4 checkpoint vs llama.cpp Q4_K GGUF** (the reference of record, llama.cpp `e922afc` CPU build) | **6/10 prompts 48/48** (code, fib, long, moon, quicksort, swe). The other 4 diverge at genuine top-2 near-ties, margins 0.043–0.090 logits (capital at step 5, math/spanish at step 0, gold at step 14): each time ours and the reference are each other's rank-2 candidate. Teacher-forced (same contexts, 640 rows): mean \|Δ\| **0.097**, top-1 633/640 (98.9%); row 0 mean 0.0745, max 0.44. |

Why the second is not exact: the INT4 checkpoint's trained weights and the GGUF's Q4_K codes are the same grid
(Q4_K dequant vs INT4 dequant: mean 6.8e-6), but the INT4 dequant is not the BF16 original (mean 5.9e-4,
std 6.1e-3), and llama.cpp's Q4_K CPU dot-product accumulation order differs from our FMA order — the same
~0.1-logit floor as the NemoChonk port's CPU-vs-CUDA baseline. Greedy replies on clear margins match; near-ties
can flip. `--ref-dir` reproduces the teacher-forced numbers; `tools/muse-forward/ref_dump_hf.py` regenerates
the HF dumps and `llama_dump.cpp` (outside CMake; needs a llama.cpp build) the Q4_K ones.

Sample (greedy 48): `capital` → ` Paris. The capital of France is Paris. ...`; `code` → ` Probably operator
precedence: sum(xs) / len(xs) - 1 should be sum...`; `chat` with the template → ` to=selfWe need to answer:
What is 17...` (the template's recipient markup is part of the model's format; a chat parser for it is future work).

## Sizing on Arc Pro B70 (for the GPU path, M2)

Measured/derived (model card + our checks):
- **LLM params 27.85 B** (we count embed+lm_head 2.69 B, attention 6.65 B, FFN 11.34 B per 52 layers, norms
  ~0.03 B); we measured 28.74 B with an earlier counting bug (fixed: 27.85 B; the card's "~29.6B incl. vision"
  is ~27.85 B text + ~1.8 B ViT).
- INT4 checkpoint resident: **14.37 GB** (all 418 linears + embeddings at 4.25 bpw incl. scales); BF16: 55.7 GB.
  NVFP4 is 17.4 GB, SGLang/vLLM only.
- **KV at 1M tokens**: 13 global layers × 2 KV heads × 128 dim × (K+V) × 2 B (bf16) = **13.3 KB/token → 13.9 GB**
  at 1M; int4 group-32 global KV (the trained recipe: 4.25 bpw: 16 B codes + fp16 scale + fp16 offset per 32
  values = 4.16 KB/token) ≈ **4.4 GB** at 1M. Local SWA layers: 39 × 2048 × 2 × 128 × 2 × 2 B ≈ 0.08 GB bf16 (a
  ring per layer; negligible). F32 KV for the CPU runner: 382 MB at
  8192 context, ~48 GB at 1M — so 1M on CPU needs the int4 KV or a shorter context.
- **1 card (24 GB / B70 32 GB)**: INT4 weights 14.4 GB + 1M int4 KV 4.4 GB + activations/workspace ~1–2 GB ≈
  **20–21 GB**, fits a 24 GB card; with 1M bf16 KV (~14 GB) it is ~30 GB — a 32 GB B70 only, tight.
  At 512K context bf16 KV: 14.4 + 7.0 + 1.5 ≈ 23 GB → 24 GB card. Weights are dense: every token reads all 14.4 GB, so
  decode is memory-bound: 608 GB/s (B70) / 14.4 GB ≈ 42 tok/s theoretical, realistically 20–30 tok/s for one
  user; 2 cards TP2 → ~2× (weights split, ~7.2 GB/card) and 2M context possible. No MoE, no expert paging.
- **Quant plan for the Intel fast path**: our quant tool is MoE/experts-oriented (int8 rows / IQ blocks for
  expert tensors); Muse-Glimmer is dense, and Meta's INT4 checkpoint is the *trained* 4-bit grid — keep it.
  The natural B-Line formats are (a) v1: load the INT4 checkpoint's `fractional_q4` codes directly with our
  own XMX kernels (weight = (q+off)·scale, group 256; activations int8 per token as the trained recipe) —
  no re-quantization, exact trained weights; (b) later, for 2–3-bit: our int4 g128 / g64 or IQ-style dense
  quant from the BF16 original, evaluated on perplexity/KL before shipping (the model card warns re-rounding
  the trained grid at smaller groups costs ~3% perplexity, so a 2-bit path is a new quantization of the BF16,
  not a repack of the INT4). NVFP4 is Blackwell-only and not a B-Line target. No quality evals tonight.

## Not done yet (M2 / future)

- Intel Arc (XMX) kernels: int4 group-256 matvec/matmul, gated GQA attention with 2048 SWA + global NoPE,
  RoPE, SwiGLU, norms; a packed layout for the GPU; int4 group-32 global KV (1M context); a serving backend
  and the OpenAI API path; batching; sampling (temp 1.0 / top_p 0.95 / top_k 64 are the recommended settings);
  the chat template's `to=self` / `<atem:...>` tool format parser; the DFlash-2 drafter; image/video (ViT-G/14,
  mmproj); the `reasoning_effort` budget semantics.
- CPU speed beyond ~0.3 s/token: the AVX2 path is scalar-accumulation-limited; int32 dp4a-style int8
  activation × int4 weights would give a several-fold boost if the CPU preview needs it.

## Credits and licence

Muse-Glimmer-1.5-30B © Meta Superintelligence Labs, Apache-2.0 (see the checkpoint's `LICENSE`,
`USAGE_POLICY.md` and the model card: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B). The
architecture reading was cross-checked against Hugging Face's `modeling_muse_glimmer.py` and llama.cpp's
`src/models/muse-glimmer.cpp` + `conversion/muse_glimmer.py` (both Apache-2.0/MIT); **no llama.cpp or
transformers code is in the B-Line forward** — the reader, tokenizer mode and forward are ours.
B-Line is our modified fork of Niluthon's Xenithium (Apache-2.0); this port is unofficial and not endorsed by
Niluthon or Meta. Weight files are not distributed here.
