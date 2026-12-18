# B-Line v1.1.3 — faster prompt reading: dense trunk on XMX tiles and Engram prefetch

B-Line is our modified fork of Niluthon's Xenithium. This release is our modified fork's work on the same
DeepSeek-V4.1-Flash-1214 quant and the same 4 x Intel Arc Pro B70 8 x 1M preset; nothing is re-hosted.

## What changed

- **Dense trunk GEMMs on XMX: a 32 x 32 work-item and a 32-k batch** (auto on the wide projections; the old
  kernel kept as the forced A/B path). The five prompt-chunk trunk GEMMs were running at 5-7 TFLOPS of ~30;
  a one-card bench at the real TP4 shapes goes from 7.09 to 1.79 ms/layer/card (4.0x); output is bit-identical
  (220 identity checks, 0 mismatches; same first token on the 32K read).
- **Engram prompt-chunk prefetch**: the layers-1/14 Engram rows for a prompt chunk are gathered and
  dequantised on a helper thread from the call start (the existing decode/verify prefetch generalised to
  prompt chunks; 12.6 MiB pinned host staging, no VRAM change; kill switch XEN_DS41_ENGRAM_CHUNK_PREFETCH=0).
  +1.4-1.9 % on the host-exchange layout; neutral on the peer layout; bit-identical.
- **No decode changes**: decode speed is unchanged (chat 53.1 / code 76.3 / agent 70.2 / math 85.8 / edit
  144.1 tok/s T=0 default, 1 user, 8 x 1M preset, peer layout); the decode kernel work (M=2..8 multi-token)
  is not in this release.
- **XMX attention/indexer kernels are in the tree but OFF in this release.** The XMX indexer kernel is
  ~1.4x faster in-engine on nvfp4 keys (+1.9 % on the peer 1M read), but on the random-prompt 1M needle the
  deep code was lost with it on (3 misses in 4 runs with the Engram prefetch also on; 1 pass / 1 run with the
  prefetch off), against 2/2 passes without it and 2/2 for v1.1.2 — a borderline deep-code recall pushed
  over the edge. The ~2 % read gain is not worth that risk: **the shipped preset runs without
  `XEN_DS41_IDX_XMX`**. The XMX attention core is also off: on the nvfp4 + host-rows KV pool it is 41.7 %
  slower in-engine (the scalar fast core keeps 1,280 threads on the host reads). A `pool_host` guard falls
  back to scalar on a host-pinned pool, so manual `XEN_DS41_CORE_XMX=1` is safe; bf16-KV configs keep its
  3.88x. Both belong to `not_in_release` in `docs/ds41/release.json`.

## Measured (release windows, 18 Dec 2026, same build as shipped = release-v113 + the preset without IDX_XMX)

| | v1.1.2 | v1.1.3 |
|---|---:|---:|
| peer 1M read (8-11, shipped preset) | 426.7 tok/s | **470.2** (+10.2 %) |
| host-exchange 1M read (4-7) | 542.7 | **662.9** (+22 %) |
| peer 2K / 8K / 32K prompt reads | 223.8 / 345.5 / 397.2 | 251.6 / 391.4 / 450.3 (measured with the indexer kernel; the shipped preset reads ~2 % less) |
| host 2K / 8K / 32K prompt reads | — | **322.3 / 537.3 / 596.4** |
| 8 x 64K needles | 8/8 | **8/8 PASS** (peer 18 min; host 13 min) |
| 1M random-prompt needle | 2/2 PASS | **2/2 PASS** on the shipped preset (host 1/1, peer 1/1); 1/4 with IDX_XMX=1 + prefetch; 1/1 with IDX_XMX=1, prefetch off; fixed-salt prompt 3/3 identical across IDX on / IDX off / v1.1.2 |
| KL-2K (85 contexts, 680 positions) vs v1.1.2 | — | **100.0 % agreement, KL 0.0** (numerically identical) |
| tools / uncensored / loops / smoke / think / identity | pass | 22/22, 6/6, 0/10, 14/14, 5/5, 3/3+5/5 PASS (peer and host layout) |
| host gates | — | **102/102**; test-install 483/0, ds41-install 82/0, ds41-release 43/0, docs 39/0, models 96/0, recommend 201/0, fetch 72/0, catalog, pcie-topo |

Host-layout decode (8 x 1M preset, T=0 default, 1 user): chat 38.0 / code 56.3 / agent 52.4 / math 65.1 /
edit 125.6 tok/s — the host-exchange layout trades decode speed for its ~+38 % faster prompt read; the peer
layout stays the default.

## Known limits

- The random-prompt 1M needle is a borderline-recall test, and the samples are small: v1.1.2 2/2, shipped
  v1.1.3 2/2 (host + peer), IDX_XMX=1 + prefetch 1/4, IDX_XMX=1 + prefetch off 1/1, fixed-salt prompt 3/3
  identical across builds (answer sha equal). A 5-prompt random A/B was not run.
- The 470.2 tok/s peer 1M read ran while the host-layout quick pass was reading on the other four cards;
  the earlier 480.7 peer measurement was with the indexer kernel (dropped). The host 662.9 ran alongside the
  peer window.
- HV expert format (c840-hv-loader) is not in this release: the mixed-format kernel gives +4.5 % on the
  prompt read and the real layer is 3.97 ms/layer/card (2.3x Q8), but the pack fails quality (unc 5/6, early
  EOS, old KL) — parked.
- The decode M=2..8 multi-token kernel: in progress (ident test not yet passing).
- Same as v1.1.2: a second user waits for a running drafted reply; a lone request and concurrent requests
  can give slightly different greedy text; no logprobs; pack ~1.5 bits on experts; 8 x 1M needs 4 cards.
- Speeds are from our machine and harness; yours will differ.

Rollback: the release tag points at the merge for this release; the earlier v1.1.2 tag remains.

## Credits
B-Line is our modified fork of Niluthon's Xenithium.
- DeepSeek-AI: DeepSeek-V4.1-Flash-1214 (MIT licence), including its MTP layers, Engram tables, tokenizer
  and reference code, which we use unchanged.
- Niluthon: Xenithium, the engine B-Line is a modified fork of (Apache-2.0).
- Qwen team (Alibaba Cloud): the Qwen4-35B-A3B port whose card-exchange, numerics and drafting machinery the
  DeepSeek path was built from (design only; no Qwen weights).
- RadixArk (DFlash 2 drafter design) and Liran Ringel and Yaniv Romano (DDTree draft trees): ideas only, no
  code or weights.
- NVIDIA: the OpenCodeInstruct dataset used in calibration (CC-BY-4.0).
- ggml / llama.cpp (MIT): IQ1_XS and IQ2_XXS block formats; Unsloth: the IQ1_XS layout in its ggml fork and
  the importance-aware mixed-precision idea.
- Project Maya / Maya-XS (mw00), ISTA-DASLab GSQ-RCO and SoloSpec: ideas only, no code; b70-lab and xe-serve:
  published speed numbers used as bars.
- Calibration datasets: NVIDIA OpenCodeInstruct, Microsoft Orca-Math, Salesforce xLAM function-calling,
  NousResearch Hermes function-calling (licences: DATASETS-LICENSES.md in the quant repository).
BottleCap's ThinkingCap and the Qwen weights are not used by the DeepSeek path.

AI-assisted.
