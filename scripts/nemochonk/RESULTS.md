# Dual Arc Pro B60 results

Single text sequence on two 24 GiB B60s and a Ryzen 7 9700X, Intel compute runtime 26.44.40734.8, icpx 2026.2, Linux. Based on upstream `3eb9e33`. The [timing jobs](README.md#reproduce-the-timing-jobs) are synthetic. Rates are prompt / decode tokens per second, with greedy decoding, FP16 KV, no prefix hits, no graphs or speculative tokens. A background release upload was in progress. The timing jobs are a subset of a longer sequence of checks with a reset between jobs.

| Prompt + output budget | One-row control | Batched BF16 projections | Batched INT8 projections |
|---|---:|---:|---:|
| 512 + 64, median of three | 71.0 / 30.9 | 274.1 / 33.3 | 282.7 / 44.9 |
| 4,096 + 128, once | 69.0 / 29.8 | 272.1 / 32.4 | 280.2 / 42.7 |
| 7,680 + up to 512, once | unmeasured | 268.6 / 31.9 | 277.6 / 42.5 |
| 32,256 + 512, once | unmeasured | 266.0 / 31.6 | 273.6 / 41.7 |

Control code is `3ea91cd`. Both batched columns used the same executable built from the source at `28ac1f4`, with the optional INT8 mode enabled only in the final column. All three load the same mixed files. Twenty expert blocks are resident on the GPUs in INT4 g128. Eight MXFP4 blocks run on the CPU. Embeddings are host mapped. The layer split sends activations across the CPU between blocks 19 and 20. There is no tensor parallel sharding.

Both configurations retrieved all three keys at both lengths. At 7,680 tokens the answers finished in 54 and 59 tokens respectively. At 32,256 the first EOS was at token 58 in both runs. The benchmark forced the rest to test capacity. Timing includes the post-EOS tokens, which were excluded from grading. The 32K time to first token was 121.3 seconds with BF16 and 117.9 seconds with INT8.

| Projection type | Load, seconds | Peak device use, GiB | Minimum free, GiB | Peak process RSS, GiB |
|---|---:|---:|---:|---:|
| BF16 | 51.9 | 19.39 / 20.72 | 4.52 / 3.19 | 20.80 |
| INT8 | 56.7 | 18.20 / 18.78 | 5.71 / 5.13 | 20.82 |

Device memory is sampled approximately every 250 ms and can miss transient peaks. Load time includes integrity checks and repacking. OS page-cache warmth was uncontrolled.

## Checks and limitations

The BF16 path reproduced 12 saved token sequences and 10 short teacher-forced logit files from the native baseline. A separate check compared every vocabulary score after each 128-token chunk against one-row execution on 13 prompt lengths through 2,077. This includes partial batches and the sparse indexer transition. The test set also includes two sandboxed Python checks and two function calls. All passed in both modes. INT8 changed the logits and both long generation trajectories.

On 89 code and 99 prose tokens, perplexity relative to a separate MXFP4 GGUF runner was +1.50% / +2.02% for BF16 and +2.45% / +1.65% for INT8. The runner is an approximate reference. The one-sided 95% bounds on degradation exceed 3% in all four cases. Quality remains inconclusive. Use BF16 projections for reproducibility.

In a separate HTTP check, the same 1,540-token request took 5.42 seconds cold and 0.51 seconds with 1,536 cached tokens. The server reused the prefix on a different suffix, then reported zero cached tokens for an unrelated request. These are single whole-request timings with a 16-token output cap.

## Native MTP with INT8 dense projections

Tested on the same dual B60 workstation with code revision `91fe89f`. The native NextN layer uses CPU MXFP4 experts and the target's shared head. This is a mixed CPU/GPU run. Greedy, one slot, 32K allocation, 128-token chunks, 32-row microbatches, FP16 KV, eager execution, no lookup or prefix reuse. The sidecar stayed loaded for the direct control, with no draft work at depth 0. One warmup per depth plus a 512-token direct warmup preceded the comparison. We rotated the order across prompts.

Rates below are **prefill / decode tokens per second**. TTFT includes the first target token. Decode times include draft generation and correction. The first two rows give medians across distinct prompts. Each longer prompt ran once per setting.

| Workload | Direct | Depth 1 | Depth 2 | Depth 3 |
|---|---:|---:|---:|---:|
| Four short coding and tool prompts | 263.3 / 44.6 | 257.7 / 59.2 | 258.6 / 60.7 | 261.9 / 63.2 |
| 512 + 64, three coding prompts | 289.9 / 44.9 | 288.5 / 60.2 | 288.6 / 66.2 | 287.9 / 61.0 |
| 4,096 + 128 | 284.4 / 43.4 | 284.3 / 54.3 | 285.2 / 52.9 | 284.3 / 50.3 |
| 7,680 + 59 to EOS | 281.4 / 42.9 | 281.9 / 54.4 | 282.5 / 57.3 | 282.2 / 54.4 |
| 32,256 + 512, forced | 277.4 / 41.5 | 277.4 / 57.1 | 277.4 / 64.0 | 277.1 / 65.3 |
| 32,256 to first EOS, decode only | 41.3 | 55.2 | 54.7 | 47.9 |

Confirmed proposals divided by all proposals, pooled within each workload.

| Workload | Depth 1 | Depth 2 | Depth 3 |
|---|---:|---:|---:|
| interactive | 73/90 (81.1%) | 96/136 (70.6%) | 108/165 (65.5%) |
| 512 | 87/102 (85.3%) | 114/147 (77.6%) | 121/197 (61.4%) |
| 4096 | 54/72 (75.0%) | 67/117 (57.3%) | 74/153 (48.4%) |
| 7680 | 26/33 (78.8%) | 34/50 (68.0%) | 37/66 (56.1%) |
| 32256 | 243/267 (91.0%) | 320/380 (84.2%) | 353/471 (74.9%) |

Across the ten jobs, counting decode only through first EOS or the generation cap (592 decode tokens, excluding the first token of each job), pooled rates were 43.9, 57.3, 59.6, 57.3 tok/s in depth order 0–3. The 32K answer stopped at token 58. The rest of its 512-token run was a capacity test. Depth 2 improved pooled decode by 36%. Summed wall time through each answer fell from 177.7 to 174.0 seconds since prompt processing dominates the longer requests.

All 1,056 output IDs at each depth matched the direct INT8 control and the previous INT8 baseline, including forced generation. Both lookup answers recovered all three keys. The four possible commit lengths matched serial full-vocabulary logits and next-step logits on a short prompt and at the 2,048-token sparse attention boundary. Freshly primed and repaired draft caches produced identical next proposals. These checks cover this test set and precision only.

Sampled minimum free VRAM was 5.66 GiB on 03:00.0 and 4.92 GiB on 08:00.0 (250 ms polling). The depth-3 loopback server passed five coding, streaming and tool checks plus a tool-result follow-up, with 162 of 258 proposals accepted and no lookup drafts. All 103 host tests passed.

See [the MTP instructions](README.md#optional-native-multi-token-prediction) to reproduce the fixed-length and lookup jobs. The four short prompts are additional local smoke tests.

## Areas for contribution

* Compare GDP and indexed attention against independent reference kernels, particularly around 2,048 tokens and after prefix restores.
* Measure how well decode route rankings transfer across coding repositories. Selecting 64 experts per CPU layer from prefill traffic covered only 18.5% and 36.9% of decode routes on the two stages of one small run.
* Evaluate the cost of moving hot experts and staging cold weights. A packed MXFP4 kernel must preserve the intended arithmetic. Keep comparisons with changed activation precision separate.
* Help split the checkpoint, tokenizer, kernels and serving work into reviewable upstream changes. Please join [the discussion](https://github.com/nxtlvlyt/b-line/issues/45) before starting larger changes.
