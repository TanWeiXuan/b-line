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

## Areas for contribution

* Compare GDP and indexed attention against independent reference kernels, particularly around 2,048 tokens and after prefix restores.
* Measure how well decode route rankings transfer across coding repositories. Selecting 64 experts per CPU layer from prefill traffic covered only 18.5% and 36.9% of decode routes on the two stages of one small run.
* Evaluate the cost of moving hot experts and staging cold weights. A packed MXFP4 kernel must preserve the intended arithmetic. Keep comparisons with changed activation precision separate.
* Help split the checkpoint, tokenizer, kernels and serving work into reviewable upstream changes. Please join [the discussion](https://github.com/nxtlvlyt/b-line/issues/45) before starting larger changes.
