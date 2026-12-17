# ds41_golden findings (4 Dec 2026, host only, CPU, DeepSeek reference code run as shipped)

All numbers come from the folder `~/octoserver-tests/xenithium-upgrades/xen-ds41-data/golden` (9.5 GB, 64 files, 41,151 tensors, all re-hashed OK by `verify_golden.py`)
and from `golden-full40` (all-40-layer evidence runs). Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek code and weights are MIT.

## 1. FP4 nibble order: settled. Low nibble = even k index (first element), high nibble = odd.
* All 40 layers of the reference, prefill only, same weights, only the nibble order changed (`ds41_full40.py`):
  | prompt | low nibble first | high nibble first |
  |---|---|---|
  | "What is the capital of France? Answer in one word." | `Paris` 39.72, next `The` 25.24 | ` in` 10.88, `.` 10.70 (flat, garbage) |
  | "Translate 'good morning' into Spanish." (after a hi/hello turn) | `'` 41.81 (opens a quoted answer), `"` 39.48 | `Hello` 12.20, ` Hello` 9.42 (garbage) |
  Residual stream size also tells: at layer 4 |h|max is 60 (low first) vs 1.55 (high first).
* Probe on real expert weights and real routed inputs (`nibble_probe.py`, 48 experts of layers 0 and 2): with low-first the gate/up outputs are larger in 48 of 48 experts
  (median 1.39x for w1, 1.30x for w3, 2.04x for the SwiGLU product), i.e. the matrix is aligned with real inputs only when read low-first.
* The shim's `unpack_fp4(order="lo")` is therefore the order to use; `NIBBLE_ORDER` stays a switch for tests.

## 2. YaRN attention factor: the reference has none.
`model.py` uses `softmax_scale = head_dim**-0.5` on every layer. YaRN acts only on the rope frequencies of layers with compress ratio > 0 (theta 160000, factor 16,
original 65536, beta 32/1); layers 0 and 1 use plain theta 10000. Experiment: multiplying the scale by mscale^2 = (0.1 ln 16 + 1)^2 = 1.632 on the compressed layers
(`golden-full40/full40-lo_mscale.json`) still answers `Paris` (40.77, margin 13.0 vs 14.5 without) and `'` (39.34, margin 5.6 vs 2.3): the real forward cannot tell them apart
at 16-27 tokens, so the decision rests on the reference code: **no factor**. If Larry-DS applies one, that is a deviation from DeepSeek's code, not a fix.

## 3. Fake quantisation matters (reference vs fp32-only refs)
fq on vs off, relative L2: long prompt (1,724 tokens) layer 0 attention out 4.5 %, layer 2 attention out 6.4 %, layer 2 block out 4.9 %, final norm 7.4 %, logits 5.8 %;
short prompts logits 8-10 %, argmax differs at some positions. Not a bug but it is the size of the effect: the engine must do the same fp8/fp4 round trips (window KV fp8,
compressed KV fp4 with e4m3 scales per 16, indexer q and k fp4 with e8m0 per 32, attention output fp8 before wo_a) or answers drift by that much.

## 4. Top-k ties are common, not rare (indexer, top 512)
Scores are bf16 products of fp4 data. Long prompt, layer 2: of 699 queries with more than 512 reachable compressed positions, **574 have a tie exactly at the cut**, and the
reference's `torch.topk` (CPU, sorted=False) disagrees with "lowest index wins" in 539 rows (995 positions out of 358k selections = 0.28 %). A GPU torch would break ties
differently again. So a parity gate on the selected set has to be a tolerance (overlap fraction), not equality. The router top-6 uses fp32 scores and had no ties in these prompts.

## 5. Rope angles: the reference table is float32
`precompute_freqs_cis` builds `outer(arange, freqs)` in float32. Versus a float64 table: max abs difference of the complex table 7e-5 (layer 0) / 1e-4 (layer 2) up to position 2047;
angle error of the fastest pair at position 16,384: 1.7e-4 / 3.8e-4 rad, at 131,072: 1.4e-3 / 3.0e-3 rad, at 1,000,000: 0.022 / 0.041 rad. Tables are saved
(`rope_tables.safetensors`, float32, positions 0..2047, both layers). For bit-parity tests follow torch float32; for long-context quality the double table is the more accurate one
(an accuracy decision for M3, not needed before 100k tokens).

## 6. Smaller items
* gate_temp: absent from the real config; reference default 1.0 is what ran; `ds41_golden.py` refuses a config with gate_temp != 1.
* Engram hash: largest token*multiplier is 8.19e18 against int64 max 9.22e18 (11 % headroom), so no overflow for the real multipliers; saved with all hash ids
  (`engram_hash_ids.safetensors`: compressed ids, hash ids for every prompt, multipliers, primes, offsets). Compressed vocab 99,092 matches the config.
* The Engram forward (layers 1, 14) ran inside the 40-layer evidence runs only (tables read row by row from the m1 symlinks, small tensors from engram-small / the GSQ GGUF), not saved as golden.
* Noise floor of the golden itself: float32 vs float64 accumulation of the gemm emulation gives 1e-6 to 4e-4 relative at layer 0, 0.8-2 % at layer 2 attention out
  (discrete fp4/fp8 flips), 1.0-2.1 % on final logits. Two runs of the same command are bit-identical (10 files, 6,000+ tensors compared). A device kernel will not be tighter than that.
* Decode vs prefill: last-position logits of "prefill L-3 then 3 decode steps" vs "prefill L" have cosine 0.9889-0.9999 (printed in `MANIFEST.json` summaries).
* The 2-layer logits are not meaningful text (argmax is garbage by design); the golden is a tensor reference, the 40-layer runs are the semantic check.
* Everything above rests on the shim being a faithful emulation: it passes 21 self-checks against float64/numpy, and the 40-layer answers are correct, which no wrong
  quant/Sinkhorn/rope/attention/router/expert detail would survive.
