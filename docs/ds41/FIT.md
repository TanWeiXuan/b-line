# c220 · DeepSeek-V4.1-Flash-1017 on 6 x B70 in our Xenithium port: weight format, fit, converter plan

4 Dec 2026, CPU only (nice 19, cores 49-63,113-127). No GPU, no probes, no production file touched, no downloads.
Everything below is arithmetic from the safetensors/GGUF headers plus two small CPU experiments on layer 0 and 20 (section 5).
"Measured" = read from a file or run here. "Estimate" = model of mine, flagged each time.

## 1. Answer (plain)

1. **Nothing at 3 bits or more fits all-on-cards at 8 chats x 1M.** The 6 cards hold 178.8 GiB (32 GB each is 29.8 GiB; the live log agrees: free 27.80 + 2.02 loaded = 29.82). After attention, drafter, head, work space and 8 x 1M of KV there is room for 93 GiB of experts (130 GiB if the KV lives in host RAM). The experts alone are 261 GiB in our int4 g128 and 269 GiB in DeepSeek's own 4-bit. All-on-cards only works at 1.5 bits (KV on cards) or 2.1 bits (KV in host RAM). Our accounting needs 12 cards for int4 (not 9) because every card also carries work space and a copy of the KV.
2. **The real choice is how much sits in host RAM, and in which format.** Host RAM is already part of the engine (cold experts in pinned host memory exist in `ExpertStore`). octo has 499 GB.
3. **Recommended format: two tiers, picked per expert by how often it is used.** The hottest ~36-50% of experts (about 65-75% of all routed tokens) stay 4-bit on the cards; the rest sit in host RAM at about 2.25-2.5 bits. Mass-weighted weight error 0.15-0.18 against 0.19 for plain 3-bit, with a little less traffic to the cards. The 4-bit tier can be **our existing int4 g128 kernel** (error 0.071 from re-rounding) or **DeepSeek's native MXFP4 kept exactly** (error 0, +3% bytes, needs a new small decode path).
4. **Bring-up first (milestone 1): all experts int4 g128 on the existing kernel, cold ones in pinned host RAM.** Zero new quant kernels, proves the DeepSeek module end to end. **Expect it to be slower than today's 75 tok/s**, because it moves 2-3x more bytes per token over PCIe than the live 2.4-bit pack. Speed parity needs the 2-bit tail (milestone 2).
5. **Weights in our format: a converter exists as a working pilot.** `ds41_pilot.py` turned layers 0 and 20 (13.2 GiB) into our exact int4 g128 safetensors layout, streaming, with per-tensor and per-file SHA-256, 65-82 s per layer on 12 processes. All 40 layers + 3 drafter layers would take about 1 hour and 263 GiB of disk.
6. **Two findings that change plans:** (a) `src-1017` is missing shards 47-48 (the engram small tensors); only the engram tables exist (in `gsq1017-huihui/engram-layers.*`). The rest of engram (wkv, q/k weights) exists only inside the GSQ GGUF as F16. (b) Sergio's XeBit3 is not a "3 bit" saver: group 16 with 16-bit scales is about 4.0 bits per weight, same as our int4 g128 (4.125).

## 2. What is in src-1017 (native dtype and size, from the headers)

Total in the 46 shards present: **286.1 GiB** (the 287 GB). Engram (shards 47-48, +188.8 GiB) is not in that folder.

| component | native dtype | GiB | note |
|---|---|---:|---|
| routed experts, 40 layers x 384 x (w1, w2, w3) | **MXFP4**: I8 (2 x E2M1 per byte, low nibble = even index) + F8_E8M0 per 32 along K | 253.1 + 15.8 = **268.9** | 543.6 B weights, 35.39 M per expert, 4.25 bit |
| drafter (DSpark) experts, 3 layers x 128 | same | 6.3 + 0.4 = 6.7 | `mtp.N.ffn.experts` |
| attention, 40 layers | F8_E4M3 + E8M0 32x32 block scales | 4.72 | wq_a 0.24, wq_b 1.56, wkv 0.10, wo_a 1.25, wo_b 1.56 |
| shared expert, 40 layers | F8_E4M3 + E8M0 | 1.32 | |
| router gate (384 x 5120) + bias + bias_vl | BF16 / F32 | 0.15 | sqrtsoftplus, bias, route scale 1.5 |
| hyper-connection `hc_{attn,ffn}_{fn,base,scale}` | F32 | 0.15 | fn is one [24, 20480] matrix per sublayer |
| indexer (8 layers: 2,8,14,20,24,28,32,36) + compressor (4 layers: 2,8,14,20) | FP8 wq_b, BF16 rest | 0.08 | |
| embed + head (129,280 x 5120) | BF16 | 1.23 + 1.23 | |
| drafter non-expert (attn, shared, main_proj, markov, confidence heads) | FP8 / BF16 | ~0.75 | |
| vision tower + aligner | BF16 | ~0.9 | not served by the text engine |
| **engram tables, layers 1 and 14** (in `gsq1017-huihui/engram-layers.*`) | F8_E4M3 `[384.0 M, 256]` + E8M0 `[384.0 M, 8]` | **2 x 94.4 = 188.8** | row = 264 bytes; 48 rows (12.4 KB) read per token; keys are hashes of token ids so they can be fetched before the forward starts |

Files for this: `headers-summary.txt` (every tensor group), `gguf-gsq-summary.txt` (the live GSQ GGUF).

## 3. Numbers behind the fit

### 3.1 KV per token (from `config.json`, checked against DeepSeek's own `model.py` in `~/AI/gsq-rco/dsv41-inference`)

- Every layer has a sliding window of 128 raw KV vectors, one head, 512 wide (64 rope + 448 plain), K = V. Ring per layer: 128 x 512 x 2 B = 128 KiB; 43 layers (incl. drafter) = 5.2 MiB per chat. Constant, negligible.
- `compress_ratios`: layers 0-1 = 0 (window only); layers 2-19 = 2; layers 20-39 = 1.
- **Only the `kv_source_layer_ids` (2, 8, 14, 20) own a long KV.** `model.py`: "compress_ratio > 0 does not mean the layer compresses its own KV: only kv_source_layers do". Layers 2, 8, 14 keep 1 entry per 2 tokens; layer 20 keeps 1 entry per token. Layers 3-19 and 21-39 read their source's cache.
- Entries per 1M-token chat: 3 x 0.5 M + 1 M = 2.5 M. Entry = 512 values. **fp4 (e2m1 + E4M3 per 16, what Larry-DS stores) = 288 B**; bf16 = 1024 B.
- Indexer keys (128 wide, fp4/MXFP4 = 68 B) for the same 2.5 M entries. Layer 20 also picks 2048 candidate blocks of 8 (small).
- **Per 1M chat: 0.703 + 0.166 + 0.005 = 0.874 GiB (fp4).** bf16 comp KV: 2.67 GiB. 8 chats: 7.0 GiB fp4.
- Per layer per token (the figure asked for): the 4 source layers cost 2.5 entries / 4 layers x 288 B ~ 180 B/token/layer on average (fp4); the other 36 layers cost 0 beyond the ring. Whole model: ~0.9 KB per token (fp4).
- **Measured in the live engine's log** (6 cards, 8 x 1M positions, fp4): the KV map reserves 55.75 GiB on card 0 (6.97 GiB per 1M chat) and maps it lazily. That is ~8x my figure, so Larry-DS allocates per layer, not per kv-source. **Our module should share by source** (0.87 GiB/chat). *To confirm with a golden run before we rely on it.*
- Single KV head means tensor-parallel attention needs the whole KV on every card, so KV is replicated (7.0 GiB/card for 8 x 1M fp4). Spreading 64 heads over 6 cards is uneven (Larry-DS runs ranks of 8 and 16 heads); `o_groups` = 8.

### 3.2 Per card, everything except routed experts (GiB, estimate)

| piece | GiB/card |
|---|---:|
| attention + shared + router + hc, FP8 verbatim, TP over 6 (gate/hc replicated) | 1.6 |
| head, bf16, split over 6 (embedding stays in host RAM, one row per token) | 0.2 |
| drafter: 3 layers x 128 experts int4 g128 (6.5 GiB) + non-expert 0.75, /6 | 1.2 |
| work space: graphs, activations, prefill chunk (Qwen4's was 1.4; DeepSeek has 4 x 5120 streams) | 3.0 |
| free reserve (task: 1-2) | 1.5 |
| KV, 8 x 1M, fp4, replicated | 7.0 |
| **A: total** | **14.2** |

Scenarios: **A** as above, room for experts 15.6 GiB/card = **93 GiB**. **C** KV in host RAM, 128K per chat kept on cards (the `kvoff` / `kv_spill` machinery that Qwen4 has): overhead 8.1, room **130 GiB**. B (bf16 comp KV on all cards) leaves 7 GiB, so the fp4 KV store is mandatory.

### 3.3 Option table (experts only; full output in `fit_calc.out`)

Columns: share of experts that fit on the cards, layers' worth, hit share if the hottest experts are placed first, GiB per token moved from host to cards (estimate: hit = share^0.41, a fit to the one point we have, GSQ's census "first 8 GiB of 153 = 29.9% of routed tokens"; Larry-DS's measured live hit rate was ~78%).

| format | bits/weight | experts GiB | per layer | A: fits / layers / hit / GiB per token | C: fits / layers / hit / GiB per token |
|---|---:|---:|---:|---|---|
| (a) MXFP4 native, lossless | 4.25 | 268.9 | 6.72 | 35% / 13.9 / 65% / 1.48 | 48% / 19.4 / 74% / 1.08 |
| **(a) int4 g128 (our kernel)** | 4.125 | 261.0 | 6.53 | 36% / 14.3 / 66% / 1.40 | 50% / 20.0 / 75% / 1.01 |
| (b) int3 g32 (Q3_K class) | 3.5 | 221.5 | 5.54 | 42% / 16.9 / 70% / 1.03 | 59% / 23.5 / 80% / 0.68 |
| (b) int3 g128 fp16 scale | 3.125 | 197.8 | 4.94 | 47% / 18.9 / 74% / 0.82 | 66% / 26.3 / 84% / 0.49 |
| (b) int2 g32 | 2.5 | 158.2 | 3.96 | 59% / 23.6 / 81% / 0.48 | 82% / 32.9 / 92% / 0.19 |
| (b) **live GSQ pack** (33% ternary / 38% Q2_0 / 28% Q3_K by count) | 2.42 | 153.0 | 3.83 | 61% / 24.4 / 82% / 0.44 | 85% / 34.0 / 94% / 0.15 |
| (b) Q2_0 / int2 g64 | 2.25 | 142.4 | 3.56 | 66% / 26.3 / 84% / 0.35 | 91% / 36.6 / 96% / 0.08 |
| (b) ternary | 1.69 | 106.8 | 2.67 | 87% / 35.0 / 95% / 0.09 | 100% / 40 / 100% / 0 |
| **(c) two-tier: hot int4 g128 on cards + cold int2 g32 in host** | 4.1 / 2.5 | hot 7.7k of 15.4k experts | | A: 5.5k experts hot, hit 66%, 0.85 GiB/token, err 0.177 | C: 7.7k hot, hit 75%, **0.61 GiB/token, err 0.147** |
| (c) same with Q2_0 cold | 4.1 / 2.25 | | | A: 0.76, err 0.189 | C: 0.55, err 0.156 |

Live engine today for scale: ~0.44 GiB/token (GSQ, scenario A-like) at ~75 tok/s with the drafter. **int4-everything moves 2.3-3.2x that.** That is why milestone 1 is a bring-up, not a speed play.

- Cards needed to hold int4 g128 fully: **12** (KV counted once, sharded) or 16 (KV replicated), not 9. 9 cards is the weights-only floor (261 + 7 + 6 GiB over 29.8 GiB cards).
- Host RAM, scenario C, two-tier: cold experts 71-79 GiB pinned + KV spill (up to 7 GiB) + embedding 1.2 GiB. **Engram stays on NVMe** (188.8 GiB; page cache catches hot rows; 12.4 KB per token; fetch issued before the forward). Putting engram in RAM too (189 GiB) + int4-all cold pool (131-168 GiB) = 320-357 GiB; octo shows 254 GiB available while Larry-DS runs, so it only works once Larry-DS is replaced.
- Sergio's XeBit (his card, Apache-2.0): XeBit4 20.08 GiB, XeBit3 16.24 GiB for Qwen4 = **~1 bit saved per weight**, from 5 to 4 bits (group 16 with fp16 scale costs 1 bit). XeBit3 is therefore ~4.0 bits effective, same bytes as our int4 g128, and KL 0.1525 vs 0.0708. It does not help the fit. His G16/Hadamard experts are slightly better at 4-bit (our c193: KL 0.039 vs 0.061 on Qwen4 chat text), and that is a possible quality upgrade for the 4-bit tier later (needs the G16 kernel path that today runs 13% slower in c185).

### 3.4 Weight-only error of each format on the real DeepSeek experts (measured, `ds41_pilot.py err`)

Relative RMS error of the weights against DeepSeek's exact (dequantised MXFP4) values, mean of 12 matrices (layers 0, 20, 39; w1/w2/w3), CPU. Rounding = our bake's RTN rule. Not calibrated, not a logit KL; it orders formats, it does not say how good the answers are.

| format | err | bits/weight |
|---|---:|---:|
| native MXFP4 | **0** | 4.25 |
| int4 g32 / g64 / **g128** | 0.064 / 0.068 / **0.071** | 4.5 / 4.25 / 4.125 |
| int3 g32 / g64 / g128 | 0.188 / 0.206 / 0.223 | 3.5 / 3.25 / 3.125 |
| int2 g16 / g32 / g64 | 0.339 / 0.379 / 0.415 | 3.0 / 2.5 / 2.25 |

Agrees with Larry-DS's note (layer 0, all experts alike to 3 decimals: Q3 0.183, Q2 0.378, ternary 0.443; "weight-only priors cannot rank experts"). So **hotness, not weight statistics, must decide the tier**: `rank.bin` (15,360 pairs, agentic/coding calibration) and `V41-GSQ-1017.gguf.experts.json` (per expert tier chosen from activation calibration) are both on disk and reusable as inputs.

Two things this shows: (1) re-rounding DeepSeek's FP4 into int4 g128 costs 7% weight error that the original did not have; (2) uniform 2-bit costs 0.38-0.42, which is why GSQ puts calibration and mixing on top.

## 4. Recommendation

**Format.** Per-expert tiers by hotness, three states, one file layout:

| tier | where | format | kernel |
|---|---|---|---|
| T4 hot | cards | int4 g128 (existing) -> later native MXFP4 or G16 | existing W4 path; MXFP4 = 16-entry table lookup to int8 (values x2 = 0,1,2,3,4,6,8,12), one E8M0 scale per 32 = exactly one s8 DPAS call (`kW4S4CallK` = 32), so the pow-2 scale applies after each call |
| T2 cold | host RAM (pinned), read over PCIe on a miss | int2 g32 (2.5 bit) or Q2_0 class | **new**; port the Q2_0/Q3_K dequant-GEMV; reference is Larry-DS's ggml-SYCL fork |
| T3 mid (optional) | cards or host | int3 g64 / Q3_K | same new kernel family |

**Order.**
- M1 (bring-up, correctness first): T4 only, int4 g128, every expert; hot by `rank.bin`, rest pinned host. Compare against the golden run (`ds41_golden.py`, `~/AI/gsq-rco/dsv41-inference`). Needs: the DeepSeek module only.
- M2 (speed): T2 tail + KV in host RAM beyond 128K per chat (scenario C). Expected 0.55-0.61 GiB/token, i.e. about the traffic of the live pack. Then measure; drafter gains are separate.
- M3 (quality): swap T4 to exact MXFP4 or XeBit-style G16; calibrate T2/T3 with GPTQ on our chat set (as Q3 does for Qwen4).
- Where it can beat today's engine: traffic parity above, plus Xenithium's TP-wide expert path (443 tok/s on 2 cards for Qwen4). The live DeepSeek engine's own notes put the wall at host/PCIe data movement (57-66 ms per expert call, ~25 ms waiting for input), so the gain has to come from moving fewer, smaller blobs, not from faster maths. **No speed number is promised.**

## 5. Evidence run here (CPU, in `~/models-ds41-pilot/w4g128` on octo, 13.2 GiB)

- `ds41_pilot.py conv --layers 0,20 --procs 12`: 3456 tensors per layer (384 experts x 9), 6.58 GiB per layer, 82 s and 64 s. Mean weight error 0.0705 / 0.0685 against the source. Output headers read back: `qweight I32 [640,2304]`, `qzeros I32 [40,288]`, `scales F16 [40,2304]` (gate/up; down is `[288,5120]`, `[18,640]`, `[18,5120]`), same names and scheme string (`w4g128-sym-rtn`) as `~/models/qwen4-35b-a3b-w4/experts-L*.safetensors`. `sha256sum -c SHA256SUMS` passes. Pack round-trip (unpack == codes) asserted on every projection.
- **Not yet checked on the engine** (no GPU allowed, and the engine's own loader was not run): that the engine accepts these tensors. The shapes are multiples of 128/16/8 that the kernel needs (K = 5120 = 40 groups, K = 2304 = 18 groups, N multiples of 16); TP6 slices of 2304 are 384 = 3 groups, so an intermediate-wide split over 6 cards is legal.
- Nibble order (low nibble = even index) is taken from DeepSeek's notes in `V41_RESUME_PROMPT.md:1889` and not independently re-proved here; a wrong order would give the same error table. A check against the GSQ Q3_K data of the same expert, or the golden run, settles it before M1.
- Fit arithmetic: `fit_calc.py`, output `fit_calc.out`.

## 6. Converter plan: src-1017 safetensors -> our engine's on-disk format

**Our format (read from the live Qwen4 bake, `~/models/qwen4-35b-a3b-w4`, `scripts/bake.sh`, `tools/bake/*`):** a model directory of safetensors files plus `config.json`, tokenizer, `manifest.txt`, `SHA256SUMS`. `experts-LNN.safetensors` (GPTQ-style `qweight/qzeros/scales`, scheme `w4g128-sym-rtn`), `trunk-NN.safetensors` (everything else, BF16, scheme `trunk-bf16`), `ple-int8-NN.safetensors` (n-gram table rows = `dim` int8 + f32 scale, scheme `ple-int8-row-f32scale`), `native/experts-LNN.s4.tp2` (optional prepacked blobs for the 2-card TP), `runtime/mtp-int4`. Bake stages: `calib, ple, rtn/tune, assemble, pack-native, mtp, inspect`, each resumable and CPU-only (tuning uses cards; not needed for RTN). Qwen4 bake of 40 layers took 57 s (RTN) because the source is BF16 read with parallel preads.

**Gaps in the engine for a DeepSeek source (xen-ds41 @ 15db9e8):**
1. `include/xenithium/model/dtype.hpp` has no `f8_e8m0` (and `I8` as packed fp4 needs a name): add.
2. `tools/bake/experts.cpp` `read_fused_experts` accepts BF16 only: add a per-expert MXFP4 reader (3 preads of weight + 3 of scale per expert).
3. `bake.hpp::expert_shape` reads `moe_intermediate_size/num_experts`: DeepSeek spells them `n_routed_experts` under `text_config`.
4. Registry: new `arch::ds41` entry for `model_type deepseek_v41` (reuse Qwen4 pieces; the engine's budget `inspect` tool then covers it).

**Stages (new subcommands of `xenithium-bake`, Python reference = `ds41_pilot.py`):**

| stage | in | out | rule | cost |
|---|---|---|---|---|
| `ds-experts` | `layers.L.ffn.experts.E.w{1,2,3}.{weight,scale}` | `experts-LNN.safetensors`, per expert gate=w1, up=w3, down=w2 | dequant MXFP4 exactly (E2M1 table, low nibble first, 2^(e-127)); RTN int4 g128 with our sign rule; `gptq_pack`; later: tier per `rank.bin`/`experts.json` | ~70 s per layer on 12 processes, ~1 GB RAM each; 40 layers ~ 50 min |
| `ds-experts-mx` (M3) | same | native MXFP4 repacked to our tile order | no rounding; bit-exact | I/O bound, a few minutes per layer |
| `ds-dense` | attn, shared, router, hc, indexer, compressor, norms, head | `trunk-NN.safetensors` | copy **verbatim** (FP8 e4m3 + E8M0 block scales, BF16, F32); no re-quant; head BF16 (or int8 row-wise at load as for Qwen4) | read-bound, ~10 GiB |
| `ds-engram` | `engram-layers.{1,14}/*.safetensors` (embed + scale) | M1: **no copy**: an `engram.json` pointing at both files (row r = 256 B at r x 256 + 8 B at r x 8); later optional interleave to row264 | lossless; checks: row count 384,006,168 / 384,016,682, header sizes, SHA-256 of both files against `gsq1017/SHA256SUMS` (the README lists them) | 0 GB (interleave: 202 GB write) |
| `ds-engram-small` | `engram.q_weight/k_weight/wkv` | `trunk` | **only in the GSQ GGUF** (`blk.{1,14}.engram_kv` F16 `[6144,25600]`, `engram_q_norm/k_norm` `[5120,4]` F32): shards 47-48 are not on disk. F16 holds an FP8 x 2^k exactly unless the scale leaves fp16 range; verify per tensor. If not exact, ask for a download of two small ranges (owner decision). | tiny |
| `ds-mtp` | `mtp.{0,1,2}.*` | `runtime/mtp-int4` + trunk | same expert path (128 experts each), markov/confidence heads BF16 | 3 min |
| `verify` | output | `manifest.txt`, `SHA256SUMS` | per tensor sha256 in the manifest (as in the pilot's `manifest.json`), file sha256, shape/dtype audit against the arch module's expected list, **dequant-and-compare** of 8 random experts per layer against the source (error within 1.01 x the table above) | minutes |

**Streaming and safety:** per-expert pread of ~13 MB (never a whole shard); results appended to an in-memory layer (6.6 GiB) then written once; layer-level resume (`progress` file like the Qwen4 bake); `nice -n 19`, `taskset 49-63,113-127`, 12 procs max; peak RAM ~8 GiB + 12 x 0.6 GiB; output to a new directory only; refuse to run if free disk < 2x the output. No part of the old production model dirs is read-write.

**Full-run size/time (estimate from the pilot):** experts 263 GiB + trunk 7 GiB (+ drafter 6.6 GiB) ~ **277 GiB, ~1 h**. Free disk 888 GB. (This phase wrote 13.2 GiB of the 40 GB allowed.)

## 7. The DeepSeek module: what the Qwen4 pieces cover (from file headers and config only; code not yet run or fully read)

| need | Qwen4 piece | status |
|---|---|---|
| 4-stream hyper-connection, sinkhorn | `src/arch/qwen38/hc.cpp`, `src/kernels/residual/hc*.cpp` | reuse the streams and fused residual; **mixer weights differ**: DeepSeek has one F32 `fn [24, 20480]` + base/scale, 20 sinkhorn iterations, eps 1e-6, and single-pass wiring (each sublayer's mixes give the next one's pre-mix); Qwen4 uses low-rank down/up (256) |
| engram / PLE table | `ple_table.cpp`, `kernels/embed/ple*.cpp` | reuse the hashed n-gram row fetch and host/NVMe residency; **row format differs** (264 B e4m3+E8M0 for 256 dims vs int8+f32), 24 rows per token (orders 2-4 x 8 heads), table 384 M rows, inserted at layers 1 and 14 before the block with a sigmoid(signed-sqrt) gate |
| sparse-attention indexer | `qsa.cpp`, `kernels/attention/qsa*.cpp` | partly: DeepSeek indexer = 32 heads x 128, top-512, 8 indexer layers, **two levels** (layer 20 picks 2048 candidate blocks of 8) |
| MoE rows | `moe*.cpp`, `kernels/moe/*` | shapes change (hidden 5120, 384 x 2304, top-6, 1 shared); sqrtsoftplus + bias routing, route scale 1.5, per-layer swiglu clamp 10, `bias_vl` for image tokens (skip, text only) |
| attention (new) | none | q_lora 1280 -> 64 heads x 512; one shared 512-wide KV head with K = V, rope 64 (yarn x16 on compressed layers, theta 160000); window 128; grouped output projection (o_groups 8, o_lora 1024); attn sink; ratio-2 compressor with learned gate; kv/index source sharing; fp4 KV store. `V41_PLAN.md`/`DSV4_ARCH_SPEC.md` in Larry-DS describe it |
| drafter | `drafter.cpp`, `mtp.cpp` | DSpark: 3 layers on target layers 37-39, block 5, own 128-expert MoE (top-3), Markov and confidence heads |

## 8. Risks and open items

- Estimates that can move: hit-rate curve (one census point; recalibrate with real routing counts from a first run), work space 3.0 GiB (Larry-DS saw ~10 GiB drop in free VRAM after graphs, KV rows and staging), PCIe/host bandwidth per card (not measured here: no cards).
- Larry-DS KV layout is 8x larger than the config implies; sharing by source must be proven with the golden run.
- `src-1017` shards 47-48 absent (above). Everything else needed for M1 is on disk. Nothing was downloaded.
- Licences: Xenithium is Niluthon's, Apache-2.0 (our port). Larry-DS / Xolotl: MIT, "Niko1221 and the Strata contributors". GSQ pack and DeepSeek weights: MIT; GSQ method is antirez's (ds4). Sergio's `xe-serve`: model card says Apache-2.0, the engine repo is not on disk, so its licence is **unchecked**. **No code from any of them was copied.** Reading Larry-DS for reference is fine; porting a kernel needs the MIT notice in the file and a credit line ("our port on Xenithium (Niluthon); Q2_0/Q3_K kernels after Larry-DS/Strata, MIT").
- Pilot rounding is plain RTN; GPTQ or AutoRound on DeepSeek would need calibration text and cards (not this phase).
- The worktree `~/octoserver-tests/xenithium-upgrades/xen-ds41` (branch `xen-ds41-m1`, 15db9e8 = `prefill-r1-1204`, which contains the live 8aa68ea plus the c210 switches and the speed-r2 commits) already existed and is clean; the files in `docs/ds41/` there are uncommitted copies.

## 9. Files

On omarchy `~/claude-jobs/c220-xen-deepseek/`: `FIT.md`, `fit_calc.py`, `fit_calc.out`, `ds41_pilot.py`, `headers-summary.txt`, `gguf-gsq-summary.txt`.
On octo: `~/models-ds41-pilot/w4g128/` (2 layers, manifest, SHA256SUMS, conv.log one level up), worktree `docs/ds41/` mirror, `/tmp/ds41_pilot.py`.
Reproduce: `nice -n 19 taskset -c 49-63,113-127 ~/octoserver-tests/hf-g16-1202/venv-g16/bin/python -I ds41_pilot.py err` (numpy only, torch never imported).
