# c220 - DeepSeek-V4.1-Flash on our Xenithium port: what we reuse, what is new

Written 4 Dec 2026 (EST), read-only study. Nothing was built, no card was touched, no download, no production file touched.
This is OUR port on Niluthon's Xenithium (Apache-2.0). Worktree: `~/octoserver-tests/xenithium-upgrades/xen-ds41`, branch `xen-ds41-m1`,
created from `prefill-r1-1204` (15db9e8). That branch contains 8aa68ea (the live Qwen4 build's source) plus the c210 prefill switches, i.e. what is live.
No other worktree was modified (only a `git worktree add` in the shared repo of `q4x`).

All `file:line` below are in that worktree (`src/...`, `include/xenithium/...`) unless it says Larry-DS
(`~/octoserver-tests/ds-combined-1203/src`, MIT, "Niko1221 and the Strata contributors").
Effort = engineer-days of careful work including a CPU host reference and gates, NOT including waits for GPU windows.
The local swarm compresses calendar time, not effort. Accuracy about +/-40%.

---------------------------------------------------------------------------------------------------

## 0. Short answer

1. It is a real port, not a flag. About **110-160 engineer-days (itemised sum 160) to a first correct 6-card decode** ("M1", below), then more for 1M x 8 chats and speed.
   The earlier c219 guess (2-3 weeks to correct output) left out the D=512 / 64-head attention kernel and the 6-card wire. Bottom-up, those two are the long poles.
2. Things the task text assumed that are NOT true in our tree:
   - **Our HC mixers have no Sinkhorn.** `grep -ri sinkhorn src include tools` is empty. Qwen4's "hyper-connection" is a low-rank mixer
     (norm -> down GEMM -> silu -> up GEMM -> gate mix, `include/xenithium/kernels/residual/hc.hpp:1-12`). DeepSeek's mHC (a 24 x 20480 mix matrix, sigmoid pre/post, a 4x4 Sinkhorn "comb" matrix with 20 iterations) is new math. We reuse the 4-stream state, the fused launch skeleton and the prefill/owner plumbing, not the arithmetic.
   - **Our "QSA" is not DeepSeek's attention.** QSA = head_dim 256, separate K and V, 12/8 q heads per kv head, 4 indexer heads, 1 key per 4 tokens, kernel constants fixed (`include/xenithium/kernels/attention/qsa_ref.hpp:12-40`). DeepSeek: 64 q heads, ONE shared K=V head of 512, a 128-token raw window plus compressed rows at ratio 2 or 1, a 32-head indexer, candidate blocks. We reuse the indexer idea (score, radix top-512, page plan, merge), not the kernels as built.
   - **6 cards do not work anywhere today.** `kMaxCards = 4` (`include/xenithium/arch/qwen38/model.hpp:85`), `kWireCardsMax = 4` (`include/xenithium/kernels/comm/wire.hpp:29`), the head pick wire runs on 1/2/4 cards (`src/arch/qwen38/head.cpp:19`), `moe_decode` accepts cards 1/2/4 (`src/kernels/moe/moe.cpp:1884`), `cards_for` knows tp 1/2/4 (`src/serve/backend.cpp:78-100`). 64 heads and 8 o-groups do not split by 6; vocab 129,280 and wq_b's 32,768 rows do not divide by 6.
   - **The original release on octo is NOT complete.** `~/models-deepseek/src-1017` has 46 of 48 shards (287 GiB). Shards 47 and 48 are missing: they hold all 12 Engram tensors (the two 98 GB embedding tables + `q_weight`, `k_weight`, `wkv` of layers 1 and 14). The index lists them (`total_size` 510 GB vs 307 GB on disk). The two big tables exist in `~/models-deepseek/gsq1017/engram-layers.{1,14}/engram-L{1,14}.safetensors` (F8_E4M3 [384,006,168 x 256] + F8_E8M0 [.. x 8], 95 GiB each; verified from the header only). The small Engram tensors are only in the GSQ GGUF (as F16/F32: Larry-DS `ds41_geometry.hpp:342-345`). So the converter needs those two sources, or a small GGUF reader.
   - **The checkpoint dtypes are new to us.** Dense weights are `F8_E4M3` with `F8_E8M0` 32x32 block scales; routed experts are `I8` holding packed FP4 (e2m1) with E8M0 scale per 32 along k. Our loader knows `F8_E4M3` only as the PLE table (`src/model/checkpoint.cpp:22`, `include/xenithium/model/dtype.hpp:10`: no E8M0), and `DenseStore::load` rejects a non-bf16/f16 source for matrices (`src/load/dense_store.cpp:257`).
3. Fit: DeepSeek's routed experts are 543.6 G params. At our int4 g128 (fp16 scale, 4.125 bpw) that is **280 GB**; the source's own FP4 is 4.25 bpw = 289 GB. 6 cards = 191 GiB = 205 GB. After dense (7-15 GB), KV (7-26 GB) and reserve (~5 GB) about **160-186 GB** is left for experts. So int4 g128 only fits with **34-43 % of the experts in pinned host RAM** (our expert store already has hot/cold: `include/xenithium/arch/qwen38/expert_store.hpp:1-25`). All-in-VRAM needs about **2.4-2.7 bpw** (a 2-bit and a 3-bit expert tier, which we do not have).
4. Recommended order: M1 = int4 g128 + host cold tier (zero new expert math), M2 = long context, M3 = sub-3-bit tiers, M4 = drafting. Details in section 6.

---------------------------------------------------------------------------------------------------

## 1. How an arch module is built (what the new module copies)

| Piece | Where | What DeepSeek needs |
|---|---|---|
| Arch interface | `include/xenithium/model/arch.hpp:158-185` (`Arch`: `id/describe/classify/validate/budget/dense_plan`, `ArchEntry`) | implement it once (`src/arch/deepseek41/arch.cpp`) |
| Registry | `src/model/registry.cpp:52-60` (one line per arch), `open_arch` `:62-71` | add `arch::deepseek41::entry()` |
| Serve backend registry | `src/serve/registry.cpp:12-17`, `Backend` iface `include/xenithium/serve/backend.hpp:44-60`, card choice `src/serve/backend.cpp:75-100` | add `serve_entry()`, accept 6 cards |
| ModelConfig | `include/xenithium/model/config.hpp:11-48` (`text()` = `text_config`, checked lookups) | reads the DeepSeek `text_config` as is |
| Typed config + invariants | `src/arch/qwen38/arch.cpp:48-151` (parse), `:135-149` (invariants), `include/xenithium/arch/qwen38/arch.hpp:24-86` | new `Config` (q_lora, o_groups, compress_ratios, kv/index sources, engram, hc) |
| classify/validate/budget | `src/arch/qwen38/arch.cpp:216`, `:245`, `:393` (+ budget body) | new names (`layers.N.attn.wq_a.weight` ...), new KV budget |
| Dense plan (TP placement of every non-expert tensor) | `src/arch/qwen38/arch.cpp:409-492` (`DenseSpec` split replicate/rows/cols/host, `Store` i8/bf16/raw/w4/w4r/w4d, `include/xenithium/model/arch.hpp:101-151`) | new plan; 6-way splits need padded rows (`slice_row_ranges` throws unless rows % cards == 0, `src/model/registry.cpp:13-29`) |
| Weight loader | `src/load/dense_store.cpp:235-700` (`DenseStore::load`: pread, convert bf16->int8 per row, pack to DPAS layout, per-card split) | new source types (FP8 block-scale), see 4.2 |
| Experts | `include/xenithium/arch/qwen38/expert_store.hpp` (EP or TP placement, hot VRAM / cold pinned host, rank-based hot set, native prepacked blobs), `experts.hpp` (blob layout), `src/arch/qwen38/experts.cpp:18` (`ExpertLayout::of(Config)`), `:60` (`pack_expert`) | generalise `of()` to hidden 5120 / inter 2304; new pack from FP4 |
| Row reader (tables on NVMe / RAM) | `include/xenithium/model/row_reader.hpp:22`, `make_resident` `src/model/row_reader.cpp:167` | reused for Engram (95 GiB x2) |
| Step model | `include/xenithium/core/batch_engine.hpp:63-123` (`StepModel`: slots, prefill, verify/accept, logprobs), adapter `src/arch/qwen38/step_model.cpp` (300 lines) | new adapter, copy the shape |
| The runtime (`Model`) | `include/xenithium/arch/qwen38/model.hpp:425` (class), ctor `src/arch/qwen38/model.cpp:98`, decode `Model::submit_step` `:1936`, per-layer loop `:1960-2070` (HC mixer `:1881`, PLE `:1978`, QSA `:2010`, GDN `:2020`, MoE `:2056`), recorded step graphs `:2177-2260` | the biggest copy-and-rewrite: DeepSeek has no GDN, one attention type, MoE every layer |
| Prefill (layer-major chunks) | `src/arch/qwen38/prefill.cpp` (2227 lines; header comment `:1-20`) | same structure, new kernels |
| KV pool (host page table) | `include/xenithium/model/kv_pages.hpp:36` (`KvPages`, 64-token pages, share/CoW), `kv_lend.hpp`, `kv_spill.hpp:61` | reuse the class; the page content differs (4.4) |
| Prefix cache / spill | `src/arch/qwen38/prefix.cpp`, `kv_spill.cpp` | new snapshot pieces (compressor state, rings) |
| Batch engine, sampler, HTTP server, tools | `src/core/batch_engine.cpp`, `src/core/sampler.cpp`, `src/server/*` | unchanged |
| Chat / tokenizer registry | `src/text/chat_registry.cpp:19-53`, `include/xenithium/text/chat_formats.hpp:21` (`ChatTemplate`), Jinja `src/text/jinja.cpp` | add DeepSeek (4.9) |
| Probe / bake tools | `tools/probe/*.cpp`, `tools/bake/{main,dense,experts,assemble,mtp}.cpp` | new `probe ds41`, new `bake ds41` |

Closest existing modules to copy from: `qwen38` (HC + PLE + QSA + MoE + MTP, TP over 1/2/4 cards) for the shape of everything, and `flint`
(`src/arch/flint`, GLM-style MoE with sigmoid router, per-head sinks, sliding-window layers with a KV ring) for sinks, windows and the router/shared-expert wiring.
`qwen35`/`llama` serve through `qwen35` runtime (`src/serve/registry.cpp:15`).

---------------------------------------------------------------------------------------------------

## 2. Inventory of what exists (kernels and components)

| Component | Files | What it is | Constraints that matter for DeepSeek |
|---|---|---|---|
| HC mixer (Qwen4) | `src/kernels/residual/hc.cpp` (323), `hc_fused.cpp` (650), `include/.../residual/hc.hpp`, `src/arch/qwen38/hc.cpp` | [row][4 streams][hidden] state with double-buffered `HcState` (`hc.hpp`), fused combine+norm (ESIMD), many-row `hc_mixer_rows` (`hc.hpp`: prefill), owner-row variants, host ref `hc_mix_ref` | fast path wants 4 streams, hidden % 512 == 0, lowrank <= 512 (`hc_fast_supported`, `hc_fused.cpp:587`); 5120 % 512 = 0 ok. Math differs from DeepSeek mHC. No Sinkhorn. |
| PLE / n-gram table | `src/kernels/embed/ple.cpp` (357), `include/.../embed/ple.hpp`, `ple_ref.hpp`, `src/arch/qwen38/ple.cpp`, `ple_table.cpp` (135), `RowReader` | host n-gram hash -> rows from a big table (fp8 / int8 / bf16, in RAM or on NVMe) -> kv GEMM -> per-stream gate (`sigmoid(sign(d) sqrt|d|)`) -> dilated conv -> add to the 4 streams | conv kernel/dilation hard-coded 4 / 3 (`src/arch/qwen38/ple.cpp:10`, `ple_ref.hpp:13`); table layout derivation is Qwen-specific (`PleTable::PleTable` `ple_table.cpp:48`, 16 primes from 10M) |
| QSA (indexer + sparse attention) | `src/kernels/attention/qsa.cpp` (1711), `qsa_ref.cpp`, `topk_wg.hpp`, `include/.../attention/qsa.hpp` (384), `qsa_ref.hpp`, `src/arch/qwen38/qsa.cpp` | qkv GEMM, prep (norm, rope, cache write, 4-token block compression), score (DPAS, relu sum over 4 heads), radix top-512 select, page-plan pack, attention walk, LSE merge, gate, o GEMM, two-card sum; KV bf16 / int8 / int8+int4 V; prefill `qsa_rows`; trees | `kQsaDim 256`, rot 64, idx 4 x 128, compress 4, top 512 blocks, page 64, max 262,144 blocks (`qsa_ref.hpp:12-40`); `QsaSet::from` refuses anything else (`src/arch/qwen38/qsa.cpp:11-14`); G (q per kv) = 6/8/12 instances only (`qsa.cpp:669-681`) |
| Dense GQA / flash / window / sinks | `src/kernels/attention/gqa*.cpp`, `include/.../attention/gqa.hpp` | split-context decode attention, flash prefill (`gqa_fa.cpp`), sliding window with a KV ring (`gqa.hpp:160-162`, `gqa.cpp:70`) and per-head sinks in the softmax denominator (`gqa.hpp:137-139`, `gqa.cpp:580`) | head_dim 128 or 256 only; flint path: grp 8, D 128 (`gqa.hpp:68-90`) |
| GEMMs | `src/kernels/gemm/dense.cpp` (`dense_gemm_m4`, bf16 / int8 per-row / int2), `w4a16_gemm.cpp`, `w4a16_rows.cpp`, `pf_dense.cpp` (many-row), `onednn_pf.cpp`, `include/.../gemm/dense.hpp:25-48` | decode 1-8 rows and prefill many-row GEMMs; int8 weights with ONE fp32 scale per output row; int4 g128 sym with fp16 scales; **int2** per (row,128-k) group exists for the MTP draft head (`pack.hpp:223-231`) | n and k multiples of 16 (`dense.hpp:42`); no FP8-block-scale kind (an FP8 E4M3 W8A16 tile exists: `include/.../tile/fp8_tile.hpp`, but with per-output-channel scale only) |
| MoE decode / rows | `src/kernels/moe/moe.cpp` (2054), `moe_rows.cpp`, `moe_rows_gu.cpp`, `moe_aff.cpp` (Flint, int4 g64 affine, sigmoid router), `moe_cpu.cpp`, headers `include/.../moe/moe.hpp:1-295` | router GEMM (bf16), top-k route, per-unique-expert gate_up (swiglu epilogue) and down, shared expert (int8), weighted combine + all-reduce; expert TP (each card 1/cards of every expert, pieces of 64-k half groups so inter/cards need not be a multiple of 128: `moe.cpp:215-220`, `:1173`), EP, hot/cold blobs through a pointer table, CPU path, W4A8 + Hadamard rotation options | experts <= 1024, topk <= 16 (`moe.hpp` constants), cards 1/2/4 (`moe.cpp:1884`), softmax-over-selected-logits router with bf16 logit sort key (`moe.cpp:65-77`), silu*up with no clamp, shared expert with sigmoid gate |
| Expert blobs | `src/arch/qwen38/experts.cpp`, `expert_store.cpp` (476), `tools/bake/experts.cpp`, `include/xenithium/kernels/pack.hpp:31-65` | int4 g128 sym (GPTQ nibble order), DPAS "s4" tile order, fp16 scales, 4 KiB stride; prepacked native TP2 files | one format only |
| Wire (all-reduce) | `src/kernels/comm/wire.cpp` (933), `include/.../comm/wire.hpp` (328) | mailbox sums in peer memory: pair, quad (recursive doubling, 2 hops), owner-rows sums/shares, prefill split sends | max 4 cards |
| Head | `src/kernels/head/head.cpp`, `src/arch/qwen38/head.cpp` | embedding gather (host-pinned table), vocab-parallel lm_head, greedy pick over cards (1/2/4) | vocab rows split evenly |
| MTP / drafters | `src/arch/qwen38/mtp.cpp`, `drafter.cpp` (926), `src/arch/common/dflash.cpp` (1254), `dspine_head.cpp`, `src/kernels/drafter/*` | Qwen MTP layer on the cards (own KV, MoE experts requantised g32 -> g128), DFlash 2 block drafter (Qwen decoder layers), DSpine | Qwen-shaped |
| KV pool | `include/xenithium/model/kv_pages.hpp`, `kv_lend.hpp`, `kv_spill.hpp` | host page table, sharing / CoW, lending, NVMe spill | page = 64 tokens of ONE sequence stream |
| Rope / YaRN | `src/kernels/attention/qsa_ref.cpp:17-61` (`qsa_yarn_bounds`, `qsa_yarn_for`, `qsa_rope_table`) | host table of cos/sin with YaRN | NeoX halves; DeepSeek needs the compress theta 160000 and its own attention factor |
| Tokenizer | `src/text/tokenizer.cpp` | BPE + ByteLevel; pre-tokenizers: Qwen (2 patterns), Flint (3 splits) (`:192-300`, `:448-468`) | DeepSeek's 3rd split differs from Flint's (4.9) |
| Graph record / replay | `src/arch/qwen38/model.cpp:2177-2300`, `Graphs`, `include/.../model.hpp:1319-1360` | one SYCL graph per (rows, segment rows, bound bucket), eviction, record-ahead | key set changes with the new attention |

---------------------------------------------------------------------------------------------------

## 3. DeepSeek-V4.1-Flash config, as the engine must read it

Read from `~/models-deepseek/src-1017/config.json` (text_config) and the safetensors headers (header bytes only; no tensor data read).

- 40 layers + 3 MTP, hidden 5120, vocab 129,280 (embed and head both BF16 [129280, 5120], untied), 1M positions, YaRN factor 16 over 65,536, theta 10,000; compressed layers use `compress_rope_theta` 160,000.
- Attention (every layer the same shapes): `wq_a` 1280x5120 -> `q_norm` -> `wq_b` 32768x1280 (64 heads x 512) -> per-head RMS; `wkv` 512x5120 -> `kv_norm`: ONE head, K = V; rope on the last 64 of 512; `attn_sink` F32 [64]; `wo_a` 8192x4096 (8 groups x rank 1024, grouped) -> `wo_b` 5120x8192. All FP8 E4M3 + E8M0 32x32 block scales (`wkv.scale` [16,160], `wo_a.scale` [256,128] ...).
- Per-layer window 128 raw tokens. `compress_ratios` = [0,0, 2 x18 (layers 2-19), 1 x20 (layers 20-39), 0,0,0 (MTP)].
- `kv_source_layer_ids` [2, 8, 14, 20]: only those layers own a compressor (`compressor.wkv/wgate/norm` BF16 [512,5120]; ratio 1 has no `wgate`) and an indexer key (`indexer.wk` [128,512], `k_norm`). A layer reads the compressed rows of the latest source <= itself (Larry-DS `ds41_geometry.hpp:70-76`).
- `index_source_layer_ids` [2, 8, 14, 20, 24, 28, 32, 36]: only those layers own `indexer.wq_b` (FP8 [4096,1280] = 32 heads x 128) and `indexer.weights_proj` (BF16 [32,5120]); the layers between reuse the previous source's top-512.
- `candidate_source_layer_id` 20, `candidate_block_size` 8, `candidate_topk_blocks` 2048: layer 20 keeps the best 2048 blocks of 8 rows; the later index sources rank only inside them (Larry-DS `ds41_dense.cpp:1166-1246`). `index_topk` 512.
- HC: `hc_mult` 4, 20 Sinkhorn iterations, eps 1e-6. Per layer `hc_attn_fn`/`hc_ffn_fn` F32 [24, 20480], `*_base` [24], `*_scale` [3]; no head HC tensor was found in the index (`hc_head_*` names do not occur; check the model.py head on conversion, Larry-DS `DSV4_ARCH_SPEC.md` section 6 lists `output_hc_*` for V4).
- MoE every layer: 384 routed experts, top 6, inter 2304, 1 shared expert (FP8, inter 2304, **no sigmoid gate**), router `ffn.gate.weight` BF16 [384,5120] + `bias` and `bias_vl` F32 [384] (no hash layers: no `tid2eid` tensors), `sqrtsoftplus` score, selection on score + bias, weights unbiased, normalised, x 1.5; `swiglu_limit` 10. Experts `w1`/`w3` [2304, 2560 bytes] and `w2` [5120, 1152 bytes] `I8` = packed FP4, scales E8M0 [2304,160] / [5120,72] (one per 32 k).
- Engram on layers 1 and 14: 4-gram max (n-grams 2..4), 8 heads x 256, 24 row lookups per token per layer, compressed vocab 99,092, `engram_kv` [6144 -> (4+1) x 5120], `q_weight`/`k_weight` norms. No conv tensor in the index (the PLE conv is not needed).
- MTP: 3 layers (`mtp.0-2`), each a full DeepSeek layer with 128 experts (gate [128,5120]), `main_proj` FP8 [5120,15360] (the e|h fusion), `markov_head` (embed + head [129280, 256]), `confidence_head`; DSpark block 5, noise token 128799, target layers 37-39 (Larry-DS `V41_START_HERE.md:5-9`). A DFly2 drafter (Apache-2.0) is on disk in `~/models-deepseek/dfly2-dsv41` (block 6).
- Vision tower (32 ViT layers, 0.49 G params) is out of scope for M1-M3.

---------------------------------------------------------------------------------------------------

## 4. Op-by-op map (reuse as-is / reuse with new shapes / new code)

Legend: **A** = reuse as is, **S** = reuse with new shapes/constants, **N** = new code (may borrow structure).
Days include the host reference and gate. Citations = what we start from.

### 4.1 Skeleton and config

| Op | Verdict | Starting point | Work | Days |
|---|---|---|---|---|
| Arch module (config, classify, validate, budget, dense_plan, registry lines, serve entry, probe/test target) | N (copy `qwen38`) | `src/arch/qwen38/arch.cpp:48-658`, `src/model/registry.cpp:52-60`, `src/serve/registry.cpp:12-17` | new `Config` fields: q_lora 1280, o_groups 8 / o_lora 1024, compress_ratios, kv/index/candidate sources, engram, hc 4 / iters 20, swiglu_limit, routed_scaling, sqrtsoftplus; ratio 1/2 per layer; names `layers.N.attn...`, `mtp.N...`; `validate` against the real index | 6 |
| Budget (VRAM plan, KV bytes per token) | N | `src/arch/qwen38/arch.cpp:393` `budget`, `include/.../model/arch.hpp:52-96` | new KV math (4.4) | 2 |
| Checkpoint: dtype `F8_E8M0` | S | `src/model/checkpoint.cpp:18-40`, `dtype.hpp:10` | add enum + string; `I8` already exists | 0.5 |

### 4.2 Weights in, dense trunk

| Op | Verdict | Starting point | Work | Days |
|---|---|---|---|---|
| FP8 + E8M0 32x32 -> engine dense matrix | N | `src/load/dense_store.cpp:235-700` (`w4d` = GPTQ->dense at load is the nearest pattern; `:257` rejects non-bf16/f16) | new `Store` kind: dequant block-scaled FP8 (exact: e4m3 x 2^e8m0 fits bf16) then to bf16 or per-row int8. Per-row int8 loses the 32x32 block scale ranges, so M1 should use `dense_bytes = 2` (bf16, `arch.hpp:57`) and measure int8 later | 3 |
| Dense GEMMs (wq_a, wq_b, wkv, wo_b, shared expert, engram kv, indexer wq_b, router) | S | `dense_gemm_m4` / `pf_dense`, `include/.../gemm/dense.hpp:25-102` | shapes only (k = 5120 / 1280 / 8192 all % 16; wq_b n 32768) | 2 |
| Grouped `wo_a` (8 groups, each 4096 -> 1024, block diagonal) | N | none; closest: `pf_dense` / `dense_gemm_m4` per group | batched or 8-launch grouped GEMM, decode + rows | 4 |
| Embedding (BF16 host-pinned gather) | A | `include/.../head/head.hpp` `embed_gather` (`DenseSpec::Split::host`) | none | 0 |
| LM head (vocab 129,280 over 6 cards) | S | `src/arch/qwen38/head.cpp`, `kernels/head/head.cpp` | pad rows to a multiple of 6 x 16; pick wire for 6 (4.7) | 2 (+ wire) |
| Final RMS norm, per-head RMS, q/kv norms (eps 1e-20!) | S | `src/kernels/residual/rmsnorm.cpp` | check fp32 eps handling (1e-20 underflows nothing in fp32, but bf16 rounding points must match the reference) | 1 |

### 4.3 Hyper-connection mHC and the residual stream

| Op | Verdict | Starting point | Work | Days |
|---|---|---|---|---|
| 4-stream state `[row][4][5120]` + double buffer, combine in place | S | `include/.../residual/hc.hpp:79-120` (`HcState`, `hc_combine`), `src/arch/qwen38/head.cpp` | reuse the state/scratch/owner plumbing at hidden 5120 | 1 |
| mHC math: flat RMS over 20,480, GEMV `hc_fn` [24 x 20480], `scale`/`base`, sigmoid pre/post (+eps), 4x4 Sinkhorn comb (20 iters), `hc_pre` (weighted stream sum -> block input, then `attn_norm`/`ffn_norm`), `hc_post` (post x block + comb^T x streams) | **N** | Larry-DS `tools/v41/engine/ds41_dense.cpp:732-790` (ggml `dsv41_hc_*`), `docs/ds4/DSV4_ARCH_SPEC.md` section 7 (MIT) as oracle; our fused skeleton `src/kernels/residual/hc_fused.cpp` | decode fused launch(es) per site (2 sites x 40 layers), many-row prefill version, owner-row variant, host ref `hc_mix_ref`-style; tiny per-row Sinkhorn kernel. The GEMV reads 24 x 20480 x 4 B = 2 MB per site per layer: keep F32/bf16, replicate on every card (as Qwen HC) | 8 |
| Final head mix (stream -> 1) before the head norm | N (small) | `src/arch/qwen38/head.cpp` | `output_hc_*` tensor names not found in the safetensors index: confirm from the reference model code / GGUF before building | 1 |

### 4.4 Attention (the large new block)

| Op | Verdict | Starting point | Work | Days |
|---|---|---|---|---|
| q path: `wq_a` -> RMS -> `wq_b` -> per-head RMS -> rope(64) with YaRN + attention factor | S/N | `src/kernels/attention/qsa.cpp` prep, `qsa_ref.cpp:17-61` (YaRN table), `src/arch/qwen38/model.cpp:247-254` (yarn use) | new prep for D = 512, 64 heads (per-card 16 at TP4); theta 10,000 (raw) vs 160,000 + `1/(1+0.1 ln(1/s))` factor (compressed layers) | 5 |
| kv path: `wkv` -> RMS -> rope; one K=V vector; raw window of 128 per layer | S | flint's windowed KV ring `gqa.hpp:160-162`, `gqa.cpp:70`; sinks `gqa.hpp:137-139`, `gqa.cpp:580` | ring of 128 + step rows; store K once (V = K), 512 dims | 3 |
| Attention sink (`attn_sink` [64]) in the softmax | A/S | `gqa.cpp:548-580` (flint sinks) | port into the new kernel | included |
| Compressor: ratio 2 = softmax-gated pooling over 2 token states (`wkv`,`wgate`, norm), ratio 1 = projection + norm; running state across steps; kv source layers only (4 of 40) | **N** | none (QSA compresses by a plain mean of 4 raw index keys: `qsa.hpp:11-14`); oracle Larry-DS `ds41_dense.cpp:1103-1130`, `:1521-1600` | decode + rows kernels, state ring, 3 sources x 0.5 rows/token + 1 source x 1 row/token | 6 |
| Indexer key from compressed kv (`wk` 512 -> 128 + `k_norm`) | N (small) | `qsa.cpp` prep (index key norm + rope) | | 2 |
| Indexer score: 32 heads x 128, per-head weight from `weights_proj` (x -> 32), `sum_h w_h relu(q_h . k)` over all visible rows (ratio 2: up to 524,288 rows; ratio 1: up to 1,048,576) | S | QSA score `index_scores`, `index_scores_tile`, fp16 XMX variant (`qsa.cpp`, `trained_qsa_device.cpp`; `qsa.hpp:11-30` semantics) | heads 4 -> 32 (`kQsaIdxHeads`), per-token per-head weights (QSA uses a constant 1/sqrt(128)), 1M rows (`kQsaMaxBlocks = 262144` -> 1,048,576, `qsa_ref.hpp:31`) | 6 |
| Top-512 select | S | `qsa_select` (`qsa.cpp:572-574`, radix, `topk_wg.hpp`); limits `kQsaChunk 16384`, `kQsaMaxChunks 16` = 262,144 rows (`qsa_ref.hpp:23,30`) | raise to 1M rows (64 chunks), same top 512 | 3 |
| Candidate blocks (layer 20: block-max over 8-row blocks, keep top 2048 blocks, newest pinned; layers 24-36 rank only inside) | **N** | none; oracle Larry-DS `ds41_dense.cpp:1166-1246` | block max + second selection stage | 4 |
| Attention core: 64 q heads (16 per card at TP4) x 512 over ONE kv head, K = V read once, keys = window 128 raw + 512 selected compressed rows (two pools: this layer's raw ring, the source layer's compressed rows), scale 1/sqrt(512), sink | **N** | structure of `qsa.cpp:669-681` (DPAS walk, 64-token tiles, `kLines`), `merge_d` `gqa.cpp:539-710` | the existing walk is built for D 256 and G 6/8/12 with separate V; this is D 512, G 16-64, K=V, register/SLM budget redone. Highest technical risk | 14 |
| Prefill attention (many rows, flash style, same key set per row) | N | `gqa_fa.cpp`, `qsa.cpp` `qsa_rows` | D 512 flash tile, sparse key list per row | 10 |
| Output: de-rope the last 64 dims of each head, grouped `wo_a`, `wo_b`, TP sum | S/N | `qsa.cpp` merge + o GEMM; sums via `pair_reduce` `wire.hpp:139` | inverse rope in the merge; `wo_a` see 4.2 | 3 |
| KV storage formats | S | int8 / int4-V pools `qsa.hpp:30-47`, FP4 QAT round trip `qsa_ref_nvfp4` (Qwen4) | M1 bf16 (K only, 1 KiB/row). Later NVFP4 for compressed rows (Larry-DS stores NVFP4 / MXFP4 bit-exactly) | 0 (M1) |
| Page layout + pool sizing + snapshots | S/N | `kv_pages.hpp:36`, `src/arch/qwen38/prefix.cpp`, `kv_spill.cpp` | pages per stream: raw ring (128), ratio-2 pool, ratio-1 pool, indexer keys, compressor state | 8 |

KV size check (1M x 8 chats), because it decides the plan: compressed rows per token = 3 sources x 0.5 + 1 source x 1 = 2.5, each 512 dims; indexer keys the same 2.5 rows x 128 dims; raw ring 128 x 40 layers per sequence (about 5 MB).
bf16: 2.5 x 1024 B + 2.5 x 256 B = **3.2 KB / token = 3.2 GB per 1M chat, 25.6 GB for 8**. NVFP4 + MXFP4: about 0.9 KB / token = **7 GB for 8**. So KV is small next to the weights; the weights decide the cards.

### 4.5 MoE

| Op | Verdict | Starting point | Work | Days |
|---|---|---|---|---|
| Router: bf16 GEMM [384 x 5120] | S | `moe_decode` router launch (`src/kernels/moe/moe.cpp`, header `moe.hpp:30-45`), `kMoeMaxExperts 1024` | n 384 | 0.5 |
| Route: `sqrtsoftplus(logit)`, select by score + bias, weights = unbiased score, normalise over the 6, x 1.5; `bias_vl` row bias for image rows (later) | **N** (replace the route) | Qwen route sorts bf16 logits (`moe.cpp:65-77`, softmax over the selected); Flint has sigmoid + renormalise (`moe_aff.hpp:1-12`) | fp32 compare of score + bias, tie rule lowest id; keeps the unique-expert list + row masks of the existing route | 3 |
| Routed experts gate_up / down | S | `moe.cpp` gate_up (`:1173` TP pieces), `moe_rows*.cpp` prefill, `include/.../moe/moe.hpp:243-255` `moe_tp_layout`, `moe_split_tp` | hidden 5120 (40 groups of 128), inter 2304 -> per card 384 (TP6) = 6 half groups (works with the half-group pieces; TP4 = 576 = 9 half groups also works). `swiglu_limit` 10: clamp up to +-10 and gate to <= 10 in the epilogue | 5 |
| Shared expert (inter 2304, FP8 source, no gate, not sigmoid) | S | `MoeWeights::shared_gu/shared_down` (int8), `moe.hpp` | drop the sigmoid; bf16/int8 | 1 |
| Combine + all-reduce over the cards | S/N | `moe.cpp` combine launch, `wire.hpp` | 6-card form (4.7) | (in 4.7) |
| Expert blob format and loader | S | `ExpertLayout::of` `experts.cpp:18`, `ExpertStore` `expert_store.hpp`, int4 g128 | M1: int4 g128 sym blobs, `ExpertLayout` generalised (hidden 5120, inter 2304: blob 18.25 MB); hot/cold already there | 2 |
| Expert placement for 6 cards | S | `expert_store.hpp` TP mode (every card 1/cards of every expert), rank placement | cards 6, `rank` file for a DeepSeek routing profile (the live Larry-DS has one: `~/models-deepseek/gsq1017/rank.bin`) | 2 |
| Prefill MoE many-row | S | `moe_rows.cpp`, `moe_rows_gu.cpp` (`pf` tuning) | retune tiles at 2304/5120 (GPU time) | 3 |
| Sub-4-bit expert tiers (2-bit, 3-bit) | **N** | dense int2 exists (`pack.hpp:223-231`, `dense.hpp:22-48`); GSQ tier map in `gsq1017/V41-GSQ-1017.gguf.experts.json` (Q3_K 4497 / PTQ1_0 5750 / Q2_0 5113 gate-up, similar for down, over 15,360 experts) | new blob types + gate_up/down kernels + mixed tiers per expert in one layer | 12-15 (M3) |
| Native FP4 (e2m1 + E8M0 per 32) tile, lossless from the release | S/N | widen path `include/.../tile/w4_widen.hpp`, `fp8_tile.hpp` (exact widen idea) | 16-entry e2m1 table widen to bf16, E8M0 scale per 32 k (4 per 128 group) | 5 (optional) |

### 4.6 Engram (layers 1 and 14)

| Op | Verdict | Starting point | Work | Days |
|---|---|---|---|---|
| n-gram hash (2..4-grams, compressed vocab map, primes, multipliers per layer; 24 lookups per token) | N (borrow structure) | `src/arch/qwen38/ple_table.cpp:48` (layout check, host ids), `ple_ref.hpp:24` `PleLayout`; DeepSeek's MIT `engram.py` logic as in Larry-DS `tools/v41/engine/ds41_engram.cpp`, `v41_gguf_meta.py` | token_map [129280], `engram.primes`, `multipliers` come from the model (inside the missing shards / GSQ GGUF metadata) | 3 |
| Row source: 2 x 95 GiB fp8 + E8M0 tables | S | `RowReader` (`row_reader.hpp:22`, `make_resident` `row_reader.cpp:167`) | tables from `gsq1017/engram-layers.{1,14}`; resident = 190 GiB of host RAM (octo: 499 GB total, ~250 GB free, shared with the live engines) or NVMe reads | 1 |
| Gate: key/value GEMM `engram_kv` (6144 -> 25,600), per-stream `sigmoid(sign(d) sqrt|d|)`, add to the 4 streams, no conv | S | `src/kernels/embed/ple.cpp` gate launch (`ple.hpp:1-30`), `ple_decode`/`ple_rows` | drop the conv (taps hard-coded 4/3 at `src/arch/qwen38/ple.cpp:10`), hidden 5120, kv_n = 5 x 5120 | 3 |
| Prefill rows + prefetch while earlier layers run | S | `ple_rows`, `ple_wait_rows` (`ple.hpp:84,111-115`) | | included |

### 4.7 Cards, wire, split

| Op | Verdict | Starting point | Work | Days |
|---|---|---|---|---|
| 6-card sum for attention outputs, MoE combine, pick, logprob | **N** | `wire.hpp` pair / quad (recursive doubling, `:29-44`), owner sums | hierarchical 3 pairs + a 3-way exchange (or 2 + 4); mailbox layout, replay-safe words, `kWireCardsMax`, `kMaxCards`, `wire_hops`; `moe_decode` card check `moe.cpp:1884`; `cards_for` (`backend.cpp:78-100`); head pick `head.cpp:19` | 10 |
| Attention head split: 64 heads / 6 does not divide; `o_groups` 8 | N (design) | `DenseSpec` rows/cols splits `arch.hpp:101-151` | options: attention TP4 on 4 cards while MoE runs TP6 (needs a 4-to-6 stage handoff), or uneven heads 11/11/11/11/10/10 (kernels assume even), or attention TP2 x 3 replicas. Needs a measured choice. M1 suggestion: dense + attention TP2 on each of 3 pairs would triple dense weight memory; take TP4 attention + TP6 MoE | 4 (+ bring-up) |
| Padding for splits that do not divide (lm_head 129,280, wq_b rows, indexer 4096) | S | `slice_row_ranges` `registry.cpp:13-29` | pad to multiples of 6 x 16 | 1 |

### 4.8 Drafting (MTP / DSpark / DFly2) - not in M1

| Op | Verdict | Starting point | Days |
|---|---|---|---|
| DeepSeek MTP (3 nextn layers, each a full layer with 128 experts, e|h fuse `main_proj`, markov + confidence head) | N | `src/arch/qwen38/mtp.cpp`, `drafter.cpp:1-12` (pass structure), `tools/bake/mtp.cpp` | 15-20 |
| DFly2 block drafter `dfly2-dsv41` (Apache-2.0, 4 shards 9 GB, DeepSeek-style layers) | N (large) | `src/arch/common/dflash.cpp` | 15-20 |
| Verify / accept / tree rows through the new attention (rows 1..8 per step) | S | `StepModel` `batch_engine.hpp:110-123`, `Model::verify_batch` | 6 |

### 4.9 Text side

| Op | Verdict | Starting point | Days |
|---|---|---|---|
| Tokenizer: BPE 128,000 + ByteLevel, pre-tokenizer Sequence[digits {1,3}, CJK, words, ByteLevel] | S | the Flint 3-split path `src/text/tokenizer.cpp:192-300`, parse `:448-468`; DeepSeek's third split is `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`, not Flint's `kFlintWords` | 2 |
| Chat template: the model's own `chat_template.jinja` (DSML tool calls, thinking modes, effort) through our Jinja engine | S | `src/text/jinja.cpp`, `src/text/chat_registry.cpp:19-53` | 1 |
| DSML tool-call + reasoning parser | N | `src/text/chat/parser_glm47.cpp`, `parser_qwen3.cpp` as models | 3 |
| Model registry / `ChatTemplate` enum entry, effort aliases | S | `chat_formats.hpp:21`, `chat_registry.cpp` | 1 |

### 4.10 Tools, tests, graphs

| Op | Verdict | Work | Days |
|---|---|---|---|
| Host references for each new op (mHC, compressor, indexer, attention D=512, route, engram, grouped o) + gates, using Larry-DS ggml graphs and `tools/v41/ds41_golden.py` as oracles (MIT) | N | Xenithium style: every kernel has a `*_ref` | 10 |
| Step graphs / record-ahead for the new key set; prefill chunk pipeline | S | `model.cpp:2177-2300` | 5 (inside Model rewrite) |
| `xenithium-probe ds41`, `xenithium-bake ds41` (section 7) | N | | in 7 |

---------------------------------------------------------------------------------------------------

## 5. Effort summary

| Block | Days |
|---|---|
| 4.1 skeleton, config, budget, dtype | 8.5 |
| 4.2 weights in, dense, grouped o, head | 12 |
| 4.3 mHC | 10 |
| 4.4 attention + compressor + indexer + pages | 64 (attention core 14, prefill 10, indexer 15, compressor 6, q/kv 8, pages 8, o 3) |
| 4.5 MoE (M1: int4 g128) | 18 |
| 4.6 Engram | 10 |
| 4.7 6-card wire, split, padding | 15 |
| 4.9 text | 7 |
| 4.10 references and gates | 10 |
| Converter (section 7) | 8 |
| **M1 total (correct greedy decode, 6 cards, int4 g128 + host cold experts, bf16 dense, no drafting, up to ~64K context, no vision)** | **about 160 engineer-days serial** |

The itemised sum is the upper end of the 110-160 range; overlap (shared test rigs, shared kernels such as the compress/score pair) and the swarm's parallel tracks bring the calendar to roughly **8-10 weeks with 3-4 parallel workers** and 1-2 weeks of GPU windows spread inside it. The honest range for M1 serial effort is 110-160 days. It is not the 2-3 weeks from c219, and it is not clearly better than what the live Larry-DS engine already does (75 tok/s one user).

Later milestones (serial days): M2 long context + 8 slots + NVFP4 KV + prefix cache (about 25), M3 sub-3-bit tiers so all experts fit in VRAM (about 35 incl. converter), M4 drafting (about 40), vision (about 15).

Longest poles (do these first, in parallel): (1) attention core D=512, (2) 6-card wire + head split, (3) indexer 32 heads / 1M rows / candidates, (4) mHC fused launch.

---------------------------------------------------------------------------------------------------

## 6. Task 2: a DeepSeek that fits 6 cards

Facts (from the safetensors headers, streamed; nothing else read):

| Part | Size |
|---|---|
| routed experts (40 layers x 384 x 3 x 2304 x 5120) | 543.6 G params; source 271.8 GB codes + 17.0 GB scales = **288.8 GB** |
| MTP experts (3 x 128) | 13.6 G params, 7.2 GB |
| attention (FP8) | 5.1 G params, 5.15 GB |
| shared experts | 1.4 G params |
| embed + head (bf16) | 1.3 + 1.3 GB (embed stays on host) |
| other dense | ~0.1 G |
| engram tables (not in src-1017) | 2 x ~98 GB fp8 + scales (95 GiB each) |
| vision | 0.97 GB |

Cards: 6 x 31.85 GiB = 191.1 GiB = **205.2 GB**; less reserve (0.75 GiB each, `DeployParams::reserve_gib` `arch.hpp:68`) about 200.4 GB usable.

| Plan | Experts | dense | KV (8 x 1M) | Left for experts | Experts fit? |
|---|---|---|---|---|---|
| int4 g128 (fp16 scale, 4.125 bpw) | 280.3 GB | int8 7.3 GB | NVFP4 ~7 GB | ~186 GB | 66 % hot, 34 % (95 GB) in host RAM |
| same | 280.3 GB | bf16 14.6 GB | bf16 25.6 GB | ~160 GB | 57 % hot, 43 % (120 GB) host |
| lossless native FP4 (4.25 bpw) | 288.8 GB | | | | 55-64 % hot |
| 3.0 bpw | 203.8 GB | | | ~160-186 | does not fit all hot (needs 5-20 % host) |
| 2.5 bpw (e.g. mixed 2-bit / 3-bit) | 169.9 GB | | | ~160-186 | **fits all hot** only with the compact KV |
| GSQ 2.25 bpw (the live pack: 42.8 % ternary, 39.2 % Q2_0, 18 % Q3_K) | 152.9 GB | | | | fits all hot with 30 GB to spare |
| 9 cards at int4 g128 | | | | 9 x 31.85 | fits |

What this means:
- Our int4 g128 with all experts in VRAM needs 9 cards (owner's number holds: 280 GB / 31.85 GiB).
- **Fastest route to a working engine (M1):** keep our int4 g128 blob and the existing hot/cold expert store. About 35-45 % of experts live in pinned host RAM. A decode token touches 40 layers x 6 experts x 18.3 MB = 4.4 GB of experts; if 35-45 % are cold and read in place over PCIe, that is 1.5-2.0 GB per token over six links (250-330 MB per card), an extra 7-12 ms per token at 25-40 GB/s per card (my estimate; not measured on this box). Rank-based hot placement should do better than the uniform case (the store supports it, `ExpertStoreOptions::rank`), but the hit rate on DeepSeek routing is unmeasured. So M1 is a correctness vehicle, not a speed win: expect tens of tokens per second, not 75.
- **The format that makes 6 cards fast (M3):** a mixed tier of about 2.5 bpw. We have a 2-bit dense kind (`pack.hpp:223-231`), no 2-bit/3-bit MoE kernels, and no 3-bit anything. The GSQ pack already exists (162 GiB, uncensored, per-expert tier map `V41-GSQ-1017.gguf.experts.json`), so the fastest way to a sub-3-bit blob without re-quantising is to convert FROM the GSQ GGUF: its Q2_0 / Q3_K / PTQ1_0 (ternary fits 2 bits) map onto a 2-bit and a 3-bit expert blob with per-group scales. That needs a GGUF reader (none in our tree: `grep -ril gguf src include tools` is empty; Larry-DS has one under MIT) and a ggml-format decoder per type.
- Quality caveat for converting the FP4 release to int4 g128: FP4 (e2m1 grid) -> uniform int4 is a second rounding. Options in 4.5: native FP4 tile (lossless, +3 % bytes, 5 days) or int4 g128 with Hadamard rotation + MSE scale search (`DenseSpec::w4_rot`, `w4_mse`, `arch.hpp:146-149`), which the Qwen4 bake already does for dense matrices; for experts, `tools/bake/experts.cpp`. Decide with a KL test on layers 0-1 (disk-cheap: 1-2 layers = 7-14 GB int4).

---------------------------------------------------------------------------------------------------

## 7. Task 3: weights in a format our engine can read (converter plan)

New tool `xenithium-bake ds41` (`tools/bake/`, same flow as `rtn`, `assemble`, `pack-native`, `mtp`; Qwen4's Python recipe is under `~/models-qwen4/quants/tools` as the cookbook). Streams one tensor at a time from the safetensors, never the whole 287 GB.

Source -> engine map (all names from the index):

| DeepSeek tensor(s) | Engine form | Notes |
|---|---|---|
| `embed.weight` BF16 | raw bf16, host-pinned (`Split::host`) | as Qwen |
| `head.weight` BF16 | bf16 or int8, vocab rows split over cards | pad 129,280 to 6 x 16 |
| `layers.N.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.weight/.scale` FP8 + E8M0 32x32 | dequant to bf16 (M1) or int8 per row (later); `wo_a` kept as 8 groups | new loader kind |
| `attn.{q_norm,kv_norm}`, `attn_norm`, `ffn_norm`, `attn_sink` | raw | |
| `attn.compressor.{wkv,wgate,norm}`, `indexer.{wk,k_norm,wq_b,weights_proj}` | bf16 / dequantised bf16 | source layers only |
| `hc_{attn,ffn}_{fn,base,scale}` F32 | f32 or bf16, replicated | 24 x 20480 per site |
| `ffn.gate.{weight,bias,bias_vl}` | bf16 router, f32 biases | |
| `ffn.shared_experts.w{1,2,3}` FP8 | bf16 / int8 | |
| `ffn.experts.E.w{1,3}.weight` I8 FP4 [2304, 2560] + E8M0 [2304,160]; `w2` [5120,1152] + [5120,72] | M1: dequant exactly to float, re-quantise int4 g128 sym (RTN with the rotation + MSE options), pack into our blob (gate|up s4 order + down nibble order, fp16 scales, 4 KiB stride; `experts.cpp:60`) per card TP slice (`moe_split_tp`) as `experts-LNN.s4.tp6` | 7.0 GB per layer in int4; 1-2 layers = 7-14 GB, inside the 40 GB phase budget |
| `layers.{1,14}.engram.embed.{weight,scale}` | **not in src-1017**: link `gsq1017/engram-layers.N/engram-LN.safetensors` (no copy) | row reader, fp8 + E8M0 per 32 |
| `layers.{1,14}.engram.{q_weight,k_weight,wkv.*}` | **not in src-1017**: from the GSQ GGUF (`engram_q_norm` F32, `engram_k_norm` F32, `engram_kv` F16 [6144, 25600]) | small; needs one GGUF read or a Larry-DS dump |
| engram hash metadata (token_map, primes, multipliers, pad id) | arch metadata blob | in GGUF keys `deepseek41.engram.*` (Larry-DS `ds41_geometry.hpp:270-287`); a DeepSeek config alone is not enough |
| `mtp.N.*` | M4 | `main_proj` FP8 [5120,15360], experts 128 per layer |
| `vision.*`, `aligner.*`, `image_*` | later | |
| tokenizer.json, chat_template.jinja | copied | |

Engine output: a model directory with `config.json`, converted dense tensors (safetensors written by the bake, as Qwen4's `dense-assemble`), `native/experts-LNN.s4.tp6` blobs, `engram/` links, `tokenizer`. `check-layout` and `synth` (existing bake commands, `tools/bake/main.cpp:76-95`) get DeepSeek shapes.

Gate for the converter (1-2 layers only, this phase's disk allowance): layer 0 and layer 2 (a compressor + indexer layer): dequant FP4 -> float must equal the reference exactly (bf16 representable); int4 requant KL vs the float expert on random activations.

The task link `mrfakename/DeepSeek-V4.1-Flash-1017-GGUF` (a small q4) was not fetched (no downloads in this phase). If it is a standard ggml-quant GGUF it needs the same GGUF reader; it does not remove any of the engine work.

---------------------------------------------------------------------------------------------------

## 8. Licences and credit

- Xenithium: Apache-2.0, Copyright 2026 Niluthon (`NOTICE`, `LICENSE` in the worktree); our modifications are credited in `NOTICE`/`CHANGES.md`. Wording for anything public: "our port / patches on Xenithium", never "our own engine".
- Larry-DS / Strata (`ds-combined-1203/src`, `~/larry-ds`): MIT, "Copyright (c) 2026 Niko1221 and the Strata contributors". Reading for reference: fine. Copying code needs the MIT notice kept and a credit line; the GPU code is ggml/CUDA/SYCL-ggml graphs and does not port as text, so expect to use it as an oracle, not as source. Its `v41_gguf_meta.py` says it follows DwarfStar / ds4.c (MIT, The ds4.c authors) and DeepSeek's MIT `engram.py` / `model.py`: keep those credits if any logic is carried over.
- DeepSeek-V4.1-Flash-1017 weights: MIT (`~/models-deepseek/src-1017/LICENSE`, Copyright 2023 DeepSeek). DFly2 drafter `dfly2-dsv41`: Apache-2.0 (its README). The uncensoring patch (`huihui-patch`) has its own terms; I did not open it.
- Sergio's xe-serve: not found on octo (`ls ~/*xe-serve*` empty); its licence is unknown, so read-only if ever found; nothing was copied.
- No code was copied from anywhere in this phase.

## 9. Rules check (this phase)

- No GPU/Level Zero/SYCL device was opened; nothing was run that could (only `ls`, `cat`, `grep`, a python header reader on octo, and `git worktree add` + `tar` of sources). The python header reads ran under `nice -n 19` (and `taskset` on the one that scanned all 46 shard headers) and read only safetensors headers (8 bytes + JSON) and two engram headers.
- Production engines, build dirs, serve scripts, lroute, DeepSeek/Qwen services: untouched. `PROD/*` was only read (`PATCHES.txt`, grep of `serve-xenithium.sh`; no keys printed, no ps output).
- No downloads. Disk written on octo: the new worktree (source only, ~15 MB) and this doc's mirror under `docs/ds41/`. Nothing was committed (the worktree has untracked docs).
- No secrets were read or printed; `~/octoserver-login.txt` was not read.

## 10. Open questions for the owner / next steps

1. Attention split on 6 cards (4.7): TP4 attention + TP6 MoE, or something else? Needs a short design spike before kernels (2-3 days, no GPU).
2. M1 weight choice: lossless native FP4 (+5 days, 289 GB, 55-64 % hot) vs int4 g128 requant (zero kernel work, a small quality risk, 280 GB). Suggest int4 g128 first, KL-checked on layers 0 and 2 (can be done now with 1-2 layers and CPU only).
3. Engram small tensors and hash metadata live only in the GSQ GGUF (shards 47/48 are missing). A converter run needs a minimal GGUF read; decide: write a reader (2 days) or dump with Larry-DS's python.
4. Is it worth it? The live engine does ~75 tok/s for one user on 6 cards. M1 will be slower (host-cold experts); the payoff only appears at M3 (all-VRAM sub-3-bit tiers + our drafting + graphs). The c219 advice to improve Larry-DS first still stands as the lower-risk way to the same speed; this port is the long play.
