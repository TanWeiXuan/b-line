# c220 DESIGN: DeepSeek-V4.1-Flash-1017 in OUR port on Xenithium (Niluthon, Apache-2.0)

4 Dec 2026. Design only. Built from SPEC.md, REUSE.md, FIT.md in this folder (read them for citations). No GPU, no download, no production file touched.
Worktree: `~/octoserver-tests/xenithium-upgrades/xen-ds41`, branch `xen-ds41-m1` (from 15db9e8 = prefill-r1-1204, contains live 8aa68ea).
Credit: "our port on Xenithium (Niluthon, Apache-2.0)". Larry-DS/Strata is MIT (Niko1221 and the Strata contributors): oracle for tests; any copied code needs the MIT notice in the file plus a credit line. DeepSeek reference code is MIT. Sergio's xe-serve: not on disk, nothing used.

## 0. Decisions (made, so nobody waits)

| # | Decision | Why | Revisit when |
|---|---|---|---|
| D1 | New arch id `deepseek41`, model_type `deepseek_v41`, directory `src/arch/deepseek41/`, copied in shape from `qwen38` (runtime) and `flint` (sinks, window ring, sigmoid-style router) | one module + one registry line is how Qwen4 was added | never |
| D2 | Attention TP4 on cards 0-3 (16 heads, 2 o-groups per card); MoE TP6 over all 6 cards (inter 2304 / 6 = 384 = 3 groups of 128); cards 4-5 get the attention result by a small broadcast | 64 heads and 8 o-groups do not divide by 6; replicating attention costs +23.5 GiB (FIT) | M3, measure against "wq_b/wo_b rows over 6, core replicated" |
| D3 | KV: one KV head, so TP replicates it. M1-M3: replicate on the 4 attention cards (small up to 64K). M4: token-split over the 4 cards (`KvShard::tokens` idea) | 8 x 1M = 7.0 GiB at NVFP4, but replicating x4 costs 28 GiB | M4 |
| D4 | Weight format v1 ("ds41-w4"): experts int4 g128 sym (our existing `X4` tile, exact layout of Qwen4 `experts-L*.safetensors`) re-rounded from FP4; hot set on cards by rank, cold in pinned host RAM. Dense trunk BF16 (FP8 x E8M0 dequantised exactly, wo_a too) | zero new expert kernels; BF16 trunk removes dense-quant noise from correctness gates | M3 gate passes, then M5 |
| D5 | Weight format v2 ("ds41-mx", optional, +5 d): lossless MXFP4 tile `XF4` (same 4 KiB tile, 16-entry e2m1 LUT, E8M0 byte per 32 k) | int4 re-round costs 7% weight error (measured); XF4 costs about 3% more bytes | after M3 |
| D6 | Weight format v3 ("ds41-tier", the one that fits all-on-cards): per-expert tier byte per layer, tiers `X4` / `X3` (Q3_K class) / `X2` (Q2_0 class), assignment copied from the calibrated GSQ `experts.json` tier map and rank.bin (B1, no recalibration). Average about 2.4-2.5 bpw (ceiling 2.5-2.6 with MTP on cards) | uniform 3 bpw (198 GiB) cannot fit; GSQ is 2.42 bpw / 153 GiB | M5 |
| D7 | Engram tables stay where they are (`gsq1017-huihui/engram-layers.{1,14}`, 2 x 95 GiB), referenced by `engram.json`, never copied; read through `RowReader` | 196 GB copy gains nothing | M4 |
| D8 | Engram small tensors (wkv, q_weight, k_weight; shards 47-48 missing) come from the GSQ GGUF via a minimal GGUF reader (python in the converter, C++ later only if needed) | only source on disk; no download allowed | owner OK needed only if the F16 round trip is not exact |
| D9 | M1 = bring-up, not speed. No speed number is promised. Today's engine is 75 tok/s one user | cold experts over PCIe move 2.3-3.2x more bytes than GSQ | M5 |

## 1. Module design

### 1.1 Files to add (all new, under the worktree)

```
include/xenithium/arch/deepseek41/
  config.hpp        Config struct + parse + invariants (section 1.2)
  names.hpp         tensor-name builders and the expected-tensor list per layer role
  roles.hpp         per-layer role table (compress ratio, kv source, index source, engram, candidate source)
  ref.hpp           host reference ops (all "*_ref"): hc_mix, sinkhorn, hc_pre/post, rope, compressor, indexer, candidates, attn, route, moe, engram_hash
  layout.hpp        KV/state byte math (budget), expert blob layout (XF4/X4 geometry)
  model.hpp         runtime class (M2+; stub in M1)
src/arch/deepseek41/
  arch.cpp          Arch interface: id/describe/classify/validate/budget/dense_plan + entry()
  config.cpp        parse + invariants
  ref_hc.cpp ref_attn.cpp ref_moe.cpp ref_engram.cpp   host references (M1)
  model.cpp prefill.cpp step_model.cpp head.cpp experts.cpp engram.cpp   runtime (M2-M4)
src/kernels/deepseek41/   (M2+)  hc_mix.cpp attn_d512.cpp compressor.cpp indexer.cpp candidates.cpp route.cpp wo_a_grouped.cpp xf4_tile.cpp
tools/probe/ds41.cpp        `xenithium-probe ds41` (reads config + headers, prints plan; host only)
tools/bake/ds41/            C++ bake stage (later; the Python converter is the M1 tool)
tools/ds41/                 Python converter, size tool, tests (Part A)
tests/host/ds41_*.cpp       host unit tests (Part B)
docs/ds41/                  SPEC.md REUSE.md FIT.md DESIGN.md FORMAT.md
```
One-line edits to existing files (owned by Part B only): `src/model/registry.cpp` (add entry, like lines 52-60), `src/serve/registry.cpp` (M2), `include/xenithium/model/dtype.hpp` (+`f8_e8m0`), `CMakeLists` test target. Nothing else existing is modified.

### 1.2 Config struct (parsed from `text_config`, checked lookups, fail loudly on any unknown value)
hidden 5120, layers 40, vocab 129280, heads 64, head_dim 512, rope_dim 64, q_lora 1280, o_groups 8, o_lora 1024, window 128, index_heads 32, index_dim 128, index_topk 512, candidate_blocks 2048 x 8 (layer 20 source), n_routed 384, topk 6, n_shared 1, moe_inter 2304, routed_scale 1.5, scoring sqrtsoftplus, swiglu_limit 10, hc_mult 4, sinkhorn_iters 20, hc_eps, norm_eps 1e-20, mtp_layers 3, engram layers {1,14} (orders 2-4, 8 heads, 256 dims, table sizes 384006168 / 384016682), per-layer `compress_ratios[40]` (0,0,2 x18,1 x20), rope theta 10000 (layers 0,1, MTP, no YaRN) vs 160000 + YaRN (layers 2-39).
Invariants checked in `validate`: ratios legal {0,1,2}; kv-source layers exactly {2,8,14,20}; index-source layers exactly {2,8,14,20,24,28,32,36}; no dense-FFN layer, no hash-routed layer; heads % 4 == 0 (TP4), o_groups % 4 == 0; inter % (6 x 128) == 0 (TP6); every expected tensor present with right shape/dtype in the safetensors index (engram shards excepted, reported as "external").

### 1.3 Per-op mapping (A reuse, S reuse with new shapes, N new). Days from REUSE.md.

| Op | Verdict | Xenithium piece it starts from | New work |
|---|---|---|---|
| Embedding gather, final norm | A/S | `head.hpp embed_gather`, `rmsnorm.cpp` | eps 1e-20 rounding points |
| LM head + pick | S | `head.cpp` | rows padded to 6 x 16 multiple; 6-card pick wire |
| 4-stream state, double buffer, launch skeleton | S | `hc.hpp HcState`, `hc_fused.cpp` | hidden 5120 |
| mHC math (flat RMS 20480, GEMV 24 x 20480, sigmoid pre/post, 4x4 Sinkhorn x20, hc_pre, hc_post, pre-mix handed to next consumer, final collapse reuses last FFN pre-mix) | N (8 d) | skeleton only; **no Sinkhorn anywhere in our tree** | all math; host ref first |
| q path wq_a -> norm -> wq_b (no per-head norm) -> interleaved rope 64, inverse rope on output | S/N (5 d) | `qsa.cpp` prep, YaRN table `qsa_ref.cpp` | D 512, 64 heads, interleaved pairs, two thetas, attention factor (parity-test it) |
| kv path wkv -> norm -> rope, K = V, ring of 128 | S (3 d) | flint window ring `gqa.cpp:70` | 512 wide, K stored once |
| Sink (learned per-head term in denominator only) | S | flint sinks `gqa.cpp:548-580` | |
| Compressor ratio 2 (gated pooling of 2) and ratio 1 (project + norm), kv-source layers 2/8/14/20 | N (6 d) | none | decode + rows kernels, running state |
| Indexer 32 heads x 128, relu score, top-512, 8 index layers sharing | S/N (6+3 d) | `qsa_select` radix top-k, score kernels | 1M rows, per-token head weights |
| Candidate blocks (layer 20: 2048 blocks of 8; later indexers masked to them) | N (4 d) | none | block max + second stage |
| Attention core D=512, 64 heads (16/card), K=V, window + selected rows | N (14 d, biggest risk) + prefill (10 d) | DPAS walk structure `qsa.cpp:669-681` | new register/SLM budget |
| wo_a grouped (8 x 4096 -> 1024, block-diagonal) + wo_b + sum | N (4 d) | `dense_gemm_m4` per group | wo_a dequantised to bf16 |
| Router: bf16 GEMM 384 x 5120, sqrtsoftplus + bias select, unbiased weights, normalise over 6, x1.5 | S/N (3.5 d) | `moe.cpp` route, flint sigmoid | fp32 compare, lowest-id tie rule |
| Routed experts gate_up/down, swiglu clamp 10 | S (5 d) | `moe.cpp`, `moe_rows*.cpp` | hidden 5120 / inter 2304, TP6 slices of 384, clamp in epilogue |
| Shared expert (2304, no gate) | S (1 d) | `shared_gu/shared_down` | drop sigmoid |
| Expert store: hot VRAM / cold pinned host, rank order | S (4 d) | `expert_store.hpp` | 6 cards, rank.bin from live pack |
| Engram (layers 1, 14): hash, 24 row reads, gate, add to 4 streams, no conv | N+S (10 d) | `PleTable`, `RowReader`, `ple.cpp` gate | new hash, 264 B rows (e4m3 x256 + E8M0 x8), q*k plain product |
| 6-card wire (sum, pick, logprob) | N (10 d) | `wire.hpp` pair/quad | `kMaxCards`/`kWireCardsMax` 4 -> 6, 3 pairs + 3-way exchange, `cards_for`, `moe_decode` card check |
| MTP / DSpark block drafter (3 layers, 128 experts, Markov + confidence head) | N (15-20 d) | `mtp.cpp`, verify/accept machinery | M6 |
| Tokenizer + chat template + DSML tool parser | S/N (7 d) | flint split path, Jinja, `parser_glm47.cpp` | third pre-tokenizer split differs |

### 1.4 TP layout over 6 cards (D2)
- Cards 0-3: attention. q heads 16 each; wq_b rows 32768/4; wo_a groups 2 each; wo_b cols split, sum over the 4 cards (`pair_reduce`-style, 4-way exists). Shared expert and indexer ride on these 4.
- All 6 cards: MoE TP6, every expert sliced 384 of 2304 on every card; combine = 6-card sum. Router replicated (0.4 MB).
- HC state: 4 x 5120 per row replicated on all 6 (small). hc_fn (2 MB per site) replicated.
- Handoff attention -> MoE: result row (5120 bf16) from the 4-card sum is broadcast to cards 4-5 (through the new 6-wire). Cost to be measured; PCIe topology of cards 4-5 unknown.
- LM head: vocab padded to 129,280 + pad (multiple of 96), split by rows over 6, pick merge over the 6-wire.
- Dense trunk memory: attention 4.7 GiB / 4 cards; MoE-side dense (shared 1.3, gates, hc, head) split or replicated per card; see FIT section 3.2 (25-28 GiB total with MTP).

### 1.5 KV layout
Pools per sequence: (a) raw ring 128 x 512 per layer x 40 (about 5 MB, bf16); (b) compressed rows shared by source: layers 2, 8, 14 hold 1 row per 2 tokens, layer 20 holds 1 per token (= 2.5 rows/token total x 512 dims); (c) indexer keys 2.5 rows/token x 128 dims; (d) compressor running state. Later layers read the source layer's pool (sharing by source, not per layer; Larry-DS reserves about 8x more because it allocates per layer; prove sharing with the golden run). 64-token pages through `KvPages`; page content is new, the class is reused. bf16 in M1-M3 (3.2 KB/token, 3.2 GB per 1M chat), NVFP4 rows from M4 (0.874 GiB per 1M chat, 7.0 GiB for 8).

### 1.6 MoE expert placement
Blob = one expert (gate, up, down) contiguous, 4 KiB stride, as today. v1 blob 18.25 MB (X4). Per layer 384 blobs; `rank.bin` (from the live pack, `~/models-deepseek/gsq1017/rank.bin`) orders hot-first; hot experts per card slice live in VRAM until the byte budget (about 93 GiB room with KV on cards, about 130 GiB with KV in host RAM) is used, rest pinned host, read in place over PCIe on a miss. Per-layer tier byte table (D6) added in v3; all tiers keep "one blob, stride 4 KiB". MTP experts (3 x 128) use the same store, pinned in host in M1.

The expert pool carries an in-place switch, `forbid_in_place` (environment variable `DS41_FORBID_IN_PLACE`), part of our port / patches on Xenithium (Apache-2.0): it decides whether the compute kernels may read a cold expert's weights straight from the pinned host-RAM pool on a cache miss. The library default is OFF — with the option absent or 0, a miss that cannot free a slot is still served in place and counted in `in_place`, exactly as before — while all three deepseek41-flash presets turn it ON (`DS41_FORBID_IN_PLACE=1`), because the first card windows must not let the kernels read host RAM in place. With the switch ON, a miss for which no slot can be freed is never served in place: the pool raises the typed error `InPlaceForbidden`, whose message names the layer, the expert and the number of free slots, and the runner turns it into exit code 4, stating that no card work was done. No counter is renamed, removed or repurposed — hits, misses, evictions, `in_place` and `fetched_bytes` keep their names and meanings, and with the switch ON `in_place` simply stays 0 because the call throws before it is counted. The host tests prove the algorithm — the error fires exactly where `in_place` used to be counted, and with enough free slots nothing is raised — not the card; on-card behaviour is not proven.

### 1.7 MTP
Not in M1-M5. M6: DSpark block drafter on target layers 37-39 (block 5, own 128-expert MoE top-3, Markov head, confidence head), reuse verify/accept; DFly2 drafter (`dfly2-dsv41`) is a later alternative. Converter writes `runtime/dspark/` from M1 (Part A) so the format is frozen early.

## 2. Weight format and converter

Output directory layout ("ds41-w4", mirrors Qwen4 bake):
```
config.json  tokenizer files  manifest.json  SHA256SUMS
experts-LNN.safetensors      qweight I32 / qzeros I32 / scales F16, scheme "w4g128-sym-rtn" (gate=w1, up=w3, down=w2)
trunk-NN.safetensors         attention, shared expert, router, hc_*, indexer, compressor, norms, head: BF16/F32, scheme "trunk-bf16"
engram.json                  token map, 24 primes/layer, multipliers, table file refs (in place), row format fp8e4m3x256+e8m0x8
engram-small.safetensors     wkv, q_weight, k_weight from GSQ GGUF (F16->BF16)
runtime/dspark-NN.safetensors  mtp.0..2
native/experts-LNN.s4.tp6    prepacked per-card blobs (M3, after loader proven)
```
Converter = `tools/ds41/convert.py` (numpy only; torch never imported, as the pilot; `ds41_pilot.py` is the seed). Rules: streaming per-expert pread (~13 MB), never a whole shard; layer-level resume file; nice 19, taskset 49-63,113-127, at most 12-16 processes; output to a new dir; refuse if free disk < 2x output; per-tensor + per-file SHA-256; dequant exact FP8 x E8M0 and e2m1 x E8M0 (low nibble first) with a torch-free table; self-verify by dequant-and-compare of 8 random experts per layer. Size tool `tools/ds41/size.py` prints bytes per format/tier/card-count (replaces `budget.py`/`fit_calc.py`, same numbers).
Full run estimate (not this phase): about 277 GiB, about 1 h. This phase: 1-2 layers, at most 16 GB of the 40 GB allowed.

## 3. Milestones with exact gates

| M | Scope | Gate (all must pass) | GPU? |
|---|---|---|---|
| **M1** host only (this phase's next step) | Part A: converter (layers 0-1, optionally 20 + 1 MTP layer) + size tool + verify. Part B: `deepseek41` arch registered, config parse + invariants, `classify/validate/budget/dense_plan` against the real safetensors index, host `*_ref` for mHC/Sinkhorn, rope (both thetas), compressor ratio 1 and 2, indexer+top-k+candidates, attention D=512 with window + sink + K=V, router, MoE with clamp, engram hash. | (1) `xenithium-probe ds41` on `src-1017` lists 40 layers, roles table equals SPEC 1.1, and reports shards 47-48 as external, exit 0. (2) Unit tests: config rejects 8 mutated configs (ratio 3, wrong kv-source set, heads not %4, ...). (3) Converter on layers 0,1 reproduces pilot output bit-exact (SHA-256 equal to `~/models-ds41-pilot/w4g128` layer 0) and the engine-side header audit (shape/dtype/scheme) passes; dequant error within 1.01 x the FIT table (0.0705). (4) FP8/FP4 dequant matches torch `float8_e4m3fn`/`float8_e8m0fnu`/`float4_e2m1fn_x2` on real bytes of layer 0 (torch used only inside the test, CPU, hidden devices; if torch is absent, vs the reference `kernel.py` math in `ref/`). (5) Each `*_ref` matches the DeepSeek reference (`ref/model.py`, `kernel.py`, `engram.py`) run on CPU on small random inputs: max abs err 0 for integer/routing outputs (top-6 set identical, top-512 set identical, hash ids identical), cosine > 0.99999 and rel err < 1e-3 for float outputs; Sinkhorn rows/cols sum to 1 within 1e-5. (6) Clean build with at most 16 jobs; all tests under 5 min; `git status` shows only the new files + the 4 one-line edits. | no |
| **M2** 1-card smoke, 2-layer truncated model (layers 0 and 2 + head) | runtime skeleton, kernels hc_mix, attn_d512 (decode), router, moe on 1 card (all experts cold in host), loader for FP8/BF16 trunk | needs a GPU window and the owner's OK after the PCIe SERR cause is known. Layer outputs vs host refs: cosine > 0.9999, top-6 agreement 100% over 256 random rows; 100 steps no hang, no reset | yes, **not this phase** |
| **M3** full 40 layers, 6 cards, v1 weights, up to 64K context, text only | 6-card wire, TP4/TP6 layout, compressor, indexer, candidates, prefill, Engram, tokenizer + template | greedy: first 256 tokens identical to Larry-DS golden (`ds41_golden.py`) on 10 prompts, or first divergence at a logit near-tie (top-2 gap < 0.05) documented; per-layer cosine > 0.999 and routing agreement > 99%; no card error over 2 h soak | yes |
| **M4** long context + slots | token-split NVFP4 KV, 8 slots, 1M context, prefix cache, fp4 round-trip parity, Engram prefetch | 8 chats x 1M fit with logs showing free VRAM; needle-in-haystack at 1M pass on 8/8; KV bytes equal `layout.hpp` budget (0.874 GiB per 1M chat) within 5%; M3 greedy match still holds | yes |
| **M5** fit on cards | `XF4` (optional) then X3/X2 tiers from the GSQ tier map, per-expert tier byte, T4 hot set by rank | all experts in VRAM+host policy per D6; mean expert bytes per token <= 0.61 GiB; quality: KL vs v1 on 200 chat prompts <= Larry-DS GSQ pack's own KL vs FP4; tokens/s measured and reported plainly (no target set before measurement) | yes |
| **M6** drafting + final | DSpark/MTP drafter, tools (DSML parser), uncensored patch applied (huihui) | **Final gate**: greedy text match vs Larry-DS on the 10-prompt set (token-for-token or documented near-tie divergences), 8 x 1M concurrent test, uncensored probe set refusal rate equal to Larry-DS, tool-call round trip 20/20, 2 h soak with no PCIe SERR; speed reported vs 75 tok/s | yes |

Order of long poles (start in parallel at M2): attention D=512 kernel, 6-card wire, indexer 1M, mHC fused launch.
Effort carried from REUSE.md: about 110-160 engineer-days serial to M3, calendar 8-10 weeks with 3-4 workers plus 1-2 weeks of GPU windows; M4 about 25, M5 about 35, M6 about 40 more.

## 4. Risks
1. Attention D=512, K=V, 64 heads: register/SLM budget on Xe2 may force a split design (14-24 d, highest).
2. 6-card topology unmeasured (cards 4-5 may sit behind other switches; host-bounced transfers would break the handoff in D2). The SERR resets are unexplained; every GPU step waits for that.
3. M1 speed is likely below today's 75 tok/s (cold experts, 2.3-3.2x the bytes of GSQ). Parity needs M5 tiers. We promise no number.
4. Engram small tensors only exist as F16 in the GGUF; an inexact round trip would need a download of two small ranges (owner OK).
5. Sharing KV by source is derived from `model.py`; Larry-DS allocates 8x more. If sharing is wrong the 8 x 1M budget breaks.
6. Router amplifies small errors (~14x per JigSawPT): int4 re-round or BF16-vs-FP8 trunk can flip top-6; gates use routing agreement, not cosine alone.
7. Licences: Larry-DS MIT needs notice + credit if code is copied; xe-serve licence unchecked, do not copy.
8. Octo RAM: Engram tables 190 GiB resident plus experts in host leave little room; NVMe reads are the fallback.
9. 1e-20 RMSNorm eps and interleaved/inverse rope are easy to get silently wrong; the host refs are written first for that reason.

## 5. Still unknown
- Dequant on real bytes (nibble order low-first is from Larry's notes, not re-proved).
- YaRN attention factor (absent in model.py, listed in Larry's V4 note).
- Chunked-prefill semantics (the reference defines none).
- PCIe topology and the real speed floor of 6 cards; cold-expert PCIe cost (7-12 ms/token is an estimate).
- Hit curve for hot experts (one census point).
- Whether the engine loader accepts the converted tensors (header audit only until GPU).
- Value of the port versus improving Larry-DS (c219 advice still stands as the lower-risk route to the same speed).

## 6. M1 work split (no file collisions)

Contract between parts: `docs/ds41/FORMAT.md` (names, shapes, dtypes, scheme strings, directory layout in section 2). Part A owns and writes it first (day 1); Part B only reads it. Part B's expected-tensor list is checked against A's `tools/ds41/tensor_manifest.json` in a test that is added when both exist (A emits, B reads).

### Part A: converter + size tool (python, host)
Owns exactly:
- `tools/ds41/convert.py`, `tools/ds41/dequant.py` (FP8 e4m3, E8M0, e2m1 tables, exact), `tools/ds41/gguf_small.py` (minimal GGUF reader for engram small tensors), `tools/ds41/verify.py`, `tools/ds41/size.py`, `tools/ds41/tensor_manifest.json` (generated)
- `tools/ds41/tests/` (+ `tools/ds41/testdata/`)
- `docs/ds41/FORMAT.md`, `docs/ds41/CONVERTER.md`
- Output only to `~/models-ds41-m1/` on octo (new dir, at most 16 GB).
Deliverables: gates M1 (3) and (4); size tool reproducing FIT numbers (261.0 / 268.9 / 153.0 GiB, 191.1 GiB per 6 cards).

### Part B: arch module skeleton + config parse + host tests (C++)
Owns exactly:
- `include/xenithium/arch/deepseek41/*`, `src/arch/deepseek41/*` (M1 files: config, names, roles, layout, arch, ref_*)
- `tools/probe/ds41.cpp`
- `tests/host/ds41_*.cpp` and `tests/data/ds41/*` (small fixtures, random-input goldens generated by a script it owns: `tests/data/ds41/gen_golden.py`, which runs the reference `ref/model.py`/`kernel.py` on CPU)
- the only edits to existing files, all by B: `src/model/registry.cpp` (+1 entry), `include/xenithium/model/dtype.hpp` (+`f8_e8m0`, and a string case in `src/model/checkpoint.cpp`), CMake test/probe targets.
Deliverables: gates M1 (1), (2), (5), (6).
Neither part touches `src/serve/*`, `src/kernels/*`, other arch dirs, other worktrees, or any live build.
