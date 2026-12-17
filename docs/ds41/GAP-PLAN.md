# DeepSeek-V4.1-Flash gap plan (c360, 9 Dec 2026; copy of ~/claude-jobs/c360-ds-ready/GAP-PLAN.md)

Source ladder: `~/claude-jobs/c319-ds41/MODEL-SUPPORT.md` (15 rows) and STATUS.md section 4 (gap items 1-13). State below is after c360 (branch `ds41-ready`, 3 commits on `ds41-next` afd98cb). Estimates are working time of a local worker plus owner-side review, not calendar time; card times are the caps in `windows/ds-windows.sh`. "Host now" = can be done on omarchy/octo CPU today with no card. Everything is untested on a card except layers 0 and 2.

## The goal in one sentence
When the owner says go, one command (`bash windows/run.sh`) runs w3, m3a, m3b, m3c back to back with nobody waiting on code. That needs every row marked **BEFORE** below to be finished first; the rows marked LATER do not block those four windows.

## Row by row

| # | Ladder row | State now | Exact work left | Host now | Needs card | Estimate | Blocks which window |
|---|---|---|---|---|---|---|---|
| 1 | Checkpoint facts | done | none (role table `config.cpp:250`) | - | - | 0 | - |
| 2 | Arch module + registry | done on q4x; ported onto public main in a scratch tree (LANDING-NOTE.md) | landing job only | yes | no | see LANDING | - |
| 3 | Host oracle + goldens | layers 0,1,2,14,20,37,38,39 + 3 MTP stages (sub-2, 64 files) | goldens for layers 24, 28, 32, 36 (only 20 exists) and teacher-forced ids for 37-39: `tools/ds41_golden/ds41_layers.py` (torch CPU on the system python, never the NEO env), run under taskset 49-63,113-127 nice 19 | **yes** (compute 3-6 h, review 1 h) | no | 0.5 day | m3a gate quality (layers 21-39 compared); not a hard block: golden-full40 per-layer taps already exist, these add the two-level indexer rows |
| 4 | Loader + weight format | 292 GiB xf4 converted, 88/88 sha | (a) finish the byte comparison of ALL experts vs source (only 8 of 384 per layer were compared): `verify.py` full, CPU+disk, hours; (b) streaming loader of the 292 GiB into the pinned pool (2-layer test took 95 s = 20-30 min extrapolated): code + a one-layer timing | (a) yes, overnight CPU; (b) code yes, timing partial | (b) full timing at m3a | (a) 2 h attended + 8 h unattended, (b) 1 day | **BEFORE** m3a |
| 5 | Layer kernels | layers 0 and 2 ran; all kernels compile (AOT bmg) | nothing new except what window 3 re-checks (Fix A contraction, Fix B fp32 compressor) | - | **window 3** | w3 ~35-50 min card | w3 |
| 6 | MoE routing / expert store | host pool + LRU + hit counters; xf4 on card layers 0,2 | (a) SYCL expert fetch (pool -> card h2d into the hot cache slots, overlap with compute), (b) the switch that FORBIDS in-place host reads (`expert_pool.hpp:110` only counts), (c) route census replacing `hit = share^0.41` | (a) code yes, (b) yes + host test on `pipeline_mini.hpp`, (c) tool yes | (a),(c) at m3a | (a) 2 days, (b) 3 h, (c) 1 day (host tool, numbers at m3a) | **BEFORE** m3a (a, b) |
| 7 | KV cache | device ring/pools/index keys for kv source layers; per-stage KV host-tested | (a) chunked prefill on device (`forward.cpp:467`): SeqState already holds ring/pools/state, remove the guard + continuation indexing, prove bit identity with the existing host gate; (b) positions > 2047 (`max_ctx`) | yes (code), proof host (gate exists) + one card window | card proof in the window after M3 | (a) 1 day, (b) 1 day | LATER (M3 gate is ctx <= 2047, prompt p0 = 16 tokens) |
| 8 | Special state | Engram: host flow + device wiring DONE c360 (84 checks, icpx-compiled, real tables verified on octo); candidate indexer: wired c319, 31 checks, icpx-compiled | (a) cblk carry across stage borders (layer 20's 2048 x int32 = 8 KiB/token, needed when layers 32/36 sit after layer 20's stage: PP4 stage 2 -> 3): packet format + plan bytes + mini-model test; (b) tap names: golden taps `layers.L.engram/in0` vs our `in_h` (pre/post Engram) | yes both | card proof inside m3a/m3c | (a) 1 day, (b) 2 h | (a) **BEFORE** m3c; Engram + candidate indexer prove themselves inside m3a |
| 9 | Forward + parallel plan | 1 card x 2 layers; host pipeline 181 checks | (a) `tools/ds41_m3` whole-model runner: flags `--stages --tp --pci --model --golden --host-tsv --experts --ctx --slots --card-gib --forbid-in-place --prompt --tokens --out --dry-run --help`, heartbeat line every 15 s, exit codes 0/1/3/4/5 as m2, per-layer taps vs `golden-full40` (host x3 gates), greedy vs golden with margin, report tsv `m3-report.tsv`; plus the `-host` twin for `--dry-run`; (b) `SyclTransport` (d2h/h2d through pinned host) and `SyclStageModel` (embed on host, head on the last stage, token back to stage 0) | yes (code, host twin, icpx compile); runner `--dry-run` | proof at m3a (1 stage), m3b, m3c | (a) 2 days, (b) 3 days (m3a needs only the expert h2d part of Transport) | **BEFORE** m3a (a, Transport), **BEFORE** m3b (StageModel) |
| 10 | Serving adapter | skeleton c360: option checks, `--plan`, reasoning-state helper; `open()` lists what is missing | `Ds41Backend` as `core::StepModel` over the pipeline, `/health`, warm-up, DSML parser wired in the server (parser state from the prompt, empty-reply warning), tokenizer id check for DSML tags | yes (code); test against the stub engine | needs M3 first | 3-4 days after M3 | LATER (M7) |
| 11 | Drafter / MTP | none (config only) | MTP/DSpark forward for layers 40-42 (block 5, targets 37-39, 128 experts top-3), host gate vs the 3 MTP golden stages, then acceptance on a fixed prompt set; needs chunked prefill (row 7a) for verify rows | yes (host), card after row 7 | later window | 3-4 days | LATER |
| 12 | Presets | 3 presets + 31-check test (c360) | numbers get replaced by measured ones after M3a (hit rate, link speed); add 64K and 1M presets after chunked prefill | yes | measurements | 0.5 day | - |
| 13 | Installer | none | needs the owner's decision first (292 GiB: source, mirror, licence). Then pin the 88 sha256 + engram tables, `--plan` first step, resumable | after OWNER | no | 2 days after the decision | LATER |
| 14 | Quality bank | none; Larry-DS (the reference) is down | prompts + expected behaviour from the chat/tool/uncensored sets, needles at 64K then 1M, KL against stored logits (no live reference); full-context rule | bank files yes | runs need serving (row 10) | 2 days after row 10 | LATER |
| 15 | Card windows | w3 ready since 5 Dec; `ds-windows.sh` covers w3 + m3a/b/c (dry run clean) | (a) audit of the scripts by a second model (second-model) BEFORE the owner is asked; (b) pin `DS_M3_SHA` when the runner exists; (c) journal mirror + BERT copy at start (run.sh checks) | yes | the windows | (a) 3 h | all |

## BEFORE the card day (ORIGINAL order, superseded: the CPU-expert path comes first, see RE-PLAN at the end and LFLOW-QUEUE.md)
1. Audit + start nothing: second-model audit of `windows/ds-windows.sh`, `run.sh`, PLAN.md (3 h). Fix-first rounds happened for c357 and c359; plan for one.
2. Row 6b (in-place switch) 3 h; row 9a runner skeleton with `--dry-run` + host twin 1 day; icpx build of the runner on octo (CPU, new dir) 2 h.
3. Row 6a + 9b-Transport: SYCL expert fetch and h2d/d2h; host test with the emulation + icpx compile + AOT device-link; 2-3 days. Row 4b streaming loader code 0.5 day.
4. Row 9b-StageModel (2+ stages) 2 days; row 8a cblk carry 1 day (needed for the 4-card window only).
5. Rows 3 and 4a run unattended on octo CPU while 2-4 are coded.
6. Pin the m3 runner sha (`DS_M3_SHA`), re-run `bash windows/run.sh --dry-run`: every line must say `ok` (today the m3 lines say MISSING).
Total before the card day: about 6-9 working days of host work for one worker, less if rows 3/4a overlap. The card day itself (below) is what runs "in hours".

## The card day (all caps are hard stops; stop at the first guard trip)
| Step | Window | Cards | What it proves | Card time (cap) | Expected | Continue only if |
|---|---|---|---|---|---|---|
| 1 | w3 | 8b (L0 6) | Fix A + B, xf4 FFN ~1e-4, greedy >= 15/16, pL 1,724 tokens, card determinism; R4 per-op taps | R3 12 min + R4 5 min, cap 50 min | 7 jobs pass | exit 0 or 1 (numerics) with guards clean; exit 1 ends the chain unless `DS_CONT_NUM=1` |
| 2 | m3a | 8b | whole model, 1 card: layers 0-39 incl. Engram (1, 14) and candidate indexer (20-39) for the first time; loader time; real host->card MB/s; expert hit rate | load 20-30 min (unmeasured) + run ~15-20 min, cap 70 min | per-layer taps within host x3, greedy 8 tokens equal to golden or divergence at margin < 0.05, ~330 ms/token plan (link only) | exit 0 |
| 3 | m3b | 8b, 8f | 2 stages, hand-off bytes logged (40 KiB/token), same checks | cap 70 min (load repeats unless the page cache helps; or run `--stages 1,2,4` as one process, runner feature) | ~250 ms/token plan | exit 0 |
| 4 | m3c | 8b, 8f, 87, 83 | 4 stages, layer 20's cblk carried 2 -> 3 | cap 70 min | ~170 ms/token plan | exit 0 |
Total worst case about 4.5 h of card time plus 60 s gaps and checks; typical 3-3.5 h. Nothing is restored afterwards: DeepSeek stays HELD (PAUSE-DS + stub); cards 83/87/8b/8f go back to whoever had them (RELEASE.txt says so). The group-A lock `/tmp/octo-deepseek.lock` is taken for the whole chain.

## Facts and risks to read before starting
- Group A (L0 4-7 = 83 87 8b 8f) is where the proven card 8b lives; it is currently used by Qwen3.8 work (HANDOFF 8 Dec). `run.sh` waits for the units, the lock and the render nodes (3 clean checks, no timeout) and refuses to start while the group is held.
- RAM: 300 GiB available is demanded before m3 (pool 261 GiB for 1 card + Engram page cache); octo shows 434 GiB available today (many jobs; other jobs can eat it). Stop at < 40 GiB.
- Expected speed is link-bound 3-6 tok/s at one user. M3 proves correctness, not speed. The first real numbers (hit rate, MB/s) arrive at m3a and replace the plan's two assumptions.
- Open owner questions that gate later rows, not the card day: fq1-vs-fq0 parity gates (deep-layer fq1 vs fq0 drift rel-L2 43 at L39), the 292 GiB distribution path, whether DeepSeek-MTP or a DBlaze-DS drafter is worth the training.
- Not claimed anywhere: speed, quality parity with Larry-DS, 1M context, TP, MTP, serving.

## How many cards make DeepSeek usable (added 9 Dec; planner numbers, NOT measured on this model)
Source of the DeepSeek-side numbers: `ds41-pipe --plan --experts xf4 --tp 1 --card-gib 28.3 --ctx 2047 --slots 1` (tests/ds41_pipeline_build.sh plan). Two assumptions inside it are unmeasured: the sustained PCIe 4.0 x8 link is 10 GB/s (c210 measured the x8 width, not this copy rate) and hit rate = share^0.41 (one-point fit). Speed lines are LINK ONLY (no compute, no Engram row reads, no drafter): real speed will be lower. With a 7 GB/s link the 6-card line drops from 9.0 to 6.3 tok/s. The first card day (m3a) replaces both assumptions with numbers.

| Cards (one stage each) | Experts on cards (of 15,360) | Hit rate (assumed) | RAM-tier traffic per token over PCIe (all cards) | Pinned RAM pool | Estimated tok/s, 1 user (link only) | Aggregate, 8 users, pipe full |
|---|---|---|---|---|---|---|
| 1 | 636 (4 %) | 27 % | 3,289 MB | 261 GiB | 3.0 | 3.0 |
| 4 | 4,872 (32 %) | 61-63 % | 1,695 MB | 205 GiB | 5.9 | 22.9 |
| 6 | 7,700 (50 %) | 74-79 % | 1,115 MB | 168 GiB | 9.0 | 48.6 |
| 8 | 10,526 (69 %) | 84-86 % | 648 MB | 131 GiB | 15.4 | 110.8 |
| 12 (extrapolation, same tool) | most (stage 0: 87 %, last stage 100 %) | 95-100 % | 98 MB | small | 103 | 411 |

Reading: speed roughly doubles each time the resident share goes from a third to two thirds, because the link, not compute, sets the pace; the tail (last 3 % of experts) is what makes 12 cards 10 times faster than 8 in the table, so that row is a ceiling of the model, not a plan (12 cards also means every card incl. 44/48 and c-root cards with the reset history).

Old production for comparison (QUOTED, not re-measured; ~/HANDOFF.md 2 Dec 2026 09:05, "MEASURED (run-1202-decode)", octo ~/octoserver-tests/ds-7card-16slot-1201): Larry-DS on 6 cards, 1 user decode 65.8-67.7 tok/s (7 cards 63.4-64.4, kept at 6); 4 users x 64K / 256K about 20-21.7 tok/s per user, aggregate 82-87; 8 users x ~259K: 8.6 tok/s per user, aggregate 77 (HANDOFF 2 Dec 00:20, run-1201c); prefill ~2,570 tok/s single user at 259K. That is a different, much smaller quant (GSQ 1017 mixed Q3/Q2 GGUF with its own engine), not our 292 GiB xf4, so it is a bar for usefulness, not a like-for-like comparison.

What it means: at 4 cards our port is about 9 % of the old production speed at one user (5.9 vs ~66, link-only upper bound), at 6 cards about 14 %, at 8 cards about 23 %. "Usable" (a chat that feels responsive, say 10+ tok/s) starts at about 6 to 8 cards by this plan, and 6 cards is what production used. Even then the plan says nothing about prefill, which also goes through the RAM tier. Honest verdict: the xf4 port is for correctness and quality first (exact fp4, no repack error); for speed the lever is a smaller expert format on the cards (a 3-bit tier, which needs public-data calibration and an owner decision) or more cards, not tuning. Do not promise speed before m3a/m3b/m3c have measured the link and the hit rate.

## RE-PLAN 9 Dec (late): cold experts must be computed on the CPU, not streamed; provenance; disk plan
This section SUPERSEDES the speed section above and the ordering of the jobs in rows 6/9 where they disagree. Nothing was run; every number is an estimate and says so.

### How Larry-DS did 65.8-67.7 tok/s on 6 cards (read on octo, ~/larry-ds, README.md "Decode is speculative..." and the huihui-p8 config; QUOTED, not re-measured)
- About 9,500 of the 15,360 experts (62 %) live in VRAM, hottest first (`--rank rank.bin`, `--route-bias 0.5`); the rest sit in an 85 GiB pinned RAM "arena" (8,231 experts; log "arena 85.33 GiB in 43 chunks"). "**Arena experts a pass needs run on the CPU pool.**" Hot ones are promoted into the cards' flex slots for later passes; weights are moved over PCIe only for PROMPT batches of 3,072+ tokens (staged a layer ahead, pinned by DMA, pageable ones written through the cards' BARs).
- Decode is tensor-parallel over the cards (dense half split by heads/columns, SYCL graphs) with speculative decoding (DSpark/MTP drafts up to 4 plus lookup drafts, verify up to 7 tokens a pass, 1.8-2.3 tokens per pass), and the experts are the GSQ mixed 3.4 / 2.25 / 1.75 bit pack (153-174 GB), not 4.25-bit fp4 (292 GiB).
- So: CPU computes the cold experts (activations cross PCIe, not weights), 62 % are on cards, the route is biased toward resident experts (a quality trade, KL-tested there; not exact), TP shortens the dense part, speculation amortizes it, and the experts are ~40 % smaller. Our planner assumed none of that: it streamed every miss over PCIe with PP, one token at a time.

### What octo's CPU can do (lscpu, read only)
AMD EPYC 7713, 64 cores / 128 threads, 1 socket, 1 NUMA node, 256 MiB L3. ISA flags: **AVX2 + FMA only. No AVX-512, no AVX512-BF16, no AMX, no VNNI.** DDR4-3200 on 8 channels = 204.8 GB/s peak (channel count assumed from the platform; dmidecode needs root). I assume 100 GB/s sustained for fp4 matvec across ~100 threads (range 70-130; ds-11 measures it). A decode expert read is bandwidth-bound: 18.8 MB per expert per token.

### Existing code to reuse (grep result)
- **B-Line already has a CPU expert path** for decode: `include/xenithium/kernels/moe/moe_cpu.hpp` + `src/kernels/moe/moe_cpu.cpp` (564 lines; rc4 tree). A per-card host thread pool; the card writes the step's activation rows, the expert list and row masks into a host-memory mailbox and bumps a request number; the card computes hot and the other cold experts meanwhile; a wait launch before the combine polls the done word and merges the pool's y rows; timeout falls back to the card computing them itself. ISAs: AVX-512 BF16 or **AVX2 + FMA**. Options `XEN_MOE_CPU=off|auto|avx512|avx2`, `_THREADS` (8 per card), `_CORES`, `_PCT` (70: CPU takes 70 % of each layer's cold experts, the cards read the rest over PCIe at the same time), `_MIN_COLD`, `_MIN_ROWS`, `_TIMEOUT_MS` (docs/server-env.md:137-143, options.hpp). Batch-invariant by construction (a fixed set of cold experts belongs to the pool; a row's unit depends only on its own routing). It is Qwen-only: the blob is Qwen's w4g128 layout and the epilogue is Qwen's; decode steps of <= 32 rows only; prefill still moves weights.
- **Qwen small-card mode** (c321): cold experts live in pinned RAM and by default are COPIED to the card over PCIe (the card computes them); the CPU path is the optional `XEN_MOE_CPU=auto` mode of the same presets (qwen38-flash-next.tp1/.tp2, 1-card: ~31 % hot + ~40 GiB cold in RAM, 88.4 tok/s community result, 2-card ~145). Measured small16 vs normal on Qwen4: 36 % of the speed. Upstream ships the CPU mode in its tp1/tp2 presets.
- Larry-DS / Strata: same idea ("arena experts run on the CPU pool"). We read its design only; per our rule no code is copied from Larry-DS or xe-serve.
- To reuse for DeepSeek: the mailbox protocol, the pool, the timeout/fallback and the batch-invariance rule from `moe_cpu.*`; to write new: an **xf4 expert kernel for AVX2** (e2m1 nibbles through a 16-entry table, e8m0 scale = a power of two, so a scale is an exponent add; DeepSeek expert shape 2304 x 5120 gate/up/down, swiglu clamp 10, fp32 accumulate at the reference's rounding points `ref_moe.cpp`), the device-side launch pair in `src/kernels/ds41/moe.cpp`, and the plan.

### New estimate with the CPU path (decode, 1 user, pipeline stages, no speculation; ESTIMATE)
Model: token time = attention trunk read on the cards (bf16 10.25 GB at 70 % of 608 GB/s = 24 ms) + head 3 ms + per-layer GPU<->CPU sync 4 ms + max(shared expert + resident experts on the cards, CPU time for the misses); misses from the planner (4 cards 1.70 GB/token, 6 cards 1.12 GB, 8 cards 0.65 GB); CPU 100 GB/s.
| Cards | misses per token | CPU ms | GPU MoE ms (shared 7.4 + resident) | est. ms/token | est. tok/s | same with fp8 trunk on the cards | old streaming plan with the GPU floor added |
|---|---|---|---|---|---|---|---|
| 1 | 3.29 GB | 33 | 10 | 64 | 15.6 | 22 | ~3 |
| 2 | 2.53 GB | 25 | 12 | 57 | 17.7 | 24 | ~4 |
| **4** | 1.70 GB | 17 | 14 | **48** | **~21** (18-23) | **~28** | ~5 |
| **6** | 1.12 GB | 11 | 15 | **47** | **~21.5** | **~32** | ~7 |
| 8 | 0.65 GB | 6.5 | 16.5 | 48 | ~21 | ~31 | ~10 |
Reading: with the CPU path 4 cards already reach about 21 tok/s (3-4x the streaming plan) and more cards stop helping ONE user, because the dense part (attention trunk in bf16, 9.55 GiB read per token through sequential stages) is the floor: about 31 ms, i.e. a ceiling near 30 tok/s for pipeline stages whatever the card count. More cards still help aggregate throughput (stages pipeline across users). The levers that move the floor, in order of size and cost: (1) keep the trunk in DeepSeek's own fp8 on the cards and dequantize in the kernel (the trunk is fp8 in the checkpoint; we upload bf16, twice the bytes): floor 31 -> ~19 ms, 4 cards ~28 tok/s; (2) tensor parallel inside a stage (TP2 over host-staged sums) halves the dense read again; (3) MTP/DSpark speculation (Larry: +9 % at 1 user, 1.8-2.3 tokens/pass; needs chunked prefill first); (4) route bias toward resident experts (changes outputs; Larry used 0.5; only with a KL measurement and the owner's OK); (5) a smaller expert format (needs calibration data decision). Larry-DS at 66 tok/s combined all five; our first answer will be about a third of that and should be called that.
Prefill is a separate problem: the CPU path serves decode only. A 2,048-row chunk touches every expert of a layer, so weights must still cross PCIe (staged a layer ahead as Larry does for batches >= 3,072): at 10 GB/s per card a chunk costs ~28 s on one card and ~7 s over four stage-cards in parallel, i.e. roughly 70 / 290 tok/s prefill before overlap (Larry: ~2,570). Bigger chunks (16,384) amortize it 8x. Keep SyclTransport (job ds-05) for this, in a smaller form.
Risks: AVX2 fp4 dequant speed (unmeasured: ds-11 decides go/no-go; below ~60 GB/s sustained the CPU path loses to streaming + PCIe hybrid), the 30-core taskset policy on octo (production DeepSeek needs most cores while serving: it cannot share with Qwen jobs), 40 layers x 2 syncs of GPU<->CPU latency (4 ms assumed), SMT contention, and numerics (another summation order than the GPU path: a numerics change, as Qwen's doc says).

### Provenance (read from tools/ds41/convert.py, m7_full.py, the converter log and manifest.json)
- `xen-ds41-data/full-xf4` (293 GB) was converted from **`~/models-deepseek/src-1017` = the official deepseek-ai/DeepSeek-V4.1-Flash-1017 checkpoint** (its README: "# DeepSeek-V4.1-Flash-1017", MIT; config `DeepseekV41ForCausalLM`; manifest `"source": ".../src-1017"`). Trunk fp8 -> bf16 (exact), experts a byte copy of the official fp4. **It is NOT uncensored.**
- Mixed in: the Engram tables (2 x 95 GiB, `engram.json` paths) and the small Engram tensors (wkv, q, k) come from `~/models-deepseek/gsq1017-huihui` (Larry's GSQ GGUF with the Huihui patch), because the official checkpoint's Engram shards (47/48) are absent on disk. So today's model is official trunk + official experts + Huihui-pack Engram: a provenance mix that has never been tested together.
- The production model was the Huihui uncensored copy. How Huihui made it (their README): abliteration with llama.cpp's cvector-generator on a GGUF, then published only as GGUF quantizations (GSQ mixed Q3_K / Q2_0 / ternary, Q8_0 dense) and patches over other people's GGUFs. **There is no fp4/xf4-preserving Huihui copy**: its routed experts are re-quantized GSQ tiers, so "a byte copy of the fp4 experts from the Huihui copy" is impossible. What may be possible: abliteration usually edits a few DENSE matrices (attention output / shared expert); if the Huihui diff touches only dense tensors, an **overlay conversion** works: official xf4 experts (byte copy, unchanged) + the Huihui-modified dense tensors dequantized from its Q8_0 into bf16. New job ds-14 measures that (which tensors differ from the official dequant beyond Q8 error, by layer and name) before any conversion is attempted. If it touches experts, the options are the owner's: re-run abliteration on the official weights ourselves (refusal direction from the model, our own validation) or serve the GSQ pack instead of xf4.
- Rule (owner): no switch without full-context + uncensored + tools tests on the exact converted model. Until ds-14 reports, every first-window claim is about the OFFICIAL (censored) model's numerics; the windows prove correctness, not the product model.
- Any converted output goes to /mnt/kvssd (below), same converter, same checks (88/88 sha, byte compare), a new directory, nothing overwritten.

### Disk plan (where every DeepSeek artifact lives; NOTHING moved or deleted; only NEW copies go to /mnt/kvssd)
Octo today (read-only `df`): `/` 7.2 TB, 6.2 TB used, 751 GB free, 90 %; `/mnt/kvssd` 7.3 TB NVMe, 2.7 TB used, 4.7 TB free.
| Artifact | Size | Where it is now | Where it should live | Action |
|---|---|---|---|---|
| Official checkpoint `src-1017` (source of the converter, byte compares) | 287 G | `~/models-deepseek/src-1017` (root) | stays; becomes a candidate move to `/mnt/kvssd/ds41/src-1017` | owner decides later |
| `full-xf4` (official-derived, censored) | 293 G | `~/octoserver-tests/.../xen-ds41-data/full-xf4` (root) | stays for the first windows; candidate move to `/mnt/kvssd/ds41/models/full-xf4` (frees 293 G of root) | owner decides later; presets keep `DS41_MODEL` overridable |
| Huihui GSQ pack incl. Engram tables 2 x 95 GiB, rank.bin | 163 G (+ tables) | `~/models-deepseek/gsq1017-huihui` (root) | stays (engram.json points here) | none |
| NEW: Huihui-overlay xf4 (if ds-14 says yes) | ~293 G | - | `/mnt/kvssd/ds41/models/full-xf4-huihui` | new copy on kvssd |
| NEW: goldens for layers 24..36 + 37-39 | small (tens of GB) | - | `/mnt/kvssd/ds41/golden-c360` | new |
| NEW: expert byte-verify logs, route records, hot-rank files | small | - | `/mnt/kvssd/ds41/{verify,route}` | new |
| NEW: window runs (logs, reports) | MBs | `~/c360-ds-windows` (root) | `/mnt/kvssd/ds41/windows` (`DS_WORK`) | windows default changed |
| NEW: build dirs for icpx / host gates | < 5 G | `~/c360-ds-build` (root, tiny) | `/mnt/kvssd/ds41/build` for anything new | new |
| Pinned expert pool | 205-262 G RAM | RAM, not disk | RAM (octo 499 GiB) | - |
| Other DS models (Maya, XQ, gsq-rco-uncensored, gsq1017 519 G ...) | ~1.7 TB | root | untouched; list for the owner's disk-cleanup rounds | owner |
Rules: a loader reading 293 GB prefers NVMe sequential reads: `/mnt/kvssd` is NVMe (`nvme0n1p1`), the same class as root's LVM; the move is for space, not speed, and must be re-timed at m3a. The 20-30 min load estimate (2-layer test 95 s) was measured from root.

## 200 tok/s for 1 user on 4 B70 (one root complex, TP4): the plan to get there, and how far it really is
Tags: **[M]** measured, **[Q]** quoted from a named source, **[E]** my estimate or assumption. Nothing here was run for DeepSeek on a card. Model code: `lflow/model200.py` (arithmetic only).

### 1. Bytes per token (decode, 1 row; DeepSeek-V4.1-Flash, 40 layers, 6 routed + 1 shared expert of 2304 x 5120)
- Active parameters: dense part 7.35 B (attention trunk 5.1 B + shared expert/router/hc 1.4 B + head 0.66 B) + routed 8.5 B (6 x 40 x 35.4 M) = **15.9 B, the owner's "16B active"** [E from config shapes, planner byte counts].
- Dense bytes per token: bf16 **14.7 GB** (what we upload today); fp8 or int8 **7.35 GB** (the trunk is fp8 in the checkpoint, so fp8 is native and exact); int4 3.7 GB [E].
- Routed experts per token (240 experts): xf4 native fp4 4.25 bit = 18.8 MB each = **4.51 GB** [M slot size]; 3.4 bit uniform 15.2 MB = 3.65 GB [E]; Larry-DS mixed pack (Q3_K 3.44 / Q2_0 2.25 / ternary 1.75 bit): total expert bytes **164.3 GB over 15,360 experts = 10.7 MB average (2.4 bit)**, usage-weighted 10.8 MB = **2.6 GB per token** [Q: computed from its replica-usage.txt column "bytes" on octo; the pack file is 174 GB with dense, README says 153 GiB].
- Total: xf4+bf16 19.2 GB/token; xf4+fp8 11.9 GB; mixed+fp8 **9.9 GB**; mixed+int4 trunk 6.3 GB [E].
- A verify step with R rows reads the UNION of experts: 40 layers x U(R), U = 6 / 11 / 17 / 22 / 27 / 31 unique per layer for R = 1..6 (independent routing, x0.8 correlation guess) [E]. So a 5-row speculative step reads ~3.5x the expert bytes of a 1-row step, but yields 2-3 tokens.

### 2. How many experts stay on the cards (4 x 32 GB B70)
Per card 30.4 GB usable - 1.6 reserve - 2.1 work space (decode-only could free ~1.5) = 26.7 GB; times 4 = 107 GB minus the trunk (bf16 14.7 / fp8 7.35) = **92 GB / 99.5 GB for experts** [E; planner numbers].
Hit curve: **Larry-DS's measured usage** (replica-usage.txt, 1000 calibration prompts, agentic + coding corpus, 2.15 M routed uses; global ranking) [Q, derived]: top 10 % of experts = 44 % of traffic, 20 % = 66 %, 30 % = 80 %, 40 % = 90 %, 50 % = 95 %, 60 % = 98.5 %. Caveat: a calibration corpus is narrower than open chat; our own earlier study found routing flat for Qwen (HANDOFF 5 Dec, c226), and Larry's route-bias 0.5 sharpens it by changing routing. So I give both this curve ("opt") and the planner's `share^0.41` ("pess", unmeasured assumption).
| Trunk | Expert format | Experts that fit | Hit, opt curve | Hit, pess |
|---|---|---|---|---|
| fp8 | xf4 native (289 GB) | 34 % | 84 % | 65 % |
| fp8 | 3.4 bit uniform (233 GB) | 43 % | 91 % | 71 % |
| fp8 | mixed 2.4 bit (164 GB) | 61 % | 98.6 % | 81 % |
| fp8 | 2.0 bit uniform (137 GB) | 73 % | 99.8 % | 88 % |
| bf16 | xf4 / 3.4 / mixed | 32 / 39 / 56 % | 82 / 89 / 97 % | 63 / 68 / 79 % |
Misses go to the CPU path (ds-11..13): 100 GB/s assumed [E, unmeasured], i.e. 0.0 ms at mixed+opt, 7-9 ms per 1-row step at xf4, and it stops being hidden as rows grow.

### 3. Step-time floor on 4 B70 and the calibration points
- Physics floor: 4 x 608 GB/s = 2.43 TB/s [spec]; fp8 trunk + mixed pack at 6 rows reads ~15 GB per step -> ~6 ms at 100 % bandwidth, ~9 ms at 70 % [E]. TP4 all-reduce on one root complex: the residual is 4 hyper-connection streams x 5120 x bf16 = 40 KB per row; 6 rows 240 KB over x8 Gen4 (~14 GB/s) ~17 us + latency, 2 per layer x 40 = ~2.5 ms per step [E].
- Calibration 1 (given): Qwen3.8 TP4 step 8.5 ms GPU span, ~250 tok/s at ~2.7 tokens/step [M, HANDOFF/NEON]. Its bytes are tiny (3 B active, W4), so that step is ~7 ms of launch/sync/HC/all-reduce overhead on 48 layers, not bandwidth: **overhead ~0.15 ms per layer** [E from M]. DeepSeek has 40 layers but heavier layers (compressor, indexer, 2 mHC mixes, 6 experts): I use **8 ms overhead per step** (range 6-10) [E].
- Calibration 2 (Larry-DS, quoted): decode pass 21.5-28.4 ms with 1.78-2.31 tokens per pass, 66 tok/s measured on 6 cards, 1 user [Q: HANDOFF 2 Dec run-1202-decode; ds41-xe-engine.sh comments]. My model with Larry's own configuration (fp8-class trunk, mixed pack, opt hit, 5 rows, 2.0 tokens/pass) predicts ~87 tok/s: **the model is ~1.3x optimistic** [E]. I use a 1.25 time factor in every row below, and I still tell you to expect a further ~0.75x for a first-generation engine.
- Step = 1.25 x (8 ms overhead + max(GPU bytes/(4 x 425 GB/s), CPU bytes/100 GB/s)) [E].

### 4. Speculation (DeepSeek's own MTP/DSpark heads: 3 stages, block 5, targets 37/38/39; the golden data has the 3 MTP stages)
- Quoted accept lengths: Larry-DS DSpark 1.78 (cut 0.5), 2.31 (earlier), 2.17-2.77 (our CONF/CUM diagnosis, HANDOFF 3 Dec) tokens per pass, +9 % decode at 1 user for DSpark-Auto [Q]; Qwen3.8 DFlash2 3.3-3.55 tokens/step on fixed prompts, 2.7-3.1 on natural prompts, fine-tuned drafter +0.1-0.3 [M]; verify steps there are 8-16 rows (QSA ring cap 13) [M].
- For DeepSeek's built-in MTP I assume **2.2 to 2.8 tokens/step at 4-5 rows** [E from Larry]; a trained drafter (DBlaze-DS) would have to beat that; 3.5 at 6 rows is the aim [E]. Greedy output is identical with and without speculation if verification is exact (a gate we already use).
- Cost of verify rows: more unique experts per step (section 1), which is why the cold-expert fraction matters: with xf4 the CPU path becomes the bottleneck at 4-5 rows (22-30 ms of CPU for ~2 GB of cold experts), with the mixed pack it does not.
- Prerequisite in our code: a continuation call (chunked prefill / k rows after a prefix, `forward.cpp:467` refuses it today) and the MTP forward for layers 40-42 (no code exists; sub-5 produced only an audit).

### 5. Lever combinations (estimates; step model above; tok/s = tokens per step / step time)
| # | Levers | hit | est. step ms | est. tok/s (model) | realistic (x0.75 engine maturity) |
|---|---|---|---|---|---|
| 0 | the 21 tok/s plan's levers (bf16 trunk, xf4, pess, no speculation, CPU experts) but with TP4 instead of PP | 63 % | 31 | 32 | ~24 |
| 1 | + fp8 trunk (native, exact) | 65 % | 30 | 33 | ~25 |
| 2 | xf4, fp8, opt hit, no speculation | 84 % | 19 | 53 | ~40 |
| 3 | A: xf4 + fp8 + MTP 2.8 (5 rows), opt | 84 % | 46 | 61 | ~46 (CPU-bound) |
| 4 | mixed 2.4 bit + fp8, no speculation, opt | 98.6 % | 17 | 58 | ~44 |
| 5 | B: mixed + fp8 + MTP 2.8, opt | 98.6 % | 23 | **122** | ~92 |
| 6 | B with pess hit | 81 % | 34 | 81 | ~61 |
| 6b | D (accept 3.5, 6 ms) with pess hit | 81 % | 36 | 96 | ~72 |
| 7 | C: B + overhead 6 ms (graphs + HC one-kernel, as Qwen got 0.25-0.35 ms) | 98.6 % | 20.5 | 137 | ~103 |
| 8 | D: C + accept 3.5 at 6 rows (trained DBlaze-DS) | 98.6 % | 21.8 | 160 | ~120 |
| 9 | E: D + int4 trunk (3.7 GB) | 98.8 % | 19.2 | 182 | ~137 |
| 10 | K: 2.0 bit uniform pack + fp8 + accept 3.5 + 6 ms | 99.8 % | 20.4 | 171 | ~128 |
| 11 | G: D with NO model slack (factor 1.0) | 98.6 % | 17.5 | **200** | (an upper bound) |
**Best estimate for 4 B70, 1 user: about 100-140 tok/s** with fp8 trunk + a ~2.4-bit calibrated expert pack + MTP/DBlaze drafter at ~3 tokens/step + overhead cut; **200 is reachable only if every lever lands at its optimistic value at once (row 11)**, so treat 200 as a stretch target and 100+ as the plan. Native xf4 (exact fp4) caps near 45-60 tok/s on 4 cards however we speculate, because 66 % of the experts cannot sit on the cards.

### 6. Quality cost of each lever (KL, needles, uncensored, tools must hold; measured before any switch, on the exact converted model, at full context)
| Lever | Cost | How to gate |
|---|---|---|
| fp8 trunk (native fp8, in-kernel dequant) | none expected: dequantization is exact; same products as bf16 | host twin bit-equal on layers 0 and 2 |
| int8 trunk | small, requantization of fp8 weights | KL vs xf4/bf16 path |
| int4 trunk | real: Qwen showed RTN on attention q/o KL 0.129 rejected; GPTQ with public data needed | KL + needles |
| xf4 experts | none (byte copy of the official fp4) | - |
| 3.4 / 2.4 / 2.0-bit experts | unknown for DeepSeek: Larry's mixed pack is the only reference, production-proven (1M needles, tools, uncensored pass, DSpark-Auto 3 Dec [Q]), but calibrated on a corpus of unknown provenance; ours must use PUBLIC calibration data only, never chat data, never /mnt/kvssd/recipe-a/calib* | KL vs xf4 on public prompts, needles 8x1M 8/8, tools 20/20, uncensored 6/6 |
| MTP / DBlaze drafter | none on greedy (exact verification); quality of sampled output unchanged in distribution | greedy equal with and without |
| route-bias toward resident experts (Larry used 0.5) | changes outputs; needs KL and owner OK | KL + the full bank; not in the plan unless needed |
| fewer syncs / graphs / HC fusion | none (numerics identical or near) | greedy equal |
| Huihui overlay (uncensored) | separate question (ds-14) | uncensored 6/6 |

### 7. Cheapest path to >= 100, then to 200
1. **fp8 trunk** (job ds-15, now first): free quality, floor 31 -> ~19 ms of dense read in the 21 tok/s plan; also frees ~1.8 GB per card for experts.
2. **TP4 on one root complex** instead of PP (the 200 target needs 4 cards working on ONE token; PP leaves 3 of 4 cards idle for a single user): xf4 TP4 is legal (inter 2304/4 = 576 = 18 x 32; the int4 g128 blocker does not apply), attention heads 64/4 and o_groups 8/4 divide. New job ds-17.
3. **A ~2.4-bit mixed expert pack made from the official weights with public calibration data** (job ds-18; owner decision on the format, 10.7 MB average per expert). This is the biggest single lever (58 -> 122 with speculation) and the one with a quality bill.
4. **MTP verify path** (ds-16 + chunked prefill ds-19): x2.2-2.8.
5. **Step overhead** (ds-20: graphs, fused HC, fused all-reduce): 8 -> 6 ms, +12 %.
6. Only then a trained DS drafter (needs the MTP path first) and, if still short, int4 trunk or route-bias.
First milestone that needs none of the quality-risky steps: xf4 + fp8 + CPU experts + TP4, about 45-55 tok/s; say so.
