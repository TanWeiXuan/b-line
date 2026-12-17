# ds41 attention (M2 prep, part "attn")

Host-tested, compile-only SYCL. Never run on a card. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference MIT, see attn_NOTICE.

## Files
- `attn_core.hpp`  phase code shared by device and host: bf16, the reference's fp8/fp4 round trips, rope (float32 torch-style angle; double host option), core attention phases, merge, prep phases.
- `attn_comp.hpp`  compressor (ratio 2 / 1), indexer key / q prep / score phases, radix key.
- `attn_args.hpp`  one argument struct per op; CPU twin and SYCL launcher take the same struct.
- `attn_layout.hpp` KV layout (pools by source, 64-token pages, ring, state); checked against `deepseek41/layout.cpp`.
- `attn_cpu.cpp`   CPU path = the same phase functions run for every item of a work-group, phase by phase (the barrier).
- `attn_test.cpp`, `attn_build.sh`  host tests vs the M1 refs; `sycl` / `sycl-aot` compile-only builds.
- `src/kernels/ds41/attn.hpp, attn_core.cpp, attn_prep.cpp, attn_index.cpp`  SYCL launchers.

## Kernel design (decode and prefill share the core)
- Core: work-group 128 items = (token, 16 q heads, split). Tiles of 64 keys: K tile to SLM (bf16, 64 KB) + q 16 KB + scores 4 KB = ~87 KB SLM;
  scores 2 heads x 4 keys per item (FMA, v0); online softmax by 16 items; P V with item = (head, 64 dims) in registers.
  Keys = 128 window rows (decode: ring slot order; prefill: linear rows) then the selected compressed rows of the source layer. K = V (one read).
- Split-K over tiles (up to 10 = 640 keys), merge kernel adds the attention sink (denominator only), divides, applies the inverse rope on the
  item that owns dims 448..511, optional fp8 fake quant of o (block 32), writes bf16. Empty row gives zeros.
- Decode vs prefill differ only in the window source (ring vs linear rows) and the position/descriptor build (`core_desc`).
- Compressor: one work-group per completing group; members come from the batch or the state (one code path for decode and chunked prefill);
  `comp_state_save` keeps the unfinished tail. Ratio 1 = projection only. Latent (pre-rope) is emitted for the indexer key.
- Indexer: q prep (rope + fp4 E8M0), key (wk, norm, rope at j*ratio, fp4), score (item = one key, 32 heads in registers), block select
  (top 2048 of blocks of 8, newest pinned, -inf dropped), select (top 512, ties lowest id, ascending, ids >= visible -> -1).
  Later indexers score only the 16,384 rows of the candidate blocks (`cblk`), not 1M rows. Selects reuse `attention/topk_wg.hpp`.
- GEMMs (wq_a, wq_b, wkv, comp wkv / wgate, idx wq_b, weights_proj, wo_a grouped, wo_b) are not here: they reuse `dense_gemm_m4` (DESIGN 1.3).

## Left
- DPAS (joint_matrix) score / PV; the v0 uses FMA from SLM. SLM 87 KB must be confirmed on the B70 (launcher throws otherwise; fallback tile 32).
- Prefill: several tokens per work-group to share the window K tile; chunk-level KV page reads; NVFP4 row readers (bf16 only now).
- Real-card tests (M2), register spill check (ocloc builds succeed for bmg; no spill report read), tune nsplit.
- Fake-quant parity of window KV / compressed KV / indexer q,k / o is implemented (flags) and unit-tested against nearest-even tables, but not against torch.

## Merge order and fake-quant placement (D2 / D3, settled on the host, 5 Dec 2026)
- Merge (`merge_item`): `o = bf16(acc / L)`, inverse rope on that row, bf16 round of the rotated tail (dims 448..511), then the fp8 round trip (block 32). `MergeOpts::round_pre / round_post` (default true) are these two bf16 roundings; false/false is the first draft and moves 3 to 4 % of the o values by one fp8 step (chained logits error 6.8 % instead of 3.0 %).
- fq placement (all four stages, bit exact against torch on every golden file): rope first, bf16 round of the rotated tail, then fq. Not before the rope (10 to 39 % wrong), not without the tail round (0.4 % wrong). Window KV: fp8 b32 over all 512 dims after the rope; compressed KV: rope at the group start, fp4 b16 e4m3; indexer q / k: fp4 b32 e8m0 after the rope; o: fp8 b32 after the inverse rope.
- Host study switch (not used by the device launchers): env `XEN_DS41_MERGE_ORDER=ref|legacy|pre|post` read in `attn_cpu.cpp`. Tests: `tests/ds41_numerics_build.sh d2u | d3`.
