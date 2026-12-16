# FORMATS.md - compact DeepSeek-1214 expert block formats (c677 kernels <-> c676 quant agent)

Status 14 Dec: AGREED = "use the ggml blocks exactly as the quantizer writes them today, no repack". Nothing for the quant agent to change.
Source of truth for the byte layouts: the unsloth ggml fork `~/llamacpp-unsloth-b12631/libggml-base.so.1.0.0` (MIT). IQ1_XS (type 64, 46 B) is
NOT in upstream ggml; its layout was read from the disassembly of `dequantize_row_iq1_xs` and is checked bit-for-bit against the library
(tools/gen_vectors.py + tests/ds41_iq_test.cpp). Lookup grids are dumped from the same library (src/kernels/ds41/iq_tables.hpp).

## Tensors (what quantize_ds41_1214.py writes now - keep it)
- `...mlp.experts.{e}.{gate_proj|up_proj|down_proj}.iq_blocks`, dtype U8, shape [N, (K/256)*block_bytes]. Row n = output row n; blocks along K in
  NATURAL k order (block b covers k = 256*b .. 256*b+255; the GPTQ actorder permutation is undone before writing - keep it that way).
- gate_proj, up_proj: N=2304, K=5120 (20 blocks/row). down_proj: N=5120, K=2304 (9 blocks/row).
- gate and up of one expert MUST share one format (already asserted). down may differ per expert (tier_map.json).
- No separate scale tensors. Formats the kernels support: IQ1_XS (46 B), IQ2_XXS (66 B) [recipe sota8x1m], IQ1_S (50 B), IQ1_M (56 B) [3k / std recipes].
- Block sizes are not 4-byte multiples (46, 50, 66 are 2 mod 4, IQ1_XS row of 9 blocks = 414 B): rows are packed back to back, no padding.
  Device loader: keep the bytes unchanged; do not pad or reorder. Kernels read 16-bit aligned words only. Copy to device in <= 1 GiB pieces.
- Device image per expert: `gu` = gate rows then up rows concatenated (4608 rows), `dn` = down rows. Loader concatenates; bytes otherwise unchanged.
- Engine-side per-expert format code (u8) for gate_up and for down: 0=IQ1_XS 1=IQ2_XXS 2=IQ1_S 3=IQ1_M (from tier_map.json).

## Block layouts (256 weights per block, little endian)
IQ1_XS (46 B): d fp16 @0 | qs[32] u8 @2 | qh[8] u8 @34 | sc[4] u8 @42.
  sub-block ib (0..7, 32 weights = 4 groups of 8): group l idx = qs[4*ib+l] | ((qh[ib] >> (2*l)) & 3) << 8  (10 bits -> iq1_xs_grid[1024], 8 x int8 in {-1,0,1});
  nib = (sc[ib>>1] >> (4*(ib&1))) & 15; dl = d * (2*(nib&7)+1); delta = (nib & 8) ? -0.125 : +0.125; w = dl * (grid[j] + delta).
IQ2_XXS (66 B): d fp16 @0 | qs[32] u16 @2 (ggml block_iq2_xxs). sub-block ib (0..7): a = 2 u32 at qs+4*ib: bytes 0..3 of a0 = grid idx of group l (iq2xxs_grid[256], 8 x u8 {8,25,43});
  a1: bits 28..31 = scale s; signs of group l = ksigns_iq2xs[(a1 >> 7*l) & 127] (bit j set => weight j negative); db = d * (0.5 + s) * 0.25; w = db * grid[j] * sign.
IQ1_S (50 B): d fp16 | qs[32] | qh[8] u16 (ggml block_iq1_s): group l of sub-block ib idx = qs[4*ib+l] | ((qh[ib] >> 3*l) & 7) << 8 (iq1s_grid[2048]); dl = d*(2*((qh>>12)&7)+1); delta = (qh & 0x8000) ? -0.125 : 0.125.
IQ1_M (56 B): ggml block_iq1_m (qs[32], qh[16], scales[8] with the fp16 d packed in the top nibbles of the 4 scale words).
All dequant: fp16 d -> fp32, products in fp32, exactly as the library (bit-exact: the test compares every weight bit-for-bit).

## Activation / dot contract
- Exact path ("fp32 dequant in registers"): y[n] = sum over blocks, sub-blocks in k order; per lane partial sums then a fixed xor-butterfly tree across the 16 lanes of a sub-group
  (order fixed in iqk_body.hpp, host reference = device bit-exact, -ffp-contract=off).
- Fast path ("q8"): activations quantised per 32 weights to int8 + fp32 scale (Q8_1 style), integer dot (dp4a), fp32 combine. Integer part exact; documented order in iqk_body.hpp.
  The quant agent's quality numbers (dequant fp32 x bf16) correspond to the exact path.
- TP note: IQ blocks are 256 k wide. A TP slice of the down matrix K (inter 2304) must be a multiple of 256 (2304/4 = 576 is NOT). Use pipeline stages / expert-parallel, or slices of 768 (3 ways) or 256*m.

## Publishing note: which types a stock llama.cpp can load (14 Dec)
- Upstream ggml (loadable by stock llama.cpp, subject to the model architecture itself being supported): IQ2_XXS (type 16), IQ1_S (19), IQ1_M (29), also IQ1_XXS/IQ2_XS/IQ2_S/IQ3_*.
- NOT upstream: IQ1_XS (type id 64, 46 B/block), IQ1_XXS-as-id-65 and IQ1_XXXS of the unsloth b12631 fork. A GGUF or safetensors using IQ1_XS will fail to load in stock llama.cpp
  (unknown tensor type; the id may also collide with a different upstream type). Our own loader (iq_experts.cpp) reads it fine.
- Stock-compatible variant = recipe `std116` (IQ1_S for gate/up + IQ2_XXS/IQ1_M for the top down_proj experts): kernels already support all of those (fmt 2, 1, 3), cost about +6 GB over sota8x1m
  (117 GB vs 111 GB disk); quality delta vs IQ1_XS was measured by c666 (ablation: gate/up IQ1_XS -> IQ1_S changes error by only 0.4%).
- Also needed for a stock GGUF: experts stacked per layer as 3-D tensors [n_expert, rows, row_blocks] (ffn_gate_exps / ffn_up_exps / ffn_down_exps), block layout identical to ours (rows of 256-weight blocks), plus a llama.cpp
  architecture for DeepSeek-V4.1 (mHC streams, Engram, compressor/indexer attention) that stock llama.cpp does not have. So "loads in stock llama.cpp" needs both an upstream-only type set AND arch support.
