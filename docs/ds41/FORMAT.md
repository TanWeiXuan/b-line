# ds41-w4 on-disk format (contract between converter, part A, and the arch module, part B)

Written by `tools/ds41/convert.py`. Source: DeepSeek-V4.1-Flash-1017 (`~/models-deepseek/src-1017`). Version 1. Our port on Niluthon's Xenithium (Apache-2.0).
All shapes are row-major safetensors shapes. Machine-readable list of every expected tensor: `tools/ds41/tensor_manifest.json`.

## Directory
```
config.json                       source config + a "xenithium" block (format, schemes, converted layers)
tokenizer.json tokenizer_config.json chat_template.jinja   copied
manifest.json                     per file: bytes, sha256, scheme, source shards, stats, per tensor: dtype, shape, sha256
SHA256SUMS                        file sha256, `sha256sum -c` compatible
experts-LNN.safetensors           routed experts of layer NN (scheme w4g128-sym-rtn)
experts-mtpI.safetensors          routed experts of MTP/DSpark layer I (128 experts)
trunk-LNN.safetensors / trunk-mtpI.safetensors   all other tensors of the layer (scheme trunk-bf16)
trunk-fp8-LNN.safetensors / trunk-fp8-mtpI.safetensors   the same layer's dense tensors with the fp8 ones kept native (scheme trunk-fp8-e4m3-e8m0-b32, opt-in, see below)
top.safetensors                   embed.weight, norm.weight (+ head.weight with --top embed,norm,head)   (scheme top-verbatim)
engram-small.safetensors          layers.{1,14}.engram.{wkv.weight,q_weight,k_weight}   (scheme engram-small)
engram.json                       Engram constants and table references
engram-tables/engram-LL.safetensors   symlinks to the 95 GiB tables (never copied)
```
Not written by M1 (later milestones): `native/experts-LNN.s4.tp6`, `runtime/dspark-*` repack, v2/v3 expert tiers.

## experts-*.safetensors  (scheme `w4g128-sym-rtn`, metadata `xenithium_scheme`)
Per expert e, for each of gate_proj (source w1), up_proj (w3), down_proj (w2), in this order, three tensors; name
`model.language_model.layers.<L>.mlp.experts.<e>.<proj>.<part>` (MTP: `model.language_model.mtp.<I>.mlp.experts...`):

| part | dtype | shape | content |
|---|---|---|---|
| qweight | I32 | [K/8, N] | word k/8 of column n holds codes of k = 8*(k/8) .. +7, nibble (k%8) at bit 4*(k%8); stored value = code + 8 |
| qzeros | I32 | [K/128, N/8] | always 0x77777777 (zero point 8) |
| scales | F16 | [K/128, N] | per (group of 128 along k, column) |

gate/up: N=2304, K=5120 -> qweight [640,2304], qzeros [40,288], scales [40,2304]. down: N=5120, K=2304 -> [288,5120], [18,640], [18,5120].
Dequant: `w[n,k] = (code - 8) * scale[k/128, n]`.
Rounding rule (identical to the Qwen4 bake `rtn` and the c220 pilot): source weight = exact MXFP4 dequant (e2m1 x 2^(e8m0-127), low nibble = even k);
per group a = -min(0, wmin), b = max(0, wmax); scale = a/8 if a >= b else -b/8, rounded to F16 (0 -> 2^-24); code = clip(rne(w/scale), -8, 7).
Bytes per layer-expert-set: 6.576 GiB (384 experts) = 4.156 bits per weight including qzeros.
Measured weight error vs the source (relative L2, per tensor): mean 0.0705 (FIT table 0.0705), SQNR about 23 dB.

## trunk-*.safetensors  (scheme `trunk-bf16`)
Original source tensor names (`layers.L.attn.wq_a.weight`, `layers.L.ffn.gate.weight`, `layers.L.hc_attn_fn`, ...; MTP `mtp.I....`). Every tensor of the layer
except `ffn.experts.*` and `engram.*`:
- source F8_E4M3 weight + sibling `.scale` (F8_E8M0, one per 32x32 block): written as **BF16** of the exact product (every e4m3 x 2^k is exactly a bf16);
  the `.scale` tensor is dropped. Includes wq_a, wq_b, wkv, wo_a, wo_b, shared_experts w1/w2/w3, indexer wq_b, mtp main_proj.
- BF16 and F32 source tensors are copied byte-for-byte (norms, gate.weight/bias/bias_vl, hc_*, attn_sink, compressor, indexer weights_proj/wk).
The nibble/scale grid errors Larry's note warns about do not exist here: scales are applied per 32x32 block, checked against torch `float8_e4m3fn`/`float8_e8m0fnu`.

## trunk-fp8-LNN.safetensors  (scheme `trunk-fp8-e4m3-e8m0-b32`, opt-in; ds-15)
The dense-trunk file set that keeps DeepSeek's own fp8 on the cards instead of uploading bf16. Written by
`tools/ds41/dequant.py --emit-fp8 DIR` (off by default; never writes anywhere unless pointed at a directory).
Same tensor names, order and non-fp8 content as `trunk-LNN.safetensors`, except the fp8 tensors stay fp8:

| part | dtype | shape | content |
|---|---|---|---|
| `<name>.weight` | F8_E4M3 | [N, K] | byte-for-byte the source checkpoint's e4m3 codes (no re-rounding, no arithmetic) |
| `<name>.scale` | F8_E8M0 | [N/32, K/32] | byte-for-byte the source checkpoint's e8m0 block scale of that 32x32 block |

Dequant (exact, this is the contract the fp8 GEMM must honour): `w[n, k] = e4m3(code[n, k]) * 2^(scale[n/32, k/32] - 127)`,
evaluated in f32. Every e4m3 value times a power of two is exactly a bf16, so this equals the `trunk-bf16` file's value
for the same tensor bit for bit; `trunk-LNN.safetensors` therefore stays the oracle and the fp8 path is a byte-shrunk
re-encoding of the same numbers, not a new approximation.

**Scale grid: 32x32, measured.** The task text for this job says 128x128; the checkpoint does not use that. Measured on
`~/models-deepseek/src-1017` (read-only, octo; capture `subtasks/sub-2/raw/source_facts.log`, cited as `S01`/`S02`):
every fp8 trunk tensor has `scale.shape == weight.shape / 32` in both
 dims, and the e8m0 bytes that actually occur are 114..120 (2^-13 .. 2^-7). `dequant.py` takes the block size as a parameter
 (`TRUNK_FP8_BLOCK = 32` is the default); 128 is supported for experiments only. Re-blocking the source's 32x32 scales into
 128x128 is *not* exact: a 128x128 tile covers 16 32x32 sub-blocks and would have to collapse them into one scale, and the
 measured capture already shows 6 *distinct* 32x32 scale bytes inside a single such tile — so the tile gets rescaled
 (the silent-rescale failure SPEC.md warns about). Do not emit 128x128 for this
 checkpoint. The measured cost of re-blocking is recorded in
 `subtasks/sub-2/raw/reblock_measure-run3.log` (and cited as `S04` in `subtasks/sub-2/raw/FROZEN-COUNTS.txt`);
 it is not restated here, because the log set grows between passes and a copied number goes stale.

fp8 tensors per layer (the ones that change): `attn.wq_a`, `attn.wq_b`, `attn.wkv`, `attn.wo_a`, `attn.wo_b`,
`ffn.shared_experts.w1/w2/w3`, and `attn.indexer.wq_b` where the layer has an indexer. Everything else (norms, gate,
hc_*, attn_sink, compressor, indexer weights_proj/wk, bf16/f32 tensors) is copied verbatim, exactly as in `trunk-bf16`.

 Measured sizes for the whole model (octo, read-only, from the source headers, measured 2026-12-10): fp8 codes 6.600 GiB +
 e8m0 scales 0.0064 GiB = 6.607 GiB, versus 17.039 GiB for the same tensors uploaded as bf16 plus the verbatim bf16/f32
 part (ratio 0.388). The per-card / per-model plan numbers are sub-7's job; these are the converter's own bytes.

Exactness evidence and the round-trip test: `subtasks/sub-2/test_roundtrip.py` (host, numpy, no GPU) proves
bf16 -> fp8+e8m0 -> dequant returns the original bf16 bits for the real trunk shapes at block 32 and 128, and
`subtasks/sub-2/test_cpp_dequant.cpp` proves the engine's host `dequant_fp8_block` (src/arch/ds41/loader_dequant.cpp)
agrees with the python table bit for bit on the same bytes. Real-checkpoint check: sub-2/EVIDENCE.md.

## top, engram
- `top.safetensors`: `embed.weight` BF16 [129280, 5120], `norm.weight` BF16 [5120], optionally `head.weight` BF16 [129280, 5120] (verbatim).
- `engram-small.safetensors`: source = GSQ GGUF (shards 47-48 are absent on disk). `layers.L.engram.wkv.weight` BF16 [25600,6144] (GGUF F16, converted only because
  every value is exactly representable; the converter keeps F16 and reports otherwise), `q_weight` / `k_weight` F32 [4,5120].
- `engram.json`: encoding `e4m3_e8m0_32_row264`, layer_ids [1,14], rows, compressed_vocab_size 99092, pad_id 2, token_map (129,280), primes (48), multipliers (8),
  and per layer the in-place table file (`layers.L.engram.embed.weight` F8_E4M3 [rows,256], `layers.L.engram.embed.scale` F8_E8M0 [rows,8], data offsets), row = 264 bytes.

## Header audit (what part B / the loader checks)
file scheme in metadata equals manifest scheme; every dtype/shape equals `tensor_manifest.json`; byte length = prod(shape) x dtype size; data offsets contiguous to end of file;
expert tensors only qweight/qzeros/scales with I32/I32/F16; trunk-fp8 tensors only `<name>.weight` F8_E4M3 [N,K] with a
sibling `<name>.scale` F8_E8M0 [N/32, K/32] on the 32x32 grid, and every other tensor identical to the trunk-bf16 file. `verify.py` does all of it plus sha256 re-hash.
