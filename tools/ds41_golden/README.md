# ds41_golden: golden tensors from DeepSeek's own reference code

Our port on Xenithium (Niluthon, Apache-2.0). DeepSeek's code and weights are MIT, see `NOTICE`.
Host only: PyTorch CPU. Nothing here opens a GPU, Level Zero or SYCL device.

## What it does
Runs `vendor/deepseek_ref/model.py` (DeepSeek's reference, unmodified) on CPU for a truncated model:
**layers 0 and 2 + final norm + head** (embedding, 4 hyper-connection copies, `hc_pre` with the last `pre_mix`), default dtype bf16,
real weights from `~/models-deepseek/src-1017`, real chat prompts (DeepSeek's own `dsv41_encoding.py`).
Layer 0 = sliding window only (ratio 0, plain rope). Layer 2 = first compressed layer (ratio 2, YaRN theta 160000, compressor + 32-head indexer).
Layers 0 and 2 have no Engram, so no Engram table is touched; the Engram n-gram hash ids are saved separately (`engram_hash_ids.safetensors`).

The tilelang kernels (`kernel.py`: act_quant, fp4_act_quant, fp8/fp4 gemm, sparse_attn, hc_split_sinkhorn) are re-implemented in plain torch in
`shim/kernel.py` with the same rounding steps (see its header). Variants:
* `fq1` = the reference as shipped: fake-quant ON (window KV fp8, compressed KV fp4 e4m3-scale/16, indexer q/k fp4 e8m0/32, attention output fp8 before wo_a).
* `fq0` = those four in-place round trips switched OFF (the fp8 activation quant inside every linear stays: it is part of the GEMM).
* `nib_hi` = fq1 with the other FP4 nibble order (evidence run, see `FINDINGS.md`).

## Layout of the golden folder
`<out>/<variant>/<prompt>/{prefill,prefill_part,decode0..2}.safetensors`, `engram_hash_ids.safetensors`, `MANIFEST.json`, `SHA256SUMS`, `run.log`.
Tensor names: `embed/*`, `layers.N/in_h|out_h|in_pre_mix|out_pre_mix`, `layers.N/hc_mixes.*|hc_pre.*|hc_post.*`, `layers.N.attn_norm|attn.*`
(`wq_a`, `q_norm`, `wq_b`, `wkv`, `kv_norm`, `compressor.*`, `indexer.*`, `rope`, `rope_inv`, `fakequant_fp8`, `fakequant_fp4_b16|b32`, `sparse_attn.{q,kv,idxs,out}`, `einsum_wo_a`, `wo_b`),
`layers.N.ffn.gate/{router_logits,topk.in,out.0 weights,out.1 indices}`, `layers.N.ffn.experts.I/{in0,w1,w2,w3,out}`, `shared_experts`, `layers.N.ffn/out`,
`final/{hc_pre,norm,logits}`. fp8 / e8m0 tensors are stored as uint8 (dtype in the manifest). `MANIFEST.json` has dtype, shape and sha256 (of the raw bytes) for
every tensor, the sha256 of every file, token ids, prompt texts and per-prompt summaries.
`prefill` = whole prompt in one call. `prefill_part` = first L-3 tokens, `decode0..2` = the last 3 tokens one by one (ring window, compressor state, decode indexer).
The long prompt `pL` (1724 tokens, so more than 512 compressed positions and the indexer top-512 really selects) is saved with `detail=block`: no per-expert tensors.

## Commands
```
./selftest.py                       # shim vs float64 / numpy (21 checks), no weights needed
./run.sh OUTDIR --variants fq1,fq0  # all prompts, both variants (about 12 min, 16 threads, nice 19)
./run.sh OUTDIR --prompts p0 --variants nib_hi
./verify_golden.py OUTDIR           # re-hash every file and tensor against MANIFEST.json
./compare_golden.py A B             # tensor-by-tensor difference of two folders
python ds41_full40.py --out DIR --nibble lo --prompts p0,p3   # evidence run: all 40 layers, prefill only
```
Env: `DS41_SRC` (default `~/models-deepseek/src-1017`). Needs only torch (CPU), numpy, safetensors, transformers (tokenizer), sympy, tokenizers.
`run.sh` pins `taskset -c 49-56,113-120`, `nice -n 19`, 16 threads.

## Results
See FINDINGS.md and results/ (selftest, run logs, full-depth evidence runs, analysis output). Golden data lives outside git in
~/octoserver-tests/xenithium-upgrades/xen-ds41-data/golden (+ golden-full40); results/SHA256SUMS lists every file hash.
