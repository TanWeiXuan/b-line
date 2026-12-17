# SPEC: DeepSeek-V4.1-Flash-1017 for the Xenithium port (xen-ds41-m1)

Written 4 Dec 2026 (c220, phase M1: spec only, no GPU, no downloads). Everything marked [V] was checked in a file on disk
(config.json, safetensors headers, the GGUF header, DeepSeek's own `model.py`/`kernel.py`/`engram.py`, Larry-DS sources).
[A] = my inference, to be proven by a test in the milestone named next to it.

Credit: Xenithium is Niluthon's engine (Apache-2.0). This is OUR port on it. DeepSeek's reference code is MIT (c) DeepSeek.
Larry-DS / Strata-DSV4.1 is MIT (c) 2026 Niko1221 and the Strata contributors: reading is free; any copied code needs that
licence text and a credit line in the file header. Sergio's xe-serve is not on disk here (no licence seen): nothing was read or copied.

## 0. Where the facts come from

| Source (on octo unless noted) | Used for |
|---|---|
| `~/models-deepseek/src-1017/config.json` + all 46 safetensors headers (read with a 20-line streaming reader, `hdrdump.py`; 96,073 tensors) | sizes, names, dtypes, scale tensors |
| `~/AI/gsq-rco/dsv41-inference/{model.py,kernel.py,engram.py}` (DeepSeek's inference code for V4.1; config identical to 1017 except `n_mtp_layers`/names) | THE math. Copy on omarchy: `~/claude-jobs/c220-xen-deepseek/ref/` |
| `~/models-deepseek/gsq1017-huihui/V41-GSQ-1017.gguf` header only (1,350 tensors, read with `gguf_hdr.py`) + `.experts.json` | Larry's dequantised dense/engram tensors, expert tier map, engram token map, primes, multipliers |
| `~/octoserver-tests/ds-combined-1203/src/{docs/ds4,tools/v41}` (Larry-DS) | V4.1 vs V4 differences, tooling, GSQ format, `dsv41_encoding.py` |
| `~/octoserver-tests/xenithium-upgrades/xen-ds41` (branch `xen-ds41-m1`, from `15db9e8` = prefill-r1 / c210, the live Qwen4 build's source) | what Xenithium has |

Two surprises that change the plan (details in section 8):
1. `src-1017` has **no engram shards** (the index names `model-00047/48` but the files are absent; the two tables live in
   `~/models-deepseek/gsq1017/engram-layers.{1,14}/engram-L*.safetensors`, 95 GiB each, `embed.weight` + `embed.scale` only).
   The small engram tensors (`wkv`, `q_weight`, `k_weight`) are NOT in any safetensors on disk; they exist only inside the GSQ GGUF (as F16 / F32). [V]
2. Xenithium has **no Sinkhorn anywhere** (`grep -ri sinkhorn` over src, include, docs, tools, scripts = 0 hits). Its 4-stream mixer is a different
   design (section 7). "Reuse the Sinkhorn mixer" is not available.

## 1. Constants (config.json, `text_config`) [V]

| Name | Value | Name | Value |
|---|---|---|---|
| hidden `D` | 5120 | layers | 40 (trunk) + 3 MTP/DSpark |
| vocab | 129,280 (BPE 128,000 + 1,283 added tokens) | max positions | 1,048,576 |
| heads `H` | 64 | KV heads | 1 (K and V are the same vector) |
| head_dim | 512 (448 no-pos + 64 rope) | rope dims | 64, interleaved pairs |
| q_lora_rank | 1280 | o_lora_rank / o_groups | 1024 / 8 |
| sliding window | 128 | attention scale | 512^-0.5 |
| routed experts | 384, top-6, + 1 shared | expert inner width | 2304 (shared the same) |
| router | `sqrtsoftplus`, bias for selection only, normalise, x1.5 | swiglu_limit | 10.0 |
| rms_norm_eps | **1e-20** | hc_mult / sinkhorn iters / hc_eps | 4 / 20 / 1e-6 |
| rope_theta (ratio 0 layers) | 10000, no YaRN | compress_rope_theta (ratio>0 layers) | 160000, YaRN factor 16, orig 65536, beta 32/1 |
| index_n_heads / index_head_dim / index_topk | 32 / 128 / 512 | candidates | layer 20; 2048 blocks of 8 |
| engram layers | 1, 14 | engram: ngram 2..4, 8 heads, head_dim 256, compressed vocab 99,092 | table rows 384,006,168 / 384,016,682 |
| MTP (DSpark) | 3 layers, block 5, noise token 128799, target layers 37/38/39, markov rank 256, 128 experts top-3 | tokens | bos 0, eos 1, pad 2, image 129264 |

`compress_ratios` has 43 entries = 40 trunk + 3 MTP: `[0,0, 2 x18 (layers 2-19), 1 x20 (layers 20-39), 0,0,0 (MTP)]`. A ratio of 2 means every 2
tokens give 1 compressed KV entry; **1 means one entry per token** (a second, full-length, fp4 KV stream), 0 means window only.
There is no ratio 4 or 128 (that is V4, not V4.1). There are no hash-routed or dense-FFN layers: all 40 are MoE (no `tid2eid` tensor). [V]

### 1.1 Per-layer roles [V: tensor presence matches model.py's rules]

| Layers | ratio | KV compressor (own) | KV read from | Indexer (own) | top-k read from | Other |
|---|---|---|---|---|---|---|
| 0 | 0 | no | window only | no | none | |
| 1 | 0 | no | window only | no | none | **Engram** (before the block) |
| 2 | 2 | yes: `wkv`+`wgate`+`norm` | itself | yes, owns index keys (`wk`,`k_norm`) | itself | |
| 3-7 | 2 | no | layer 2's cache | no | layer 2's top-k | |
| 8 | 2 | yes | itself | yes, owns keys | itself | |
| 9-13 | 2 | no | layer 8 | no | layer 8 | |
| 14 | 2 | yes | itself | yes, owns keys | itself | **Engram** |
| 15-19 | 2 | no | layer 14 | no | layer 14 | |
| 20 | 1 | yes: `wkv`+`norm` (no gate: ratio 1) | itself | yes, owns keys | itself | **candidate source** (level one of two-level top-k) |
| 21-23 | 1 | no | layer 20 | no | layer 20 | |
| 24, 28, 32, 36 | 1 | no | layer 20 | yes (`wq_b`, `weights_proj` only; keys read from layer 20) | itself, masked to layer 20's candidates | level two |
| 25-27, 29-31, 33-35, 37-39 | 1 | no | layer 20 | no | the nearest index layer below | |
| MTP 40-42 (`mtp.0..2`) | 0 | no | window only (its own `main_x` keys) | no | none | 128 experts top-3; see 4.9 |

Tensor counts in the headers: `compressor.wkv` x4 (2,8,14,20), `compressor.wgate` x3 (2,8,14), `compressor.norm` x4, `indexer.wq_b` /
`weights_proj` x8, `indexer.wk` / `k_norm` x4. There is no APE tensor and no overlap window (those are V4). Layers that read another
layer's cache still have their own `wq_a/wq_b/wkv/wo_*` and their own `attn_sink`.

## 2. Checkpoint tensors (`src-1017`) [V]

One layer per shard: `model-000(3+L)` holds layer L (7.39 GB); 00001 vision+aligner; 00002 embed + image tokens; 00043 `norm`+`head`;
00044/45/46 = `mtp.0/1/2`. Sizes: routed experts 268.9 GiB, trunk dense 6.4 GiB, embed+head 2.5 GiB, MTP 0.66 + 6.7 GiB (experts), vision 0.9 GiB.

Per trunk layer `layers.L.` (shape = checkpoint order [out, in]):

| Tensor | dtype | shape | scale tensor (`.scale`) |
|---|---|---|---|
| `attn_norm.weight`, `ffn_norm.weight` | BF16 | [5120] | |
| `attn.wq_a.weight` | F8_E4M3 | [1280, 5120] | F8_E8M0 [40, 160] (one per 32x32 block) |
| `attn.q_norm.weight` | BF16 | [1280] | |
| `attn.wq_b.weight` | F8_E4M3 | [32768, 1280] | [1024, 40] |
| `attn.wkv.weight` | F8_E4M3 | [512, 5120] | [16, 160] |
| `attn.kv_norm.weight` | BF16 | [512] | |
| `attn.wo_a.weight` | F8_E4M3 | [8192, 4096] (= 8 groups x 1024, in = 8 heads x 512) | [256, 128] |
| `attn.wo_b.weight` | F8_E4M3 | [5120, 8192] | [160, 256] |
| `attn.attn_sink` | F32 | [64] | |
| `ffn.gate.weight` / `.bias` / `.bias_vl` | BF16 / F32 / F32 | [384,5120] / [384] / [384] | (`bias_vl` = image tokens only; unused for text) |
| `ffn.experts.E.w1/w2/w3.weight` (E = 0..383) | **I8 = packed FP4 E2M1**, 2 per byte, low nibble = even index | w1,w3 [2304, 2560]; w2 [5120, 1152] | F8_E8M0 [2304,160] / [5120,72] (one per 32 elements along k) |
| `ffn.shared_experts.w1/w3.weight` / `w2.weight` | F8_E4M3 | [2304,5120] / [5120,2304] | [72,160] / [160,72] |
| `hc_attn_fn`, `hc_ffn_fn` | F32 | [24, 20480] | |
| `hc_attn_base`, `hc_ffn_base` | F32 | [24] | |
| `hc_attn_scale`, `hc_ffn_scale` | F32 | [3] | |
| source layers only: `attn.compressor.wkv.weight` (layers 2,8,14,20), `.wgate.weight` (2,8,14), `.norm.weight` | BF16 | [512,5120] x2, [512] | |
| index sources only: `attn.indexer.wq_b.weight` (F8_E4M3 [4096,1280] + scale [128,40]), `.weights_proj.weight` (BF16 [32,5120]); owners only: `.wk.weight` (BF16 [128,512]), `.k_norm.weight` [128] | | | |

FP8 convention: value = `e4m3(code) * 2^(e8m0 - 127)` per 32x32 block. FP4: `e2m1` magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign, times
`2^(e8m0-127)` per 32 along k. A 32x32 block scale applied to the wrong grid silently rescales every weight (Larry's V4.1 note; JigSawPT hit it). [V]

Top level: `embed.weight` BF16 [129280, 5120]; `head.weight` BF16 [129280, 5120] (NOT tied); `norm.weight` BF16 [5120]; `image_start/end/newline` BF16 [5120]; `vision.*`,
`aligner.*` (text engine ignores). There is **no `hc_head_*` tensor**: the final stream collapse reuses the last layer's FFN pre-mix (4.2).

MTP `mtp.I.` (I = 0,1,2): the same attention/hc/norm/gate/shared tensors as a trunk layer (no compressor/indexer), plus experts `ffn.experts.0..127`
(128, gate [128,5120], bias [128]); `mtp.0.main_proj.weight` F8 [5120, 15360] (+scale [160,480]) and `mtp.0.main_norm.weight` [5120];
`mtp.2.norm.weight` [5120], `mtp.2.markov_head.embed.weight` BF16 [129280,256], `mtp.2.markov_head.head.weight` [129280,256],
`mtp.2.confidence_head.proj.weight` BF16 [1, 5376].

Engram, per layer 1 and 14 (names `layers.L.engram.`): `embed.weight` F8_E4M3 [384006168 | 384016682, 256] + `embed.scale` F8_E8M0 [rows, 8]
(in `gsq1017/engram-layers.L/engram-L{L}.safetensors`); `wkv.weight` [25600, 6144] (+scale), `q_weight` [4,5120], `k_weight` [4,5120] (**missing on disk as
safetensors**; in the GSQ GGUF as `blk.L.engram_kv.weight` F16 [6144,25600 in GGUF order], `engram_q_norm.weight` / `engram_k_norm.weight` F32 [5120,4]). [V]

## 3. Number formats and rounding points (the reference is fake-quantised; parity needs these) [V: model.py, kernel.py]

Every FP8/FP4 `Linear` first quantises its input activation, then runs a block-scaled GEMM, output bf16:

| Where | Round trip applied to |
|---|---|
| any fp8 or fp4 `Linear` input | `act_quant`: FP8 E4M3, groups of 32 along k, scale rounded to a power of two (UE8M0) |
| window K/V (`kv` after rope) | the same fp8 round trip over all 512 dims, rope dims included |
| attention output `o` before `wo_a` | fp8 g32 round trip (per group of 4096) |
| compressed KV entry (after compressor norm + rope) | **fp4 E2M1, groups of 16, E4M3 scale** (round trip, full 512) |
| indexer key (`k_norm(wk(latent))`, rope on last 64) and indexer query (`wq_b(qr)`, rope on last 64) | fp4 E2M1, groups of 32, E8M0 scale |
| routed expert `w1,w3` input and `w2` input | fp8 g32 (the `Linear` rule); weights fp4 |
| compressor `wkv/wgate` (ratio 2) | computed in fp32 on `x.float()` (weights promoted to fp32); ratio 1: bf16 |
| router logits | fp32 matmul of `x.float()` with `gate.weight.float()` |
| `hc_*` mixing, softmax, sinkhorn, attention softmax | fp32 |
| head | `head.weight` as fp32, logits fp32 |

`wo_a` is stored fp8 but used as a bf16 matrix: DeepSeek's `convert.py` dequantises it (block scales applied), then `einsum`. Using the raw fp8 without scales
is the bug Larry's DSpark audit found (~1000x wrong). Our converter must dequantise it (and may dequantise every dense fp8 tensor to bf16, as the Qwen4 bake does). [V]

## 4. The forward pass, op by op

Notation: bf16 unless "f32". `S` = number of tokens in the call, `p` = absolute position. Layer index `l`.

### 4.1 Embedding and Engram

```
ids      = input token ids [S]
h0       = embed.weight[ids]                      [S, 5120] bf16
h        = repeat h0 to 4 streams                 [S, 4, 5120]          (all streams equal at the start)
pre_mix  = one-hot(stream 0) as [S, 4] f32        (only layer 0's attention uses it)
```

**Engram hash** (position-wise, computed on the host from token ids only, so it can be done before the forward pass starts; 24 ids per token per engram layer): [V]
```
cmap     = token_map[id]                          129,280 -> 99,092 ids (tokenizer-derived: NFKC, NFD, strip accents, lowercase,
                                                  collapse whitespace; GGUF key deepseek41.engram.token_map holds the exact table)
pad      = cmap[2]
for shift s in 0..3:  t_s = cmap[token at p-s]    (p-s < 0 -> pad)
prod_s   = t_s * mult[layer][s]                   int64, no overflow: mult odd, < 2^63/99092
rolling_0 = prod_0 ; rolling_i = rolling_{i-1} XOR prod_i      i = 1,2,3   (2-gram, 3-gram, 4-gram)
row id (n-gram i, head j) = offset[layer][i-1][j] + rolling_i mod prime[layer][i-1][j]     j = 0..7  -> 24 ids
```
- `prime[layer][g][j]`: for each engram layer in order (1, then 14), for each of the 3 n-gram orders, 8 primes: `next prime strictly above (running value)`, starting at
  `engram_vocab_size - 1 = 15,999,999`, never reusing a prime already handed out. `offset` = running sum of the primes within a layer, in (order, head) order.
  **Check done:** the 24 primes of layer 1 sum to 384,006,168 and those of layer 14 to 384,016,682, exactly `engram_num_embeddings`; first primes 16000057, 16000079, 16000081 equal the GGUF's `deepseek41.engram.primes`. [V]
- `mult[layer][s]` = `numpy.random.default_rng(10007 * layer).integers(0, (2^63-1)//99092//2, size=4) * 2 + 1`. layer 1: `[76632096046245, 4839876093313, 35959672319349, 73987337458391]`;
  layer 14: `[67716810739261, 51510806800915, 30921347202721, 82619226485591]`. Both match the GGUF's `deepseek41.engram.multipliers`. [V] The converter writes these numbers (and the token map and primes) to a JSON
  so the engine needs neither numpy nor the tokenizer library.
- This is NOT Xenithium's `PleLayout::derive` (splitmix64 multipliers, eos-aware history reset, different prime walk). New hash code.

**Engram block** (before layer 1 and before layer 14, on the 4-stream state `h`): [V]
```
rows     = dequant(embed[24 ids])                 [S, 24, 256]  each row: 256 fp8 codes x e8m0 scale per 32 -> bf16 (exact)
e        = flatten(rows)                          [S, 6144]
kv       = wkv(e)                                 [S, 25600]  (fp8 Linear: input act-quant g32; GGUF has it dequantised to F16)
key      = kv[:, :20480] viewed [S, 4, 5120] (f32);  value = kv[:, 20480:] [S, 5120]
w        = q_weight * k_weight                    [4, 5120] f32   (only ever used as a product)
hh       = h as f32                               [S, 4, 5120]
rstd     = rsqrt(mean_d(hh^2) + eps) * rsqrt(mean_d(key^2) + eps)            per (token, stream); eps = 1e-20
dot      = sum_d(hh * w * key) * rstd * 5120^-0.5                            [S, 4]
gate     = sigmoid( copysign( sqrt(max(|dot|, 1e-6)), dot ) )                [S, 4]
h        = bf16( hh + gate[..., None] * value[:, None, :] )                  value is shared by the 4 streams
```
Rows of image tokens are masked (no image support planned for M1). Table lookups: 48 random 264-byte rows per token (2 layers x 24); Larry prefetches them before the forward starts (12 KB/token).

### 4.2 One decoder block with hyper-connections (single-pass mixing) [V: `Block.forward`, `hc_split_sinkhorn_kernel`]

State `x` = [S, 4, 5120]. `pre_mix` [S,4] f32 is handed down the stack: **each sub-block's mixer produces the pre-mix for the NEXT consumer**.

```
hc_mixes(x, fn[24,20480], scale[3], base[24]):
    xf     = flatten(x) as f32 [S, 20480]
    mixes  = (xf @ fn^T) * rsqrt(mean(xf^2) + 1e-20)                       [S, 24]   (one RMS over the whole 20480 vector)
    pre    = sigmoid(mixes[0:4]  * scale[0] + base[0:4]) + hc_eps          [S, 4]
    post   = 2 * sigmoid(mixes[4:8] * scale[1] + base[4:8])                [S, 4]
    c      = mixes[8:24] * scale[2] + base[8:24]  reshaped [4,4] row-major (c[j][k] = index 8 + 4j + k)
    c      = softmax(c, over k) + hc_eps
    c      = c / (sum over j of c[j][k] + hc_eps)                          # column normalise
    repeat 19 times (= hc_sinkhorn_iters - 1):
        c  = c / (sum over k of c[j][k] + hc_eps)                          # row normalise
        c  = c / (sum over j of c[j][k] + hc_eps)                          # column normalise
    return pre, post, comb = c
hc_pre(x, m)  = bf16( sum over stream h of m[h] * x[h] )                   [S, 5120]
hc_post(y, res, post, comb):  out[k] = post[k] * y + sum over j of comb[j][k] * res[j]      k = destination stream, j = source stream

Block(x, pre_mix):
    res = x
    a_pre, a_post, a_comb = hc_mixes(x, hc_attn_fn, hc_attn_scale, hc_attn_base)        # on the stream ENTERING this layer
    y = hc_pre(x, pre_mix)              # pre_mix from the previous layer's FFN mixer (one-hot for layer 0)
    y = attn_norm(y)                    # RMSNorm, weight, eps 1e-20
    y = Attention(y)                    # 4.4
    x = hc_post(y, res, a_post, a_comb)
    res = x
    f_pre, f_post, f_comb = hc_mixes(x, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)           # on the stream AFTER attention
    y = hc_pre(x, a_pre)                # the attention mixer's pre of THIS layer
    y = ffn_norm(y)
    y = MoE(y)                          # 4.5
    x = hc_post(y, res, f_post, f_comb)
    return x, f_pre                     # f_pre becomes the next layer's pre_mix
```
After layer 39: `h = hc_pre(x, f_pre of layer 39)`, then `norm`, then `head` (4.6). A V4 file would need `hc_head_*`; V4.1 does not have them.
Initial `pre_mix` is the one-hot stream 0. Order inside a layer with Engram: engram first, then the block above. The DSpark "main hidden" is
`mean over the 4 streams of x` taken at the entry of layers 37, 38, 39 (after any engram; none there), concatenated -> [S, 15360].

Numerics: RMSNorm is `bf16(weight * (x_f32 * rsqrt(mean(x_f32^2) + eps)))`, eps = 1e-20 (not 1e-6). hc_eps = 1e-6 is separate.

### 4.3 Norms

`attn_norm`, `ffn_norm`, `q_norm`(1280), `kv_norm`(512), `compressor.norm`(512), `indexer.k_norm`(128), final `norm`(5120): all the same RMSNorm with a learned weight, eps 1e-20.
**There is no per-head RMS norm on q** (V4 had one; JigSawPT kept it by mistake and got 0.78 correlation at layer 39). [V]

### 4.4 Attention (`Attention.forward`) [V]

```
qr   = q_norm( wq_a(x) )                          x: attn_norm output [S,5120] -> [S,1280]
q    = wq_b(qr) -> [S, 64, 512]                   (no norm on q)
q[..., 448:] = rope(q[..., 448:], p)              interleaved pairs, theta/YaRN by layer ratio (below)
kv   = kv_norm( wkv(x) )  [S, 512]                one vector: used as K AND V
kv[..., 448:] = rope(kv[..., 448:], p);  kv = fp8_g32_roundtrip(kv)
window: ring of 128 entries (slot = p mod 128). Decode attends the ring (old to new, -1 for unfilled slots);
        prefill attends, per query, the previous min(128, p+1) tokens of the same sequence (causal).
if ratio > 0:  compressed entries + top-k selection (4.4.1-4.4.3), indices offset by the window length
o    = sparse_attn(q, kv_all, attn_sink, idx, scale = 512^-0.5)
o[..., 448:] = rope_inverse(o[..., 448:], p)      the output is de-rotated (keys keep the rotation)
o    = view [S, 8 groups, 4096] ; fp8_g32_roundtrip(o) ; o = einsum(o, wo_a[8, 1024, 4096]) -> [S, 8, 1024]   (wo_a dequantised to bf16)
y    = wo_b( flatten(o) [S, 8192] )               [S, 5120]
```
`sparse_attn` (per query, per head h): gather the selected `kv` rows `K_i` (V = K), `s_i = q_h . K_i * 512^-0.5`, a missing slot (-1) is masked; online softmax in f32 with the learned
per-head **sink**: `denominator += exp(sink_h - max)`; output `= sum_i softmax_i * K_i / denominator` (the sink adds no value vector). A row with no valid slot gives zeros (finite -1e30 floor).

**RoPE**: `freqs[i] = theta^(-2i/64)`, i = 0..31, pair `(x[2i], x[2i+1])` rotated by `p * freqs[i]` (NOT the NeoX half-split that Xenithium's QSA kernels use).
Ratio-0 layers (0, 1, MTP): theta 10000, no YaRN. Layers 2-39: theta 160000 with YaRN: `corrected_dim(r) = 64 * ln(65536 / (r * 2pi)) / (2 ln theta)`, `low = max(floor(cd(32)), 0)`,
`high = min(ceil(cd(1)), 63)`, `ramp = clamp((i - low) / max(high - low, 1e-3), 0, 1)`, `freq = freq/16 * ramp + freq * (1 - ramp)`. No attention-factor / mscale is applied in `model.py`. [V]
(Larry's llama.cpp-side spec lists an extra YaRN attention factor for V4; the V4.1 reference code has none. Parity test in M2.)

#### 4.4.1 Compressor (source layers 2, 8, 14: ratio 2; layer 20: ratio 1) [V]
```
ratio 2:  kvr = wkv(x_f32) [S,512], score = wgate(x_f32) [S,512]   (fp32 weights, no APE, no overlap)
          per group of 2 consecutive tokens (p = 2j, 2j+1):  latent_j = sum_t kvr_t * softmax_over_the_2_tokens(score_t)   (a softmax per channel)
          latent_j = compressor.norm(latent_j)
          an unfinished group waits in an f32 state [2, 512] (kv and score), emitted when (p + 1) mod 2 == 0
ratio 1:  latent_p = compressor.norm( wkv(x) )                     (bf16, no gate)
store:    latent[..., 448:] = rope(latent[..., 448:], position = j * ratio)      (the group's FIRST token)
          latent = fp4_g16_e4m3_roundtrip(latent)  -> compress_kv_cache[layer][j]
```
The indexer needs the **pre-rope** latent, so it runs before the rope/quant write. Layers that are not kv sources read the cache of the nearest source below.
`compress_len` for a query at position p = `(p + 1) // ratio` entries (a block is visible once the query has passed its last token).

#### 4.4.2 Indexer (layers 2, 8, 14, 20, 24, 28, 32, 36) [V]
```
if owner (2, 8, 14, 20) and a new latent exists:
    k = k_norm( wk(latent) ) [128]  (bf16);  k[..., 64:] = rope(k[..., 64:], j * ratio);  k = fp4_g32_e8m0_roundtrip(k) -> index_k_cache
q  = wq_b(qr) -> [S, 32, 128] (fp8 Linear);  q[..., 64:] = rope(q[..., 64:], p);  q = fp4_g32_e8m0_roundtrip(q)     # rope uses the attention layer's own table
w  = weights_proj(x) [S, 32] (bf16)  * (128^-0.5 * 32^-0.5)
score[t] = sum over 32 heads of relu(q_h . index_k[t]) * w_h                 for t < compress_len, else -inf
```
Candidates (level one, layer 20 only): `block score = max of score over 8 consecutive entries`; the block that holds the newest visible entry is pinned (+inf); keep the top
**2048 blocks** -> boolean mask over entries (`repeat_interleave(8)`); layer 20 itself still takes its top-512 from the **unmasked** score. Layers 24/28/32/36
(`index_source_layers` after the candidate layer) first set `score = -inf` outside the candidate mask. Then for every index layer:
`k = min(512, compress_len)`, `idx = top-k(score)` re-sorted ascending, `-1` where `idx >= compress_len`, else `idx + window_length` (offset into `kv_all`). Ties and unsorted top-k: order does not matter to `sparse_attn`.
Layers between index layers reuse the nearest lower index layer's `idx` unchanged.

#### 4.4.3 What a layer attends to
`kv_all = [window entries (<=128) | compress_kv_cache[source][0:compress_len] (ratio>0)]`, `idx = [window idx | top-512 compressed idx]` -> at most 128 + 512 = 640 keys per query per layer, from 64 heads
that all share the one 512-wide key. Ratio-0 layers (0, 1) see only the window.

Reference gaps: `model.py` supports prefill at `start_pos = 0` of any length and decode of exactly 1 token; **chunked prefill (start_pos > 0, many tokens) is not defined there**.
The engine needs it (1M prompts). The natural extension (window = ring history + the chunk, causal) is what Larry's engine does; M3 must test chunked == one-shot.

### 4.5 MoE (all 40 layers, `Gate` + `MoE`) [V]

```
x       = ffn_norm output [S, 5120] bf16
logit   = x_f32 @ gate.weight_f32^T                 [S, 384]
score   = sqrt(softplus(logit))                     (softplus(z) = ln(1 + e^z))
sel     = top-6 of (score + bias)                   bias [384] f32: selection only (text tokens; bias_vl is for image tokens)
w       = score[sel]  (UNBIASED);  w = w / (sum(w) + 1e-20);  w = w * 1.5
for each selected expert e:  g = w1_e(x) (f32), u = w3_e(x) (f32)
        u = clamp(u, -10, 10);  g = min(g, 10)                  (up two-sided, gate only from above)
        h = silu(g) * u * w_e                                   (the routing weight is applied BEFORE w2, then rounded to bf16)
        y_e = w2_e(bf16(h))
y   = sum_e y_e (f32)  +  shared(x)                             shared = same SwiGLU, same clamps, weight 1 (route scale NOT applied), fp8 weights
out = bf16(y)
```
No expert groups, no hash layers, no load-balance dropping. The shared expert is one expert of width 2304 (`n_shared_experts = 1`).
Where Xenithium's Qwen path differs: softmax over the top-k logits, no bias, no clamp, `w_k * y_k` after the down GEMM, a sigmoid-gated shared expert.

### 4.6 LM head
`x = norm(hc_pre(h, f_pre of layer 39))` -> `logits = f32(x_last) @ f32(head.weight)^T` -> [129280]. Untied. Sampling is outside the model (`temperature`, Gumbel max in the reference).

### 4.7 Weights per decode token (what a step reads)
Dense per layer: `wq_a` 6.6 MB + `wq_b` 41.9 MB + `wkv` 2.6 MB + `wo_a` 33.6 MB + `wo_b` 41.9 MB = 126.6 MB, shared expert 35.4 MB, at 1 byte per weight; x 40 = **6.5 GB**; head 0.66 GB (int8).
Routed experts per row: 6 x 35.4 M weights x 40 layers = 8.5 B weights = 4.4 GB at 4.125 bpw, 2.5 GB at 2.4 bpw (more rows share experts).

### 4.8 KV / state sizes (per sequence of N = 1,048,576 tokens) [V arithmetic, `budget.py`]
| Item | Entries | Bytes each | Total |
|---|---|---|---|
| compressed KV, layers 2, 8, 14 (ratio 2) | 524,288 each | 288 (512 x fp4 + 32 e4m3 scales) | 453 MB |
| compressed KV, layer 20 (ratio 1) | 1,048,576 | 288 | 302 MB |
| index keys (same four caches) | 3 x 524,288 + 1,048,576 | 68 (128 x fp4 + 4 scales) | 178 MB |
| window KV, 40 layers x 128 | 5,120 | 528 (512 fp8 + 16 scales) | 2.7 MB |
| compressor state (ratio-2 layers) | 3 | 2 x 2 x 512 x 4 | 24 KB |
| **Total per 1M sequence** | | | **0.87 GiB**; 8 x 1M = **7.0 GiB** |

KV is small because there is ONE kv head and the compressed caches exist only on the four source layers. One caveat: the indexer must score up to 1M index keys per index layer per token (68 MB read each, 8 layers).
A KV stored at its fake-quant formats (fp8 g32 window, fp4 g16 compressed, fp4 g32 index) is exactly what the reference rounds to, so it adds no error beyond the reference's.

### 4.9 MTP / DSpark (`mtp.0..2`; `DSparkBlock`, `DSparkAttention`, `forward_spec`) [V]

A block drafter, not a classic next-token MTP: it proposes 5 tokens at once.
```
at each target step (position p, main hiddens from the trunk forward):
  main_hidden = concat over layers 37,38,39 of mean_over_streams(x entering that layer)       [5120*3 = 15360]
  main_x      = mtp.0.main_norm( mtp.0.main_proj(main_hidden) )                                [5120]
  block ids   = [ next_token, 128799, 128799, 128799, 128799 ]                                 (5 slots; 128799 = the noise token)
  x           = embed(block ids) repeated to 4 streams                                         [5, 4, 5120]
  pre_mix     = one-hot stream 0
  for I in 0..2:  (x, pre_mix) = DSparkBlock_I(x, p, pre_mix, main_x)
DSparkAttention (ratio 0, theta 10000, no YaRN):
  main_kv = kv_norm(wkv(main_x)); rope at position p; fp8 g32 roundtrip; written into this layer's own 128-slot window ring at slot p mod 128
  q,kv for the 5 block rows from x (qr = q_norm(wq_a(x)); rope at positions p+1 .. p+5)
  every block row attends: all valid ring entries (min(128, p+1)) + all 5 block kv entries (non-causal inside the block); sink as usual
  prefill (p = 0 call) only seeds each MTP layer's ring from the whole prompt's main_x (main_kv of every prompt position); it computes no draft
Block structure otherwise = trunk layer: hc_mixes / attn / hc_post / hc_mixes / MoE / hc_post, with 128 routed experts, top-3, route scale 1.5, + 1 shared
head after layer mtp.2:
  x      = hc_pre(x, pre_mix); logits = head( mtp.2.norm(x) ) (trunk head, [5, 129280])
  for i in 0..4:  logits[i] += markov.embed[ids[i]] @ markov.head^T   ([256] x [129280, 256]);  ids[i+1] = sample(logits[i])      (sequential)
  confidence[i] = proj( concat(x[i] (5120, after hc_pre, before norm), markov.embed[ids[i]] (256)) )   (5376 -> 1, f32)
```
The trunk's `embed` and `head` are shared with the MTP stack (no own copies). Larry measured about 3.3 accepted drafts per pass offline (4.3 tokens/pass) and 2.1-3.3 tokens/pass live.

### 4.10 Prompt format and tokenizer [V]
- Tokenizer: `src-1017/tokenizer.json` (byte-level BPE, 128,000 + 1,283 added). Ids: `<begin>`=0, `<end>`=1, `<pad>`=2, `<System>`=128799 (same id as the DSpark noise token),
  `<fim hole/begin/end>`=128800-2, `<User>`=128803, `<Assistant>`=128804, tool-call marks 128806-14, `<think>`=128821, `</think>`=128822, `<DSML>`=128825, `<latest_reminder>`=128828,
  `<action>/<query>/<authority>/<domain>/<title>/<read_url>`=128829-32,128836,128845, image `<deepseek_image>`=129264.
  (Token strings use the fullwidth bar and the lower-eighth-block, e.g. `<｜User｜>`, `<｜begin▁of▁sentence｜>`.)
- `src-1017` has a `chat_template.jinja` (16.7 KB; thinking_mode, drop_thinking, reasoning_effort, tools) and README says the official encoder is a Python `encoding/` folder (NOT on disk). Larry's
  `tools/v41/dsv41_encoding.py` is the self-contained encoder; use it as the oracle.
- Text layout: `BOS` then per message. First turn in thinking mode starts with `<System>` + `Reasoning Effort: {1-100} (range 1-100, the higher the value, the more thorough the reasoning)\n\n`
  (low=50, high=75 default, max=100); a system message follows (also under `<System>` when it is the first message). `<User>` + text; generation header `<Assistant>` followed by
  `<think>` (thinking mode, up to the last user turn) or `</think>` (chat mode). Assistant history: `reasoning </think>` (dropped unless after the last user turn or tools are present) + answer + tool calls + `<end>`.
- Tools: DSML blocks `\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="P" string="true|false">VALUE</｜DSML｜ parameter>...</｜DSML｜ invoke>\n</｜DSML｜ calls>`; tool results go
  inside the next user turn as `<tool_result>...</tool_result>`; mid-conversation system messages use `<System>` and trigger the assistant header. Stop on `<end>` (id 1).

## 5. Weights format that fits: the numbers [V arithmetic: `budget.py`]

Routed experts = 543.58 B weights (40 x 384 x 3 x 5120 x 2304). Cards: 6 x 31.85 GiB free = **191.1 GiB** (sysman, `util::plan_card`).

| Expert format | bpw | GiB | Fits 6 cards? |
|---|---|---|---|
| FP4 E2M1 + E8M0 per 32 (the release, lossless) | 4.25 | 268.9 | no (needs ~10 cards) |
| int4 g128 + fp16 scale (our engine's) | 4.125 | 261.0 | no (about 280 GB decimal, the owner's ~275 GB figure; 9-10 cards) |
| int3 g128 / g64 | 3.125 / 3.25 | 197.8 / 205.7 | **no** (more than all six cards, before dense and KV) |
| Larry's live GSQ pack (Q3_K 29%/27%, Q2_0 33%/44%, PTQ1_0 37%/29% of gate-up/down) | 2.42 | 153.0 | yes (it is what runs now on 6 cards with a host expert pool) |
| int2 g64 + fp16 scale | 2.25 | 142.4 | yes |

Everything else that must sit on the cards (all single copies, nothing replicated):
trunk dense 8-bit incl. head 7.0 GiB (attention 4.7 + shared experts 1.3 + gates, hc, indexer, compressor, head int8 1.0), KV 8 x 1M 7.0 GiB (token-split over cards),
MTP 0.5 GiB dense + 6.5 GiB int4 experts (3.8 GiB at 2.4 bpw), reserve 0.75 GiB x 6 = 4.5 GiB, graphs and scratch (estimate 2 GiB) -> about **25-28 GiB** with MTP in VRAM (20.5 GiB without).

=> The ceiling for routed experts is **about 163-166 GiB = 2.5-2.6 bpw average** (2.65 without MTP). A uniform 3 bpw (190 GiB) does not fit on 6 cards at any setting; the owner's "2.5-3 bpw"
means in practice **2.4-2.6 bpw**. If attention is replicated on every card (see 8.2) that costs +23.5 GiB (ceiling about 2.15 bpw); replicating a 1-head KV on every card costs another +35 GiB (about 1.6 bpw).
That is why the layout decision in 8 comes before the format decision.

### 5.1 Options
- **A. Int4 g128 experts, hot set on the cards, rest in pinned host RAM.** Needs no new quant kernel: Xenithium's `ExpertStore` already keeps cold experts in host memory and reads them in place over PCIe. 6 cards hold about 65% of the 261 GiB (after 25-28 GiB of other state);
  octo has 499 GB RAM. Costs: every miss is a PCIe read (an 18.2 MB expert), Larry's own CPU expert pool is the comparison point (7-9 ms per pass on his 4-card box). Quality = int4 requant of the FP4 release (small error, RTN or GPTQ).
- **B. Fit entirely on the cards at 2.4-2.6 bpw with a per-expert mixed format.** Best speed; needs new kernels (a 2-bit and a 3-bit tile at least) and a calibrated assignment.
  Two ways to get the weights: (B1) repack Larry's calibrated GSQ pack (`V41-GSQ-1017.gguf`: Q3_K 3.44, Q2_0 2.25, PTQ1_0 1.75 bpw; tier map in `.experts.json`; the pack is already uncensored via the huihui patch; no re-calibration, ~25 GPU-hours saved)
  -> three new tile kernels; or (B2) our own GPTQ to int4/int2: only the int4 path exists in `tools/quant`, the 2-bit path is new.
- **Recommendation: A first (M3-M5, correctness on cards with the lossless or int4 weights), then B1** (the owner's "format our engine doesn't have yet" = a 2-bit/3-bit/ternary-capable tile set), keeping the tier map and `rank.bin` order of the live pack so the quality that was already measured carries over.
  A pure FP4-lossless variant (XF4: same 4 KiB tile as W4 but a 16-entry E2M1 LUT and an e8m0 byte per 32) is the cleanest first target for the correctness gates because it removes quantisation error from the comparison; it only fits as a hot subset.

### 5.2 Expert blob layouts proposed (extending `qwen38::ExpertLayout`)
Tile = 128 k x 16 n = 2048 weights.
| Name | Gate-up codes | Down codes | Scales |
|---|---|---|---|
| `X4` (exists) | W4 tiles 1024 B, s4 operand order, `[hidden/128][2*inter/16]` | `[inter/128][hidden/16]` | fp16 per 128 k: gu `[40][4608]`, down `[18][5120]` |
| `XF4` (new, lossless) | same tiles, nibble = E2M1 code | same | **e8m0 byte per 32 k**: gu `[160][4608]` B, down `[72][5120]` B -> 18.8 MB per expert |
| `X2` (new) | 2-bit tiles 512 B, `[hidden/128][2*inter/16]` | | fp16 per 64 k |
| `X3/XQ3K` (new) | per Larry's Q3_K block (110 B per 256) re-tiled | | in-block |
All keep the "one expert = one contiguous blob, stride rounded to 4 KiB" rule so hot/cold/lent placement and the per-card pointer table stay unchanged. Per-expert format = one byte in a per-layer table, as Larry's `ffn_exps_gu_type/down_type`.
All dims divide: 5120 % 128 = 0, 2304 % 128 = 18 groups, 2304 % 16 = 0, and with 6-way tensor split 2304 / 6 = 384 = 3 x 128.

## 6. Converter spec (weights on disk -> our format) [design; nothing written yet]

`xenithium-bake ds41 --src <dir> --engram <dir> --gguf <file> --out <dir> [--layers A-B]` streaming, one layer shard at a time, `nice -n 19`, `taskset 49-63,113-127`, at most 16 threads; never more than ~15 GB resident.

| Output | From | Transform |
|---|---|---|
| `config.json` (+ `xenithium` block: format ids, tier map name) | `config.json` | copy; `model_type deepseek_v41` -> new arch id `deepseek41` in the registry |
| `trunk-L*.safetensors` (dense per layer, original tensor names) | `layers.L.attn.*`, `shared_experts`, `gate`, `hc_*`, norms, compressor, indexer | fp8 x e8m0 (32x32) -> exact f32 -> BF16 (wo_a included). The engine makes int8-per-row at load (`Store::i8`) as for Qwen4, or a future fp8 path; `gate.*`, `attn_sink`, `hc_*`, norms stay f32/bf16 |
| `embed`, `head`, `norm` | top-level | copy (head: int8 rows at load) |
| `native/experts-LNN.<fmt>.tp6` (per-layer prepacked per-card blobs) | `ffn.experts.E.w{1,2,3}` fp4 + e8m0 | `XF4`: byte-repack (no arithmetic); `X4`: dequant exact then RTN/GPTQ to int4 g128; `X2/X3`: from the GSQ GGUF tier map (B1). Split with a 6-way TP of inter (384 columns each) |
| `engram.json` + `engram-L1/14` refs | `gsq1017/engram-layers.*/`, GGUF header | token map (129,280 u32), 48 primes, 8 multipliers, row format `e4m3 x 256 + e8m0 x 8` (264 B); table files referenced in place (symlink), NOT copied (196 GB); add a `Format::fp8_e8m0_g32` to `PleTable`/`RowReader` (two preads per row) |
| `engram-L*.small.safetensors` | GGUF `blk.{1,14}.engram_kv/q_norm/k_norm` (F16/F32) | the only source on disk for `wkv`, `q_weight`, `k_weight`; store as BF16/F16 dense. Verify against `model-00047/48` if they are ever fetched (a download is out of scope) |
| `runtime/dspark/` | `mtp.0..2.*` | dense as above; 128 experts per layer in the chosen expert format; markov embed/head BF16 [129280,256]; confidence proj F32 |
| `MANIFEST.json` | | sha256 per output file, source shard + tensor list, `--layers` range written |

Reader changes needed: `DType` has no `F8_E8M0` (the header parser keeps it as `unknown` with `dtype_str`, so read by string) and no FP4; add `f8_e8m0` (1 byte, value `2^(b-127)`, 0xFF = NaN) and treat `I8` + a sibling `.scale` as `fp4_e2m1_x2`.
Validation (M2, CPU): per-tensor dequant of layer 0 and 1 vs `torch` (`float8_e4m3fn`, `float8_e8m0fnu`, `float4_e2m1fn_x2`) and vs Larry's GGUF dequant; RMS error 0 for XF4.
Disk budget for this phase (1-2 layers): about 2 x (126 MB x 4 + 6.9 GB fp4 experts) < 16 GB.

## 7. Reuse map: what the Qwen4 pieces really are [V: headers and kernels read]

| Piece asked for | What exists | Verdict |
|---|---|---|
| 4-stream mixing + Sinkhorn | `kernels/residual/hc.hpp`, `arch/qwen38/hc.cpp`: 4 streams `[row][stream][hidden]`, low-rank 320 down GEMM + silu + up GEMM + gate mix, Gemma `(1+w)` norm, `res + block * 2*sigmoid(inj/S)`; HcState double buffer; `hc_mixer`, `hc_mixer_rows`, split-K prefill | **Same stream layout, different math, no Sinkhorn.** Reuse the state/double-buffer/launch skeleton and the dense-GEMM path (`hc_fn` is a 24 x 20480 f32 GEMV, small). New: `hc_mixes` (GEMV + sigmoid + 4x4 Sinkhorn x20), `hc_pre` weighted sum, `hc_post` 4x4 mix; the "pre-mix handed to the next consumer" ordering |
| Lookup table (PLE / engram) | `PleTable` + `RowReader` (row reads from shards, threads, resident or NVMe), `ple_fp8_lut`, gate kernel with kn/qn, signed-sqrt sigmoid, shared value | **Partly.** Reuse row reader, thread pool, FP8 LUT idea, the gate structure. Different: hash (compressed token map, XOR, primes: new), no conv, `q_weight*k_weight` plain product (no Gemma affine), per-32 E8M0 scales (not one global scale), 256-wide rows, 24 rows per token per layer, two layers |
| Sparse-attention indexer | `kernels/attention/qsa*.hpp`: head_dim **256** (constant), 4-token blocks, 4 index heads, 128-dim index, top-512 blocks, 2,051 selected tokens, K and V separate, NeoX rope | **Not reusable as is.** New kernels: MQA 64 x 512 with K=V, sink, 128 window + compressed KV (ratio 2/1), fp4 compressed KV, 32 x 128 fp4 indexer scoring over up to 1M entries, 2-level candidate top-k, interleaved rope + inverse rope. Reusable ideas: radix top-k select (`topk_wg.hpp`), page tables, `kQsaMax*` chunking, softmax merge |
| MoE rows | `kernels/moe/moe*.hpp`: router GEMV + route + gate_up + down + combine, W4 tiles g128, 1-64 rows, `kMoeMaxExperts` 1024, `kMoeMaxTopk` 16, hot/cold/lent blobs, `ExpertStore`, route record | **Mostly.** Change: router scoring (sqrtsoftplus + bias select + normalise + x1.5), swiglu clamp 10, weight before down in bf16, shared expert 2304 (not sigmoid-gated), 384 experts x 2304, EP/TP over 6 cards, per-expert formats |
| Word picker | `kernels/head/head.hpp` (lm head GEMV, pick, logprobs), sampler | **Reusable** with vocab 129,280, hidden 5120 (check shape limits in M3) |
| MTP | `qwen38/mtp.cpp`, `kernels/drafter/{mtp,dflash,dspine}` | Different design (DSpark block drafter with a Markov head and confidence). New code; reuse the verify/accept machinery |
| Cards | `kMaxCards = 4` (`qwen38/model.hpp:85`), pair/quad mailboxes (`comm/wire.hpp`) | **Blocker for 6 cards**: a 6-way reduce topology is new work |
| Checkpoint | `model::Checkpoint` mmap header catalog; `DenseSpec` plan; `Arch` interface; one module + one registry line | Reusable as designed (BAKE.md: "no code changes were needed" for Qwen4) |

Larry-DS code (MIT, credit line required if copied): V4.1 dense graph `tools/v41/engine/ds41_dense.cpp`, Engram `ds41_engram.cpp`, geometry `ds41_geometry.hpp`, DSpark `ds41_dspark.cpp`, Xe kernels under `src/sycl` and `tools/v41/engine/xe`,
GSQ tile decoders. It is the right reference for Xe-specific tricks (fp4 KV on SYCL: `kvfp4-ggml-sycl`, `test_ds41_kvfp4_xe.cpp`; HC mixer tests `test_ds41_hcmix.cpp`).

## 8. Design decisions and blockers for M2 and later

1. **Cards: 6, but `kMaxCards = 4`.** Both the mailbox collectives and per-card arrays assume <= 4. A 6-card step needs a new reduce (e.g. two groups of 3, or a ring over mailboxes). Open: the 2 extra B70s sit behind other PCIe switches than the 4 (peer-to-peer or host-bounced?). [A, unmeasured: no device queries allowed in this phase]
2. **Attention split.** 64 heads and 8 `o_groups` do not divide by 6. Options: (a) TP over 4 cards + 2 cards do experts only, (b) head groups 11/11/11/11/10/10 with an uneven `wo_a` group split (a group is 8 heads; 8 groups over 6 cards is also uneven), (c) data-parallel attention (replicates 4.7 GiB x 6 and KV x 6, ruled out by section 5), (d) split the very large `wq_b`/`wo_b` by rows over 6 and keep the cheap attention core replicated. Decide in M3 with the byte budget; (a)/(d) fit the budget in section 5.
3. **KV split.** One KV head means head-parallel TP replicates KV on every card (7.0 GiB x 6). Split KV by token (Qwen4 TP4's `KvShard::tokens` idea), or run attention rows data-parallel over the sequence slots (8 chats over 6 cards is uneven too).
4. **Dense precision.** Source is block-fp8 (32x32). The Qwen4 path makes int8 per row at load. Needs a KL check vs the fp8 reference at M3; keep an fp8-native option.
5. **Window across chunks** (4.4 gap) and **fp4 KV round-trip equivalence**: both need goldens.
6. **Host-side Engram**: 12 KB per token random reads from 2 x 95 GiB (decode: 48 rows; a 4,096-token prefill chunk: ~200k rows). Larry measures SSD random read latency as the cost; prefetch before the forward starts (the hash depends on ids only). Put the tables on the fastest drive; RAM (499 GB) can hold both fully (190 GiB) if page cache is allowed.
7. **Order of correctness work (CPU only until the card-safety question is settled):** M2 loader + converter + CPU golden (torch CPU fallbacks in Larry's `tools/v41/torch_kernels/kernel.py` run `model.py`'s math layer by layer; run with devices hidden, e.g. `ZE_AFFINITY_MASK=` and `CUDA_VISIBLE_DEVICES=`, no `intel_extension`);
   M3 attention+HC+MoE kernels per layer vs golden on 1 card (only after the PCIe SERR cause is known); M4 6-card layout and comm; M5 full model + Engram + MTP; M6 expert tier (A then B1).
   Gate for each: layer output cosine and routing agreement (top-6 set), not cosine alone (the router amplifies small errors ~14x per JigSawPT).

## 9. Not done / open [A]
- No tensor data was read, only headers (plus the GGUF header). The nibble order and E8M0 convention are confirmed by Larry's converter comment ("low nibble = even index") and torch's `float4_e2m1fn_x2`, but a dequant test on real bytes is M2's first test.
- Engram `wkv/q/k` fp8 originals are unavailable; the GGUF's F16 dequant is the only source (it was dequantised by Larry's tool; trust it after the M2 end-to-end check).
- YaRN attention-factor and exact `fp4_act_quant` rounding (round-half cases) need parity tests against `kernel.py`.
- Per-step cost estimate (bytes per token 6.5 GB dense + 2.5-4.4 GB experts per row on 6 cards) says a floor near 2-3 ms; the live engine does 75 tok/s (13 ms). A real estimate needs card measurements, not allowed now.
- Sergio's xe-serve not on disk: no licence read, no code used.

## 10. Reproducing the facts (all read-only, CPU)
`hdrdump.py <dir> <out.json>` (streaming safetensors headers), `gguf_hdr.py <file.gguf>` (header + tensor table, no data), `budget.py` (all byte numbers in sections 4.7, 4.8, 5), `engram_primes.py` (primes + multipliers check).
All in `~/claude-jobs/c220-xen-deepseek/` and mirrored to `~/octoserver-tests/xenithium-upgrades/xen-ds41/docs/ds41/` (uncommitted).
