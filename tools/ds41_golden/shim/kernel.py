"""Plain-PyTorch CPU stand-in for DeepSeek's tilelang `kernel.py` (MIT, DeepSeek).

Our port on Xenithium (Niluthon, Apache-2.0). This file is written by us from the *behaviour* of the
reference kernels (vendor/deepseek_ref reads `from kernel import ...`; tilelang and a GPU are not available
here). Every function mirrors the semantics of the matching tilelang kernel, including its rounding steps:

  act_quant       block absmax (fp32), ue8m0 pow2 scale = 2^ceil(log2(max(amax,1e-4)/448)), x/s clamp +-448,
                  cast e4m3fn (RNE), inplace -> back to fp32, * s, cast to input dtype
  fp4_act_quant   e2m1 values (RNE ties-to-even-code), E8M0 scale (block 32, indexer) or E4M3 scale (block 16,
                  compressed KV; scale = e4m3(amax/6), amax floor 6*2^-9)
  fp8_gemm        dequant to fp32/fp64, matmul, cast to default dtype (bf16)
  fp4_gemm        same, with fp4 nibbles unpacked in NIBBLE_ORDER ("lo" = low nibble is the even k index)
  sparse_attn     blockwise (64 slots) online softmax exactly like the tilelang loop, P rounded to bf16 before
                  the PV product, sink only in the denominator, -1e30 initial max, bf16 output
  hc_split_sinkhorn  pre/post sigmoid, comb softmax(+eps) then column then 19 x (row, col) normalisations

Global switches (module attributes, set by the driver):
  FAKEQUANT   True  -> inplace act_quant / fp4_act_quant do the fp8/fp4 round trip (as the reference does)
              False -> they are no-ops (the "fake quant off" variant); non-inplace act_quant inside linear() stays
  NIBBLE_ORDER "lo" | "hi"
  GEMM_ACC    torch.float32 | torch.float64
"""
import torch

_einsum = torch.einsum  # bound at import: the driver patches torch.einsum to record, our internals must not be recorded

FAKEQUANT = True
NIBBLE_ORDER = "lo"
GEMM_ACC = torch.float32

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_FP4_LUT = torch.cat([_E2M1, -_E2M1])  # code 0..7 positive, 8..15 negative (sign = bit 3)

FP8_MAX = 448.0


def _log2_ceil_f32(x: torch.Tensor) -> torch.Tensor:
    """ceil(log2(x)) from the float32 bit pattern (same as kernel.fast_log2_ceil), x > 0 normal."""
    bits = x.contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    return (exp - 127 + (man != 0).to(torch.int32)).to(torch.int32)


def _pow2(e: torch.Tensor) -> torch.Tensor:
    return ((e + 127) << 23).to(torch.int32).view(torch.float32)


def _round_scale(amax: torch.Tensor, inv: float) -> torch.Tensor:
    return _pow2(_log2_ceil_f32(amax * torch.tensor(inv, dtype=torch.float32)))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    N = x.size(-1)
    assert N % block_size == 0
    if inplace and not FAKEQUANT:
        return x
    z = x.float().unflatten(-1, (N // block_size, block_size))
    amax = z.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    if scale_fmt is not None:
        s = _round_scale(amax, 1.0 / FP8_MAX)
    else:
        s = amax * torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)
    y8 = (z / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        out = (y8.float() * s).flatten(-2).to(x.dtype)
        x.copy_(out)
        return x
    sc = s.squeeze(-1).to(scale_dtype)
    return y8.flatten(-2).contiguous(), sc.contiguous()


def _fp4_round(v: torch.Tensor) -> torch.Tensor:
    """Round float32 values (already clamped to +-6) to the e2m1 grid: nearest, ties to the even code."""
    a = v.abs()
    # thresholds between grid points; tie -> even code (codes 0,2,4,6 = 0,1,2,4)
    #   0.25->0.0  0.75->1.0  1.25->1.0  1.75->2.0  2.5->2.0  3.5->4.0  5.0->4.0
    code = torch.zeros_like(a, dtype=torch.int64)
    code += (a > 0.25).long()
    code += (a >= 0.75).long()
    code += (a > 1.25).long()
    code += (a >= 1.75).long()
    code += (a > 2.5).long()
    code += (a >= 3.5).long()
    code += (a > 5.0).long()
    mag = _E2M1[code]
    return torch.where(v < 0, -mag, mag)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    N = x.size(-1)
    assert N % block_size == 0
    if inplace and not FAKEQUANT:
        return x
    z = x.float().unflatten(-1, (N // block_size, block_size))
    amax = z.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6 * 2.0 ** -9)
        s = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(6 * 2.0 ** -126)
        s = _round_scale(amax, 1.0 / 6.0)
    q = _fp4_round((z / s).clamp(-6.0, 6.0))
    if inplace:
        x.copy_((q * s).flatten(-2).to(x.dtype))
        return x
    raise NotImplementedError("non-inplace fp4_act_quant is not used by the model")


def _deq_fp8_weight(w, s, block):
    """w [N,K] fp8, s [ceil(N/b), ceil(K/b)] e8m0 -> float32 [N,K]"""
    N, K = w.shape
    sf = s.float()
    sf = sf.repeat_interleave(block, 0)[:N].repeat_interleave(block, 1)[:, :K]
    return w.float() * sf


def unpack_fp4(b_u8: torch.Tensor, order: str = None) -> torch.Tensor:
    """b_u8 [N, K/2] uint8 -> codes -> float32 values [N, K]."""
    order = order or NIBBLE_ORDER
    lo = (b_u8 & 0x0F).long()
    hi = (b_u8 >> 4).long()
    first, second = (lo, hi) if order == "lo" else (hi, lo)
    out = torch.stack([_FP4_LUT[first], _FP4_LUT[second]], dim=-1)
    return out.flatten(-2)


def _deq_fp4_weight(b, s):
    u8 = b.view(torch.uint8) if b.dtype != torch.uint8 else b
    v = unpack_fp4(u8)  # [N,K]
    N, K = v.shape
    sf = s.float()  # [N,K/32]
    return (v.unflatten(-1, (K // 32, 32)) * sf.unsqueeze(-1)).flatten(-2)


def _mm(a_f, w_f, out_dtype):
    acc = GEMM_ACC
    c = torch.matmul(a_f.to(acc), w_f.to(acc).t())
    return c.to(out_dtype)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    K = a.size(-1)
    M = a.numel() // K
    af = a.view(M, K).float().unflatten(-1, (K // block_size, block_size))
    af = (af * a_s.view(M, -1).float().unsqueeze(-1)).flatten(-2)
    wf = _deq_fp8_weight(b, b_s, block_size)
    c = _mm(af, wf, torch.get_default_dtype())
    return c.view(*a.size()[:-1], b.size(0))


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    K = a.size(-1)
    M = a.numel() // K
    af = a.view(M, K).float().unflatten(-1, (K // act_block_size, act_block_size))
    af = (af * a_s.view(M, -1).float().unsqueeze(-1)).flatten(-2)
    wf = _deq_fp4_weight(b, b_s)
    c = _mm(af, wf, torch.get_default_dtype())
    return c.view(*a.size()[:-1], b.size(0))


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    b, s, _ = mixes.size()
    m = mixes.float().reshape(-1, (2 + hc_mult) * hc_mult)
    hc = hc_mult
    pre = torch.sigmoid(m[:, :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[:, hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[:, 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).view(-1, hc, hc)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, qchunk=64):
    """q [b,m,h,d] bf16, kv [b,n,d] bf16, attn_sink [h] fp32, topk_idxs [b,m,topk] int32 (-1 = none)."""
    b, m, h, d = q.shape
    topk = topk_idxs.size(-1)
    block = 64
    nblk = (topk + block - 1) // block
    scale = torch.tensor(softmax_scale, dtype=torch.float32)
    out = torch.empty(b, m, h, d, dtype=q.dtype)
    kvf = kv.float()
    sink = attn_sink.float()
    for bi in range(b):
        for q0 in range(0, m, qchunk):
            q1 = min(m, q0 + qchunk)
            qf = q[bi, q0:q1].float()  # [c,h,d]
            c = q1 - q0
            acc_o = torch.zeros(c, h, d)
            sum_exp = torch.zeros(c, h)
            smax = torch.full((c, h), -1e30)
            for t in range(nblk):
                idx = topk_idxs[bi, q0:q1, t * block:(t + 1) * block].long()  # [c,<=64]
                valid = idx != -1
                kvg = kvf[bi][idx.clamp_min(0)]  # [c,k,d]
                kvg = kvg * valid.unsqueeze(-1)
                s = _einsum("chd,ckd->chk", qf, kvg)
                s = s.masked_fill(~valid.unsqueeze(1), float("-inf")) * scale
                prev = smax
                smax = torch.maximum(prev, s.amax(-1))
                sc = torch.exp(prev - smax)
                p = torch.exp(s - smax.unsqueeze(-1))
                sum_exp = sum_exp * sc + p.sum(-1)
                pb = p.to(torch.bfloat16).float()
                acc_o = acc_o * sc.unsqueeze(-1) + _einsum("chk,ckd->chd", pb, kvg)
            sum_exp = sum_exp + torch.exp(sink - smax)
            out[bi, q0:q1] = (acc_o / sum_exp.unsqueeze(-1)).to(q.dtype)
    return out
