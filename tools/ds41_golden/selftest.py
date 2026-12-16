#!/usr/bin/env python3
"""Self-test of shim/kernel.py against independent float64 / numpy math, plus a real-weight linear check.
Host only. usage: selftest.py [--real]   (--real also loads layer-0 wq_a / an fp4 expert row from the checkpoint)"""
import os, sys, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "shim")); sys.path.insert(0, os.path.join(HERE, "vendor", "deepseek_ref"))
import numpy as np, torch
import kernel as K

torch.manual_seed(0)
npass = nfail = 0
def check(name, ok, info=""):
    global npass, nfail
    if ok: npass += 1
    else: nfail += 1
    print(("PASS " if ok else "FAIL ") + name + (" " + info if info else ""))

# 1 fp4 grid, ties to even code
g = torch.tensor([0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7.0])
exp = torch.tensor([0, 0, .5, 1, 1, 1, 1.5, 2, 2, 2, 3, 4, 4, 4, 6, 6.0])
r = K._fp4_round(g.clamp(max=6)); check("fp4 round grid+ties (positive)", torch.equal(r, exp), str(r.tolist()))
check("fp4 round sign", torch.equal(K._fp4_round(-g.clamp(max=6)), -exp))
# 2 nibble unpack
b = torch.tensor([[0x21, 0x73]], dtype=torch.uint8)  # low nibble 1 -> 0.5, high 2 -> 1.0 ; low 3 -> 1.5, high 7 -> 6
check("unpack lo-first", unpack := torch.equal(K.unpack_fp4(b, "lo"), torch.tensor([[0.5, 1.0, 1.5, 6.0]])))
check("unpack hi-first", torch.equal(K.unpack_fp4(b, "hi"), torch.tensor([[1.0, 0.5, 6.0, 1.5]])))
# 3 act_quant inplace vs float64 reference of the same recipe
x = (torch.randn(5, 256) * torch.tensor([1, 10, 100, 0.01, 3.0]).unsqueeze(1)).to(torch.bfloat16)
x0 = x.clone(); K.FAKEQUANT = True
K.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, True)
ok = True
for i in range(5):
    for j in range(8):
        blk = x0[i, j * 32:(j + 1) * 32].double()
        amax = max(blk.abs().max().item(), 1e-4)
        s = 2.0 ** math.ceil(math.log2(amax / 448.0))
        y = torch.clamp(blk / s, -448, 448).float().to(torch.float8_e4m3fn).double() * s
        ok &= torch.equal(y.float().to(torch.bfloat16), x[i, j * 32:(j + 1) * 32])
check("act_quant inplace == float64 recipe (pow2 scale, e4m3)", ok)
yq, sq = K.act_quant(x0, 32, "ue8m0", torch.float8_e8m0fnu, False)
check("act_quant non-inplace dtype/scale shape", yq.dtype == torch.float8_e4m3fn and sq.dtype == torch.float8_e8m0fnu and sq.shape == (5, 8))
rel = ((yq.float().unflatten(-1, (8, 32)) * sq.float().unsqueeze(-1)).flatten(-2) - x0.float()).abs().max() / x0.float().abs().max()
check("act_quant dequant error < 2^-4 of max", rel < 0.07, f"{rel:.4f}")
# 4 fp4 quant e8m0 + e4m3 scale: values on grid*scale, idempotent
for blk, sd in ((32, torch.float8_e8m0fnu), (16, torch.float8_e4m3fn)):
    z = torch.randn(4, 128).to(torch.bfloat16); z0 = z.clone()
    K.fp4_act_quant(z, blk, True, sd); z1 = z.clone(); K.fp4_act_quant(z, blk, True, sd)
    check(f"fp4_act_quant block {blk} {sd} idempotent", torch.equal(z1, z))
    levels = z1.float().unflatten(-1, (128 // blk, blk))
    nz = (levels.abs().amax(-1) > 0).all()
    check(f"fp4_act_quant block {blk} {sd} at most 8 magnitudes per block", all(len(torch.unique(l.abs())) <= 8 for l in levels.reshape(-1, blk)))
    check(f"fp4_act_quant block {blk} error bounded", ((z1.float() - z0.float()).abs().max() < 1.5 * z0.float().abs().max() / 6 * 2))
z = torch.zeros(1, 32, dtype=torch.bfloat16); K.fp4_act_quant(z, 32, True); check("fp4_act_quant all-zero block stays zero", z.abs().max() == 0)
# 5 FAKEQUANT off
K.FAKEQUANT = False; w = torch.randn(2, 64).to(torch.bfloat16); w0 = w.clone()
K.act_quant(w, 32, "ue8m0", torch.float8_e8m0fnu, True); K.fp4_act_quant(w, 32, True)
check("FAKEQUANT=False makes inplace quant a no-op", torch.equal(w, w0)); K.FAKEQUANT = True
# 6 sinkhorn vs numpy float64
def sink_np(mixes, sc, base, hc=4, it=20, eps=1e-6):
    m = mixes.astype(np.float64)
    sg = lambda v: 1 / (1 + np.exp(-v))
    pre = sg(m[:hc] * sc[0] + base[:hc]) + eps; post = 2 * sg(m[hc:2 * hc] * sc[1] + base[hc:2 * hc])
    c = (m[2 * hc:] * sc[2] + base[2 * hc:]).reshape(hc, hc)
    c = np.exp(c - c.max(1, keepdims=True)); c = c / c.sum(1, keepdims=True) + eps
    c = c / (c.sum(0, keepdims=True) + eps)
    for _ in range(it - 1):
        c = c / (c.sum(1, keepdims=True) + eps); c = c / (c.sum(0, keepdims=True) + eps)
    return pre, post, c
mx = torch.randn(1, 3, 24); sc = torch.tensor([0.5, 0.7, 1.3]); bs = torch.randn(24)
pre, post, comb = K.hc_split_sinkhorn(mx, sc, bs)
ok = True
for t in range(3):
    p0, q0, c0 = sink_np(mx[0, t].numpy(), sc.numpy(), bs.numpy())
    ok &= np.abs(pre[0, t].numpy() - p0).max() < 1e-5 and np.abs(post[0, t].numpy() - q0).max() < 1e-5 and np.abs(comb[0, t].numpy() - c0).max() < 1e-5
check("hc_split_sinkhorn == numpy float64", ok)
check("sinkhorn comb ~doubly stochastic", (comb.sum(-1) - 1).abs().max() < 1e-3 and (comb.sum(-2) - 1).abs().max() < 1e-3)
# 7 sparse_attn vs float64 naive (with sink, window+compressed indices incl -1, 150 slots = 3 blocks)
b, m, h, d, n = 1, 5, 4, 64, 200
q = torch.randn(b, m, h, d).to(torch.bfloat16); kv = torch.randn(b, n, d).to(torch.bfloat16); sink = torch.randn(h)
idx = torch.randint(0, n, (b, m, 150), dtype=torch.int32); idx[:, :, 100:120] = -1; idx[0, 2, :] = -1; idx[0, 2, 7] = 5
sc_ = d ** -0.5
o = K.sparse_attn(q, kv, sink, idx, sc_)
ref = torch.zeros(b, m, h, d, dtype=torch.float64)
for qi in range(m):
    ii = idx[0, qi][idx[0, qi] >= 0].long()
    s = torch.einsum("hd,kd->hk", q[0, qi].double(), kv[0, ii].double()) * sc_
    mxs = torch.maximum(s.amax(-1), sink.double())
    e = torch.exp(s - mxs[:, None]); den = e.sum(-1) + torch.exp(sink.double() - mxs)
    ref[0, qi] = (e / den[:, None]) @ kv[0, ii].double()
err = (o.double() - ref).abs().max() / ref.abs().max()
check("sparse_attn vs float64 naive (rel max err < 2e-2, bf16 P)", err < 2e-2, f"{err:.4f}")
# 8 gemm dequant paths vs float64
a = torch.randn(7, 128).to(torch.bfloat16)
aq, as_ = K.act_quant(a, 32, "ue8m0", torch.float8_e8m0fnu, False)
w8 = torch.randn(64, 128).clamp(-4, 4).to(torch.float8_e4m3fn); ws = (2.0 ** torch.randint(-6, -2, (2, 4)).float()).to(torch.float8_e8m0fnu)
c = K.fp8_gemm(aq, as_, w8, ws, torch.float8_e8m0fnu, 32)
af = (aq.float().unflatten(-1, (4, 32)) * as_.float().unsqueeze(-1)).flatten(-2).double()
wf = (w8.float() * ws.float().repeat_interleave(32, 0).repeat_interleave(32, 1)).double()
check("fp8_gemm == float64 dequant matmul (bf16 out)", torch.equal(c, (af @ wf.t()).to(torch.bfloat16)) or ((c.double() - af @ wf.t()).abs().max() < 0.02 * (af @ wf.t()).abs().max()))
w4 = torch.randint(0, 256, (32, 64), dtype=torch.uint8); s4 = (2.0 ** torch.randint(-4, 0, (32, 4)).float()).to(torch.float8_e8m0fnu)
c4 = K.fp4_gemm(aq, as_, w4, s4, torch.float8_e8m0fnu, 32)
v = K.unpack_fp4(w4, "lo").double(); v = (v.unflatten(-1, (4, 32)) * s4.float().double().unsqueeze(-1)).flatten(-2)
check("fp4_gemm == float64 dequant matmul", ((c4.double() - af @ v.t()).abs().max() < 0.02 * (af @ v.t()).abs().max()))
c4h = K.fp4_gemm(aq, as_, w4, s4, torch.float8_e8m0fnu, 32)
K.NIBBLE_ORDER = "hi"; c4h = K.fp4_gemm(aq, as_, w4, s4, torch.float8_e8m0fnu, 32); K.NIBBLE_ORDER = "lo"
check("nibble order switch changes the result", not torch.equal(c4, c4h))
print(f"\n{npass} passed, {nfail} failed")
sys.exit(1 if nfail else 0)
