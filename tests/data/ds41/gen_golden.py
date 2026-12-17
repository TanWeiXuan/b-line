#!/usr/bin/env python3
"""Golden data for tests/host/ds41_ref.cpp: small random inputs and the expected outputs of every host reference op.

HONEST STATUS: the DeepSeek reference (ref/model.py, kernel.py, engram.py) needs torch (and tilelang for the two kernels);
torch is not installed on omarchy or octo and nothing may be installed in this phase. So this file is a by-hand NUMPY PORT of
the reference formulas written in the reference's own batch (tensor) style, in float64, with no fake-quantisation. It shares
no code with the C++ (which loops one token at a time). When torch exists, replace the numpy bodies by calls into ref/ and
keep the file format; the C++ test does not change.

Usage: gen_golden.py OUT.txt   (deterministic: numpy default_rng seeds are fixed)
NOTE (xen-ds41-m2-fixes): top-k selection now calls torch.topk (CPU, float32) so ties match the reference; run with a python that has numpy + torch.
File format: repeated  `name count` newline, then `count` numbers on one line (inputs are float32-exact, so C++ casts losslessly).
"""
import math
import sys

import numpy as np
import torch  # only for torch.topk: the reference breaks score ties the way torch CPU does (xen-ds41-m2-fixes); everything else stays numpy float64

def torch_topk(row, k, sorted_=True):
    """ids of the k largest of a 1-D row, tie order of torch.topk on the float32 row (what the reference and the C++ port see)."""
    return torch.tensor(np.asarray(row, dtype=np.float32)).topk(int(k), dim=-1, sorted=sorted_).indices.numpy()


rng = np.random.default_rng(4100)
OUT = {}


def f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def R(*shape, scale=1.0):
    return f32(rng.standard_normal(shape) * scale)


def put(name, a):
    OUT[name] = np.asarray(a, dtype=np.float64).reshape(-1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def rms(x, w, eps):
    return w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps))


# ---------------------------------------------------------------- formats
def e4m3(code):
    s, e, m = code >> 7, (code >> 3) & 15, code & 7
    if e == 15 and m == 7:
        return float("nan")
    v = (m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
    return -v if s else v


def formats():
    put("fmt.e4m3", np.array([e4m3(c) for c in range(256)]))
    put("fmt.e2m1", np.array([(-1 if n & 8 else 1) * [0, .5, 1, 1.5, 2, 3, 4, 6][n & 7] for n in range(16)]))
    put("fmt.e8m0", np.array([2.0 ** (b - 127) for b in range(255)]))
    # one fp4 row: 64 values, packed low nibble = even index
    nib = rng.integers(0, 16, size=64)
    sc = rng.integers(120, 130, size=2)
    packed = np.array([nib[2 * i] | (nib[2 * i + 1] << 4) for i in range(32)])
    put("fp4.packed", packed)
    put("fp4.scales", sc)
    put("fp4.expect", np.array([(-1 if nib[i] & 8 else 1) * [0, .5, 1, 1.5, 2, 3, 4, 6][nib[i] & 7] * 2.0 ** (sc[i // 32] - 127) for i in range(64)]))
    codes = rng.integers(0, 127, size=64)  # no NaN codes (positive half)
    sc8 = rng.integers(120, 130, size=2)
    put("fp8.codes", codes)
    put("fp8.scales", sc8)
    put("fp8.expect", np.array([e4m3(int(codes[i])) * 2.0 ** (sc8[i // 32] - 127) for i in range(64)]))


# ---------------------------------------------------------------- hyper-connections
def hc_split(mixes, scale, base, hc, iters, eps):
    pre = sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = mixes[:, 2 * hc:].reshape(-1, hc, hc) * scale[2] + base[2 * hc:].reshape(hc, hc)
    comb = softmax(comb, -1) + eps
    comb = comb / (comb.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + eps)
        comb = comb / (comb.sum(-2, keepdims=True) + eps)
    return pre, post, comb


def hc():
    d, h, iters, eps, neps = 32, 4, 20, 1e-6, 1e-20
    x = R(1, h, d)
    fn = R((2 + h) * h, h * d, scale=0.05)
    scale, base = R(3, scale=0.5) + 0.3, R((2 + h) * h, scale=0.3)
    xf = x.reshape(1, -1)
    mixes = (xf @ fn.T) * (1.0 / np.sqrt((xf * xf).mean(-1, keepdims=True) + neps))
    pre, post, comb = hc_split(mixes, scale, base, h, iters, eps)
    y = (pre[:, :, None] * x).sum(1)  # [1, d]
    sub = R(1, d)  # a sublayer output
    out = post[:, :, None] * sub[:, None, :] + (comb[:, :, :, None] * x[:, :, None, :]).sum(1)  # sum over the SOURCE stream j (torch: dim 2 with the seq axis present)
    for k, v in [("x", x), ("fn", fn), ("scale", scale), ("base", base), ("pre", pre), ("post", post), ("comb", comb), ("y", y), ("sub", sub), ("out", out)]:
        put("hc." + k, v)


# ---------------------------------------------------------------- rope
def freqs_table(dim, seqlen, orig, base, factor, bf, bs):
    f = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    if orig > 0:
        cd = lambda r: dim * math.log(orig / (r * 2 * math.pi)) / (2 * math.log(base))
        low, high = max(math.floor(cd(bf)), 0), min(math.ceil(cd(bs)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / max(high - low, 1e-3), 0, 1)
        smooth = 1 - ramp
        f = f / factor * (1 - smooth) + f * smooth
    return np.exp(1j * np.outer(np.arange(seqlen), f)), f


def rope(x, fc, inverse=False):  # x [..., rd] adjacent pairs as complex, fc [..., rd/2] broadcastable
    c = x[..., 0::2] + 1j * x[..., 1::2]
    if inverse:
        fc = np.conj(fc)
    y = c * fc
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = y.real, y.imag
    return out


def ropes():
    for tag, (orig, base, factor) in {"plain": (0, 10000.0, 16), "yarn": (65536, 160000.0, 16), "yarn_small": (4096, 160000.0, 16)}.items():
        fc, f = freqs_table(64, 128, orig, base, factor, 32, 1)
        put(f"rope.{tag}.freqs", f)
        x = R(64)
        put(f"rope.{tag}.x", x)
        put(f"rope.{tag}.fwd", rope(x, fc[37]))
        put(f"rope.{tag}.inv", rope(x, fc[37], True))


# ---------------------------------------------------------------- compressor
def compressor():
    d, n, D = 12, 7, 20
    for ratio in (2, 3):  # 3 exercises a partial tail; the model only has 2
        x = R(n, D)
        wkv, wg, nw = R(d, D, scale=0.4), R(d, D, scale=0.4), 1 + R(d, scale=0.1)
        kv, score = x @ wkv.T, x @ wg.T
        cut = n - n % ratio
        g = (kv[:cut].reshape(-1, ratio, d) * softmax(score[:cut].reshape(-1, ratio, d), 1)).sum(1)
        put(f"comp{ratio}.x", x), put(f"comp{ratio}.wkv", wkv), put(f"comp{ratio}.wgate", wg), put(f"comp{ratio}.norm", nw)
        put(f"comp{ratio}.pooled", g)
        put(f"comp{ratio}.out", rms(g, nw, 1e-20))
    x = R(5, 20)
    wkv, nw = R(12, 20, scale=0.4), 1 + R(12, scale=0.1)
    put("comp1.x", x), put("comp1.wkv", wkv), put("comp1.norm", nw)
    put("comp1.out", rms(x @ wkv.T, nw, 1e-20))


# ---------------------------------------------------------------- attention stack
CFG = dict(D=24, H=4, hd=16, rd=8, q_lora=12, groups=2, o_lora=6, window=8, ih=3, idim=16, itopk=5, cblocks=4, cblock=2, n=40)
YARN = dict(orig=4096, factor=16.0, fast=32.0, slow=1.0)
LAYERS = {  # name: (ratio, kv_source, index_source, index_keys, cand_source, uses_cand, rope_base)
    "W": (0, 0, 0, 0, 0, 0, 10000.0),
    "A": (2, 1, 1, 1, 0, 0, 160000.0),
    "B": (2, 0, 0, 0, 0, 0, 160000.0),
    "C": (1, 1, 1, 1, 1, 0, 160000.0),
    "Dd": (1, 0, 1, 0, 0, 1, 160000.0),
    "E": (1, 0, 0, 0, 0, 0, 160000.0),
}


def window_idxs(window, n):
    end = np.arange(n)[:, None]
    idxs = np.maximum(end - window + 1, 0) + np.arange(min(n, window))
    return np.where(idxs > end, -1, idxs)


def select_blocks(logits, clen, topk_blocks, bsz):  # logits [n, w], clen [n]
    n, width = logits.shape
    pad = np.full((n, -width % bsz), -np.inf)
    sc = np.concatenate([logits, pad], 1).reshape(n, -1, bsz).max(-1)
    nb = sc.shape[1]
    last = (clen - 1) // bsz  # numpy floor division: python semantics
    sc = np.where(np.arange(nb)[None, :] == last[:, None], np.inf, sc)
    keep = np.zeros_like(sc, dtype=bool)
    for i in range(n):
        order = torch_topk(sc[i], min(topk_blocks, nb))
        for j in order:
            if sc[i, j] > -np.inf:
                keep[i, j] = True
    return np.repeat(keep, bsz, axis=1)[:, :width]


def attention(x, W, spec, shared):
    c = CFG
    n, H, hd, rd, ratio = c["n"], c["H"], c["hd"], c["rd"], spec["ratio"]
    fcT, _ = freqs_table(rd, n, YARN["orig"] if ratio else 0, spec["base"], YARN["factor"], YARN["fast"], YARN["slow"])
    eps = 1e-20
    qr = rms(x @ W["wq_a"].T, W["q_norm"], eps)
    q = (qr @ W["wq_b"].T).reshape(n, H, hd)
    q[..., -rd:] = rope(q[..., -rd:], fcT[:, None, :])
    kv = rms(x @ W["wkv"].T, W["kv_norm"], eps)
    kv[..., -rd:] = rope(kv[..., -rd:], fcT)
    win = window_idxs(c["window"], n)
    kv_all, topk = kv, win
    if ratio:
        g = n // ratio
        latent = None
        if spec["kv_source"]:
            xs, kvp, sc = x, x @ W["comp_wkv"].T, None
            if ratio == 1:
                latent = rms(kvp, W["comp_norm"], eps)
            else:
                sc = x @ W["comp_wgate"].T
                cut = n - n % ratio
                pooled = (kvp[:cut].reshape(-1, ratio, hd) * softmax(sc[:cut].reshape(-1, ratio, hd), 1)).sum(1)
                latent = rms(pooled, W["comp_norm"], eps)
        if spec["index_source"]:
            if spec["index_keys"]:
                k = rms(latent @ W["idx_wk"].T, W["idx_knorm"], eps)
                fk = fcT[: n - n % ratio : ratio]
                k[..., -rd:] = rope(k[..., -rd:], fk)
                shared["index_k"] = k
            iq = (qr @ W["idx_wq_b"].T).reshape(n, c["ih"], c["idim"])
            iq[..., -rd:] = rope(iq[..., -rd:], fcT[:, None, :])
            wts = (x @ W["idx_wproj"].T) * (c["idim"] ** -0.5 * c["ih"] ** -0.5)
            score = np.einsum("shd,td->sht", iq, shared["index_k"][:g])
            score = (np.maximum(score, 0) * wts[:, :, None]).sum(1)  # [n, g]
            clen = (np.arange(1, n + 1) // ratio)
            score = np.where(np.arange(g)[None, :] >= clen[:, None], -np.inf, score)
            if spec["cand_source"]:
                shared["cand"] = select_blocks(score, clen, c["cblocks"], c["cblock"])
            elif spec["uses_cand"]:
                score = np.where(~shared["cand"], -np.inf, score)
            kk = min(c["itopk"], g)
            ids = np.zeros((n, kk), dtype=np.int64)
            for i in range(n):
                ids[i] = np.sort(torch_topk(score[i], kk, False))
            shared["topk"] = np.where(ids < clen[:, None], ids + n, -1)
        if spec["kv_source"]:
            lat = latent.copy()
            lat[..., -rd:] = rope(lat[..., -rd:], fcT[: n - n % ratio : ratio])
            shared["compress_kv"] = lat
        kv_all = np.concatenate([kv, shared["compress_kv"][:g]], 0)
        topk = np.concatenate([win, shared["topk"]], 1)
    out = np.zeros((n, c["D"]))
    scale = hd ** -0.5
    for i in range(n):
        idx = topk[i][topk[i] >= 0]
        K = kv_all[idx]  # K = V
        s = np.einsum("hd,md->hm", q[i], K) * scale
        logits = np.concatenate([s, W["sink"][:, None]], 1)  # sink: denominator only
        p = softmax(logits, 1)[:, : len(idx)]
        o = p @ K  # [H, hd]
        o[..., -rd:] = rope(o[..., -rd:], fcT[i], True)
        og = o.reshape(c["groups"], -1)  # group g = heads g*H/G ..
        wa = W["wo_a"].reshape(c["groups"], c["o_lora"], -1)
        r = np.einsum("gd,grd->gr", og, wa).reshape(-1)
        out[i] = r @ W["wo_b"].T
    return out, topk


def attention_stack():
    c = CFG
    D, H, hd, ql, G, ol = c["D"], c["H"], c["hd"], c["q_lora"], c["groups"], c["o_lora"]
    shared = {}
    put("attn.cfg", np.array([c[k] for k in ("D", "H", "hd", "rd", "q_lora", "groups", "o_lora", "window", "ih", "idim", "itopk", "cblocks", "cblock", "n")]))
    put("attn.yarn", np.array([YARN["orig"], YARN["factor"], YARN["fast"], YARN["slow"]]))
    for name, (ratio, kvs, ixs, ixk, cs, uc, base) in LAYERS.items():
        spec = dict(ratio=ratio, kv_source=kvs, index_source=ixs, index_keys=ixk, cand_source=cs, uses_cand=uc, base=base)
        W = dict(wq_a=R(ql, D, scale=0.4), q_norm=1 + R(ql, scale=0.1), wq_b=R(H * hd, ql, scale=0.5), wkv=R(hd, D, scale=0.4), kv_norm=1 + R(hd, scale=0.1),
                 wo_a=R(G * ol, H * hd // G, scale=0.2), wo_b=R(D, G * ol, scale=0.3), sink=R(H, scale=0.5))
        if kvs:
            W.update(comp_wkv=R(hd, D, scale=0.4), comp_norm=1 + R(hd, scale=0.1))
            if ratio > 1:
                W.update(comp_wgate=R(hd, D, scale=0.4))
        if ixs:
            W.update(idx_wq_b=R(c["ih"] * c["idim"], ql, scale=0.5), idx_wproj=R(c["ih"], D, scale=0.4))
            if ixk:
                W.update(idx_wk=R(c["idim"], hd, scale=0.5), idx_knorm=1 + R(c["idim"], scale=0.1))
        x = R(c["n"], D)
        out, topk = attention(x, W, spec, shared)
        put(f"attn.{name}.spec", np.array([ratio, kvs, ixs, ixk, cs, uc, base]))
        put(f"attn.{name}.x", x)
        for k, v in W.items():
            put(f"attn.{name}.{k}", v)
        put(f"attn.{name}.out", out)
        put(f"attn.{name}.topk", topk)  # window ids then compressed ids
        if cs:
            put(f"attn.{name}.cand", shared["cand"].astype(np.float64))
        if ixs and ixk:
            put(f"attn.{name}.index_k", shared["index_k"])
        if kvs:
            put(f"attn.{name}.compress_kv", shared["compress_kv"])


# ---------------------------------------------------------------- MoE
def moe():
    d, inter, E, topk, limit, rscale = 24, 16, 12, 4, 1.5, 1.5
    x = R(d, scale=2.0)
    gw, bias = R(E, d, scale=0.5), R(E, scale=0.3)
    z = gw @ x
    sp = np.where(z > 20, z, np.log1p(np.exp(z)))
    scores = np.sqrt(sp)
    idx = torch_topk(scores + bias, topk)
    w = scores[idx]
    w = w / (w.sum() + 1e-20) * rscale
    experts = [(R(inter, d, scale=0.6), R(d, inter, scale=0.6), R(inter, d, scale=0.6)) for _ in range(E)]  # w1, w2, w3
    shared = (R(inter, d, scale=0.6), R(d, inter, scale=0.6), R(inter, d, scale=0.6))

    def expert(x, ws, weight=None):
        w1, w2, w3 = ws
        gate, up = w1 @ x, w3 @ x
        up = np.clip(up, -limit, limit)
        gate = np.minimum(gate, limit)
        h = gate / (1 + np.exp(-gate)) * up
        if weight is not None:
            h = weight * h
        return w2 @ h

    y = sum(expert(x, experts[i], w[j]) for j, i in enumerate(idx)) + expert(x, shared)
    put("moe.cfg", np.array([d, inter, E, topk, limit, rscale]))
    put("moe.x", x), put("moe.gate_w", gw), put("moe.bias", bias)
    put("moe.idx", idx), put("moe.weight", w), put("moe.y", y)
    put("moe.e_out", expert(x, experts[int(idx[0])], w[0]))
    for i, (w1, w2, w3) in enumerate(experts):
        put(f"moe.w1.{i}", w1), put(f"moe.w2.{i}", w2), put(f"moe.w3.{i}", w3)
    put("moe.s1", shared[0]), put("moe.s2", shared[1]), put("moe.s3", shared[2])
    # how often the clamp bites on this input (so the test knows it is exercised)
    put("moe.clamped", np.array([(np.abs(experts[i][2] @ x) > limit).sum() + (experts[i][0] @ x > limit).sum() for i in idx]))


# ---------------------------------------------------------------- Engram
def isprime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def engram():
    layers, ngram, heads, start = 2, 4, 3, 1000
    seen, primes = set(), []
    for _ in range(layers):
        per = []
        for _ in range(ngram - 1):
            cur, sizes = start - 1, []
            for _ in range(heads):
                cur += 1
                while not isprime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        primes.append(per)
    flat = [[p for per in layer for p in per] for layer in primes]
    offsets = [np.cumsum([0, *s[:-1]]) for s in flat]
    mult = np.stack([rng.integers(0, 2 ** 40, size=ngram, dtype=np.int64) * 2 + 1 for _ in range(layers)])
    put("eng.primes", np.array(primes)), put("eng.offsets", np.array(offsets)), put("eng.mult", mult)
    toks = rng.integers(0, 400, size=12).astype(np.int64)
    toks[5] = -1  # a dead token (an image span in the model)
    pad = 3
    n = len(toks)
    ids = np.zeros((n, layers, (ngram - 1) * heads), dtype=np.int64)
    pos = np.arange(n)
    tokens, blocked = [], np.zeros(n, dtype=bool)
    for s in range(ngram):
        src = toks[np.maximum(pos - s, 0)]
        blocked = blocked | (pos < s) | (src == -1)
        tokens.append(np.where(blocked, pad, src))
    tokens = np.stack(tokens, -1)
    prod = tokens[:, None, :] * mult[None]  # [n, layers, ngram]
    rolling, hs = prod[..., 0], []
    P = np.array(primes)  # [layers, ngram-1, heads]
    for i in range(1, ngram):
        rolling = np.bitwise_xor(rolling, prod[..., i])
        hs.append(rolling[..., None] % P[:, i - 1])
    ids = np.concatenate(hs, -1) + np.array(offsets)
    put("eng.toks", toks), put("eng.pad", np.array([pad])), put("eng.ids", ids)
    # gate
    hc_, d = 4, 16
    h, key, val = R(hc_, d), R(hc_, d), R(d)
    qw, kw = 1 + R(hc_, d, scale=0.2), 1 + R(hc_, d, scale=0.2)
    eps = 1e-20
    w = qw * kw
    rstd = 1 / np.sqrt((h * h).mean(-1) + eps) / np.sqrt((key * key).mean(-1) + eps)
    dot = (h * w * key).sum(-1) * rstd * d ** -0.5
    gate = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot))
    put("eng.h", h), put("eng.key", key), put("eng.val", val), put("eng.qw", qw), put("eng.kw", kw)
    put("eng.gate_out", h + gate[:, None] * val[None, :])


def main():
    formats(), hc(), ropes(), compressor(), attention_stack(), moe(), engram()
    with open(sys.argv[1], "w") as f:
        for k in sorted(OUT):
            a = OUT[k]
            f.write(f"{k} {len(a)}\n")
            f.write(" ".join("nan" if np.isnan(v) else ("inf" if v == np.inf else ("-inf" if v == -np.inf else repr(float(v)))) for v in a) + "\n")


if __name__ == "__main__":
    main()
