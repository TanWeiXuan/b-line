#!/usr/bin/env python3
"""Torch-made golden data for tests/host/ds41_fixes.cpp (the three M2-prep fixes). Unlike gen_golden.py (numpy, float64) this calls REAL torch ops
(CPU, float32, int64): the reference's precompute_freqs_cis / apply_rotary_emb (functions extracted from ref/model.py with ast, one line
patched to also return the inverse frequencies), torch.topk with deliberately tied values, and the Engram hash arithmetic of engram.py
(int64 wrap-around included). DeepSeek reference code is MIT (see NOTICE).

Usage: gen_torch_golden.py REF_DIR OUT.txt      (REF_DIR holds model.py; deterministic seeds; ~300 MB RAM for the 1M-position rope table)
File format as gen_golden.py: `name count` newline, then `count` numbers.
"""
import ast, math, sys
import numpy as np
import torch

ref_dir, out_path = sys.argv[1], sys.argv[2]
torch.set_num_threads(1)
OUT = {}
def put(name, a):
    OUT[name] = np.asarray(a).reshape(-1)

# ---- rope: the reference functions, extracted verbatim from model.py
src = open(ref_dir + "/model.py").read()
tree = ast.parse(src)
fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("precompute_freqs_cis", "apply_rotary_emb")}
code = ""
for name in ("precompute_freqs_cis", "apply_rotary_emb"):
    seg = ast.get_source_segment(src, fns[name])
    code += "\n".join(l for l in seg.splitlines() if not l.startswith("@lru_cache")) + "\n"
code = code.replace("    freqs = torch.outer(torch.arange(seqlen), freqs)", "    INV.append(freqs.clone())\n    freqs = torch.outer(torch.arange(seqlen), freqs)")
INV = []
ns = {"torch": torch, "math": math, "INV": INV}
exec(code, ns)
POS = [0, 1, 2, 7, 37, 127, 1000, 4095, 65535, 65536, 131071, 262144, 524287, 1000003, 1048575]
rng = np.random.default_rng(4101)
for tag, base, orig in (("plain", 10000.0, 0), ("yarn", 160000.0, 65536)):
    INV.clear()
    table = ns["precompute_freqs_cis"](64, 1048576, orig, base, 16, 32, 1)
    inv = INV[0]
    put(f"rope.{tag}.inv", inv.numpy())
    put(f"rope.{tag}.pos", np.array(POS))
    rows = table[POS]
    put(f"rope.{tag}.cos", rows.real.numpy())
    put(f"rope.{tag}.sin", rows.imag.numpy())
    x = torch.tensor(rng.standard_normal((len(POS), 64)).astype(np.float32))
    put(f"rope.{tag}.x", x.numpy())
    fwd = ns["apply_rotary_emb"](x.clone().unsqueeze(0), rows)
    inv_out = ns["apply_rotary_emb"](x.clone().unsqueeze(0), rows, True)
    put(f"rope.{tag}.fwd", fwd.numpy())
    put(f"rope.{tag}.invout", inv_out.numpy())
    # also the exact (double) angle at the same positions, to quantify what float32 costs at 1M
    dinv = 1.0 / (base ** (np.arange(0, 64, 2, dtype=np.float64) / 64))
    del table

# ---- topk with ties
cases = []
shapes = [(8, 3), (16, 4), (256, 8), (256, 6), (384, 6), (600, 512), (1000, 64), (4096, 512), (4096, 100), (33000, 512), (40000, 512), (300, 300), (9, 1)]
r2 = np.random.default_rng(4102)
for ci, (n, k) in enumerate(shapes):
    for variant, levels in enumerate((2, 5, 50, 1)):
        v = (r2.integers(0, levels, size=n) / 4.0).astype(np.float32)
        if variant == 2 and n > 100:
            v[r2.random(n) < 0.3] = -np.inf  # masked candidates
        for sorted_ in (True, False):
            idx = torch.tensor(v).topk(k, dim=-1, sorted=sorted_).indices
            cases.append((n, k, sorted_, v, idx.numpy()))
put("topk.count", np.array([len(cases)]))
for i, (n, k, s, v, ids) in enumerate(cases):
    put(f"topk.{i}.meta", np.array([n, k, int(s)]))
    put(f"topk.{i}.v", v)
    put(f"topk.{i}.ids", ids)
# router-like: 3D [rows, 256] rows with tied biased scores, topk(6) default sorted
vv = (r2.integers(0, 4, size=(64, 256)) / 8.0).astype(np.float32)
put("topk.router.v", vv)
put("topk.router.ids", torch.tensor(vv).topk(6, dim=-1)[1].numpy())

for n in (4, 8, 16, 32, 64, 256):  # constant rows: every score ties (the old "lowest id" test), k = 4, torch default sorted
    put(f"topk.const.{n}.ids", torch.zeros(n).topk(4, dim=-1)[1].numpy())

# ---- engram hash (engram.py Engram.forward arithmetic), int64 wrap included
L_LAYERS, NG, HEADS = 2, 4, 3
primes = np.array([[[1009, 1013, 1019], [1021, 1031, 1033], [1039, 1049, 1051]], [[1061, 1063, 1069], [1087, 1091, 1093], [1097, 1103, 1109]]], dtype=np.int64)  # [layer][ngram-1][head]
offsets = []
for l in range(L_LAYERS):
    run, off = 0, []
    for g in range(NG - 1):
        for h in range(HEADS):
            off.append(run); run += int(primes[l, g, h])
    offsets.append(off)
r3 = np.random.default_rng(4103)
for tag, hi in (("small", 2 ** 40), ("big", 2 ** 62 - 1)):  # "big" overflows int64 on token * mult: the guard case
    mult = (r3.integers(0, hi // 2, size=(L_LAYERS, NG), dtype=np.int64) * 2 + 1)
    toks = r3.integers(0, 99092, size=40).astype(np.int64)
    toks[[5, 6, 21]] = -1  # DEAD
    PAD = 2
    cache = torch.tensor(toks)[None]
    positions = torch.arange(0, 40)[None]
    tl, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
    for shift in range(NG):
        source = cache.gather(1, (positions - shift).clamp_min(0))
        blocked = blocked | (positions < shift) | (source == -1)
        tl.append(torch.where(blocked, torch.tensor(PAD), source))
    tokens = torch.stack(tl, dim=-1)
    products = tokens.unsqueeze(2) * torch.tensor(mult)
    rolling, hashes = products[..., 0], []
    pr = torch.tensor(primes)  # [layer][ng-1][head]
    for i in range(1, NG):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % pr[:, i - 1])
    ids = torch.cat(hashes, dim=-1) + torch.tensor(offsets)
    put(f"eng.{tag}.mult_hi", mult >> 32)  # 64-bit values do not survive the reader's doubles: two 32-bit halves
    put(f"eng.{tag}.mult_lo", mult & 0xFFFFFFFF)
    put(f"eng.{tag}.toks", toks)
    put(f"eng.{tag}.ids", ids.numpy())  # [1, 40, layer, 9]
put("eng.primes", primes)
put("eng.offsets", np.array(offsets))

with open(out_path, "w") as f:
    for k, a in OUT.items():
        f.write(f"{k} {a.size}\n")
        if a.dtype.kind == "f":
            f.write(" ".join("nan" if np.isnan(x) else ("inf" if x > 0 else "-inf") if np.isinf(x) else "%.9g" % x for x in a.astype(np.float32 if a.dtype == np.float32 else np.float64)) + "\n")
        else:
            f.write(" ".join(str(int(x)) for x in a) + "\n")
