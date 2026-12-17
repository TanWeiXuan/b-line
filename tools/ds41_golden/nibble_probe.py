#!/usr/bin/env python3
"""Cheap statistical probe of the FP4 nibble order on real expert weights and real routed inputs (host only).

For routed experts that real tokens were sent to (inputs recorded by the golden run), compute the gate/up
pre-activation g = x . W1^T with the low-nibble-first and the high-nibble-first reading, and compare
(a) the output energy ||g|| (a correctly read trained matrix is aligned with real inputs, a pair-swapped one is not),
(b) the energy of the SwiGLU intermediate silu(clamp g) * clamp(u).
Only evidence: the end-to-end answer (ds41_full40.py) is the real test.
usage: nibble_probe.py GOLDEN_DIR [--max-experts 24]"""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import ds41_golden as G
import kernel as KS
from safetensors.torch import load_file

gd = sys.argv[1]
maxe = int(sys.argv[sys.argv.index("--max-experts") + 1]) if "--max-experts" in sys.argv else 24
torch.set_num_threads(8)
src = G.Src(G.SRC)
rows = []
for lid in (0, 2):
    seen = {}
    for pid in ("p0", "p1", "p2", "p3", "p4", "p5"):
        d = load_file(os.path.join(gd, "fq1", pid, "prefill.safetensors"))
        for k, v in d.items():
            pre = f"layers.{lid}.ffn.experts."
            if k.startswith(pre) and k.endswith("/in0") and "." not in k[len(pre):k.index("/")]:
                e = int(k[len(pre):k.index("/")])
                seen.setdefault(e, []).append(v)
    for e in sorted(seen, key=lambda e: -sum(x.size(0) for x in seen[e]))[:maxe]:
        x = torch.cat(seen[e]).float()
        out = {}
        for nm in ("w1", "w3"):
            w, _ = src.get(f"layers.{lid}.ffn.experts.{e}.{nm}.weight"); s, _ = src.get(f"layers.{lid}.ffn.experts.{e}.{nm}.scale")
            for order in ("lo", "hi"):
                v = KS.unpack_fp4(w, order)
                W = (v.unflatten(-1, (-1, 32)) * s.float().unsqueeze(-1)).flatten(-2)
                out[(nm, order)] = x @ W.t()
        g = {o: out[("w1", o)].clamp(max=10.0) for o in ("lo", "hi")}
        u = {o: out[("w3", o)].clamp(-10.0, 10.0) for o in ("lo", "hi")}
        inter = {o: torch.nn.functional.silu(g[o]) * u[o] for o in ("lo", "hi")}
        rows.append((lid, e, x.size(0),
                     float(out[("w1", "lo")].norm() / out[("w1", "hi")].norm()),
                     float(out[("w3", "lo")].norm() / out[("w3", "hi")].norm()),
                     float(inter["lo"].norm() / inter["hi"].norm())))
print("layer expert ntok  |w1x| lo/hi  |w3x| lo/hi  |swiglu| lo/hi")
for r in rows:
    print(f"{r[0]:5d} {r[1]:6d} {r[2]:4d}  {r[3]:10.3f}  {r[4]:10.3f}  {r[5]:10.3f}")
import statistics as st
for j, nm in ((3, "w1x"), (4, "w3x"), (5, "swiglu")):
    xs = [r[j] for r in rows]
    print(f"{nm}: median lo/hi {st.median(xs):.3f}, min {min(xs):.3f}, max {max(xs):.3f}, fraction lo>hi {sum(x > 1 for x in xs)/len(xs):.2f}")
