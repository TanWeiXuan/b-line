#!/usr/bin/env python3
"""Torch-made golden for tests/ds41_cover/ds41_cover.cpp: rope at positions ABOVE 2047 (dense: block edges, YaRN original length 65536, up to 1,048,575)
and the decode-step window ring above 2047. Calls the reference functions precompute_freqs_cis / apply_rotary_emb / get_window_topk_idxs extracted
verbatim (ast) from DeepSeek model.py (MIT). CPU torch, 1 thread, no GPU.  Usage: gen_pos_golden.py REF_DIR OUT.txt  (~300 MB RAM for the 1M table)."""
import ast, math, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

ref_dir, out_path = sys.argv[1], sys.argv[2]
torch.set_num_threads(1)
OUT = {}
def put(name, a):
    OUT[name] = np.asarray(a).reshape(-1)

src = open(ref_dir + "/model.py").read()
tree = ast.parse(src)
want = ("precompute_freqs_cis", "apply_rotary_emb", "get_window_topk_idxs")
fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want}
code = ""
for name in want:
    seg = ast.get_source_segment(src, fns[name])
    code += "\n".join(l for l in seg.splitlines() if not l.startswith("@lru_cache")) + "\n"
ns = {"torch": torch, "math": math}
exec(code, ns)

rng = np.random.default_rng(20481)
edges = [2047, 2048, 2049, 4095, 4096, 8191, 8192, 16383, 16384, 32767, 32768, 65535, 65536, 65537, 131071, 131072, 262143, 262144, 524287, 524288, 786431, 1000000, 1048574, 1048575]
rand = sorted(int(x) for x in rng.integers(2048, 1048576, 40))
POS = edges + rand
for tag, base, orig in (("plain", 10000.0, 0), ("yarn", 160000.0, 65536)):
    table = ns["precompute_freqs_cis"](64, 1048576, orig, base, 16, 32, 1)
    rows = table[POS]
    put(f"pos.{tag}.pos", POS)
    put(f"pos.{tag}.cos", rows.real.numpy())
    put(f"pos.{tag}.sin", rows.imag.numpy())
    x = torch.tensor(rng.standard_normal((len(POS), 64)).astype(np.float32))
    put(f"pos.{tag}.x", x.numpy())
    put(f"pos.{tag}.fwd", ns["apply_rotary_emb"](x.clone().unsqueeze(0), rows).numpy())
    put(f"pos.{tag}.invout", ns["apply_rotary_emb"](x.clone().unsqueeze(0), rows, True).numpy())
    del table

# decode ring: window 128, one query at start_pos
SP = [1, 5, 127, 128, 129, 255, 2047, 2048, 2049, 5000, 65535, 65536, 1000000, 1048575]
put("win.sp", SP)
rows = []
for sp in SP:
    rows.append(ns["get_window_topk_idxs"](128, 1, 1, sp).reshape(-1).numpy())
put("win.idx", np.concatenate(rows))

with open(out_path, "w") as f:
    for k, v in OUT.items():
        f.write(f"{k} {len(v)}\n")
        f.write(" ".join(("%d" % x) if v.dtype.kind in "iu" else ("%.9g" % x) for x in v) + "\n")
print("wrote", out_path, len(OUT), "arrays")
