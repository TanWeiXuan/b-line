#!/usr/bin/env python3
"""Answers to the M1 open items that the golden folder can answer (host only).
usage: analyze_golden.py GOLDEN_DIR
  1. indexer top-512 ties: how often does the reference's torch.topk choice differ from 'lowest index wins ties'
  2. rope: float32 table of the reference vs a float64 table (error by position)
  3. fake-quant on vs off: relative L2 difference of block outputs and logits"""
import os, sys, math, json
import numpy as np, torch
from safetensors.torch import load_file
gd = sys.argv[1]
torch.set_num_threads(2)

print("== 1. indexer top-k ties (pL, layer 2, fq1)")
d = load_file(os.path.join(gd, "fq1", "pL", "prefill.safetensors"))
sc = d["layers.2.attn.indexer/topk.in"][0].float()      # [L, T] raw scores, -inf = unreachable
out = d["layers.2.attn.indexer/out"][0]                  # [L, K] idx + offset or -1
L, T = sc.shape; K = out.size(1)
offset = int(out[out >= 0].min()) if (out >= 0).any() else 0
rows = diff_rows = tie_rows = diff_elems = 0
for q in range(L):
    reach = int(torch.isfinite(sc[q]).sum())
    if reach <= K:
        continue
    rows += 1
    ref = set((out[q][out[q] >= 0] - (L)).tolist())      # offset = window kv length = L in prefill
    s = sc[q].numpy()
    order = np.lexsort((np.arange(T), -s))               # score desc, ties -> lowest index
    ours = set(order[:K].tolist())
    kth, nxt = s[order[K - 1]], s[order[K]]
    if kth == nxt:
        tie_rows += 1
    if ours != ref:
        diff_rows += 1; diff_elems += len(ours ^ ref) // 2
print(f"rows with more than {K} reachable positions: {rows}; rows with a tie at the cut: {tie_rows}; "
      f"rows where reference set != lowest-index-wins set: {diff_rows}; differing positions total: {diff_elems}")

print("== 2. rope float32 table (reference) vs float64")
rt = load_file(os.path.join(gd, "rope_tables.safetensors"))
cfgp = os.path.join(os.path.expanduser("~/models-deepseek/src-1017"), "config.json")
t = json.load(open(cfgp))["text_config"]
for lid, theta, yarn in ((0, float(t["rope_theta"]), False), (2, float(t["compress_rope_theta"]), True)):
    tab = torch.view_as_complex(rt[f"layers.{lid}/freqs_cis"])  # [seq, 32]
    dim = t["qk_rope_head_dim"]
    f = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    if yarn:
        rs = t["rope_scaling"]; o = rs["original_max_position_embeddings"]
        cd = lambda r: dim * math.log(o / (r * 2 * math.pi)) / (2 * math.log(theta))
        low = max(math.floor(cd(rs["beta_fast"])), 0); high = min(math.ceil(cd(rs["beta_slow"])), dim - 1)
        ramp = np.clip((np.arange(dim // 2) - low) / max(high - low, 1e-3), 0, 1); sm = 1 - ramp
        f = f / rs["factor"] * (1 - sm) + f * sm
    n = tab.size(0); ang = np.outer(np.arange(n), f)
    ref = np.exp(1j * ang)
    err = np.abs(tab.numpy() - ref).max()
    print(f"layer {lid}: positions 0..{n-1}: max |float32 table - float64 table| = {err:.2e}")
    for P in (2 ** 14, 2 ** 17, 10 ** 6):
        a32 = (np.float32(P) * f.astype(np.float32)).astype(np.float64); a64 = P * f
        print(f"   pos {P}: worst angle error float32 vs float64 over the 32 pairs = {np.abs(a32 - a64).max():.3g} rad")

print("== 3. fake quant off vs on (relative L2)")
a = d; b = load_file(os.path.join(gd, "fq0", "pL", "prefill.safetensors"))
for k in ("layers.0.attn/out", "layers.0/out_h", "layers.2.attn/out", "layers.2/out_h", "final/norm", "final/logits"):
    if k in a:
        x, y = a[k].float(), b[k].float()
        print(f"pL {k}: {((x - y).norm() / y.norm()):.4g}")
for pid in ("p0", "p1", "p4"):
    a = load_file(os.path.join(gd, "fq1", pid, "prefill.safetensors")); b = load_file(os.path.join(gd, "fq0", pid, "prefill.safetensors"))
    x, y = a["final/logits"].float(), b["final/logits"].float()
    print(f"{pid} final/logits rel L2 {((x - y).norm() / y.norm()):.4g}, same argmax at every position: {bool((x.argmax(-1) == y.argmax(-1)).all())}")
