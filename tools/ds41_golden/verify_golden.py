#!/usr/bin/env python3
"""Re-hash a golden folder against its MANIFEST.json (file sha256 and every tensor sha256). Host only.
usage: verify_golden.py GOLDEN_DIR      exit 0 = all match"""
import hashlib, json, os, sys
import torch
from safetensors.torch import load_file
d = sys.argv[1]
m = json.load(open(os.path.join(d, "MANIFEST.json")))
nf = nt = bad = 0
for rel, e in sorted(m["files"].items()):
    p = os.path.join(d, rel)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 24), b""):
            h.update(ch)
    nf += 1
    if h.hexdigest() != e["sha256"]:
        bad += 1; print("FILE MISMATCH", rel)
    t = load_file(p)
    for k, info in e["tensors"].items():
        nt += 1
        x = t[k].contiguous().reshape(-1)
        u8 = x if x.dtype == torch.uint8 else x.view(torch.uint8)
        if hashlib.sha256(u8.numpy().tobytes()).hexdigest() != info["sha256"]:
            bad += 1; print("TENSOR MISMATCH", rel, k)
print(f"{nf} files, {nt} tensors checked, {bad} mismatches")
sys.exit(1 if bad else 0)
