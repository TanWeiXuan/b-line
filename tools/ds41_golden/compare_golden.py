#!/usr/bin/env python3
"""Compare two golden folders tensor by tensor (same relative file names). Host only.
usage: compare_golden.py DIR_A DIR_B [--sub PREFIX] [--show N] [--b-sub PREFIX_IN_B]
  --sub    only files of A whose path starts with PREFIX (e.g. fq1/p0)
  --b-sub  replace the prefix in B (e.g. compare fq1/p0 of A with fq0/p0 of B: --sub fq1/p0 --b-sub fq0/p0)
Prints per file: tensors bit-identical / total, and the worst relative L2 error among the float tensors with their names."""
import json, os, sys
import torch
from safetensors.torch import load_file
a, b = sys.argv[1], sys.argv[2]
arg = lambda n, d=None: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
sub, bsub, show = arg("--sub", ""), arg("--b-sub", None), int(arg("--show", 4))
ma = json.load(open(os.path.join(a, "MANIFEST.json")))["files"]
mb = json.load(open(os.path.join(b, "MANIFEST.json")))["files"]
for rel in sorted(ma):
    if not rel.startswith(sub):
        continue
    relb = rel if bsub is None else bsub + rel[len(sub):]
    if relb not in mb:
        print(rel, "missing in B"); continue
    same = tot = 0; diffs = []
    need = [k for k, ia in ma[rel]["tensors"].items() if k in mb[relb]["tensors"]]
    ta = tb = None
    for k in need:
        tot += 1
        if ma[rel]["tensors"][k]["sha256"] == mb[relb]["tensors"][k]["sha256"]:
            same += 1; continue
        if ta is None:
            ta, tb = load_file(os.path.join(a, rel)), load_file(os.path.join(b, relb))
        x, y = ta[k], tb[k]
        if x.shape == y.shape and x.is_floating_point():
            d = (x.float() - y.float()).norm() / (y.float().norm() + 1e-30)
            diffs.append((float(d), k))
        else:
            diffs.append((float("nan"), k))
    diffs.sort(key=lambda t: -(t[0] if t[0] == t[0] else 9e9))
    print(f"{rel}: {same}/{tot} bit-identical; worst rel-L2: " + ", ".join(f"{k} {d:.3g}" for d, k in diffs[:show]))
