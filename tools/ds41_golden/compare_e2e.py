#!/usr/bin/env python
"""compare_e2e.py: independent check of the host end-to-end test (tests/ds41_e2e.cpp) against the torch golden.

Our port on Xenithium (Niluthon, Apache-2.0); the golden comes from DeepSeek's reference code (MIT), see NOTICE. Host only: numpy / torch CPU, nothing here opens a device.

ds41_e2e dumps the last-position logits of every run as raw float32 (logits-<prompt>-<file>-<mode>-g<glue>-<experts>-m<merge>.f32) and writes e2e-report.tsv.
This script re-reads the golden `final/logits` (last position) with safetensors, recomputes max/mean abs error, relative L2, cosine, top-1 / top-5 agreement, the
softmax KL and the greedy token, with torch (not with the C++ code), prints the table, and checks that its numbers equal the C++ report's within 1e-4 relative.

  python compare_e2e.py --out DIR [--golden DIR/golden/fq1] [--tsv DIR/e2e-report.tsv]
  python compare_e2e.py --pair DIR_A DIR_B   (two runs of OUR kernels, e.g. different GEMM summation orders, against each other and the golden)
  python compare_e2e.py --noise [--golden .../golden/fq1] [--golden-f64 .../golden-f64/fq1]
      the torch-vs-torch noise floor: the golden (fp32 GEMM accumulation) against golden-f64 (fp64 accumulation) for the prompts both folders hold (p0, p4):
      last-position logits and the layer / final-norm outputs. A kernel port cannot be expected to be closer to the golden than this.
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np
import torch
from safetensors import safe_open

V = 129280


def golden_last(golden, prompt, fname):
    with safe_open(os.path.join(golden, prompt, fname + ".safetensors"), "pt") as f:
        sl = f.get_slice("final/logits")
        shape = sl.get_shape()
        if len(shape) == 3:
            return sl[0:1, shape[1] - 1:shape[1], :].reshape(-1).float()
        return sl[:, :].reshape(-1).float()


def metrics(a, g):
    d = (a.double() - g.double())
    rel = (d.norm() / g.double().norm()).item()
    cos = (torch.dot(a.double(), g.double()) / (a.double().norm() * g.double().norm())).item()
    ta, tg = torch.topk(a, 5).indices.tolist(), torch.topk(g, 5).indices.tolist()
    kl = (torch.softmax(g.double(), 0) * (torch.log_softmax(g.double(), 0) - torch.log_softmax(a.double(), 0))).sum().item()
    srt = torch.sort(g, descending=True).values
    return dict(max_abs=d.abs().max().item(), mean_abs=d.abs().mean().item(), rel_l2=rel, cos=cos, top1=ta[0] == tg[0], top5_set=set(ta) == set(tg), top5_order=ta == tg,
                top5_overlap=len(set(ta) & set(tg)), argmax_ours=ta[0], argmax_gold=tg[0], gold_margin=(srt[0] - srt[1]).item(), kl=kl)


def noise_floor(golden, golden64):
    print(f"{'file':22s} {'logits(last) rel_l2':>20s} {'cos':>9s} top1  layers.0/out_h  layers.2/out_h  final/norm")
    for pr in sorted(os.listdir(golden64)):
        for fn in ("prefill", "prefill_part", "decode0", "decode1", "decode2"):
            a, b = os.path.join(golden, pr, fn + ".safetensors"), os.path.join(golden64, pr, fn + ".safetensors")
            if not os.path.exists(b):
                continue
            x, y = golden_last(golden, pr, fn).double(), golden_last(golden64, pr, fn).double()
            rel = ((x - y).norm() / y.norm()).item()
            cos = (torch.dot(x, y) / (x.norm() * y.norm())).item()
            outs = []
            with safe_open(a, "pt") as fa, safe_open(b, "pt") as fb:
                for nm in ("layers.0/out_h", "layers.2/out_h", "final/norm"):
                    u, v = fa.get_tensor(nm).double(), fb.get_tensor(nm).double()
                    outs.append((u - v).norm().item() / v.norm().item())
            print(f"{pr + '/' + fn:22s} {rel:20.4f} {cos:9.6f} {'same' if torch.argmax(x).item() == torch.argmax(y).item() else 'DIFF':>5s} {outs[0]:13.2e} {outs[1]:15.2e} {outs[2]:11.2e}")


def pair(dir_a, dir_b, golden):
    """our run A against our run B (same file names): how far apart two valid orderings of OUR kernels land, next to how far each is from the golden."""
    print(f"{'run':44s} {'A-B rel_l2':>10s} {'A-gold':>8s} {'B-gold':>8s}")
    sa = sb = ab = 0.0
    n = 0
    for fa in sorted(glob.glob(os.path.join(dir_a, "logits-*.f32"))):
        fb = os.path.join(dir_b, os.path.basename(fa))
        if not os.path.exists(fb):
            continue
        m = re.match(r"logits-(p\w+?)-(prefill_part|prefill|decode\d)-", os.path.basename(fa))
        a, b = torch.from_numpy(np.fromfile(fa, dtype=np.float32)).double(), torch.from_numpy(np.fromfile(fb, dtype=np.float32)).double()
        g = golden_last(golden, m.group(1), m.group(2)).double()
        r_ab, r_ag, r_bg = ((a - b).norm() / g.norm()).item(), ((a - g).norm() / g.norm()).item(), ((b - g).norm() / g.norm()).item()
        print(f"{os.path.basename(fa)[7:-4]:44s} {r_ab:10.4f} {r_ag:8.4f} {r_bg:8.4f}")
        ab += r_ab
        sa += r_ag
        sb += r_bg
        n += 1
    if n:
        print(f"\nmean over {n} runs: A-B {ab / n:.4f}, A-golden {sa / n:.4f}, B-golden {sb / n:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, metavar=("DIR_A", "DIR_B"))
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--golden-f64", default=os.path.expanduser("~/octoserver-tests/xenithium-upgrades/xen-ds41-data/golden-f64/fq1"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--golden", default=os.path.expanduser("~/octoserver-tests/xenithium-upgrades/xen-ds41-data/golden/fq1"))
    ap.add_argument("--tsv", default=None)
    a = ap.parse_args()
    if a.pair:
        pair(a.pair[0], a.pair[1], a.golden)
        return 0
    if a.noise:
        noise_floor(a.golden, a.golden_f64)
        return 0
    if not a.out:
        ap.error("--out is required (or use --noise)")
    tsv = {}
    path = a.tsv or os.path.join(a.out, "e2e-report.tsv")
    if os.path.exists(path):
        for line in open(path).read().splitlines()[1:]:
            c = line.split("\t")
            if c[1] == "final/logits[last pos]":
                tsv[c[0]] = dict(max_abs=float(c[3]), mean_abs=float(c[4]), rel_l2=float(c[5]), cos=float(c[6]))
    rows, bad = [], 0
    for fp in sorted(glob.glob(os.path.join(a.out, "logits-*.f32"))):
        m = re.match(r"logits-(p\w+?)-(prefill_part|prefill|decode\d)-([TC])-g(\d)-(int4|fp4)-m(ref|kernel)(-fq0)?\.f32", os.path.basename(fp))
        if not m:
            continue
        pr, fn, mode, glue, ex, mg, fq0 = m.groups()
        ours = torch.from_numpy(np.fromfile(fp, dtype=np.float32))
        if ours.numel() != V:
            print("skip (size)", fp)
            continue
        g = golden_last(a.golden, pr, fn)
        mt = metrics(ours, g)
        tag = f"{pr}/{fn}/{mode}/g{glue}/{ex}/m{mg}" + ("/fq0" if fq0 else "")
        ref = tsv.get(tag)
        agree = ""
        if ref:
            ok = all(abs(mt[k] - ref[k]) <= 1e-4 * max(abs(ref[k]), 1e-6) + 1e-7 for k in ("max_abs", "mean_abs", "rel_l2")) and abs(mt["cos"] - ref["cos"]) < 1e-6
            agree = "agrees" if ok else "DIFFERS"
            bad += not ok
        rows.append((tag, mt, agree))
    print(f"{'run':44s} {'max_abs':>9s} {'mean_abs':>9s} {'rel_l2':>8s} {'cosine':>9s} {'KL':>9s} top1 top5set top5ord  golden-margin  C++ report")
    for tag, mt, agree in rows:
        print(f"{tag:44s} {mt['max_abs']:9.4f} {mt['mean_abs']:9.5f} {mt['rel_l2']:8.5f} {mt['cos']:9.6f} {mt['kl']:9.2e} {'Y' if mt['top1'] else 'N':>4s} {'Y' if mt['top5_set'] else 'N':>7s} {'Y' if mt['top5_order'] else 'N':>7s} {mt['gold_margin']:13.3f}  {agree}")
    n = len(rows)
    if n:
        t1 = sum(1 for _, m_, _a in rows if m_["top1"])
        print(f"\n{n} runs: greedy token equal in {t1}/{n}; top-5 set equal in {sum(1 for _, m_, _a in rows if m_['top5_set'])}/{n}")
    print("python/C++ cross-check:", "all agree" if not bad else f"{bad} DIFFER")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
