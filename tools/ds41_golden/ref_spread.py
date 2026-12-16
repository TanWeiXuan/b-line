#!/usr/bin/env python3
"""c542: the reference's own spread per prompt, for the m3 runner's margin rule (lead decision 10 Dec 2026).

A token-0 flip of the card against the golden is a FAIL only when the golden top1-top2 margin exceeds BOTH 0.05 and the reference's own
spread across CPU settings; otherwise a WARN. The spread of a prompt = the largest change of that same margin (logit of the golden top1 minus
logit of the golden top2) between any two runs of the CPU reference (different thread counts / runs), including the golden itself.

Runs are given as files:
  *.safetensors  ds41_full40_taps.py outputs (full40-taps-<prompt>.safetensors, final/logits F32 [vocab] of the last prompt token)
  *.json         full40-lo.json-shaped top10 files ({prompt: {"top10": [[id, logit, text], ...]}}); only their top10 ids are known
Writes a tsv: prompt, spread, max_dlogit (largest |logit change| over the golden top10 ids, information), runs (how many views had both ids),
golden_margin, sources. Host only, no GPU.

usage: ref_spread.py --golden GOLDEN.json --out ref-spread.tsv RUN [RUN ...]
Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek code and weights are MIT."""
import argparse, itertools, json, os, struct, sys

import numpy as np


def st_logits(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        e = h["final/logits"]
        if e["dtype"] != "F32":
            raise SystemExit(f"{path}: final/logits is {e['dtype']}, expected F32")
        a, b = e["data_offsets"]
        f.seek(8 + n + a)
        return np.frombuffer(f.read(b - a), dtype=np.float32)


def prompt_of_st(path):
    b = os.path.basename(path)
    if not (b.startswith("full40-taps-") and b.endswith(".safetensors")):
        raise SystemExit(f"{path}: expected full40-taps-<prompt>.safetensors")
    return b[len("full40-taps-"):-len(".safetensors")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    gold = json.load(open(a.golden))
    views = {p: [("golden:" + a.golden, {int(t[0]): float(t[1]) for t in v["top10"]})] for p, v in gold.items()}
    for r in a.runs:
        if r.endswith(".safetensors"):
            p = prompt_of_st(r)
            if p not in gold:
                continue
            lg = st_logits(r)
            ids = [int(t[0]) for t in gold[p]["top10"]]
            views[p].append((r, {i: float(lg[i]) for i in ids}))
        elif r.endswith(".json"):
            for p, v in json.load(open(r)).items():
                if p in gold:
                    views[p].append((r, {int(t[0]): float(t[1]) for t in v["top10"]}))
        else:
            raise SystemExit(f"{r}: neither .safetensors nor .json")
    rows = []
    for p in sorted(gold):
        top = gold[p]["top10"]
        t1, t2 = int(top[0][0]), int(top[1][0])
        gm = float(top[0][1]) - float(top[1][1])
        ms = [(src, d[t1] - d[t2]) for src, d in views[p] if t1 in d and t2 in d]
        spread = max((abs(x[1] - y[1]) for x, y in itertools.combinations(ms, 2)), default=0.0)
        md = 0.0
        for (_, x), (_, y) in itertools.combinations(views[p], 2):
            for i in x:
                if i in y:
                    md = max(md, abs(x[i] - y[i]))
        # identical files are one run, not two: count distinct margins for the record
        rows.append((p, spread, md, len(ms), gm, ";".join(os.path.relpath(s.split(":", 1)[-1], "/") for s, _ in views[p])))
        print(f"{p}: golden margin {gm:.4f}, spread {spread:.4f} over {len(ms)} views, max |d logit| top10 {md:.4f}")
    with open(a.out + ".tmp", "w") as f:
        f.write("prompt\tspread\tmax_dlogit_top10\truns\tgolden_margin\tsources\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]:.6f}\t{r[2]:.6f}\t{r[3]}\t{r[4]:.6f}\t{r[5]}\n")
    os.replace(a.out + ".tmp", a.out)
    if any(r[3] < 2 for r in rows):
        print("WARNING: a prompt with fewer than 2 views has spread 0 (the 0.05 rule alone applies to it)", file=sys.stderr)


if __name__ == "__main__":
    main()
