#!/usr/bin/env python3
# Copyright 2026 nxtlvltech. Added for an unofficial Muse-Glimmer-1.5-30B / B-Line port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Reference dumps for Muse-Glimmer-1.5-30B, from the vendor HF implementation.

Runs the checkpoint with transformers' `MuseGlimmerForConditionalGeneration` (transformers main, the
modeling_muse_glimmer.py generated from the vendor's modular file) in F32 over the BF16 checkpoint and
greedy-decodes, writing the same dump schema as `xenithium-muse-forward`:

  {model, prompt:[ids incl BOS], generated:[ids], n_vocab,
   steps:[{step, token, logit, full_row, top:[[id,logit] x 64]}],
   full_logits_file, full_logits_rows}

Rows: row s = logits after prompt[0..s] (s < P) or after prompt + generated[0..s-P] (s >= P); a row's argmax
predicts the next token, and the last generated token also gets its row. Teacher-forced positions are just
the prompt rows plus every generated row (the contexts match ours in the --ref-dir run).

Usage (on a machine with torch + transformers main + the BF16 checkpoint):
  python3 ref_dump_hf.py --model /mnt/nas/muse/model/BF16 --prompts prompts.tsv --out-dir REFDIR \
      --max-new 48 [--threads 64] [--dtype float32|bfloat16]
Writes REFDIR/<name>.json (+ .logits.f32) and REFDIR/batch.tsv (name<TAB>ids incl BOS) for
`xenithium-muse-forward --batch REFDIR/batch.tsv`.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration


def unescape(text: str) -> str:
    out = []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            c = text[i + 1]
            out.append("\n" if c == "n" else c)
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True, help="TSV: name<TAB>text")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--only", default="", help="comma-separated prompt names")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out_dir, exist_ok=True)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = []
    with open(args.prompts, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            name, _, text = line.partition("\t")
            text = unescape(text)
            prompts.append((name, text))
    only = set(x for x in args.only.split(",") if x)
    if only:
        prompts = [(n, t) for n, t in prompts if n in only]

    batch_lines = []
    encoded = []
    for name, text in prompts:
        ids = tok(text, add_special_tokens=True).input_ids
        batch_lines.append(f"{name}\t" + ",".join(str(i) for i in ids))
        encoded.append((name, list(ids)))

    t0 = time.time()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="eager"
    )
    model.eval()
    print(f"loaded {args.model} in {time.time() - t0:.1f} s ({args.dtype})", flush=True)

    for name, ids in encoded:
        prompt = list(ids)
        P = len(prompt)
        generated = []
        t1 = time.time()
        with torch.no_grad():
            out = model(input_ids=torch.tensor([prompt], dtype=torch.long), use_cache=True)
            rows = [r for r in out.logits[0].float().cpu()]  # P rows, each [V]
            cache = out.cache
            t_pre = time.time()
            print(f"[{name}] prefill {P} tokens in {t_pre - t1:.1f} s", flush=True)
            for it in range(args.max_new):
                nxt = int(rows[-1].argmax())
                generated.append(nxt)
                out = model(input_ids=torch.tensor([[nxt]], dtype=torch.long), cache=cache, use_cache=True)
                cache = out.cache
                rows.append(out.logits[0].float().cpu()[0])
                if (it + 1) % 8 == 0 or it + 1 == args.max_new:
                    el = time.time() - t_pre
                    print(f"[{name}] decode {it + 1}/{args.max_new} ({el:.1f} s, {el / (it + 1):.2f} s/tok)", flush=True)
        dt = time.time() - t1
        full = torch.stack(rows, dim=0).numpy().astype(np.float32)
        n_rows, n_vocab = full.shape
        bin_file = os.path.join(args.out_dir, name + ".json.logits.f32")
        full.tofile(bin_file)
        steps = []
        for s in range(n_rows):
            row = full[s]
            tok_id = prompt[s] if s < P else generated[s - P]
            k = min(args.top, n_vocab)
            idx = np.argpartition(-row, k - 1)[:k]
            idx = idx[np.argsort(-row[idx], kind="stable")]
            steps.append({
                "step": s, "token": int(tok_id), "logit": float(row[idx[0]]), "full_row": s,
                "top": [[int(i), float(row[i])] for i in idx],
            })
        doc = {
            "model": os.path.basename(args.model.rstrip("/")), "dtype": args.dtype, "n_vocab": int(n_vocab),
            "prompt": [int(x) for x in prompt], "generated": [int(x) for x in generated],
            "steps": steps, "full_logits_file": bin_file, "full_logits_rows": int(n_rows),
        }
        with open(os.path.join(args.out_dir, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(doc, f)
        txt = tok.decode(generated, skip_special_tokens=True)
        print(f"[{name}] P={P} greedy {dt:.1f} s ({dt / max(args.max_new, 1):.2f} s/tok); "
              f"generated: {generated[:12]}{'...' if len(generated) > 12 else ''}\n  text: {txt[:160]!r}", flush=True)
        if len(generated) >= 8:
            print(f"  step0 argmax={int(full[P - 1].argmax())} row0 max={float(full[0].max()):.4f}", flush=True)
    with open(os.path.join(args.out_dir, "batch.tsv"), "w", encoding="utf-8") as f:
        f.write("\n".join(batch_lines) + "\n")
    print(f"wrote {len(prompts)} dumps to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
