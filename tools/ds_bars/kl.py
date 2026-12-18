"""Check 3: KL-200 and top-1 agreement of the served model vs a reference logits dump.

DUMP FORMAT  "bline-kl1"  (JSON lines; one header line, then one line per prompt)
  header : {"format":"bline-kl1","k":20,"model":"<name>","source":"<who made it>","note":"..."}
  prompt : {"id":"p017","ids":[t0,t1,...,t(n-1)],"assistant_from":J,
            "rows":[{"t":t1,"tlp":-0.8,"i":[top-k ids],"l":[their logprobs, descending]}, ...]}
  rows has n entries. Row j is the next-token distribution after ids[0..j]; "t" is ids[j+1]
  (the last row's "t" is the greedy next token), "tlp" its logprob, "i"/"l" the top-k.
  assistant_from = index of the first assistant (answer) token; rows j >= assistant_from-1
  score assistant tokens. This is the same row layout as `xenithium-kl dump` (src/eval).
INPUT (prompts) : JSON list of {"id","ids":[...],"assistant_from":J}, token ids so no tokenizer
  sits between the engines (the 200-prompt public set of the quant helper is the intended input).
METRICS (match the style the quant helper reports, 12-window AtomicChat table):
  top1  = share of positions where argmax(ref) == argmax(test)
  KL    = mean over positions of KL(REF || TEST) on REF's top-k plus one tail bucket;
          ids missing from TEST's top-k take TEST's lowest logprob (bound; KL understated there,
          the count is reported as 'bound_share').
Both numbers are also given for assistant tokens only.
"""
import json
import math

from common import completion_logprobs

FORMAT = "bline-kl1"
ATOMIC_CHAT = [  # AtomicChat 12-window numbers, for context in the report (top-1 %, KL)
    ("IQ1_M 231.5 GB", 81.96, 0.308), ("IQ2_XXS 249.0 GB", 85.20, 0.213), ("Q2_K-Fast 303.7 GB", 89.61, 0.101)]
EPS = 1e-12


def read_prompts(path):
    d = json.load(open(path))
    out = []
    for n, p in enumerate(d):
        if "ids" not in p:
            raise SystemExit("prompt %d has no 'ids' (token ids needed)" % n)
        out.append({"id": p.get("id", "p%03d" % n), "ids": p["ids"], "assistant_from": p.get("assistant_from", 1)})
    return out


def read_dump(path):
    with open(path) as f:
        head = json.loads(f.readline())
        if head.get("format") != FORMAT:
            raise SystemExit("%s: not a %s file" % (path, FORMAT))
        return head, [json.loads(l) for l in f if l.strip()]


def write_dump(path, head, prompts):
    with open(path, "w") as f:
        f.write(json.dumps(dict(head, format=FORMAT)) + "\n")
        for p in prompts:
            f.write(json.dumps(p) + "\n")


def dump(base, model, prompts, k, out, source="served", progress=print, timeout=3600, workers=1):
    """Ask a server for the dump (top-k logprobs for every position of every prompt)."""
    done = []
    for n, p in enumerate(prompts):
        rows = completion_logprobs(base, model, p["ids"], k, timeout)
        done.append({"id": p["id"], "ids": p["ids"], "assistant_from": p["assistant_from"], "rows": rows})
        if (n + 1) % 10 == 0 or n + 1 == len(prompts):
            progress("kl dump: %d/%d prompts" % (n + 1, len(prompts)))
    write_dump(out, {"k": k, "model": model, "source": source}, done)
    return done


def kl_row(ref, test):
    """KL(ref||test) on ref's top-k + tail bucket. Returns (kl, bound_used, same_top1)."""
    t = dict(zip(test["i"], test["l"]))
    floor = min(test["l"]) if test["l"] else -30.0
    kl, pm, qm, bound = 0.0, 0.0, 0.0, False
    for tid, lp in zip(ref["i"], ref["l"]):
        p = math.exp(lp)
        if tid in t:
            q = math.exp(t[tid])
        else:
            q, bound = math.exp(floor), True
        pm += p
        qm += q
        kl += p * (lp - math.log(max(q, EPS)))
    pt, qt = max(1.0 - pm, 0.0), max(1.0 - qm, 0.0)
    if pt > 1e-9:
        kl += pt * (math.log(pt) - math.log(max(qt, EPS)))
    top1 = ref["i"][0] == test["i"][0] if ref["i"] and test["i"] else False
    return max(kl, 0.0), bound, top1


def compare(ref_prompts, test_prompts):
    tmap = {p["id"]: p for p in test_prompts}
    agg = {"all": [0, 0.0, 0, 0], "assistant": [0, 0.0, 0, 0]}  # n, klsum, top1, bound
    per = []
    missing, mism = [], []
    for rp in ref_prompts:
        tp = tmap.get(rp["id"])
        if tp is None:
            missing.append(rp["id"])
            continue
        if tp["ids"] != rp["ids"] or len(tp["rows"]) != len(rp["rows"]):
            mism.append(rp["id"])
            continue
        n, ks, t1 = 0, 0.0, 0
        for j, (a, b) in enumerate(zip(rp["rows"], tp["rows"])):
            kl, bound, same = kl_row(a, b)
            for key in ("all",) + (("assistant",) if j >= rp["assistant_from"] - 1 else ()):
                g = agg[key]
                g[0] += 1
                g[1] += kl
                g[2] += int(same)
                g[3] += int(bound)
            n += 1
            ks += kl
            t1 += int(same)
        per.append({"id": rp["id"], "n": n, "kl": ks / max(n, 1), "top1": t1 / max(n, 1)})
    res = {"prompts_ref": len(ref_prompts), "prompts_compared": len(per), "missing": missing, "token_mismatch": mism}
    for key, (n, ks, t1, bd) in agg.items():
        res[key] = {"positions": n, "mean_kl": ks / n if n else None, "top1": t1 / n if n else None,
                    "bound_share": bd / n if n else None}
    res["per_prompt"] = per
    return res


def verdict(res, min_prompts, max_kl, min_top1):
    a = res["all"]
    ok = (res["prompts_compared"] >= min_prompts and not res["missing"] and not res["token_mismatch"]
          and a["mean_kl"] is not None and a["mean_kl"] <= max_kl and a["top1"] >= min_top1)
    return ok


def run(base, model, prompts_path, ref_path, k=20, out_dump=None, min_prompts=200, max_kl=0.05,
        min_top1=0.85, limit=None, progress=print):
    prompts = read_prompts(prompts_path)
    if limit:
        prompts = prompts[:limit]
    ref_head, ref = read_dump(ref_path)
    ref = [r for r in ref if r["id"] in {p["id"] for p in prompts}]
    test = dump(base, model, prompts, min(k, ref_head.get("k", k)), out_dump or ref_path + ".served.jsonl", progress=progress)
    res = compare(ref, test)
    res.update({"check": "kl", "pass": verdict(res, int(min_prompts), max_kl, min_top1),
                "thresholds": {"max_mean_kl": max_kl, "min_top1": min_top1, "min_prompts": int(min_prompts),
                               "prompts_available": len(prompts)},
                "ref_source": ref_head.get("source")})
    return res
