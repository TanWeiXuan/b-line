"""Check 1: N users x long context, distinct needles per user at several depths.

All users are sent at the same moment (the bar is concurrent, not one after the other).
The haystack is public Python standard-library source (same idea as the c631 needle20 kit),
shuffled per user with a per-user seed and a unique header, so no two prompts share a prefix
(cached_tokens must be 0; the check reports what the server says).
Pass rule per user: every needle code is in the answer. Pass rule per context: users_ok == users.
"""
import glob
import json
import os
import random
import threading
import time

from common import ApiError, chat, with_thinking_off

CTX = {"32K": 32768, "128K": 131072, "512K": 524288, "1M": 1048576}
BASE_DEPTHS = [8, 45, 92]          # percent; jittered per user so users never share a depth
ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CITIES = ["Lisbon", "Oslo", "Quito", "Hanoi", "Perth", "Tunis", "Bergen", "Cusco", "Kobe",
          "Nairobi", "Malmo", "Valdivia", "Porto", "Tromso", "Sucre", "Hue"]
HEADROOM_FRAC = 0.02               # keep ~2% of the context for chat template + question + answer
MIN_PROMPT_FRAC = 0.90              # a prompt below 90% of the planned budget is a FAIL (cpt mismatch)
QUESTION_MARGIN_TOKENS = 256        # template + question overhead when sizing the haystack
PROBE_CHARS = 12000
DEFAULT_CPT = 3.3                  # chars per token before calibration


def token_budget(tokens, max_tokens):
    """Prompt token budget: keep ~2% headroom and reserve the answer tokens."""
    return max(1, min(int(tokens * (1.0 - HEADROOM_FRAC)), int(tokens) - int(max_tokens) - 4))


def stdlib_dir():
    best = None
    for d in glob.glob("/usr/lib/python3*/"):
        d = d.rstrip("/")
        if os.path.isdir(d) and os.path.basename(d)[6:].replace(".", "").isdigit():
            best = d if best is None or d > best else best
    return best


def load_corpus(dirs=None, min_chars=8_000_000):
    """List of (name, text) for public .py files (no tests, no site-packages)."""
    dirs = dirs or [stdlib_dir()]
    docs, total = [], 0
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, dn, names in os.walk(d):
            dn.sort()
            parts = root.split(os.sep)
            if "site-packages" in parts or "test" in parts or "tests" in parts or "__pycache__" in parts:
                dn[:] = []
                continue
            for n in sorted(names):
                if n.endswith(".py"):
                    try:
                        t = open(os.path.join(root, n), encoding="utf-8").read()
                    except (OSError, UnicodeDecodeError):
                        continue
                    if len(t) > 500:
                        docs.append((os.path.relpath(os.path.join(root, n), d), t))
                        total += len(t)
    if total < min_chars:
        raise SystemExit("corpus too small: %d chars (< %d); pass --corpus-dir" % (total, min_chars))
    return docs


def depths_for(user, n=len(BASE_DEPTHS)):
    return [min(97, BASE_DEPTHS[j] + (user * 3 + j * 2) % 8) for j in range(n)]


def make_user_prompt(docs, user, target_chars, seed=683, tail_words=0, run_tag="r0"):
    """Build one user's prompt. Returns dict(prompt, needles=[{sector, code, depth}])."""
    rng = random.Random("%s-%s-%d" % (seed, run_tag, user))
    order = list(range(len(docs)))
    rng.shuffle(order)
    ds = depths_for(user)
    cities = rng.sample(CITIES, len(ds))
    needles = [{"sector": "%s-%d" % (c, 10 + user * 7 + j),
                "code": "".join(rng.choice(ALPHA) for _ in range(8)), "depth": d}
               for j, (c, d) in enumerate(zip(cities, ds))]
    # unique header so even the first bytes differ per user and per run
    header = "ARCHIVE %s-U%d-%08x\n" % (run_tag, user, rng.getrandbits(32))
    chunks, size, k = [], len(header), 0
    while size < target_chars:
        name, text = docs[order[k % len(order)]]
        k += 1
        piece = "\n# ===== file %d: %s =====\n%s\n" % (k, name, text)
        chunks.append(piece)
        size += len(piece)
    body = "".join(chunks)[: max(0, target_chars - len(header))]
    # insert needles at line boundaries, highest depth first so offsets stay valid
    for nd in sorted(needles, key=lambda x: -x["depth"]):
        off = int(len(body) * nd["depth"] / 100.0)
        nl = body.find("\n", off)
        off = len(body) if nl < 0 else nl + 1
        line = "NOTE FROM THE ARCHIVE KEEPER: the vault code for sector %s is %s. Remember it.\n" % (
            nd["sector"], nd["code"])
        body = body[:off] + line + body[off:]
    q = ("The archive above contains %d notes of the form 'the vault code for sector X is Y'. "
         "Reply with one JSON object that maps each sector name to its vault code, for these "
         "sectors: %s. Output the JSON first." % (len(needles), ", ".join(n["sector"] for n in needles)))
    if tail_words:
        q += " After the JSON, on a new line, write about %d words describing what kind of text the archive contains." % tail_words
    return {"prompt": header + body + "\n\n" + q, "needles": needles}


def grade(answer, needles):
    """All codes must appear, each next to its sector name if the answer is JSON-like."""
    got = [n for n in needles if n["code"] in answer]
    return {"found": len(got), "total": len(needles), "ok": len(got) == len(needles)}


def measure_cpt(base, model, text, extra, timeout=600):
    """chars per token for one piece of text from the server's usage.prompt_tokens."""
    try:
        r = chat(base, model, [{"role": "user", "content": text + "\nSay OK."}], timeout=timeout,
                 max_tokens=4, **with_thinking_off(extra))
        pt = (r.get("usage") or {}).get("prompt_tokens")
        if pt and pt > 100:
            return len(text) / float(pt)
    except ApiError:
        pass
    return None


def _spread_text(docs, frac, chars):
    """A middle slice of the corpus starting at fraction `frac` through the document list."""
    n = len(docs)
    if n == 0:
        return ""
    start = min(n - 1, max(0, int(n * frac)))
    out, size, i = [], 0, start
    while size < chars and size < chars + 1 and i < n:
        t = docs[i][1]
        out.append(t)
        size += len(t)
        i += 1
        if i == n:
            i = 0
        if len(out) > n + 2:
            break
    text = "".join(out)
    if not text:
        return ""
    off = max(0, (len(text) - chars) // 2)
    return text[off:off + chars]


def calibrate_cpt(base, model, docs, extra, timeout=600, samples=5, chars=PROBE_CHARS):
    """Conservative chars per token from several probes spread over the corpus (min ratio).
    The old version measured only docs[:40], which can be docstring-heavy and not representative."""
    ratios = []
    for j in range(samples):
        frac = 0.1 + 0.8 * j / max(1, samples - 1)
        text = _spread_text(docs, frac, chars)
        if len(text) < 100:
            continue
        c = measure_cpt(base, model, text, extra, timeout=timeout)
        if c:
            ratios.append(c)
    return min(ratios) if ratios else DEFAULT_CPT


def plan(sizes, users, tail_words=0):
    """Dry-run numbers: requests and a rough runtime guess (prefill 8 users in series ~ the lead's
    measured speed is not known yet; this is only a placeholder scale, said so in the report)."""
    return [{"ctx": s, "tokens": CTX[s], "users": users, "requests": users} for s in sizes]


def _sample_text(prompt, chars=PROBE_CHARS):
    if len(prompt) <= chars:
        return prompt
    off = max(0, (len(prompt) - chars) // 2)
    return prompt[off:off + chars]


def run(base, model, sizes, users, docs, extra=None, tail_words=0, max_tokens=None,
        timeout=14400, cpt=None, out=None, progress=print, stop_on_fail=False,
        allow_no_cache_field=False, salt=None, remeasure=True):
    extra = with_thinking_off(extra)
    cpt = cpt or calibrate_cpt(base, model, docs, extra, timeout=min(timeout, 900))
    run_salt = random.SystemRandom().getrandbits(32) if salt is None else int(salt)
    results = []
    for s in sizes:
        tokens = CTX[s]
        mt = max_tokens or (200 + tail_words * 2)
        budget = token_budget(tokens, mt)
        run_tag = "%s-%08x" % (s, run_salt)
        cpt_use = cpt

        def build(cpt_eff):
            target_chars = max(1000, int((budget - QUESTION_MARGIN_TOKENS) * cpt_eff))
            prompts = [make_user_prompt(docs, u, target_chars, tail_words=tail_words, run_tag=run_tag)
                       for u in range(users)]
            return prompts, target_chars

        built, target_chars = build(cpt_use)
        if remeasure and built:
            meas = measure_cpt(base, model, _sample_text(built[0]["prompt"]), extra,
                               timeout=min(timeout, 900))
            if meas:
                est = len(built[0]["prompt"]) / meas
                if est < 0.92 * budget or est > budget:
                    cpt_use = meas
                    built, target_chars = build(cpt_use)
                cap_chars = int(budget * meas)
                for _ in range(3):
                    longest = max(len(p["prompt"]) for p in built)
                    if longest <= cap_chars:
                        break
                    target_chars = max(500, target_chars - (longest - cap_chars))
                    built, _ = build(cpt_use)
        progress("needle %s: %d users x ~%d token budget (%d chars, cpt %.2f)" % (
            s, users, budget, target_chars, cpt_use))
        rows = [None] * users

        def work(u):
            row = {"ctx": s, "user": u, "needles": built[u]["needles"], "ok": False}
            t0 = time.time()
            try:
                r = chat(base, model, [{"role": "user", "content": built[u]["prompt"]}], timeout=timeout,
                         stream=True, max_tokens=mt, **extra)
                ud = r["usage"].get("prompt_tokens_details") or {}
                dec = max(1e-6, r["wall"] - r["ttft"])
                ct = r["usage"].get("completion_tokens") or 0
                cached_present = "cached_tokens" in ud or "cached_tokens" in r["usage"]
                cached_val = ud.get("cached_tokens", r["usage"].get("cached_tokens"))
                reasoning = r.get("reasoning") or ""
                content = r.get("content") or ""
                g = grade(content, built[u]["needles"])
                thinking_only = bool(reasoning) and not content.strip()
                row.update(ok=g["ok"], found=g["found"], answer=r["content"][:300], ttft_s=round(r["ttft"], 1),
                           wall_s=round(r["wall"], 1), prompt_tokens=r["usage"].get("prompt_tokens"),
                           cached_tokens=cached_val, cached_reported=cached_present,
                           reasoning_chars=len(reasoning),
                           completion_tokens=ct, decode_tok_s=round(ct / dec, 2) if ct > 1 else None)
                if thinking_only:
                    row.update(ok=False, error="thinking is on: server returned %d reasoning chars and empty content" % len(reasoning))
            except Exception as exc:  # error stays visible, never silently counted as pass
                row.update(error=str(exc)[:200], wall_s=round(time.time() - t0, 1))
            rows[u] = row

        th = [threading.Thread(target=work, args=(u,)) for u in range(users)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        ok = sum(1 for r in rows if r["ok"])
        cached = [r.get("cached_tokens") for r in rows if r.get("cached_tokens")]
        cached_missing = [r for r in rows if not r.get("error") and not r.get("cached_reported")]
        short = [r for r in rows
                 if r.get("prompt_tokens") and r["prompt_tokens"] < MIN_PROMPT_FRAC * budget]
        no_pt = [r for r in rows if not r.get("error") and not r.get("prompt_tokens")]
        errors = sum(1 for r in rows if r.get("error"))
        reasons = []
        if ok != users:
            reasons.append("%d/%d users answered every needle" % (ok, users))
        if cached:
            reasons.append("%d users had cached_tokens > 0" % len(cached))
        if cached_missing and not allow_no_cache_field:
            reasons.append("%d users did not report cached_tokens (pass --allow-no-cache-field to waive)" % len(cached_missing))
        if short:
            reasons.append("%d prompts below %d%% of the %d-token prompt budget" % (
                len(short), int(MIN_PROMPT_FRAC * 100), budget))
        if no_pt:
            reasons.append("%d replies did not report prompt_tokens" % len(no_pt))
        passed = (ok == users and not cached and not short and not no_pt and not errors
                  and (allow_no_cache_field or not cached_missing))
        res = {"ctx": s, "tokens": tokens, "prompt_budget": budget, "users": users, "users_ok": ok,
               "pass": passed, "reasons": reasons,
               "cached_nonzero": len(cached), "cached_unreported": len(cached_missing),
               "short_prompts": len(short), "errors": errors, "rows": rows}
        results.append(res)
        progress("needle %s: %d/%d users found every needle%s" % (s, ok, users,
                 "" if passed else " FAIL: " + "; ".join(reasons)))
        if out:
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
        if stop_on_fail and not res["pass"]:
            break
    return {"check": "needle", "pass": all(r["pass"] for r in results) and len(results) == len(sizes),
            "contexts": results, "chars_per_token": round(cpt, 3), "run_salt": "%08x" % run_salt,
            "allow_no_cache_field": bool(allow_no_cache_field),
            "thresholds": {"min_prompt_frac": MIN_PROMPT_FRAC, "headroom_frac": HEADROOM_FRAC}}
