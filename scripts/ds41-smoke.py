#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""ds41-smoke.py - the checks of the DeepSeek-V4.1-Flash-1214 smoke test, against a RUNNING engine process and (optionally) the server in front.
scripts/ds41-smoke.sh starts both, runs this, and stops them; the installer runs that script last. Stdlib only, loopback only, prints no keys.

  ds41-smoke.py --engine-port 18098 [--server-port 8000] [--served-name deepseek-v4.1-flash-1214] [--api-key-file F]
                [--tokens 96] [--expect-stages 4] [--no-mtp] [--out smoke.json] [--md-row LABEL]

Engine checks (POST /v1/generate, token ids in and out; the prompt ids are scripts/data/ds41-smoke-prompts.json, made with the quant's tokenizer.json,
whose sha256 is checked against --model DIR/tokenizer.json when given):
  E1 /health: loaded, the expected card count, the drafter on when expected
  E2 three prompts (chat, code, agent), greedy: tokens come back, no non-finite logits, a finish reason
  E3 the same request twice gives the same tokens (deterministic)
  E4 drafted (DSpark k=3 + the per-request switches + prompt lookup): exactly the tokens of plain decoding; tok/s and drafts accepted
Server checks (OpenAI API, only with --server-port):
  S1 /v1/models lists the served name   S2 a short question answered (17 + 25 -> 42)   S2b that answer ENDS by itself (finish "stop",
  not "length": c769 window 3 found the model answering 42 and then running on to max_tokens)   S3 the same streamed
  S4 a tool call: get_weather(city=Paris) comes back as tool_calls (finish "tool_calls"). The replies are kept in --out for diagnosis.
Exit 0 when every check passed, 1 otherwise. --md-row prints one result-table row (plain | chat k3 | code k3 | agent k3 | accepted | identity).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "data", "ds41-smoke-prompts.json")
TIMEOUT = 900


def http(port, path, body=None, key=None, timeout=TIMEOUT, raw=False):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, headers=h, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode("utf-8", "replace")
            return r.status, (txt if raw else (json.loads(txt) if txt.strip() else {}))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:400]
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 0, str(e)[:400]


class Report:
    def __init__(self):
        self.checks, self.data = [], {}

    def add(self, cid, ok, what, detail=""):
        self.checks.append({"id": cid, "ok": bool(ok), "what": what, "detail": detail})
        print("  %-4s %-2s %s%s" % (cid, "ok" if ok else "NO", what, (": " + detail) if detail and not ok else ""), flush=True)
        return ok

    @property
    def passed(self):
        return all(c["ok"] for c in self.checks) and bool(self.checks)


def engine_checks(a, rep, prompts):
    st, h = http(a.engine_port, "/health", timeout=30)
    ok = st == 200 and isinstance(h, dict) and h.get("loaded") is True
    ok = rep.add("E1", ok and h.get("stages") == a.expect_stages and (a.no_mtp or h.get("mtp_enabled") is True),
            "engine /health: loaded, %d cards%s" % (a.expect_stages, "" if a.no_mtp else ", drafter on"),
            "status %s, %s" % (st, json.dumps({k: h.get(k) for k in ("loaded", "stages", "mtp_enabled", "mtp_k", "max_ctx")}) if isinstance(h, dict) else h))
    if not ok:
        return
    rep.data["engine_health"] = {k: h.get(k) for k in ("stages", "slots", "max_ctx", "max_rows", "mtp_k", "mtp_enabled", "load_s")}
    base = {}
    plain = {}
    for p in prompts:
        st, d = http(a.engine_port, "/v1/generate", {"prompt_ids": p["ids"], "max_tokens": a.tokens, "temperature": 0, "stop_ids": [], "mtp": False})
        good = st == 200 and isinstance(d, dict) and isinstance(d.get("output_ids"), list) and len(d["output_ids"]) >= 1
        if good:
            base[p["kind"]] = d["output_ids"]
            plain[p["kind"]] = d
        rep.add("E2", good and d.get("nonfinite", 1) == 0 and d.get("finish_reason") in ("eos", "length", "max_ctx", "stop"),
                "plain %s: %s tokens, %s tok/s" % (p["kind"], len(d["output_ids"]) if good else "-", "%.1f" % d.get("decode_tok_s", 0) if good else "-"),
                "status %s %s" % (st, (json.dumps({k: d.get(k) for k in ("nonfinite", "finish_reason")}) if good else str(d)[:200])))
    rep.data["plain"] = {k: {"tok_s": round(v.get("decode_tok_s", 0), 2), "tokens": len(v["output_ids"]), "prefill_tok_s": round(v.get("prefill_tok_s", 0), 1)} for k, v in plain.items()}
    if "chat" in base:
        st, d = http(a.engine_port, "/v1/generate", {"prompt_ids": prompts[0]["ids"], "max_tokens": a.tokens, "temperature": 0, "stop_ids": [], "mtp": False})
        rep.add("E3", st == 200 and isinstance(d, dict) and d.get("output_ids") == base["chat"], "the same request twice: same tokens",
                "differs" if st == 200 else "status %s" % st)
    if a.no_mtp:
        return
    drafted = {}
    for p in prompts:
        if p["kind"] not in base:
            continue
        st, d = http(a.engine_port, "/v1/generate", {"prompt_ids": p["ids"], "max_tokens": a.tokens, "temperature": 0, "stop_ids": [], "mtp": True,
                                                       "mtp_k": 3, "c749": 7, "lookup": 1})
        good = st == 200 and isinstance(d, dict) and isinstance(d.get("output_ids"), list)
        ms = d.get("mtp_stats", {}) if good else {}
        same = good and d["output_ids"] == base[p["kind"]]
        if good:
            drafted[p["kind"]] = {"tok_s": round(d.get("decode_tok_s", 0), 2), "accepted": ms.get("accepted"), "drafted": ms.get("drafted"),
                                  "tokens_per_pass": round(ms.get("tokens_per_pass", 0), 2), "same_as_plain": same}
        rep.add("E4", same and ms.get("passes", 0) > 0, "drafted %s (k=3 + lookup): same tokens as plain, %s tok/s, %s/%s drafts accepted" % (
                p["kind"], "%.1f" % d.get("decode_tok_s", 0) if good else "-", ms.get("accepted", "-"), ms.get("drafted", "-")),
                "status %s, same=%s, passes=%s" % (st, same, ms.get("passes")))
    rep.data["drafted"] = drafted


def server_checks(a, rep, key):
    st, m = http(a.server_port, "/v1/models", key=key, timeout=30)
    ids = [x.get("id") for x in m.get("data", [])] if isinstance(m, dict) else []
    rep.add("S1", st == 200 and a.served_name in ids, "server /v1/models lists %s" % a.served_name, "status %s, models %s" % (st, ids or str(m)[:120]))
    q = {"model": a.served_name, "messages": [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}], "max_tokens": 400, "temperature": 0}
    t0 = time.time()
    st, d = http(a.server_port, "/v1/chat/completions", q, key=key)
    msg = d["choices"][0]["message"] if st == 200 and isinstance(d, dict) and d.get("choices") else {}
    text = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
    fin = d["choices"][0].get("finish_reason") if msg else None
    rep.data["chat"] = {"seconds": round(time.time() - t0, 1), "finish_reason": fin, "completion_tokens": (d.get("usage") or {}).get("completion_tokens") if isinstance(d, dict) else None,
                        "content": (msg.get("content") or "")[:600], "reasoning_chars": len(msg.get("reasoning_content") or ""), "reasoning_head": (msg.get("reasoning_content") or "")[:300]}
    rep.add("S2", "42" in (msg.get("content") or "") or ("42" in text and fin == "length"),
            "chat: 17 + 25 answered 42", "status %s, content %r" % (st, (msg.get("content") or str(d))[:160]))
    rep.add("S2b", fin == "stop", "chat: the answer ends by itself (finish stop, %s of %d tokens)" % (rep.data["chat"]["completion_tokens"], q["max_tokens"]),
            "finish %s after %s tokens; content %r" % (fin, rep.data["chat"]["completion_tokens"], (msg.get("content") or "")[:120]))
    st, body = http(a.server_port, "/v1/chat/completions", dict(q, stream=True), key=key, raw=True)
    got, done = "", False
    if st == 200:
        for line in body.splitlines():
            if line.startswith("data: "):
                if line[6:].strip() == "[DONE]":
                    done = True
                    continue
                try:
                    ch = json.loads(line[6:])["choices"][0].get("delta", {})
                    got += (ch.get("content") or "") + (ch.get("reasoning_content") or "")
                except (ValueError, KeyError, IndexError):
                    pass
    rep.add("S3", st == 200 and done and "42" in got, "chat streamed: 42 (answer or reasoning) and [DONE]", "status %s, done=%s, text %r" % (st, done, got[:120]))
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    q = {"model": a.served_name, "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool."}],
         "tools": tools, "tool_choice": "auto", "max_tokens": 1024, "temperature": 0}
    st, d = http(a.server_port, "/v1/chat/completions", q, key=key)
    ch = d["choices"][0] if st == 200 and isinstance(d, dict) and d.get("choices") else {}
    calls = (ch.get("message") or {}).get("tool_calls") or []
    args = {}
    if calls:
        try:
            args = json.loads(calls[0]["function"]["arguments"])
        except (ValueError, KeyError, TypeError):
            args = {}
    rep.data["tool"] = {"finish_reason": ch.get("finish_reason"), "completion_tokens": (d.get("usage") or {}).get("completion_tokens") if isinstance(d, dict) else None,
                        "calls": calls[:2], "content": ((ch.get("message") or {}).get("content") or "")[:400], "reasoning_chars": len((ch.get("message") or {}).get("reasoning_content") or "")}
    rep.add("S4", ch.get("finish_reason") == "tool_calls" and calls and calls[0].get("function", {}).get("name") == "get_weather" and "paris" in str(args.get("city", "")).lower(),
            "tool call: get_weather(city=Paris)", "status %s, finish %s, calls %s" % (st, ch.get("finish_reason"), json.dumps(calls)[:200] if calls else str(d)[:200]))


def md_row(label, data):
    pl = data.get("plain", {})
    dr = data.get("drafted", {})
    if not pl:
        return "| %s | not measured | | | | | |" % label
    mean = sum(v["tok_s"] for v in pl.values()) / len(pl)
    acc = sum((v.get("accepted") or 0) for v in dr.values())
    tot = sum((v.get("drafted") or 0) for v in dr.values())
    ident = "ALL IDENTICAL" if dr and all(v["same_as_plain"] for v in dr.values()) else ("NOT IDENTICAL" if dr else "n/a")
    f = lambda k: "%.1f" % dr[k]["tok_s"] if k in dr else "n/a"
    return "| %s | %.1f (%.1f ms) | %s | %s | %s | %d/%d | %s |" % (label, mean, 1000.0 / mean if mean else 0, f("chat"), f("code"), f("agent"), acc, tot, ident)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-port", type=int, required=True)
    ap.add_argument("--server-port", type=int, default=0)
    ap.add_argument("--served-name", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--model", default="", help="engine folder: its tokenizer.json must match the one the smoke prompts were made with")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--expect-stages", type=int, default=4)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--md-row", default="")
    a = ap.parse_args()
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    pj = json.load(open(PROMPTS))
    rep = Report()
    print("ds41-smoke: engine 127.0.0.1:%d%s" % (a.engine_port, ", server 127.0.0.1:%d" % a.server_port if a.server_port else ""), flush=True)
    if a.model:
        tj = os.path.join(a.model, "tokenizer.json")
        sha = hashlib.sha256(open(tj, "rb").read()).hexdigest() if os.path.isfile(tj) else ""
        rep.add("E0", sha == pj["tokenizer_sha256"], "the model's tokenizer.json is the one the smoke prompts were made with", "sha256 %s vs %s" % (sha[:12] or "missing", pj["tokenizer_sha256"][:12]))
    t0 = time.time()
    engine_checks(a, rep, pj["prompts"])
    if a.server_port:
        server_checks(a, rep, key)
    out = {"passed": rep.passed, "seconds": round(time.time() - t0, 1), "checks": rep.checks, **rep.data}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
    print("ds41-smoke: %s (%d of %d checks passed, %.0f s)" % ("PASS" if rep.passed else "FAIL", sum(c["ok"] for c in rep.checks), len(rep.checks), out["seconds"]))
    if a.md_row:
        print(md_row(a.md_row, rep.data))
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
