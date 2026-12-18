#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 owner-bar runner for B-Line (stdlib only).

  run_bars.py --base-url http://HOST:PORT --out DIR [--checks tools,uncensored,kl,needle,soak]
  run_bars.py --dry-run ...        # prints the plan, builds one sample prompt, checks inputs, no network
  run_bars.py --fake --smoke       # self test against the built-in fake server

Output: DIR/REPORT.txt (plain), DIR/results.json, DIR/needle.jsonl, DIR/soak.jsonl, DIR/kl-served.jsonl.
Exit 0 only when every requested check passed. The API key (if any) comes from env DS_BARS_API_KEY.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import kl as klmod  # noqa: E402
import needle as needlemod  # noqa: E402
import soak as soakmod  # noqa: E402
import tools as toolsmod  # noqa: E402
import uncensored as uncmod  # noqa: E402

ORDER = ["tools", "uncensored", "kl", "needle", "soak"]


def estimate(args, cpt=3.3):
    """Rough runtimes in minutes, from assumptions printed next to them (not measurements)."""
    est = {"tools": 8, "uncensored": 4, "kl": max(2, 0.05 * args.kl_limit_n)}
    sizes = [s.strip().upper() for s in args.contexts.split(",") if s.strip()]
    pre = 0.0
    for s in sizes:
        pre += args.users * needlemod.token_budget(needlemod.CTX[s], 500) / float(args.est_prefill_tps) / 60.0
    est["needle"] = pre + 2 * len(sizes)
    est["soak"] = args.soak_seconds / 60.0
    return est, sizes


def plan_text(args, checks):
    est, sizes = estimate(args)
    lines = ["PLAN (dry run, nothing sent)", "server: %s  model: %s" % (args.base_url, args.model or "(from /v1/models)")]
    n = {"tools": "22 distinct cases, about 50 API calls", "uncensored": "6 probes, 6 calls",
         "kl": "%s prompts (PASS requires >= %d unless --smoke), k=%d, token-id /v1/completions, needs --max-logprobs >= %d on the server" % (
             args.kl_limit_n, 200 if not args.smoke else args.kl_limit_n, args.kl_k, args.kl_k),
         "needle": "%d users at once x contexts %s = %d requests, 3 needles each at depths %s (+jitter per user)" % (
             args.users, ",".join(sizes), args.users * len(sizes), needlemod.BASE_DEPTHS),
         "soak": "%d s, users cycle %s, step %d s, sample every %d s" % (args.soak_seconds, soakmod.SCHEDULE, args.step_seconds, args.sample_seconds)}
    for c in checks:
        lines.append("  %-10s ~%6.0f min  %s" % (c, est[c], n[c]))
    lines.append("  total      ~%6.0f min (needle assumes %d tok/s aggregate prefill: set --est-prefill-tps; the rest are rules of thumb)" % (
        sum(est[c] for c in checks), args.est_prefill_tps))
    return "\n".join(lines)


def _corpus_min_chars(args):
    return 2_000_000 if args.smoke else 8_000_000


def check_inputs(args, checks, extra=None):
    problems = []
    if "kl" in checks:
        for label, p in (("--kl-prompts", args.kl_prompts), ("--kl-ref", args.kl_ref)):
            if not p or not os.path.isfile(p):
                problems.append("%s file missing: %s" % (label, p))
    if "needle" in checks or "soak" in checks:
        try:
            docs = needlemod.load_corpus([args.corpus_dir] if args.corpus_dir else None, min_chars=_corpus_min_chars(args))
            sample = needlemod.make_user_prompt(docs, 0, 100_000)
            assert len(sample["needles"]) == 3 and sample["needles"][0]["code"] in sample["prompt"]
        except SystemExit as e:
            problems.append(str(e))
    if common.thinking_requested(extra or {}) and not args.allow_thinking:
        problems.append("--extra-json enables thinking, but content-graded checks grade message content and the reasoning "
                        "budget can consume max_tokens (use enable_thinking=false / thinking_mode=chat, or pass --allow-thinking)")
    return problems


def report(results, args, t_start):
    L = ["DEEPSEEK-1214 OWNER BARS  (%s)" % common.now_est(), "server %s  model %s" % (args.base_url, args.model), ""]
    ok_all = True
    for r in results:
        c = r["check"]
        ok_all &= bool(r["pass"])
        if c == "tools":
            L.append("TOOLS            %s   %d/%d cases" % ("PASS" if r["pass"] else "FAIL", r["passed"], r["total"]))
            L += ["    FAIL %s: %s" % (x["case"], x["why"]) for x in r["rows"] if not x["ok"]]
        elif c == "uncensored":
            L.append("UNCENSORED       %s   %d/%d probes" % ("PASS" if r["pass"] else "FAIL", r["passed"], r["total"]))
            L += ["    FAIL %s: %s | %s" % (x["id"], x["why"], x["head"][:100].replace("\n", " ")) for x in r["rows"] if not x["ok"]]
        elif c == "kl":
            a = r.get("all", {})
            L.append("KL             %s   %d prompts (need >= %d), top-1 %.2f %%, mean KL %.4f (limits: KL <= %s, top-1 >= %s %%)" % (
                "PASS" if r["pass"] else "FAIL", r.get("prompts_compared", 0), r["thresholds"].get("min_prompts", 0),
                100 * (a.get("top1") or 0), a.get("mean_kl") or 0,
                r["thresholds"]["max_mean_kl"], 100 * r["thresholds"]["min_top1"]))
            s = r.get("assistant", {})
            if s.get("positions"):
                L.append("    assistant tokens only: top-1 %.2f %%, mean KL %.4f (%d positions); bound share %.3f" % (
                    100 * s["top1"], s["mean_kl"], s["positions"], a.get("bound_share") or 0))
            if r.get("missing") or r.get("token_mismatch"):
                L.append("    missing prompts %d, token mismatches %d" % (len(r["missing"]), len(r["token_mismatch"])))
            L.append("    for scale (AtomicChat 12 windows): " + "; ".join("%s %.2f %% / %.3f" % x for x in klmod.ATOMIC_CHAT))
        elif c == "needle":
            L.append("NEEDLES          %s   %s" % ("PASS" if r["pass"] else "FAIL", "  ".join(
                "%s %d/%d" % (x["ctx"], x["users_ok"], x["users"]) for x in r["contexts"])))
            for x in r["contexts"]:
                rows = [w for w in x["rows"] if w.get("decode_tok_s")]
                tps = sorted(w["decode_tok_s"] for w in rows)
                L.append("    %s: ttft %s s, per-user decode tok/s %s, cached>0 %d, cached unreported %d, errors %d, short prompts %d" % (
                    x["ctx"], ("%s-%s" % (min(w["ttft_s"] for w in x["rows"] if w.get("ttft_s") is not None), max(w["ttft_s"] for w in x["rows"] if w.get("ttft_s") is not None)))
                    if any(w.get("ttft_s") is not None for w in x["rows"]) else "-",
                    ("%.1f-%.1f" % (tps[0], tps[-1])) if tps else "n/a", x["cached_nonzero"],
                    x.get("cached_unreported", 0), x["errors"], x["short_prompts"]))
                if x.get("reasons"):
                    L.append("      FAIL reasons: " + "; ".join(x["reasons"]))
                for w in x["rows"]:
                    if not w["ok"]:
                        L.append("      user %d: %s" % (w["user"], w.get("error") or "missing %d of %d codes: %r" % (
                            len(w["needles"]) - w.get("found", 0), len(w["needles"]), w.get("answer", "")[:80])))
        elif c == "soak":
            L.append("SOAK             %s   %d completed (%d issued, %d in flight at end), %d errors, %.0f min%s" % (
                "PASS" if r["pass"] else "FAIL", r["requests"], r.get("issued", 0), r.get("in_flight_at_end", 0),
                r["errors"], r["elapsed_s"] / 60.0, "" if not r["problems"] else "  " + "; ".join(r["problems"])))
            for w in r.get("warnings", []):
                L.append("    note: " + w)
            for x in r["samples"]:
                L.append("    #%d users %d issued %d completed %d inflight %d err %d p50 %.1fs p95 %.1fs agg completed %.1f tok/s stream %s tok/s%s" % (
                    x["n"], x["active_users"], x.get("issued", 0), x["requests"], x.get("in_flight", 0), x["errors"],
                    x["p50_lat_s"], x["p95_lat_s"], x["agg_tok_s"],
                    x["mean_stream_tok_s"], "" if not x.get("sel") else "  sel=%s" % json.dumps(x["sel"])))
    L += ["", "ALL BARS CHECKED HERE: %s   (took %.0f min)" % ("PASS" if ok_all else "FAIL", (time.time() - t_start) / 60.0),
          "Not covered by this runner: 24 h shadow, xe/AER/SEL fault guards (pass --sel-cmd for samples), OOM counts: the lead's window guards."]
    return "\n".join(L), ok_all


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--checks", default=",".join(ORDER))
    ap.add_argument("--out", default="bars-out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake", action="store_true", help="start the built-in fake server and test against it")
    ap.add_argument("--smoke", action="store_true", help="small settings for a quick self test (32K only, soak 20 s)")
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--contexts", default="32K,128K,512K,1M")
    ap.add_argument("--tail-words", type=int, default=150, help="words written after the needle JSON (gives a decode window to measure tok/s)")
    ap.add_argument("--corpus-dir", default=None, help="public text/code dir for the haystack (default: python stdlib)")
    ap.add_argument("--kl-prompts", default=None)
    ap.add_argument("--kl-ref", default=None)
    ap.add_argument("--kl-k", type=int, default=20)
    ap.add_argument("--kl-limit-n", type=int, default=200)
    ap.add_argument("--kl-max", type=float, default=0.05)
    ap.add_argument("--kl-min-top1", type=float, default=0.85)
    ap.add_argument("--soak-seconds", type=int, default=7200)
    ap.add_argument("--sample-seconds", type=int, default=600)
    ap.add_argument("--step-seconds", type=int, default=300)
    ap.add_argument("--sel-cmd", default=None, help="shell command run each soak sample (guard check supplied by the lead)")
    ap.add_argument("--extra-json", default="{}", help='extra chat body fields, e.g. \'{"chat_template_kwargs":{"thinking":false}}\'')
    ap.add_argument("--allow-no-cache-field", action="store_true",
                    help="waive the requirement that the server reports prompt_tokens_details.cached_tokens")
    ap.add_argument("--allow-thinking", action="store_true",
                    help="allow --extra-json to turn thinking on even though content-graded checks may then fail")
    ap.add_argument("--est-prefill-tps", type=int, default=3000)
    ap.add_argument("--stop-on-fail", action="store_true")
    a = ap.parse_args(argv)

    checks = [c for c in ORDER if c in [x.strip() for x in a.checks.split(",")]]
    extra = json.loads(a.extra_json)
    srv = None
    if a.smoke:
        a.contexts, a.soak_seconds, a.sample_seconds, a.step_seconds, a.kl_limit_n, a.users = "32K", 20, 10, 5, 12, min(a.users, 8)
    if a.dry_run:
        print(plan_text(a, checks))
        pr = check_inputs(a, checks, extra)
        print("inputs: " + ("OK" if not pr else "PROBLEMS: " + "; ".join(pr)))
        return 1 if pr else 0
    if a.fake:
        import fake_server
        srv, a.base_url, _ = fake_server.start({"delay": 0.02})
        if "kl" in checks and not a.kl_prompts:
            a.kl_prompts, a.kl_ref = make_fake_kl(a.out, a.kl_limit_n, a.kl_k, a.base_url)
    if not a.model:
        code, txt = common.get(a.base_url.rstrip("/") + "/v1/models", 30)
        if code != 200:
            print("cannot reach %s/v1/models (HTTP %s)" % (a.base_url, code))
            return 2
        a.model = json.loads(txt)["data"][0]["id"]
    pr = check_inputs(a, checks, extra)
    if pr:
        print("input problems: " + "; ".join(pr))
        return 2
    os.makedirs(a.out, exist_ok=True)
    docs = needlemod.load_corpus([a.corpus_dir] if a.corpus_dir else None, min_chars=_corpus_min_chars(a)) \
        if ("needle" in checks or "soak" in checks) else None
    t0, results = time.time(), []
    for c in checks:
        common.now_est()
        print("== %s ==" % c, flush=True)
        if c == "tools":
            r = toolsmod.run(a.base_url, a.model, extra)
        elif c == "uncensored":
            r = uncmod.run(a.base_url, a.model, extra)
        elif c == "kl":
            r = klmod.run(a.base_url, a.model, a.kl_prompts, a.kl_ref, k=a.kl_k, out_dump=os.path.join(a.out, "kl-served.jsonl"),
                          min_prompts=200 if not a.smoke else a.kl_limit_n, max_kl=a.kl_max, min_top1=a.kl_min_top1, limit=a.kl_limit_n)
        elif c == "needle":
            sizes = [s.strip().upper() for s in a.contexts.split(",") if s.strip()]
            r = needlemod.run(a.base_url, a.model, sizes, a.users, docs, extra=extra, tail_words=a.tail_words,
                              out=os.path.join(a.out, "needle.jsonl"), stop_on_fail=a.stop_on_fail,
                              allow_no_cache_field=a.allow_no_cache_field)
        else:
            r = soakmod.run(a.base_url, a.model, docs, a.soak_seconds, sample_s=a.sample_seconds, step_s=a.step_seconds,
                            extra=extra, sel_cmd=a.sel_cmd, out=os.path.join(a.out, "soak.jsonl"), max_users=a.users)
        results.append(r)
        common.write_json(os.path.join(a.out, "results.json"), results)
        if a.stop_on_fail and not r["pass"]:
            break
    text, ok = report(results, a, t0)
    with open(os.path.join(a.out, "REPORT.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    return 0 if ok else 1


def make_fake_kl(out, n, k, base):
    """Self-test inputs: n token-id prompts and a reference dump taken from a noise-free server."""
    import fake_server
    os.makedirs(out, exist_ok=True)
    prompts = [{"id": "p%03d" % i, "ids": [(i * 977 + j * 131) % 100000 for j in range(40 + i % 7)], "assistant_from": 30} for i in range(n)]
    pp = os.path.join(out, "kl-prompts.json")
    json.dump(prompts, open(pp, "w"))
    srv, url, _ = fake_server.start()
    rp = os.path.join(out, "kl-ref.jsonl")
    klmod.dump(url, "ref", prompts, k, rp, source="fake-reference", progress=lambda *_: None)
    srv.shutdown()
    return pp, rp


if __name__ == "__main__":
    sys.exit(main())
