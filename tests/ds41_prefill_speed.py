#!/usr/bin/env python3
"""c681: prefill speed of a running DeepSeek engine process (xenithium-ds41-1214[-iq]) on long prompts of deterministic ordinary token ids.
    python3 -I tests/ds41_prefill_speed.py PORT [--lens 2048,8192,32768] [--gen 2]
Prints per length: prefill seconds, prefill tok/s, decode tok/s, first token (the engine's own numbers from /v1/generate). Needs --ctx > the longest length."""
import argparse, json, sys, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("port", type=int); ap.add_argument("--lens", default="2048,8192,32768"); ap.add_argument("--gen", type=int, default=2); ap.add_argument("--profile", action="store_true", help="after the prefill runs, one 1-user decode run (2048-token prompt, 24 tokens) with profile:true: prints the engine's per-phase ms per step incl. the stage hand-off (what a peer path could save)"); a = ap.parse_args()
bad = 0
for n in [int(x) for x in a.lens.split(",")]:
    ids = [(i * 104729 + 7) % 90000 + 2000 for i in range(n)]
    body = json.dumps({"prompt_ids": ids, "max_tokens": a.gen, "temperature": 0, "stop_ids": []}).encode()
    try:
        d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/generate" % a.port, body, {"Content-Type": "application/json"}), timeout=7200).read())
    except Exception as e:
        print("len %6d: FAILED %s" % (n, e)); bad += 1; continue
    ok = d.get("ok") and d.get("nonfinite", 1) == 0
    print("len %6d: prefill %8.1f s = %7.1f tok/s | decode %.2f tok/s | first token %s | nonfinite %s %s" % (n, d["prefill_s"], d["prefill_tok_s"], d.get("decode_tok_s", 0), d["output_ids"][:1], d.get("nonfinite"), "ok" if ok else "BAD"))
    bad += not ok
if a.profile:
    ids = [(i * 104729 + 7) % 90000 + 2000 for i in range(2048)]
    body = json.dumps({"prompt_ids": ids, "max_tokens": 1, "temperature": 0, "stop_ids": [], "profile": True}).encode()
    d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/generate" % a.port, body, {"Content-Type": "application/json"}), timeout=7200).read())
    print("prefill of 2048 tokens with profile: %.1f s; seconds per phase summed over the 4 stages (each phase = kernels + launch + sync): %s" % (d["prefill_s"], d.get("prefill_profile", "(none)")))
    for prof in (False, True):   # the plain run is the real speed; the profile run drains the queue at every phase boundary (slower, but it says where a step goes)
        body = json.dumps({"prompt_ids": ids, "max_tokens": 24, "temperature": 0, "stop_ids": [], "profile": prof}).encode()
        d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/generate" % a.port, body, {"Content-Type": "application/json"}), timeout=7200).read())
        n = max(1, d.get("decode_tokens", 1)); ds = d.get("decode_stats", {}); wall = 1000.0 * d.get("decode_s", 0) / n
        busy, blk, cpu = 1000.0 * ds.get("stage_busy_s", 0) / n, 1000.0 * ds.get("card_block_s", 0) / n, 1000.0 * ds.get("cpu_wait_s", 0) / n
        print("1 user decode (%s): %.2f tok/s = %.1f ms per token over %d steps" % ("with profile" if prof else "plain", d.get("decode_tok_s", 0), wall, n))
        print("  per token: stages busy %.1f ms (one user: the 4 stages run one after the other, each card busy ~1/4 of it), host blocked on a card (picks / logits waits) %.1f ms, waiting for CPU experts %.1f ms, outside the stages (hand-off copies, sampling, HTTP) %.1f ms" % (busy, blk, cpu, max(0.0, wall - busy)))
        if prof: print("  per-phase (queue drained at every phase boundary: each phase = kernels + launch + sync): %s" % d.get("profile", "(none)"))
print("prefill speed: %s" % ("done" if not bad else "FAILED")); sys.exit(1 if bad else 0)
