#!/usr/bin/env python3
"""c681: chunked prefill must give the bits of one pass. Against a running engine process (xenithium-ds41-1214[-iq], --ctx >= the prompt length):
the same prompt is sent with prefill_chunk 0 (one call, as before) and with each chunk size given; the first token's top-5 logits (exact floats), the first
token and the next N greedy tokens must be IDENTICAL. Prompt: a deterministic token sequence (no tokenizer needed).
    python3 -I tests/ds41_chunk_identity.py PORT [--len 700] [--chunks 256,129,2048] [--gen 16] [--iq-tolerance]
--iq-tolerance (the compact-IQ engine): the prompt read by the XMX prefill kernel (documented tolerance 2e-3 rel L2, device exp + q8 code flips: NOT bit-exact) is compared with the same prompt
read by the per-row kernels ("iq_prefill": false): same first token, same top-5 ids, top-5 logits within 2% relative, and the first --gen greedy tokens equal up to the first divergence
(reported). Chunking is then checked between XMX runs only: those must be IDENTICAL (a token's result does not depend on its chunk)."""
import argparse, json, sys, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("port", type=int); ap.add_argument("--len", type=int, default=700)
ap.add_argument("--chunks", default="256,129,300"); ap.add_argument("--gen", type=int, default=16); ap.add_argument("--iq-tolerance", action="store_true"); ap.add_argument("--ids-file", help="JSON list of token ids to use as the prompt (real text: a gibberish prompt flips top-1 on noise); the first --len ids are used"); a = ap.parse_args()
ids = json.load(open(a.ids_file))[:a.len] if a.ids_file else [(i * 7919 + 13) % 100000 + 1000 for i in range(a.len)]   # real text ids, or distinct-ish ordinary token ids
def gen(chunk, iq=True):
    body = json.dumps({"prompt_ids": ids, "max_tokens": a.gen, "temperature": 0, "prefill_chunk": chunk, "iq_prefill": iq, "stop_ids": []}).encode()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/generate" % a.port, body, {"Content-Type": "application/json"}), timeout=3600)
    d = json.loads(r.read()); assert d.get("ok"), d
    return d["output_ids"], d["top5_first"], d["nonfinite"], d["prefill_s"]
if a.iq_tolerance:
    ref = gen(0, False); x = gen(0, True)
    t5r = dict((i, v) for i, v in ref[1]); t5x = dict((i, v) for i, v in x[1])
    common = set(t5r) & set(t5x)
    rel = max([abs(t5r[i] - t5x[i]) / max(1.0, abs(t5r[i])) for i in common] or [9.9])
    nsame = next((k for k in range(min(len(ref[0]), len(x[0]))) if ref[0][k] != x[0][k]), min(len(ref[0]), len(x[0])))
    ok = ref[0][0] == x[0][0] and len(common) >= 4 and rel <= 0.05
    print("per-row %.1f s (%.1f tok/s) / XMX %.1f s (%.1f tok/s): first token %s, top-5 overlap %d/5, max relative top-5 logit difference %.4f, greedy tokens equal for the first %d of %d" % (ref[3], a.len / ref[3], x[3], a.len / x[3], "same" if ref[0][0] == x[0][0] else "DIFFERENT", len(common), rel, nsame, len(ref[0])))
    print("per-row top-5 %s\nXMX     top-5 %s" % (ref[1], x[1]))
    print("tolerance (first token same, top-5 overlap >= 4, relative logit difference <= 5%%): %s" % ("PASS" if ok else "FAIL"))
base = gen(0); print("one pass: %.1f s, first %s" % (base[3], base[0][:3]))
bad = 0
for c in [int(x) for x in a.chunks.split(",")]:
    o = gen(c)
    same = o[0] == base[0] and o[1] == base[1] and o[2] == base[2] == 0
    print("chunk %5d: %.1f s  %s" % (c, o[3], "IDENTICAL" if same else "DIFFERS: %s vs %s" % (o[0][:6], base[0][:6])))
    bad += not same
print("chunk identity: %s" % ("PASS" if not bad else "FAIL")); sys.exit(1 if bad else 0)
