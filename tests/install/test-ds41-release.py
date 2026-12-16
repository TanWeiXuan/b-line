#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# test-ds41-release.py - the DeepSeek-V4.1-Flash-1214 release kit, offline, no card, nothing downloaded, nothing outside the work folder:
#   1: scripts/ds41-place.py on a tiny but valid fake quant (real safetensors headers): the checks, the Engram relocation (size / header refusals),
#      the engine folder (split trunk, bf16 head, bf16 engram-small, links, PLACEMENT.json), a second run changes nothing, a file in the way stops it.
#   2: scripts/ds41-smoke.py against a fake engine and a fake OpenAI server on loopback: all pass; a drafted run with other tokens, a missing tool call,
#      a wrong answer and an engine on 3 cards each fail the run; --md-row; scripts/ds41-smoke.sh --attach passes through.
#   3: docs/deepseek.md: the generated blocks are current (render --check), every speed cell of the page is in docs/ds41/measured.json, the collector
#      takes rows only from result files (a fake jobs folder: a measured row, a BLOCKED row, a missing file).
# PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/test-ds41-release.py [WORKDIR]
import http.server
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
work = os.path.realpath(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="bline-ds41rel-"))
os.makedirs(work, exist_ok=True)
checks, failures = 0, []


def check(name, cond, detail=""):
    global checks
    checks += 1
    if cond:
        print("  ok   %s" % name)
    else:
        failures.append("%s: %s" % (name, str(detail)[:600]))
        print("  FAIL %s: %s" % (name, str(detail)[:600]))


def run(cmd, env=None, cwd=REPO, timeout=300):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", LC_ALL="C")
    e.update(env or {})
    r = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def st_write(path, tensors, meta=None):
    """tensors: [(name, dtype, shape, bytes)] -> a valid safetensors file."""
    h = {"__metadata__": meta or {"format": "pt"}}
    off = 0
    for k, dt, sh, b in tensors:
        h[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}
        off += len(b)
    hj = json.dumps(h, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for _, _, _, b in tensors:
            f.write(b)
    return 8 + len(hj)


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


cfg = json.load(open(os.path.join(REPO, "tests", "data", "ds41", "config.json")))
NL = cfg["text_config"]["num_hidden_layers"]


def fake_quant(d, src_dir="/nonexistent/src-1214"):
    os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "tier_map.json"):
        open(os.path.join(d, n), "w").write("{}\n")
    bf = lambda n: bytes(range(2 * n))[: 2 * n] if n < 128 else b"\x00\x3f" * n
    for i in range(NL):
        st_write(os.path.join(d, "experts-iq-L%02d.safetensors" % i), [("layers.%d.ffn.experts.iq" % i, "U8", [8], b"\x01" * 8)])
        st_write(os.path.join(d, "trunk-fp8-L%02d.safetensors" % i), [("layers.%d.attn_norm.weight" % i, "BF16", [4], b"\x80\x3f" * 4),
                                                                      ("layers.%d.attn.wq.weight" % i, "F8_E4M3", [4, 4], b"\x38" * 16)])
    head = b""
    for r in range(2):
        head += struct.pack("<e", 0.5) + bytes([r + 1] * 32)
    st_write(os.path.join(d, "top.safetensors"), [("norm.weight", "BF16", [4], b"\x80\x3f" * 4), ("embed.weight", "BF16", [2, 4], b"\x80\x3f" * 8),
                                                   ("head.weight.q8_0", "U8", [2, 34], head)])
    st_write(os.path.join(d, "engram-small-fp8.safetensors"), [("layers.1.engram.wkv.weight", "F8_E4M3", [32, 32], b"\x38" * 1024),
                                                               ("layers.1.engram.wkv.scale", "F8_E8M0", [1, 1], b"\x7f"),
                                                               ("layers.1.engram.q_weight", "BF16", [4], b"\x80\x3f" * 4)])
    tabs = {}
    for lid, shard in ((1, "model-00047-of-00048.safetensors"), (14, "model-00048-of-00048.safetensors")):
        tabs[str(lid)] = {"path": os.path.join(src_dir, shard), "rows": 4, "header_bytes": 0, "size_bytes": 0,
                          "tensors": ["layers.%d.engram.embed.scale" % lid, "layers.%d.engram.embed.weight" % lid]}
    json.dump({"format": "ds41-engram-v1", "layer_ids": [1, 14], "tables_in_place": tabs, "source": "test"}, open(os.path.join(d, "engram.json"), "w"))
    import hashlib
    with open(os.path.join(d, "SHA256SUMS"), "w") as f:
        for n in sorted(os.listdir(d)):
            if n.endswith(".safetensors"):
                f.write("%s  %s\n" % (hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest(), n))
    open(os.path.join(d, "DONE-IQ-OK"), "w").write("test\n")
    return d


def fake_mtp(d):
    os.makedirs(d, exist_ok=True)
    for i in range(3):
        st_write(os.path.join(d, "trunk-mtp%d.safetensors" % i), [("mtp.%d.x" % i, "BF16", [2], b"\x80\x3f" * 2)])
        st_write(os.path.join(d, "experts-xf4-mtp%d.safetensors" % i), [("mtp.%d.e" % i, "U8", [4], b"\x01" * 4)])
    return d


def fake_engram(d, quant):
    """DeepSeek's two shards (tiny), and the quant's engram.json made to match them (as the real quant's matches the real shards)."""
    os.makedirs(d, exist_ok=True)
    ej = json.load(open(os.path.join(quant, "engram.json")))
    for lid, shard in ((1, "model-00047-of-00048.safetensors"), (14, "model-00048-of-00048.safetensors")):
        p = os.path.join(d, shard)
        hb = st_write(p, [("layers.%d.engram.embed.scale" % lid, "U8", [4, 8], b"\x01" * 32), ("layers.%d.engram.embed.weight" % lid, "U8", [4, 256], b"\x02" * 1024)])
        ej["tables_in_place"][str(lid)].update(header_bytes=hb, size_bytes=os.path.getsize(p))
    json.dump(ej, open(os.path.join(quant, "engram.json"), "w"))
    return d


place = [sys.executable, "-P", os.path.join(REPO, "scripts", "ds41-place.py")]   # -P, not -I: numpy may live in the user site (the engram-small conversion needs it)
print("== 1. scripts/ds41-place.py")
shutil.rmtree(os.path.join(work, "p"), ignore_errors=True)
q = fake_quant(os.path.join(work, "p", "quant"))
m = fake_mtp(os.path.join(work, "p", "mtp"))
e = fake_engram(os.path.join(work, "p", "engram"), q)
dest = os.path.join(work, "p", "models", "deepseek41-flash-1214-iq")
rc, out = run(place + ["check", "--quant", q, "--mtp", m, "--engram", e, "--sha"])
check("check: a complete quant, MTP folder and Engram shards pass, sha256 included", rc == 0, out)
rc, out = run(place + ["check", "--quant", q])
check("check: the quant folder without its MTP layers is refused, naming them", rc == 1 and "trunk-mtp0.safetensors" in out and "--mtp DIR" in out, out)
os.rename(os.path.join(q, "experts-iq-L07.safetensors"), os.path.join(q, "x.off"))
rc, out = run(place + ["check", "--quant", q, "--mtp", m])
check("check: a missing expert file is named", rc == 1 and "experts-iq-L07.safetensors" in out and "lacks 1 file" in out, out)
os.rename(os.path.join(q, "x.off"), os.path.join(q, "experts-iq-L07.safetensors"))
with open(os.path.join(q, "trunk-fp8-L03.safetensors"), "r+b") as f:
    f.seek(-1, 2)
    f.write(b"\x39")
rc, out = run(place + ["check", "--quant", q, "--mtp", m, "--sha"])
check("check --sha: a changed byte is caught with the file name", rc == 1 and "sha256 of trunk-fp8-L03.safetensors" in out, out)
with open(os.path.join(q, "trunk-fp8-L03.safetensors"), "r+b") as f:
    f.seek(-1, 2)
    f.write(b"\x38")
big = os.path.join(e, "model-00047-of-00048.safetensors")
with open(big, "ab") as f:
    f.write(b"\x00")
rc, out = run(place + ["check", "--quant", q, "--mtp", m, "--engram", e])
check("check: an Engram shard of the wrong size is refused with both sizes", rc == 1 and "model-00047-of-00048.safetensors is" in out and "a partial or different file" in out, out)
with open(big, "r+b") as f:
    f.truncate(os.path.getsize(big) - 1)
rc, out = run(place + ["place", "--quant", q, "--mtp", m, "--engram", e, "--dest", dest, "--dry-run"])
check("place --dry-run: the plan, nothing written", rc == 0 and "dry run: nothing was written" in out and not os.path.exists(dest) and not os.path.exists(os.path.join(e, "engram.json")), out)
rc, out = run(place + ["place", "--quant", q, "--mtp", m, "--engram", e, "--dest", dest, "--sha"])
check("place: exit 0", rc == 0, out)
ej = json.load(open(os.path.join(e, "engram.json"))) if os.path.isfile(os.path.join(e, "engram.json")) else {}
paths = [t.get("path") for t in ej.get("tables_in_place", {}).values()]
check("place: <engram>/engram.json points at the shards in the Engram folder", sorted(paths) == sorted(os.path.join(e, s) for s in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")), paths)
check("place: the quant's own engram.json is untouched", "/nonexistent/src-1214" in open(os.path.join(q, "engram.json")).read())
ok_split = all(os.path.isfile(os.path.join(dest, "trunk-L%02d.safetensors" % i)) and not os.path.islink(os.path.join(dest, "trunk-L%02d.safetensors" % i)) for i in range(NL))
check("place: the trunk is split (trunk-LNN bf16 + trunk-fp8-LNN fp8) for every layer", ok_split and set(st_header(os.path.join(dest, "trunk-fp8-L00.safetensors"))) - {"__metadata__"} == {"layers.0.attn.wq.weight"}, os.listdir(dest)[:10])
top = st_header(os.path.join(dest, "top.safetensors")) if os.path.isfile(os.path.join(dest, "top.safetensors")) else {}
check("place: top.safetensors has the bf16 head", top.get("head.weight", {}).get("dtype") == "BF16" and top["head.weight"]["shape"] == [2, 32], top)
es = st_header(os.path.join(dest, "engram-small.safetensors")) if os.path.isfile(os.path.join(dest, "engram-small.safetensors")) else {}
check("place: engram-small.safetensors has wkv BF16 and q_weight F32, no scale", es.get("layers.1.engram.wkv.weight", {}).get("dtype") == "BF16" and es.get("layers.1.engram.q_weight", {}).get("dtype") == "F32" and "layers.1.engram.wkv.scale" not in es, es)
check("place: no engram-small-fp8, SHA256SUMS or manifest in the engine folder (the engine refuses two engram-small files)", not any(os.path.lexists(os.path.join(dest, n)) for n in ("engram-small-fp8.safetensors", "SHA256SUMS", "manifest.json")))
check("place: no copy or link of the Q8 head in the engine folder (the engine reads every *.safetensors there and refuses norm.weight twice)", not os.path.lexists(os.path.join(dest, "head-q8.safetensors")))
check("place: the 6 MTP files are links into the MTP folder", all(os.path.islink(os.path.join(dest, n)) and os.readlink(os.path.join(dest, n)).startswith(m) for n in ("trunk-mtp0.safetensors", "experts-xf4-mtp2.safetensors")))
check("place: experts and config are links into the quant", os.readlink(os.path.join(dest, "experts-iq-L39.safetensors")) == os.path.join(q, "experts-iq-L39.safetensors") and os.path.islink(os.path.join(dest, "config.json")))
pj = json.load(open(os.path.join(dest, "PLACEMENT.json"))) if os.path.isfile(os.path.join(dest, "PLACEMENT.json")) else {}
check("place: PLACEMENT.json names the folders and holds the verified sums", pj.get("quant") == q and pj.get("engram") == e and len(pj.get("verified", {})) == 2 * NL + 2, {k: pj.get(k) for k in ("quant", "engram")})
before = {n: os.lstat(os.path.join(dest, n)).st_mtime_ns for n in os.listdir(dest)}
rc, out = run(place + ["place", "--quant", q, "--mtp", m, "--engram", e, "--dest", dest, "--sha"])
after = {n: os.lstat(os.path.join(dest, n)).st_mtime_ns for n in os.listdir(dest)}
check("place again: exit 0 and no file in the engine folder rewritten", rc == 0 and {k: v for k, v in after.items() if k != "PLACEMENT.json"} == {k: v for k, v in before.items() if k != "PLACEMENT.json"}, out)
os.symlink(os.path.join(q, "top.safetensors"), os.path.join(dest, "head-q8.safetensors"))
rc, out = run(place + ["place", "--quant", q, "--mtp", m, "--engram", e, "--dest", dest])
check("place: the head-q8.safetensors link an earlier kit made is removed (only that link of ours)", rc == 0 and not os.path.lexists(os.path.join(dest, "head-q8.safetensors")) and "removed the old head-q8" in out, out)
os.remove(os.path.join(dest, "trunk-mtp0.safetensors"))
open(os.path.join(dest, "trunk-mtp0.safetensors"), "w").write("mine")
rc, out = run(place + ["place", "--quant", q, "--mtp", m, "--engram", e, "--dest", dest])
check("place: a real file where a link goes stops it and is kept", rc == 1 and "is not a link" in out and open(os.path.join(dest, "trunk-mtp0.safetensors")).read() == "mine", out)
os.remove(os.path.join(dest, "trunk-mtp0.safetensors"))

print("== 2. scripts/ds41-smoke.py against fake engine + server")
PR = json.load(open(os.path.join(REPO, "scripts", "data", "ds41-smoke-prompts.json")))
check("the smoke prompts: chat, code, agent, ids made with a recorded tokenizer", [p["kind"] for p in PR["prompts"]] == ["chat", "code", "agent"] and re.fullmatch(r"[0-9a-f]{64}", PR["tokenizer_sha256"]) and all(p["ids"] for p in PR["prompts"]))
STATE = {"stages": 4, "draft_diff": False, "answer": "42", "tool": True, "fin": "stop"}


class Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj, ctype="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self.send(200, {"ok": True, "loaded": True, "stages": STATE["stages"], "mtp_enabled": True, "mtp_k": 3, "max_ctx": 8192})
        if self.path == "/v1/models":
            return self.send(200, {"data": [{"id": "deepseek-v4.1-flash-1214"}]})
        self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/v1/generate":
            ids = [(sum(body["prompt_ids"]) + i) % 1000 for i in range(body["max_tokens"])]
            out = {"output_ids": ids, "nonfinite": 0, "finish_reason": "length", "decode_tok_s": 40.0, "prefill_tok_s": 300.0}
            if body.get("mtp"):
                if STATE["draft_diff"]:
                    ids = ids[:-1] + [7]
                out.update(output_ids=ids, decode_tok_s=60.0, mtp_stats={"passes": 40, "drafted": 120, "accepted": 80, "tokens_per_pass": 2.4})
            return self.send(200, out)
        if self.path == "/v1/chat/completions":
            if body.get("tools"):
                calls = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}}] if STATE["tool"] else []
                return self.send(200, {"choices": [{"finish_reason": "tool_calls" if calls else "stop", "message": {"role": "assistant", "content": "" if calls else "no", "tool_calls": calls}}]})
            if body.get("stream"):
                txt = "data: %s\n\ndata: %s\n\ndata: [DONE]\n\n" % (json.dumps({"choices": [{"delta": {"content": STATE["answer"][:1]}}]}), json.dumps({"choices": [{"delta": {"content": STATE["answer"][1:]}}]}))
                return self.send(200, txt.encode(), "text/event-stream")
            return self.send(200, {"choices": [{"finish_reason": STATE["fin"], "message": {"role": "assistant", "content": STATE["answer"]}}], "usage": {"completion_tokens": 3 if STATE["fin"] == "stop" else 400}})
        self.send(404, {})


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
smoke = [sys.executable, "-I", os.path.join(REPO, "scripts", "ds41-smoke.py"), "--engine-port", str(port), "--server-port", str(port), "--tokens", "16"]
rc, out = run(smoke + ["--out", os.path.join(work, "smoke.json"), "--md-row", "smoke c769 test"])
sj = json.load(open(os.path.join(work, "smoke.json"))) if os.path.isfile(os.path.join(work, "smoke.json")) else {}
check("smoke: a good engine and server pass every check (E1-E4, S1-S4 with S2b)", rc == 0 and sj.get("passed") is True and {c["id"] for c in sj.get("checks", [])} == {"E1", "E2", "E3", "E4", "S1", "S2", "S2b", "S3", "S4"}, out)
check("smoke --out keeps the replies (finish reason, tokens, content) for diagnosis", sj.get("chat", {}).get("finish_reason") == "stop" and sj.get("tool", {}).get("finish_reason") == "tool_calls", sj.get("chat"))
row = [l for l in out.splitlines() if l.startswith("| smoke c769 test |")]
check("smoke --md-row: one row in the result-table layout (plain mean + ms, k3 per class, accepted, identity)", row and "| 40.0 (25.0 ms) | 60.0 | 60.0 | 60.0 | 240/360 | ALL IDENTICAL |" in row[0], row)
STATE["draft_diff"] = True
rc, out = run(smoke)
check("smoke: drafted tokens that differ from plain fail the run (E4)", rc == 1 and re.search(r"E4\s+NO", out), out)
STATE.update(draft_diff=False, answer="41")
rc, out = run(smoke)
check("smoke: a wrong answer fails S2 and S3", rc == 1 and re.search(r"S2\s+NO", out) and re.search(r"S3\s+NO", out), out)
STATE.update(answer="42", fin="length")
rc, out = run(smoke)
check("smoke: a right answer that runs on to max_tokens fails S2b only (the window 3 finding)", rc == 1 and re.search(r"S2\s+ok", out) and re.search(r"S2b\s+NO", out), out)
STATE.update(answer="42", fin="stop", tool=False)
rc, out = run(smoke)
check("smoke: no tool call fails S4", rc == 1 and re.search(r"S4\s+NO", out), out)
STATE.update(tool=True, stages=3)
rc, out = run(smoke)
check("smoke: an engine on 3 cards fails E1 and stops the engine checks", rc == 1 and re.search(r"E1\s+NO", out) and "E2" not in out, out)
STATE.update(stages=4)
rc, out = run(smoke + ["--model", q])
check("smoke --model: a tokenizer.json other than the prompts' is caught (E0)", rc == 1 and re.search(r"E0\s+NO", out), out)
rc, out = run(["bash", os.path.join(REPO, "scripts", "ds41-smoke.sh"), "--attach", str(port), str(port), "--tokens", "8"])
check("ds41-smoke.sh --attach: checks the running pair, starts nothing", rc == 0 and "PASS" in out and "starting the engine" not in out, out)
rc, out = run(["bash", os.path.join(REPO, "scripts", "ds41-smoke.sh"), "--bogus"])
check("ds41-smoke.sh: an unknown flag is exit 2", rc == 2 and "unknown argument" in out, out)
srv.shutdown()

print("== 3. docs/deepseek.md from the result files")
doc_tool = [sys.executable, "-I", os.path.join(REPO, "scripts", "ds41-release-doc.py")]
rc, out = run(doc_tool + ["render", "--check"])
check("the generated blocks of docs/deepseek.md are current", rc == 0, out)
doc = open(os.path.join(REPO, "docs", "deepseek.md")).read()
meas = json.load(open(os.path.join(REPO, "docs", "ds41", "measured.json")))
blk = re.search(r"<!-- ds41:speed:begin.*?-->\n(.*?)<!-- ds41:speed:end -->", doc, re.S).group(1)
cells_ok = True
for line in blk.splitlines():
    if line.startswith("| ") and not line.startswith("| Build") and not line.startswith("| :"):
        cs = [c.strip() for c in line.strip("|").split("|")]
        for c in cs[1:7]:
            if re.search(r"\d", c) and not any(c == v.replace("|", "/") for r in meas["rows"] for v in r.get("cells", {}).values()):
                cells_ok = False
                print("    cell not from measured.json: %r" % c)
check("every number in the speed table is a cell of docs/ds41/measured.json (none typed by hand)", cells_ok)
check("measured rows carry the result file, its sha256 and the row they came from", all(r.get("sha256_16") and r.get("row") for r in meas["rows"] if r["status"] == "measured") and any(r["status"] == "measured" for r in meas["rows"]))
check("no TBD-MEASURE and no unsourced speed words left on the page", "TBD-MEASURE" not in doc and "8.2 tok/s" not in doc)
check("credits: DeepSeek-AI (MIT), B-Line as our modified fork of Niluthon's Xenithium", "DeepSeek-AI" in doc and "MIT" in doc and "modified fork of **Niluthon's Xenithium**" in doc)
jobs = os.path.join(work, "jobs")
shutil.rmtree(jobs, ignore_errors=True)
os.makedirs(os.path.join(jobs, "c750-integrate"))
os.makedirs(os.path.join(jobs, "c757-integrate2"))
open(os.path.join(jobs, "c750-integrate", "RESULT.md"), "w").write("| config | plain |\n|---|---|\n| FINAL HEAD 41eb587 (c750r) IM: x | 11.1 (90 ms) | 12.2 | 13.3 | 14.4 | 5/9 | ALL IDENTICAL |\n")
open(os.path.join(jobs, "c757-integrate2", "RESULT.md"), "w").write("| 503f318 IM, mask 7 | BLOCKED (GPU fault) | | | | | | |\n")
os.makedirs(os.path.join(jobs, "c769-ds-release"))
open(os.path.join(jobs, "c769-ds-release", "RESULT.md"), "w").write("| smoke c769 x, LOADED host | 12.0 (83 ms) | 30.0 | 40.0 | 35.0 | 9/12 | ALL IDENTICAL |\n")
saved = open(os.path.join(REPO, "docs", "ds41", "measured.json")).read()
try:
    rc, out = run(doc_tool + ["collect", "--jobs", jobs])
    mm = {r["key"]: r for r in json.load(open(os.path.join(REPO, "docs", "ds41", "measured.json")))["rows"]}
    check("collect: a row found in its file is copied verbatim", rc == 0 and mm["im-41eb587"]["status"] == "measured" and mm["im-41eb587"]["cells"]["plain"] == "11.1 (90 ms)" and mm["im-41eb587"]["cells"]["code_k3"] == "13.3", mm.get("im-41eb587"))
    check("collect: a BLOCKED row stays not measured (with the reason)", mm["im-503f318"]["status"] == "not measured" and "BLOCKED" in mm["im-503f318"].get("note", ""), mm.get("im-503f318"))
    check("collect: a row whose own text says the run was on a LOADED host is not valid, never a speed", mm["smoke-c769"]["status"] == "not valid" and not mm["smoke-c769"]["cells"], mm.get("smoke-c769"))
    check("collect: a row whose file has no such row stays not measured", mm["il-41eb587"]["status"] == "not measured")
    rc, out = run(doc_tool + ["render", "--check"])
    check("render --check notices the page no longer matches", rc == 1 and "differs" in out, out)
finally:
    open(os.path.join(REPO, "docs", "ds41", "measured.json"), "w").write(saved)
rc, out = run(doc_tool + ["render", "--check"])
check("restored: the page matches again", rc == 0, out)

print("test-ds41-release: %d checks, %d failed" % (checks, len(failures)))
for f in failures:
    print("FAIL: " + f)
sys.exit(1 if failures else 0)
