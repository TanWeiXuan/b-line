#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""ds41-release-doc.py - the generated tables of docs/deepseek.md (speeds, settings, what is still open), from measured result files only.

  ds41-release-doc.py collect --jobs DIR     read the result files named in docs/ds41/release.json (paths relative to DIR), take the table row each
                                             entry names, copy its cells VERBATIM into docs/ds41/measured.json (with the file's sha256 and the row);
                                             a missing file or row, or a cell without a number, stays "not measured" - nothing is typed in by hand
  ds41-release-doc.py render [--check]       rewrite the blocks between <!-- ds41:NAME:begin --> and <!-- ds41:NAME:end --> in docs/deepseek.md
                                             from release.json + measured.json; --check exits 1 (and changes nothing) when the page differs
Stdlib only. The result files are our own test logs (RESULT.md tables); the page quotes them with the date and the job that measured them.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
REL = os.path.join(REPO, "docs", "ds41", "release.json")
MEAS = os.path.join(REPO, "docs", "ds41", "measured.json")
DOC = os.path.join(REPO, "docs", "deepseek.md")
NUM = re.compile(r"\d+(\.\d+)?")


def cells(line):
    s = line.strip()
    if not s.startswith("|"):
        return []
    return [c.strip() for c in s.strip("|").split("|")]


def find_row(text, pattern):
    rx = re.compile(pattern)
    hits = [l for l in text.splitlines() if rx.search(l)]
    return hits[-1] if hits else None   # the LAST matching row: a result file appends its newest run at the bottom


def collect(jobs):
    rel = json.load(open(REL))
    out = {"collected": time.strftime("%Y-%m-%d %H:%M %Z"), "rows": [], "pending": []}

    def read(entry):
        p = os.path.join(jobs, entry["file"]) if entry.get("file") else ""
        if not p or not os.path.isfile(p):
            return None, None, None
        raw = open(p, "rb").read()
        return raw.decode("utf-8", "replace"), hashlib.sha256(raw).hexdigest()[:16], time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(p)))

    for e in rel["speed_rows"]:
        text, sha, day = read(e)
        rec = {"key": e["key"], "label": e["label"], "source": e["file"], "status": "not measured", "cells": {}}
        row = find_row(text, e["row"]) if text else None
        if row:
            c = cells(row)
            got = {k: (c[i] if i < len(c) else "") for k, i in e["cols"].items()}
            rec.update(row=row.strip()[:400], sha256_16=sha, file_date=day)
            bad = rel.get("invalid_row") and re.search(rel["invalid_row"], row)
            if bad:   # the log itself says the speed is not valid (e.g. measured on a loaded host): never shown as a speed
                rec.update(status="not valid", note=row.strip()[:160])
            elif NUM.search(got.get("plain", "")) and not re.search(r"(?i)blocked|fail|n/?a", got.get("plain", "")):
                rec.update(status="measured", cells=got)
            else:
                rec.update(status="not measured", note=got.get("plain", "")[:120])
        out["rows"].append(rec)
    for e in rel.get("pending_rows", []):
        text, sha, day = read(e)
        row = find_row(text, e["row"]) if text else None
        out["pending"].append({"key": e["key"], "what": e["what"], "source": e["file"], "status": "measured" if row else "not measured yet",
                               **({"row": row.strip()[:400], "sha256_16": sha, "file_date": day} if row else {})})
    with open(MEAS + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    os.replace(MEAS + ".tmp", MEAS)
    n = sum(r["status"] == "measured" for r in out["rows"])
    print("ds41-release-doc: %d of %d speed rows measured, %d of %d open items measured -> %s" % (
        n, len(out["rows"]), sum(p["status"] == "measured" for p in out["pending"]), len(out["pending"]), os.path.relpath(MEAS, REPO)))
    return 0


def md_escape(s):
    return s.replace("|", "/")


def blocks():
    rel = json.load(open(REL))
    meas = json.load(open(MEAS)) if os.path.isfile(MEAS) else {"rows": [], "pending": [], "collected": "never"}
    by = {r["key"]: r for r in meas.get("rows", [])}
    b = {}
    L = ["| Build and settings | 1 user, plain tok/s (chat / code / agent; ms per token) | chat, drafted k=3 | code, drafted k=3 | agent, drafted k=3 | drafts accepted | same tokens as plain? | Source |",
         "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
    for e in rel["speed_rows"]:
        r = by.get(e["key"], {"status": "not measured", "cells": {}})
        c = r.get("cells", {})
        if r.get("status") == "measured":
            src = "%s (%s)" % (e.get("src", e["file"].split("/")[0]), r.get("file_date", "?"))
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (md_escape(e["label"]), *(md_escape(c.get(k, "")) or "-" for k in ("plain", "chat_k3", "code_k3", "agent_k3", "accepted", "identity")), src))
        elif r.get("status") == "not valid":
            L.append("| %s | not valid: the log marks this run's speed invalid (busy test host); identity: %s | | | | | | %s (%s) |" % (
                md_escape(e["label"]), md_escape(cells(r.get("row", ""))[-1] if cells(r.get("row", "")) else "?"), e.get("src", e["file"].split("/")[0]), r.get("file_date", "?")))
        else:
            L.append("| %s | not measured yet | | | | | | %s |" % (md_escape(e["label"]), e.get("src", e["file"].split("/")[0])))
    L.append("")
    L.append("Collected %s from our own test logs by `scripts/ds41-release-doc.py collect`; a row says \"not measured yet\" until its log has it. "
             "Greedy decoding, 1 user, 4 x Arc Pro B70 on one PCIe root complex, short chat, code and agent prompts; speeds move about +-15 %% between runs "
             "on our shared test machine. These are ENGINE-DIRECT numbers from older builds (the engine's own API, `/v1/generate` with `\"mtp\": true`), not what a chat client gets: "
             "see the user-path table above. In the logs' own words, IM = the release settings, IL = 4 slots without the lean memory "
             "layout; k1 / k2 = drafting 1 or 2 tokens ahead." % meas.get("collected", "never")[:10])
    b["speed"] = "\n".join(L)
    S = ["| Key | Value | What it does |", "| :--- | :--- | :--- |"]
    for s in rel["switches"]:
        S.append("| `%s` | %s | %s |" % (s["name"], s["value"], md_escape(s["what"])))
    S.append("")
    S.append("Engine flags (passed by `scripts/start-ds41.sh` when set): " + ", ".join("`%s=%s` (`%s`)" % (f["name"], f["value"], f["flag"]) for f in rel["engine_flags"]) + ".")
    S.append("Not in the release: " + "; ".join("`%s` (%s)" % (n["name"], n["why"]) for n in rel.get("not_in_release", [])) + ".")
    b["settings"] = "\n".join(S)
    P = ["| Still open | State |", "| :--- | :--- |"]
    pend = {p["key"]: p for p in meas.get("pending", [])}
    for e in rel.get("pending_rows", []):
        p = pend.get(e["key"], {})
        done = "%s (%s, %s)" % (e.get("done_text", "measured"), e.get("src", e["file"].split("/")[0]), p.get("file_date", "?"))
        P.append("| %s | %s |" % (md_escape(e["what"]), done if p.get("status") == "measured" else "not measured yet"))
    b["open"] = "\n".join(P)
    q = rel["requirements"]
    R = ["| | |", "| :--- | :--- |",
         "| Cards | exactly **%d** Intel Arc Pro B70 or B65 (32 GB each) on **one PCIe root complex** (the cards exchange directly every layer). The installer and the launcher check the layout with `scripts/b70/check-pcie-topo.py` and refuse a set that spans root complexes; `XEN_DS41_P2P=host` runs such a set through host RAM (much slower, not measured with this build). |" % q["cards"],
         "| RAM | about **%d GiB**: DeepSeek's Engram tables are %d GiB (two files of about 95 GiB, read in place and kept in the page cache) plus %d GiB for the engine (an assumption until measured). |" % (q["ram_gib"], q["engram_gib"], q["ram_margin_gib"]),
         "| Disk | about **%d GiB**: our quant (about %d GiB), the engine folder the installer makes from it (about %d GiB), DeepSeek's two Engram files (%d GiB), room. NVMe recommended: the Engram rows are read from disk whenever they are not in the page cache. |" % (q["disk_need_gib"], q["quant_gib"], q["engine_folder_gib"], q["engram_gib"]),
         "| Low-RAM mode (Engram on NVMe) | not in this release: %s |" % ("measured, see the open items below" if pend.get("engram-nvme", {}).get("status") == "measured" else "planned; until then plan on the RAM above"),
         "| Software | the same as the other models (`scripts/install.sh` deps, Level Zero driver), python3 with numpy (the installer converts two small files), and the engine process `build/xenithium-ds41-1214-iq`. |"]
    b["needs"] = "\n".join(R)
    return b


def render(check):
    doc = open(DOC).read()
    new = doc
    for name, body in blocks().items():
        rx = re.compile(r"(<!-- ds41:%s:begin[^>]*-->\n)(.*?)(<!-- ds41:%s:end -->)" % (name, name), re.S)
        if not rx.search(new):
            print("ds41-release-doc: docs/deepseek.md has no ds41:%s block" % name, file=sys.stderr)
            return 1
        new = rx.sub(lambda m: m.group(1) + body + "\n" + m.group(3), new)
    if new == doc:
        print("ds41-release-doc: docs/deepseek.md is up to date")
        return 0
    if check:
        print("ds41-release-doc: docs/deepseek.md differs from release.json + measured.json (run scripts/ds41-release-doc.py render)", file=sys.stderr)
        return 1
    with open(DOC + ".tmp", "w") as f:
        f.write(new)
    os.replace(DOC + ".tmp", DOC)
    print("ds41-release-doc: docs/deepseek.md rewritten")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("collect", "render"))
    ap.add_argument("--jobs", default=os.environ.get("DS41_JOBS_DIR", ""), help="the folder the result files of release.json are relative to (or DS41_JOBS_DIR)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.cmd == "collect" and not a.jobs:
        ap.error("collect needs --jobs DIR (the folder that holds the result files named in docs/ds41/release.json)")
    return collect(a.jobs) if a.cmd == "collect" else render(a.check)


if __name__ == "__main__":
    sys.exit(main())
