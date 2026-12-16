#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""ds41-place.py - put DeepSeek-V4.1-Flash-1214 (our compact quant) in place from LOCAL folders; nothing is downloaded.

Our quant is on Hugging Face (nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ); the installer takes it from a folder you downloaded
(or a copy, a NAS mount, a USB disk). Three inputs, one output:
  --quant DIR    our IQ quant folder: config.json, tokenizer files, experts-iq-LNN / trunk-fp8-LNN for every layer,
                 top.safetensors (head Q8_0), engram.json, engram-small-fp8.safetensors, tier_map.json, SHA256SUMS
  --mtp DIR      the DSpark (MTP) drafter layers: trunk-mtpN + experts-xf4-mtpN (N < num_nextn_predict_layers);
                 default: the quant folder when it holds them
  --engram DIR   DeepSeek-AI's own two Engram shards (model-00047-of-00048, model-00048-of-00048), 2 x 95 GiB, read in
                 place by the engine; we never re-host them (scripts/data/deepseek41-flash-1214-engram.sha256)
  --dest DIR     the engine folder (XEN_MODEL of models/presets/deepseek41-flash-1214-iq.env), made by
                 tools/ds41_serve/iq/iq_prep_model.py (split trunk, bf16 top, bf16 engram-small, links) plus links to the
                 MTP files. The Q8_0 head stays in the quant folder (<quant>/top.safetensors, XEN_DS41_HEAD_Q8_FILE=auto finds it
                 through PLACEMENT.json): a second file with the head's tensors in the engine folder makes the engine refuse to load
It also writes <engram>/engram.json: the quant's engram.json with the table paths moved to <engram> (the quant's file
names the folder it was made in), after checking each shard's size and safetensors header length against it.

  ds41-place.py check --quant DIR [--mtp DIR] [--engram DIR] [--sha]   checks only; exit 0 / 1
  ds41-place.py place --quant DIR --engram DIR --dest DIR [--mtp DIR] [--sha] [--dry-run]
--sha hashes every file listed in SHA256SUMS (about 113 GiB: minutes on NVMe); a file whose size and mtime match an
earlier verified run (<dest>/PLACEMENT.json, or --cache FILE) is not hashed again; --cache FILE also keeps the sums a
`check --sha` made, so the `place` after it records them in PLACEMENT.json without hashing twice. --json prints JSON.
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PREP = os.path.join(REPO, "tools", "ds41_serve", "iq", "iq_prep_model.py")
ENGRAM_SHARDS = ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")


def text_cfg(quant):
    with open(os.path.join(quant, "config.json")) as f:
        c = json.load(f)
    t = c.get("text_config", c)
    return {"layers": int(t.get("num_hidden_layers", 40)), "mtp": int(t.get("num_nextn_predict_layers", 0)),
            "engram_layers": list(t.get("engram_layer_ids", [])), "model_type": c.get("model_type", "")}


def header_len(path):
    with open(path, "rb") as f:
        b = f.read(8)
    if len(b) != 8:
        raise ValueError("not a safetensors file: " + path)
    return 8 + struct.unpack("<Q", b)[0]


def quant_files(cfg):
    req = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "engram.json",
           "engram-small-fp8.safetensors", "top.safetensors", "tier_map.json", "SHA256SUMS"]
    for i in range(cfg["layers"]):
        req += ["experts-iq-L%02d.safetensors" % i, "trunk-fp8-L%02d.safetensors" % i]
    return req


def mtp_files(n):
    return [f % i for i in range(n) for f in ("trunk-mtp%d.safetensors", "experts-xf4-mtp%d.safetensors")]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def read_sums(quant):
    sums = {}
    with open(os.path.join(quant, "SHA256SUMS")) as f:
        for line in f:
            p = line.split()
            if len(p) == 2 and len(p[0]) == 64:
                sums[p[1].lstrip("*")] = p[0]
    return sums


def check_quant(quant, cfg, sha=False, cache=None):
    probs, verified = [], {}
    missing = [n for n in quant_files(cfg) if not os.path.isfile(os.path.join(quant, n))]
    if missing:
        probs.append("quant folder %s lacks %d file(s): %s" % (quant, len(missing), ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")))
    if os.path.isfile(os.path.join(quant, "SHA256SUMS")):
        sums = read_sums(quant)
        unlisted = [n for n in ("top.safetensors", "engram-small-fp8.safetensors", "experts-iq-L00.safetensors", "trunk-fp8-L00.safetensors") if n not in sums]
        if unlisted:
            probs.append("SHA256SUMS does not list " + ", ".join(unlisted))
        if sha and not missing:
            for name, want in sorted(sums.items()):
                p = os.path.join(quant, name)
                if not os.path.isfile(p):
                    probs.append("SHA256SUMS lists %s, which is not in the folder" % name)
                    continue
                st = os.stat(p)
                old = (cache or {}).get(name)
                if old and old.get("size") == st.st_size and old.get("mtime") == int(st.st_mtime) and old.get("sha256") == want:
                    verified[name] = old
                    continue
                got = sha256_of(p)
                if got != want:
                    probs.append("sha256 of %s is %s, SHA256SUMS says %s" % (name, got[:12], want[:12]))
                else:
                    verified[name] = {"size": st.st_size, "mtime": int(st.st_mtime), "sha256": want}
    return probs, verified


def check_mtp(mtp, n):
    if n <= 0:
        return []
    missing = [f for f in mtp_files(n) if not os.path.isfile(os.path.join(mtp, f))]
    return ["MTP folder %s lacks %s (the DSpark drafter layers; --mtp DIR names where they are)" % (mtp, ", ".join(missing))] if missing else []


def relocate_engram(quant, engram):
    """the quant's engram.json with the table paths moved into `engram`, after checking each shard against it."""
    with open(os.path.join(quant, "engram.json")) as f:
        ej = json.load(f)
    probs = []
    tabs = ej.get("tables_in_place")
    if not isinstance(tabs, dict) or not tabs:
        return None, ["engram.json in %s has no tables_in_place" % quant]
    for lid, t in sorted(tabs.items()):
        if t.get("missing"):
            continue
        name = os.path.basename(t.get("path", ""))
        if name not in ENGRAM_SHARDS:
            probs.append("engram.json layer %s names %s, not one of DeepSeek's two Engram shards" % (lid, name or "(no path)"))
            continue
        p = os.path.join(engram, name)
        if not os.path.isfile(p):
            probs.append("the Engram shard %s is missing (DeepSeek-AI's file, about 95 GiB)" % p)
            continue
        size = os.path.getsize(p)
        if "size_bytes" in t and size != int(t["size_bytes"]):
            probs.append("%s is %d bytes; engram.json expects %d (a partial or different file)" % (p, size, int(t["size_bytes"])))
            continue
        try:
            hl = header_len(p)
        except (OSError, ValueError) as e:
            probs.append(str(e))
            continue
        if "header_bytes" in t and hl != int(t["header_bytes"]):
            probs.append("%s has a %d-byte header; engram.json expects %d" % (p, hl, int(t["header_bytes"])))
            continue
        t["path"] = os.path.abspath(p)
    ej["source"] = str(ej.get("source", "")) + " | c769: table paths moved to " + os.path.abspath(engram) + " by scripts/ds41-place.py"
    return ej, probs


def write_if_changed(path, text):
    try:
        with open(path) as f:
            if f.read() == text:
                return False
    except OSError:
        pass
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    return True


def link(src, dst):
    if os.path.islink(dst) and os.readlink(dst) == src:
        return False
    if os.path.lexists(dst):
        if os.path.islink(dst):
            os.remove(dst)  # our own link from an earlier placement, pointing elsewhere
        else:
            raise RuntimeError("%s exists and is not a link; move it away first" % dst)
    os.symlink(src, dst)
    return True


def main():
    ap = argparse.ArgumentParser(description="Place DeepSeek-V4.1-Flash-1214 (our quant) from local folders; nothing is downloaded.")
    ap.add_argument("cmd", choices=("check", "place"))
    ap.add_argument("--quant", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--engram", default="")
    ap.add_argument("--dest", default="")
    ap.add_argument("--sha", action="store_true", help="hash every file of SHA256SUMS (skips files verified before with the same size and mtime)")
    ap.add_argument("--cache", default="", help="a JSON file of verified sums (size, mtime, sha256) to read and to update")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    quant = os.path.abspath(os.path.expanduser(a.quant))
    mtp = os.path.abspath(os.path.expanduser(a.mtp or a.quant))
    engram = os.path.abspath(os.path.expanduser(a.engram)) if a.engram else ""
    dest = os.path.abspath(os.path.expanduser(a.dest)) if a.dest else ""
    out = {"quant": quant, "mtp": mtp, "engram": engram, "dest": dest, "problems": [], "plan": [], "done": []}

    def finish(rc):
        if a.json:
            print(json.dumps(out, indent=1))
        else:
            for p in out["plan"]:
                print("  plan   " + p)
            for p in out["done"]:
                print("  ok     " + p)
            for p in out["problems"]:
                print("  STOP   " + p)
        return rc

    if not os.path.isfile(os.path.join(quant, "config.json")):
        out["problems"].append("no config.json in %s: that is not our quant folder" % quant)
        return finish(1)
    cfg = text_cfg(quant)
    out["config"] = cfg
    if cfg["model_type"] != "deepseek_v41":
        out["problems"].append("config.json model_type is %r, not deepseek_v41" % cfg["model_type"])
    cache = {}
    if dest and os.path.isfile(os.path.join(dest, "PLACEMENT.json")):
        try:
            cache = json.load(open(os.path.join(dest, "PLACEMENT.json"))).get("verified", {})
        except (OSError, ValueError):
            cache = {}
    cache_file = os.path.abspath(os.path.expanduser(a.cache)) if a.cache else ""
    if cache_file and os.path.isfile(cache_file):
        try:
            c2 = json.load(open(cache_file))
            if c2.get("quant") == quant:
                cache = {**c2.get("verified", {}), **cache}
        except (OSError, ValueError):
            pass
    probs, verified = check_quant(quant, cfg, a.sha, cache)
    if cache_file and verified and not a.dry_run:
        write_if_changed(cache_file, json.dumps({"quant": quant, "verified": verified}, indent=1, sort_keys=True) + "\n")
    out["problems"] += probs
    out["problems"] += check_mtp(mtp, cfg["mtp"])
    ej = None
    if engram:
        ej, p2 = relocate_engram(quant, engram)
        out["problems"] += p2
    elif a.cmd == "place":
        out["problems"].append("--engram DIR is needed (DeepSeek's two Engram shards)")
    if a.cmd == "place" and not dest:
        out["problems"].append("--dest DIR is needed (the engine folder)")
    out["verified_files"] = len(verified)
    if a.cmd == "check" or out["problems"]:
        return finish(1 if out["problems"] else 0)

    out["plan"] = ["engram.json with the table paths in %s -> %s/engram.json" % (engram, engram),
                   "engine folder %s from %s (tools/ds41_serve/iq/iq_prep_model.py: split trunk, bf16 top, bf16 engram-small, links)" % (dest, quant),
                   "links in %s: %s (the Q8 head stays %s/top.safetensors)" % (dest, ", ".join(mtp_files(cfg["mtp"])) or "no MTP files", quant)]
    if a.dry_run:
        out["plan"].append("dry run: nothing was written")
        return finish(0)
    try:
        import numpy  # noqa: F401  (iq_prep_model.py converts engram-small with it)
    except ImportError:
        out["problems"].append("python3 needs numpy for the engram-small conversion (pip install numpy, or your distribution's python3-numpy)")
        return finish(1)
    os.makedirs(dest, exist_ok=True)
    if write_if_changed(os.path.join(engram, "engram.json"), json.dumps(ej, indent=1) + "\n"):
        out["done"].append("wrote %s/engram.json" % engram)
    r = subprocess.run([sys.executable, PREP, quant, dest], capture_output=True, text=True)
    if r.returncode != 0:
        out["problems"].append("iq_prep_model.py failed (exit %d): %s" % (r.returncode, (r.stdout + r.stderr).strip()[-400:]))
        return finish(1)
    out["done"].append("engine folder %s (%s)" % (dest, " / ".join(l for l in r.stdout.splitlines() if l.strip())))
    try:
        n = sum(link(os.path.join(mtp, f), os.path.join(dest, f)) for f in mtp_files(cfg["mtp"]))
        old = os.path.join(dest, "head-q8.safetensors")   # an earlier kit linked the Q8 head here: the engine reads every *.safetensors of the folder and
        if os.path.islink(old) and os.readlink(old) == os.path.join(quant, "top.safetensors"):   # refuses norm.weight twice; remove only that link of ours
            os.remove(old)
            out["done"].append("removed the old head-q8.safetensors link (the engine refuses a second copy of the head tensors)")
    except (OSError, RuntimeError) as e:
        out["problems"].append(str(e))
        return finish(1)
    out["done"].append("%d link(s) made (MTP layers)" % n)
    rec = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "quant": quant, "mtp": mtp, "engram": engram,
           "config": cfg, "verified": verified if a.sha else {**cache, **verified}, "tool": "scripts/ds41-place.py"}
    write_if_changed(os.path.join(dest, "PLACEMENT.json"), json.dumps(rec, indent=1, sort_keys=True) + "\n")
    out["done"].append("%s/PLACEMENT.json" % dest)
    return finish(0)


if __name__ == "__main__":
    sys.exit(main())
