#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# test-ds41-install.py - DeepSeek-V4.1-Flash-1214 in the installer and the launcher, offline, stdlib only, nothing downloaded, no card, nothing outside the work folder.
#   1: the model menu (bline-models.py list / info --json) on fake 4-card / 3-card / low-RAM / low-disk machines: the verdict and the plain reason.
#   2: scripts/install-ds41.sh: the checks (cards, PCIe root complexes, RAM, disk) and the dry-run plan from a local quant folder (the upload is on hold),
#      the refusals with their numbers, the stop without a quant (nothing created), cross-root-complex refusal and --allow-host-exchange, --model-dir lookup,
#      a full --yes run on a tiny fake quant (placement, links, no build, no smoke), unknown flags.
#   3: scripts/start-server.sh with XEN_ENGINE=ds41 (dry run): the engine command (4 cards on one root complex, ZE mask = positions among all Intel cards,
#      the measured flags and switches, peer exchange to the engine only), then the server command; the launcher's own refusals (3 cards, RAM, no model,
#      no Engram shard / engram.json, no Q8 head, no MTP layers, cards across root complexes, a timing-probe switch).
#   4: the catalog, installer, preset, docs/ds41/release.json and mirrors agree (RAM, disk, cards, switches, flags, targets, manifests).
# PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/test-ds41-install.py [WORKDIR]
import json, os, re, subprocess, sys, tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
work = os.path.realpath(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="bline-ds41-"))
os.makedirs(work, exist_ok=True)
ID = "deepseek41-flash-1214-iq"
checks, failures = 0, []

def check(name, cond, detail=""):
    global checks
    checks += 1
    if cond:
        print("  ok   %s" % name)
    else:
        failures.append("%s: %s" % (name, detail))
        print("  FAIL %s: %s" % (name, detail[:400]))

def machine(name, cards, ram=256, extra_b60=False, rcs="80"):
    d = os.path.join(work, name)
    env = dict(os.environ, **({"EXTRA_B60": "1"} if extra_b60 else {}))
    if rcs:   # the PCIe root complex of each card ("80" = all four on one); "" = a flat tree, layout unknown
        env["PCI_RCS"] = ",".join((rcs.split(",") * cards)[:cards]) if "," not in rcs else rcs
    subprocess.run(["bash", os.path.join(HERE, "make-fake-machine.sh"), d, str(cards), str(ram)], check=True, env=env, stdout=subprocess.DEVNULL)
    return d

def envs(m, ram=None, disk=None, **kw):
    e = {"PATH": os.environ["PATH"], "HOME": os.path.join(work, "home"), "BLINE_SYSFS": os.path.join(m, "sys"), "BLINE_MEMINFO": os.path.join(m, "proc", "meminfo"),
         "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C", "BLINE_HOME": os.path.join(work, "bline-home"), "MODELS_DIR": os.path.join(work, "models")}
    if not os.path.exists(e["BLINE_MEMINFO"]):
        for cand in ("meminfo", "proc/meminfo"):
            if os.path.exists(os.path.join(m, cand)):
                e["BLINE_MEMINFO"] = os.path.join(m, cand)
    if ram is not None:
        e["BLINE_FAKE_RAM_GB"] = str(ram)
    if disk is not None:
        e["BLINE_FAKE_DISK_GB"] = str(disk)
    e.update(kw)
    return e

def run(cmd, env, cwd=REPO, stdin=subprocess.DEVNULL):
    r = subprocess.run(cmd, cwd=cwd, env=env, stdin=stdin, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr

import shutil
shutil.rmtree(os.path.join(work, "home"), ignore_errors=True)       # a fresh home: earlier runs leave no shard files behind
shutil.rmtree(os.path.join(work, "models"), ignore_errors=True)
os.makedirs(os.path.join(work, "home", "models"), exist_ok=True)
good = machine("m4", 4)
three = machine("m3", 3)
mixed = machine("m4b60", 4)
cross = machine("m4x", 4, rcs="00,00,40,40")
flat = machine("m4flat", 4, rcs="")
eight = machine("m8", 8, rcs="00,40,00,40,40,40,00,00")
# a 24 GB Arc Pro B60 that sorts BEFORE the four B70 (0000:01:00.0): it is no stage, and it moves the others to positions 1..4 among the Intel cards
bdf = os.path.join(mixed, "sys", "bus", "pci", "devices", "0000:01:00.0")
os.makedirs(bdf)
for fn, val in (("vendor", "0x8086"), ("device", "0xe211"), ("class", "0x030000"), ("current_link_width", "16"), ("max_link_width", "16")):
    open(os.path.join(bdf, fn), "w").write(val + "\n")
models_py = [sys.executable, "-I", os.path.join(REPO, "scripts", "bline-models.py")]

print("== 1. the model menu")
rc, out = run(models_py + ["list", "--json", "--all"], envs(good, ram=256, disk=2000))
rows = {m["id"]: m for m in json.loads(out)["models"]} if rc == 0 else {}
check("list --json works and has the DeepSeek entry", ID in rows, out[:200])
ds = rows.get(ID, {})
check("4 cards, 256 GiB RAM, plenty of disk: fits, 4 cards per copy, one copy", ds.get("fit", {}).get("status") == "fits" and ds["fit"].get("recommended_tp") == 4 and ds["fit"].get("max_copies") == 1, json.dumps(ds.get("fit")))
check("the entry says what it needs: 4 cards, 206 GiB, ~328 GiB disk, an estimate marked as such", ds.get("cards_supported") == [4] and ds.get("ram_gib_by_tp") == {"4": 206} and ds.get("disk_need_gib") == 328 and ds.get("download_gib_approx") is True)
rc, out = run(models_py + ["list", "--json", "--all"], envs(three, ram=256, disk=2000))
f = {m["id"]: m for m in json.loads(out)["models"]}[ID]["fit"]
check("3 cards: does not fit, and the reason names 4 x 32 GB cards", f["status"] == "does-not-fit" and "4 x 32 GB" in " ".join(f["reasons"]), json.dumps(f))
rc, out = run(models_py + ["list", "--json", "--all"], envs(good, ram=128, disk=2000))
f = {m["id"]: m for m in json.loads(out)["models"]}[ID]["fit"]
check("128 GiB RAM: does not fit, the reason has both numbers", f["status"] == "does-not-fit" and "206 GiB RAM" in " ".join(f["reasons"]) and "128 GiB available" in " ".join(f["reasons"]), json.dumps(f))
rc, out = run(models_py + ["list", "--json", "--all"], envs(good, ram=256, disk=100))
f = {m["id"]: m for m in json.loads(out)["models"]}[ID]["fit"]
check("100 GiB of disk: needs-disk with the number", f["status"] == "needs-disk" and "328 GiB disk" in " ".join(f["reasons"]), json.dumps(f))
rc, out = run(models_py + ["list"], envs(three, ram=256, disk=2000))
check("on a 3-card box the plain list hides it", ID not in out and "do not fit this box" in out, out[-300:])
rc, out = run(models_py + ["list"], envs(good, ram=256, disk=2000))
check("on a 4-card box the plain list shows it in its own group", ID in out and "DeepSeek (scripts/install-ds41.sh" in out and "compact quant" in out, out[-600:])
rc, out = run(models_py + ["info", ID], envs(good, ram=256, disk=2000))
check("info: licence, size with ~, RAM floor, the start command", rc == 0 and "MIT" in out and "~190 GB download" in out and "206 GiB on 4 cards" in out and "XEN_MODEL_ENV=" + ID in out and "install-ds41.sh" in out, out)

print("== 2. scripts/install-ds41.sh")
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location("ds41rel", os.path.join(HERE, "test-ds41-release.py"))
def fake_files():   # the tiny but valid fake quant / MTP / Engram builders of test-ds41-release.py, without running that test
    src = open(os.path.join(HERE, "test-ds41-release.py")).read()
    head = src[:src.index('place = [sys.executable')]
    ns = {"__file__": os.path.join(HERE, "test-ds41-release.py"), "__name__": "ds41rel"}
    old_argv = sys.argv; sys.argv = [sys.argv[0], os.path.join(work, "relwork")]
    try:
        exec(compile(head, "test-ds41-release.py", "exec"), ns)
    finally:
        sys.argv = old_argv
    return ns
F = fake_files()
src = os.path.join(work, "src")
shutil.rmtree(src, ignore_errors=True)
quant = F["fake_quant"](os.path.join(src, "our-quant"))
F["fake_mtp"](quant)                         # the MTP layers in the quant folder (the --mtp-from default)
shards = F["fake_engram"](os.path.join(src, "deepseek-shards"), quant)
inst = ["bash", os.path.join(REPO, "scripts", "install-ds41.sh")]
models = os.path.join(work, "models")
rc, out = run(inst + ["--dry-run"], envs(good, ram=256, disk=2000))
check("no quant folder: stops (exit 1), says where to get our quant and how to place it, nothing created", rc == 1 and "hf download nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ" in out and "--quant-from DIR" in out and not os.path.exists(os.path.join(models, "deepseek41-flash-1214-iq")), out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant, "--engram-from", shards], envs(good, ram=256, disk=2000))
check("dry run on a good box: exit 0, six plan steps, the start command, nothing changed", rc == 0 and out.count("  plan  ") >= 7 and "dry run: nothing was downloaded or changed" in out and "XEN_MODEL_ENV=deepseek41-flash-1214-iq scripts/start-server.sh" in out, out)
check("dry run: one root complex -> direct exchange (peer), RAM need and why", "share one root complex" in out and "(peer)" in out and "206 GiB" in out and "190 GiB" in out and "16 GiB" in out, out)
check("dry run: the quant is used in place, the Engram shards are linked, no download planned", "used in place" in out and "links to model-00047" in out and "download from DeepSeek-AI" not in out, out)
check("dry run created no model or Engram folder", not os.path.exists(os.path.join(models, "deepseek41-flash-1214-iq")) and not os.path.exists(os.path.join(models, "deepseek41-flash-1214-engram")))
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(good, ram=256, disk=2000))
check("dry run without the shards: the plan names the pinned download from DeepSeek-AI", rc == 0 and "download from DeepSeek-AI" in out and "deepseek41-flash-1214-engram" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", os.path.join(src, "nope")], envs(good, ram=256, disk=2000))
check("a quant folder that does not exist: exit 1", rc == 1 and "no such folder" in out, out)
os.rename(os.path.join(quant, "trunk-mtp1.safetensors"), os.path.join(quant, "mtp1.off"))
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(good, ram=256, disk=2000))
check("dry run: a missing MTP layer is named, exit 1", rc == 1 and "trunk-mtp1.safetensors" in out, out)
os.rename(os.path.join(quant, "mtp1.off"), os.path.join(quant, "trunk-mtp1.safetensors"))
rc, out = run(inst + ["--dry-run", "--model-dir", quant, "--model-dir", shards], envs(good, ram=256, disk=2000))
check("--model-dir folders: the quant and the Engram shards are found in them", rc == 0 and quant in out and "links to model-00047" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(cross, ram=256, disk=2000))
check("cards on 2 root complexes: stops, says why and the two ways out", rc == 1 and "span 2 PCIe root complexes" in out and "--allow-host-exchange" in out and "refused" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant, "--allow-host-exchange"], envs(cross, ram=256, disk=2000))
check("--allow-host-exchange: goes on, warns, start command with XEN_DS41_P2P=host", rc == 0 and "warn" in out and "XEN_DS41_P2P=host XEN_MODEL_ENV=" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(flat, ram=256, disk=2000))
check("a PCIe layout that cannot be read: stops (peer is never assumed)", rc == 1 and "could not be read" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(eight, ram=256, disk=2000))
check("8 cards, 4 of them on one root complex: ok, names those 4", rc == 0 and "4 of them share one" in out and "0000:03:00.0,0000:05:00.0,0000:09:00.0,0000:0a:00.0" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(three, ram=256, disk=2000))
check("3 cards: stops with exit 1 and the count", rc == 1 and "found 3" in out and "needs 4" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(good, ram=128, disk=2000))
check("128 GiB: stops, names 206 and 128", rc == 1 and "206 GiB of RAM" in out and "has 128 GiB" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant], envs(good, ram=256, disk=50))
check("50 GiB of disk and the Engram shards to download: stops, names the need (engine 10 + Engram 190 + 15) and the free space", rc == 1 and "215 GiB of free disk" in out and "50 GiB free" in out, out)
rc, out = run(inst + ["--dry-run", "--quant-from", quant, "--engram-from", shards], envs(good, ram=256, disk=50))
check("50 GiB of disk with the shards local (linked, not copied): enough", rc == 0 and "needs about 25 here" in out, out)
rc, out = run(inst + ["--bogus"], envs(good, ram=256, disk=2000))
check("an unknown flag is exit 2", rc == 2 and "unknown argument" in out, out)
rc, out = run(inst + ["--quant-from", quant, "--engram-from", shards], envs(good, ram=256, disk=2000))
check("no terminal and no --yes: exit 2, nothing started", rc == 2 and "--yes" in out and not os.path.exists(os.path.join(models, "deepseek41-flash-1214-iq")), out)
rc, out = run(inst + ["--yes", "--quant-from", quant], envs(good, ram=256, disk=2000))
check("--yes without the shards and without --download-engram: stops before any download, says how", rc == 1 and "--download-engram" in out and "--engram-from" in out and not os.path.exists(os.path.join(models, "deepseek41-flash-1214-iq")), out)
import site
own_dir = os.path.join(work, "own-settings")
shutil.rmtree(own_dir, ignore_errors=True)
os.makedirs(own_dir)
rc, out = run(inst + ["--yes", "--quant-from", quant, "--engram-from", shards, "--no-smoke", "--sha"], envs(good, ram=256, disk=2000, BLINE_DS41_SKIP_BUILD="1",
              PYTHONUSERBASE=site.getuserbase(), BLINE_DS41_SETTINGS_DIR=own_dir))   # the fake HOME hides a user-site numpy; the engram-small conversion needs it
eng = os.path.join(models, "deepseek41-flash-1214-iq")
edir = os.path.join(models, "deepseek41-flash-1214-engram")
check("--yes --no-smoke on a tiny fake quant: exit 0, engine folder made, smoke skipped", rc == 0 and os.path.isfile(os.path.join(eng, "PLACEMENT.json")) and "install-ds41.sh finished" in out and "smoke test passed" not in out, out)
check("the Engram shards are links into the shard folder, engram.json points at them", all(os.path.islink(os.path.join(edir, s)) for s in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")) and edir in open(os.path.join(edir, "engram.json")).read())
check("the engine folder has the MTP links and the split trunk, and no Q8 head file", not os.path.lexists(os.path.join(eng, "head-q8.safetensors")) and os.path.islink(os.path.join(eng, "trunk-mtp2.safetensors")) and os.path.isfile(os.path.join(eng, "trunk-L39.safetensors")))
pl = json.load(open(os.path.join(eng, "PLACEMENT.json"))) if os.path.isfile(os.path.join(eng, "PLACEMENT.json")) else {}
nsums = sum(1 for l in open(os.path.join(quant, "SHA256SUMS")) if l.strip())
check("--sha: PLACEMENT.json records every file of SHA256SUMS (size, mtime, sha256), so later runs need not hash again", len(pl.get("verified", {})) == nsums and nsums > 80, (len(pl.get("verified", {})), nsums))
own = os.path.join(own_dir, ID + ".env")
ot = open(own).read() if os.path.isfile(own) else ""
check("a models folder other than ~/models: the installer writes your own settings file with this machine's two folders (start-server.sh applies a file only to the checkpoint it names)",
      ot.startswith("# written by scripts/install-ds41.sh") and ("XEN_MODEL=%s\n" % eng) in ot and ("XEN_DS41_ENGRAM_DIR=%s\n" % edir) in ot and "XEN_DS41_TP4=1" in ot and "XEN_DS41_P2P=auto" in ot, ot[:600])
open(own, "w").write("XEN_MODEL=/mine\n")
rc2, out2 = run(inst + ["--yes", "--quant-from", quant, "--engram-from", shards, "--no-smoke"], envs(good, ram=256, disk=2000, BLINE_DS41_SKIP_BUILD="1", PYTHONUSERBASE=site.getuserbase(), BLINE_DS41_SETTINGS_DIR=own_dir))
check("a settings file of your own (not the installer's) is kept, with a warning naming the folders", rc2 == 0 and open(own).read() == "XEN_MODEL=/mine\n" and "is your own settings file: kept" in out2, out2[-500:])
rc, out = run(inst + ["--dry-run"], envs(good, ram=256, disk=2000))
check("after an install, a dry run without --quant-from finds the placed quant (PLACEMENT.json)", rc == 0 and "already placed from " + quant in out, out)
pj = os.path.join(eng, "PLACEMENT.json")
pjd = json.load(open(pj))
mtp_else = F["fake_mtp"](os.path.join(src, "mtp-elsewhere"))
pjd["mtp"] = mtp_else
json.dump(pjd, open(pj, "w"))
for i in range(3):
    os.rename(os.path.join(quant, "trunk-mtp%d.safetensors" % i), os.path.join(quant, "trunk-mtp%d.off" % i))
rc, out = run(inst + ["--dry-run"], envs(good, ram=256, disk=2000))
check("... and the MTP folder of that placement (not the quant folder) when the MTP layers live elsewhere", rc == 0 and "MTP layers <- " + mtp_else in out, out)
for i in range(3):
    os.rename(os.path.join(quant, "trunk-mtp%d.off" % i), os.path.join(quant, "trunk-mtp%d.safetensors" % i))
rc, out = run(models_py + ["install", ID, "--dry-run", "--model-dir", quant, "--model-dir", shards], envs(good, ram=256, disk=2000))
check("bline-ctl models install --dry-run --model-dir goes through install-ds41.sh (exit 0)", rc == 0 and "install-ds41.sh" in out and "dry run: nothing was downloaded or changed" in out, out)
rc, out = run(models_py + ["install", ID, "--dry-run"], envs(three, ram=256, disk=2000))
check("models install on 3 cards: refused by the fit gate before any script runs", rc == 1 and "does not fit this box: nothing was downloaded" in out, out)
rc, out = run(models_py + ["install", "no-such-model"], envs(good, ram=256, disk=2000))
check("an unknown id is still exit 2", rc == 2, out)

print("== 3. scripts/start-server.sh (XEN_MODEL_ENV=%s, dry run)" % ID)
home = os.path.join(work, "home")
mdir = os.path.join(home, "models", ID)
edir = os.path.join(home, "models", "deepseek41-flash-1214-engram")
os.makedirs(mdir, exist_ok=True)
os.makedirs(edir, exist_ok=True)
open(os.path.join(mdir, "config.json"), "w").write(open(os.path.join(REPO, "tests", "data", "ds41", "config.json")).read())
def serve(m, **kw):
    e = envs(m, **kw)
    e.update({"XEN_MODEL_ENV": ID, "SERVE_DRY_RUN": "1", "BLINE_SYSFS": os.path.join(m, "sys")})
    e.update({k: v for k, v in kw.items() if k.startswith("XEN_")})
    return run(["bash", os.path.join(REPO, "scripts", "start-server.sh")], e)
rc, out = serve(good)
check("no engram.json in the Engram folder: refused, pointing at the installer", rc == 1 and "no engram.json in" in out and "install-ds41.sh" in out, out)
open(os.path.join(edir, "engram.json"), "w").write("{}")
rc, out = serve(good)
check("missing Engram shards: refused with the file name", rc == 1 and "model-00047-of-00048.safetensors" in out and "is missing" in out, out)
for n in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"):
    open(os.path.join(edir, n), "w").write("x")
rc, out = serve(good)
check("XEN_DS41_HEAD_Q8_FILE=auto without PLACEMENT.json: refused, says how", rc == 1 and "no PLACEMENT.json" in out, out)
qdir = os.path.join(work, "placed-quant")
os.makedirs(qdir, exist_ok=True)
json.dump({"quant": qdir}, open(os.path.join(mdir, "PLACEMENT.json"), "w"))
rc, out = serve(good)
check("the quant's top.safetensors missing: refused with its path", rc == 1 and os.path.join(qdir, "top.safetensors") + " is missing" in out, out)
open(os.path.join(qdir, "top.safetensors"), "w").write("x")
open(os.path.join(mdir, "head-q8.safetensors"), "w").write("x")
rc, out = serve(good)
check("a head file inside the engine folder: refused (the engine would refuse duplicate tensors after loading for minutes)", rc == 1 and "must not sit in the engine folder" in out, out)
os.remove(os.path.join(mdir, "head-q8.safetensors"))
rc, out = serve(good)
check("no MTP layers with XEN_DS41_MTP_K=3: refused, names the file", rc == 1 and "trunk-mtp0.safetensors is missing" in out and "--mtp-from" in out, out)
for i in range(3):
    for n in ("trunk-mtp%d.safetensors" % i, "experts-xf4-mtp%d.safetensors" % i):
        open(os.path.join(mdir, n), "w").write("x")
rc, out = serve(good, XEN_DS41_RAM_GIB="206")
check("4 cards on one root complex, all files there: dry run prints the engine command, then the server command", rc == 0 and "# engine process, started first:" in out and "xenithium-ds41-1214-iq" in out and "# then the server:" in out and "./build/xenithium-server" in out, out)
eng_line = next((l for l in out.splitlines() if "xenithium-ds41-1214-iq" in l and l.startswith("env ")), "")
srv_line = next((l for l in out.splitlines() if "xenithium-server" in l and "--served-model-name" in l), "")
pci = re.search(r"--pci (\S+)", eng_line)
check("the engine gets the 4 cards in PCI order", pci is not None and pci.group(1).split(",") == ["0000:03:00.0", "0000:04:00.0", "0000:05:00.0", "0000:06:00.0"], eng_line)
check("ZE_AFFINITY_MASK is their positions (0,1,2,3); peer exchange, Engram folder, Q8 head and the required switches go to the engine", "ZE_AFFINITY_MASK=0,1,2,3" in eng_line and "XEN_P2P_MODE=peer" in eng_line and "XEN_DS41_ENGRAM=1" in eng_line and "XEN_DS41_CAND=1" in eng_line and "C676_ENGRAM_DIR=" + edir in eng_line and "XEN_DS41_HEAD_Q8_FILE=" + os.path.join(qdir, "top.safetensors") in eng_line, eng_line)
want_flags = ["--port 18098", "--stages 4", "--slots 8", "--ctx 1048576", "--max-rows 512", "--card-gib 31.2", "--fill-threads 12", "--cpu-experts off", "--hold-stub off", "--idx-tile 64", "--plan-ctx 1048576", "--mtp-k 8", "--lookup-span 14"]
check("the engine has the measured flags: " + " ".join(want_flags), all(f in eng_line for f in want_flags), [f for f in want_flags if f not in eng_line])
check("the server serves the model under its name, 8 slots, 1048576 context, no drafter of its own", "--served-model-name deepseek-v4.1-flash-1214" in srv_line and "--slots 8" in srv_line and "--context 1048576" in srv_line and "--drafter 0" in srv_line, srv_line)
rc, out = serve(mixed)
pci = re.search(r"--pci (\S+)", out)
check("a 24 GB card in the box is not used, and the mask counts it (cards 1,2,3,4 of 5)", rc == 0 and pci is not None and "0000:01:00.0" not in pci.group(1) and "ZE_AFFINITY_MASK=1,2,3,4" in out, out)
rc, out = serve(cross)
check("cards on 2 root complexes: refused, says why and names XEN_DS41_P2P=host", rc == 1 and "cannot exchange directly" in out and "span 2 PCIe root complexes" in out and "XEN_DS41_P2P=host" in out, out)
rc, out = serve(cross, XEN_DS41_P2P="peer")
check("XEN_DS41_P2P=peer across root complexes: refused all the same", rc == 1 and "cannot exchange directly" in out, out)
rc, out = serve(cross, XEN_P2P_MODE="peer")
check("an XEN_P2P_MODE=peer from the environment across root complexes: refused", rc == 1 and "cannot exchange directly" in out, out)
rc, out = serve(good, XEN_P2P_MODE="topo")
check("XEN_P2P_MODE=topo from the environment = auto: one root complex -> peer to the engine", rc == 0 and "XEN_P2P_MODE=peer" in out, out[-300:])
rc, out = serve(cross, XEN_DS41_P2P="host")
eng_line = next((l for l in out.splitlines() if l.startswith("env ")), "")
check("XEN_DS41_P2P=host: runs, the engine gets XEN_P2P_MODE=host, a warning says it is slower", rc == 0 and "XEN_P2P_MODE=host" in eng_line and "much slower" in out, out)
rc, out = serve(flat)
check("a PCIe layout that cannot be read: refused (never assumed peer)", rc == 1 and "could not be read" in out, out)
rc, out = serve(eight)
pci = re.search(r"--pci (\S+)", out)
check("8 cards, the first 4 across root complexes: the 4 on one root complex are used, mask = their positions", rc == 0 and pci is not None and pci.group(1) == "0000:03:00.0,0000:05:00.0,0000:09:00.0,0000:0a:00.0" and "ZE_AFFINITY_MASK=0,2,6,7" in out and "share one PCIe root complex" in out, out)
rc, out = serve(eight, XEN_DS41_PCI="0000:03:00.0,0000:04:00.0,0000:05:00.0,0000:06:00.0")
check("cards named by hand across root complexes: refused, not swapped", rc == 1 and "cannot exchange directly" in out, out)
rc, out = serve(good, XEN_DS41_PCI="03:00.0,04:00.0,05:00.0,06:00.0")
check("cards named by hand in short form: found, mask 0,1,2,3, peer", rc == 0 and "ZE_AFFINITY_MASK=0,1,2,3" in out and "XEN_P2P_MODE=peer" in out, out)
rc, out = serve(good, XEN_DS41_PCI="0000:03:00.0,0000:04:00.0,0000:05:00.0,0000:99:00.0", XEN_DS41_P2P="host")
check("a card named by hand that is not in the box: refused (no guessed mask)", rc == 1 and "could not find the cards" in out and "XEN_DS41_ZE_MASK" in out, out)
rc, out = serve(good, XEN_DS41_PCI="0000:03:00.0,0000:04:00.0")
check("2 cards named by hand for 4 stages: refused", rc == 1 and "names 2 card(s)" in out, out)
rc, out = serve(good, XEN_DS41_TP4_PEER_PROBE="1")
check("the timing-probe switch is refused", rc == 1 and "XEN_DS41_TP4_PEER_PROBE=1" in out and "wrong answers" in out, out)
rc, out = serve(three)
check("3 cards: refused, plain words", rc == 1 and "needs 4 Intel Arc Pro B70 / B65" in out and "found 3" in out, out)
low = os.path.join(work, "meminfo-128")
open(low, "w").write("MemTotal:       134217728 kB\nMemAvailable:   130000000 kB\n")
rc, out = serve(good, BLINE_MEMINFO=low)
check("128 GiB of RAM: refused with the need and the have", rc == 1 and "about 206 GiB of RAM" in out and "has 128 GiB" in out, out)
os.rename(os.path.join(mdir, "config.json"), os.path.join(mdir, "config.json.off"))
rc, out = serve(good)
check("no model folder: refused, pointing at the installer", rc == 1 and "no model at" in out and "install-ds41.sh --quant-from" in out, out)
os.rename(os.path.join(mdir, "config.json.off"), os.path.join(mdir, "config.json"))
rc, out = serve(good, XEN_DS41_PORT="80")
check("a bad engine port is refused", rc == 1 and "XEN_DS41_PORT=80" in out, out)
rc, out = serve(good, XEN_DS41_STAGES="3")
check("TP4 with 3 stages is refused", rc == 1 and "XEN_DS41_TP4=1 runs exactly 4 cards" in out, out)
rc, out = run(["bash", os.path.join(REPO, "scripts", "start-server.sh")], dict(envs(good), XEN_MODEL_ENV="qwen4-35b-a3b", SERVE_DRY_RUN="1"))
check("any other model's dry run has no engine line (the ds41 path never runs for them)", rc == 0 and "engine process" not in out and "start-ds41" not in out, out)

print("== 4. the catalog, the installer, the preset, docs/ds41/release.json and the mirrors agree")
cat = json.load(open(os.path.join(REPO, "scripts", "data", "models-catalog.json")))
e = next(x for x in cat["models"] if x["id"] == ID)
sh = open(os.path.join(REPO, "scripts", "install-ds41.sh")).read()
env = open(os.path.join(REPO, "models", "presets", ID + ".env")).read()
rel = json.load(open(os.path.join(REPO, "docs", "ds41", "release.json")))
num = lambda t, k: int(re.search(r"^%s=(\d+)" % k, t, re.M).group(1))
check("RAM: catalog, installer, preset and release.json say 206", e["ram_gib_by_tp"]["4"] == num(sh, "DS41_RAM_GIB") == num(env, "XEN_DS41_RAM_GIB") == rel["requirements"]["ram_gib"] == 206)
check("RAM = Engram + margin", num(sh, "DS41_ENGRAM_GIB") + num(sh, "DS41_RAM_MARGIN_GIB") == num(sh, "DS41_RAM_GIB"))
check("disk: catalog, installer and release.json say 328, = quant + engine folder + Engram + 15", e["disk_need_gib"] == num(sh, "DS41_DISK_NEED_GIB") == rel["requirements"]["disk_need_gib"] == num(sh, "DS41_QUANT_GIB") + num(sh, "DS41_ENGINE_GIB") + num(sh, "DS41_ENGRAM_GIB") + 15)
pre = dict(re.findall(r"^(XEN_[A-Z0-9_]+)=(.*)$", env, re.M))
check("every switch of release.json is in the preset with its value", all(pre.get(s["name"]) == s["value"] for s in rel["switches"]), [s["name"] for s in rel["switches"] if pre.get(s["name"]) != s["value"]])
check("every engine flag of release.json is in the preset with its value", all(pre.get(f["name"]) == f["value"] for f in rel["engine_flags"]), [f["name"] for f in rel["engine_flags"] if pre.get(f["name"]) != f["value"]])
check("the preset sets no switch that release.json does not list (and no probe / stats switch)", not [k for k in pre if k.startswith("XEN_DS41_") and k not in {s["name"] for s in rel["switches"]} | {f["name"] for f in rel["engine_flags"]} | {"XEN_DS41_VARIANT", "XEN_DS41_STAGES", "XEN_DS41_PORT", "XEN_DS41_ENGRAM_DIR", "XEN_DS41_RAM_GIB"}] and "XEN_DS41_TP4_PEER_PROBE" not in pre and "XEN_DS41_TP4_STATS" not in pre and "XEN_P2P_MODE" not in pre,
      [k for k in pre if k.startswith("XEN_DS41_")])
mir = json.load(open(os.path.join(REPO, "scripts", "data", "mirrors.json")))["targets"]
for t in ("deepseek41-flash-1214-iq", "deepseek41-flash-1214-engram"):
    check("mirrors.json has target %s with a manifest that exists" % t, t in mir and os.path.isfile(os.path.join(REPO, "scripts", "data", mir[t]["manifest"])))
shas = [l.split() for l in open(os.path.join(REPO, "scripts", "data", "deepseek41-flash-1214-engram.sha256")) if l.strip() and not l.startswith("#")]
check("the Engram manifest lists DeepSeek's two shards with 64-hex sha256", [s[1] for s in shas] == ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"] and all(re.fullmatch(r"[0-9a-f]{64}", s[0]) for s in shas))
check("the Engram files come from DeepSeek-AI's repository at a pinned revision", all("deepseek-ai/DeepSeek-V4.1-Flash-1214" in m["url_template"] and re.fullmatch(r"[0-9a-f]{40}", m["rev"]) for m in mir["deepseek41-flash-1214-engram"]["mirrors"]))
mf = open(os.path.join(REPO, "scripts", "data", "deepseek41-flash-1214-iq.sha256")).read().splitlines()
mj2 = json.load(open(os.path.join(REPO, "scripts", "data", "mirrors.json")))["targets"]["deepseek41-flash-1214-iq"]
check("the quant manifest lists every file with a sha256, the mirror is nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ and the installer downloads only the Engram shards (the quant is fetched by hand, then --quant-from)", len(mf) >= 99 and all(re.fullmatch(r"[0-9a-f]{64}  \S+", l) for l in mf) and any(l.endswith("  top.safetensors") for l in mf) and any(l.endswith("  experts-iq-L39.safetensors") for l in mf) and all("nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ" in m["url_template"] and not m.get("placeholder") for m in mj2["mirrors"]) and "QUANT_TARGET" not in sh and not re.search(r"--target\s+\"?deepseek41-flash-1214-iq\b", sh) and set(t.rstrip(",") for t in re.findall(r"bline-fetch.py download --target (\S+)", sh)) <= {"$ENGRAM_TARGET"} and "fetch[@]}\" download --target \"$ENGRAM_TARGET\"" in sh)
check("the preset sets no secrets", not re.search(r"(?im)^[A-Z_]*(KEY|TOKEN|PASSWORD|SECRET)[A-Z_]*=", env))

print("test-ds41-install: %d checks, %d failed" % (checks, len(failures)))
for f in failures:
    print("FAIL: " + f)
sys.exit(1 if failures else 0)
