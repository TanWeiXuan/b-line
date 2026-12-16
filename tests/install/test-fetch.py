#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# scripts/bline-fetch.py: progress, resume, mirror fallback, sha256, git-LFS pointer refusal, import-local with its
# mandatory size pre-filter. Host only: fake https servers on 127.0.0.1 (throw-away certificate), temp dirs, no real network.
#   python3 -I tests/install/test-fetch.py [WORKDIR]
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import fakeserver  # noqa: E402

FETCH = os.path.join(REPO, "scripts", "bline-fetch.py")
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(("PASS  " if cond else "FAIL  ") + name + ((" -- " + str(detail)[:600]) if detail and not cond else ""))


work = os.path.realpath(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
cert, key = fakeserver.make_cert(work)
BASE_ENV = {"SSL_CERT_FILE": cert, "PYTHONDONTWRITEBYTECODE": "1", "BLINE_FETCH_PROGRESS_SECS": "0", "TESTTOK": "tok-not-a-real-key-12345"}


def fetch(*args, env=None):
    e = dict(os.environ, **BASE_ENV)
    e.update(env or {})
    return subprocess.run([sys.executable, "-I", FETCH] + [str(a) for a in args], capture_output=True, text=True, env=e)


def sha(b):
    return hashlib.sha256(b).hexdigest()


# the model: 5 files of distinct sizes, one in a sub folder
CONTENT = {"config.json": b'{"x": 1}\n' * 20, "experts-L00.safetensors": os.urandom(300000), "experts-L01.safetensors": os.urandom(250000),
           "sub/trunk.safetensors": os.urandom(120000), "tokenizer.json": b"{" + b" " * 5000 + b"}"}
data = os.path.join(work, "data")
os.makedirs(data)
man = os.path.join(data, "t.sha256")
open(man, "w").write("".join("%s  %s\n" % (sha(b), n) for n, b in sorted(CONTENT.items())))
sizes_f = os.path.join(data, "t.sha256.sizes")
open(sizes_f, "w").write("".join("%d  %s\n" % (len(b), n) for n, b in sorted(CONTENT.items())))


def write_mirrors(templates, token_env=None):
    json.dump({"schema_version": 1, "targets": {"t": {"manifest": "t.sha256", "sums_file": "SHA256SUMS", "mirrors": [
        {"name": n, "url_template": t, "rev": "r1", "auth_env": token_env if n == "m1" else None, **({"opt_in": True} if n.startswith("opt") else {})}
        for n, t in templates]}}}, open(os.path.join(data, "mirrors.json"), "w"))


def files_for(prefix):
    return {"/%s/r1/%s" % (prefix, n): b for n, b in CONTENT.items()}


def tree_ok(d):
    return all(os.path.isfile(os.path.join(d, n)) and open(os.path.join(d, n), "rb").read() == b for n, b in CONTENT.items())


def no_part(d):
    return not any(f.endswith(".part") for r, _, fs in os.walk(d) for f in fs)


COMMON = ["--data-dir", data, "--target", "t", "--test-allow-insecure", "--backoff", "0", "--retries", "2"]

# ---- 1 the checksum-list parser ----------------------------------------------------------------------------------
bad_cases = {
    "a short hash": "abc  a.bin\n", "a path with ..": "%s  ../a.bin\n" % ("0" * 64), "an absolute path": "%s  /a.bin\n" % ("0" * 64),
    "a drive letter": "%s  C:/a.bin\n" % ("0" * 64), "a backslash path": "%s  a\\b.bin\n" % ("0" * 64),
    "a duplicate": "%s  a.bin\n%s  a.bin\n" % ("0" * 64, "1" * 64), "an empty list": "\n",
}
for label, text in bad_cases.items():
    p = os.path.join(work, "bad.sha256")
    open(p, "w").write(text)
    r = fetch("download", "--manifest", p, "--dest", os.path.join(work, "d0"), "--url-template", "https://127.0.0.1:1/{path}")
    check("manifest with %s: exit 2, nothing written" % label, r.returncode == 2 and not os.path.exists(os.path.join(work, "d0", "a.bin")), r.stderr)
p = os.path.join(work, "crlf.sha256")
open(p, "wb").write(b"\xef\xbb\xbf" + ("%s *a.bin\r\n" % ("a" * 64)).encode())
r = fetch("make-sizes", "--manifest", p, "--dir", work)
check("manifest with BOM, CRLF and a '*' binary marker parses (then fails only on the missing file, exit 1)", r.returncode == 1 and "a.bin" in r.stderr, r.stderr)

# ---- 2 download: progress, mirrors, resume, sha, LFS ---------------------------------------------------------------
with fakeserver.Server({}, cert, key) as s1, fakeserver.Server({}, cert, key) as s2:
    s1.files, s2.files = files_for("m1"), files_for("m2")
    t1, t2 = s1.base + "/m1/{rev}/{path}", s2.base + "/m2/{rev}/{path}"
    write_mirrors([("m1", t1), ("m2", t2)], token_env="TESTTOK")
    dest = os.path.join(work, "dl")
    r = fetch("download", *COMMON, "--dest", dest)
    check("download: all files fetched from the first mirror, exit 0", r.returncode == 0 and tree_ok(dest) and no_part(dest) and not s2.log, r.stderr)
    check("download: progress lines show percent, speed, ETA and the whole-job total",
          "ETA" in r.stderr and "%" in r.stderr and "/s" in r.stderr and "all:" in r.stderr and "[5/5]" in r.stderr, r.stderr)
    check("download: the token went to the https mirror as a header and is never printed",
          any(x[2] for x in s1.log) and "tok-not-a-real-key" not in r.stdout + r.stderr)
    check("download: the repo's SHA256SUMS is written from the shipped list (never fetched), byte-identical",
          open(os.path.join(dest, "SHA256SUMS"), "rb").read() == open(man, "rb").read() and not any(x[0].endswith("SHA256SUMS") for x in s1.log))
    s1.log.clear()
    r = fetch("download", *COMMON, "--dest", dest)
    check("download: a second run finds every file there and correct, and makes no request", r.returncode == 0 and not s1.log and "already there" in r.stderr, r.stderr)
    # a damaged file is fetched again
    open(os.path.join(dest, "experts-L00.safetensors"), "r+b").write(b"corrupt")
    r = fetch("download", *COMMON, "--dest", dest)
    check("download: a file that no longer matches is replaced", r.returncode == 0 and tree_ok(dest), r.stderr)

    # mirror fallback: wrong content, a git-LFS pointer, 404, 500, a dead host
    LFS = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 300000\n"
    for label, tweak in (("wrong bytes (sha256 mismatch)", lambda: s1.files.update({"/m1/r1/experts-L00.safetensors": os.urandom(300000)})),
                         ("a git-LFS pointer instead of the file", lambda: s1.files.update({"/m1/r1/experts-L00.safetensors": LFS})),
                         ("a 404", lambda: s1.status.update({"/m1/r1/experts-L00.safetensors": 404})),
                         ("a 500 on every try", lambda: s1.status.update({"/m1/r1/experts-L00.safetensors": 500}))):
        s1.files, s1.status = files_for("m1"), {}
        s2.log.clear()
        tweak()
        d = os.path.join(work, "fb-" + str(abs(hash(label))))
        r = fetch("download", *COMMON, "--dest", d)
        check("mirror fallback: mirror 1 gives %s -> the file comes from mirror 2, exit 0" % label,
              r.returncode == 0 and tree_ok(d) and no_part(d) and any(x[0].endswith("experts-L00.safetensors") for x in s2.log), r.stderr)
        if "LFS" in label or "wrong" in label:
            check("   ... and the reason is said (%s)" % label, ("git-LFS pointer" if "LFS" in label else "sha256 mismatch") in r.stderr, r.stderr)
    s1.files, s1.status = files_for("m1"), {}
    # nothing serves one file: exit 1, the others are in, the missing one named, no final file
    s1.status["/m1/r1/tokenizer.json"] = 404
    s2.status["/m2/r1/tokenizer.json"] = 404
    d = os.path.join(work, "dl-fail")
    r = fetch("download", *COMMON, "--dest", d)
    check("all mirrors fail for one file: exit 1, it is named, the other four are in place, no half file with a real name",
          r.returncode == 1 and "tokenizer.json" in r.stderr and not os.path.exists(os.path.join(d, "tokenizer.json"))
          and os.path.isfile(os.path.join(d, "config.json")) and no_part(d), r.stderr)
    s1.status.clear()
    s2.status.clear()
    r = fetch("download", *COMMON, "--dest", d)
    check("   ... run again once the mirror is back: it finishes", r.returncode == 0 and tree_ok(d), r.stderr)

    # resume: a connection that dies, then a leftover .part from an earlier run
    d = os.path.join(work, "dl-resume")
    s1.log.clear()
    s1.cut_once["/m1/r1/experts-L00.safetensors"] = 100000
    r = fetch("download", *COMMON, "--dest", d)
    rng = [x[1] for x in s1.log if x[0].endswith("experts-L00.safetensors")]
    check("resume: a connection that dies after 100000 bytes continues from there (Range: bytes=100000-)", r.returncode == 0 and tree_ok(d) and "bytes=100000-" in rng, (rng, r.stderr))
    d = os.path.join(work, "dl-resume2")
    os.makedirs(d)
    open(os.path.join(d, "experts-L01.safetensors.part"), "wb").write(CONTENT["experts-L01.safetensors"][:70000])
    s1.log.clear()
    r = fetch("download", *COMMON, "--dest", d)
    rng = [x[1] for x in s1.log if x[0].endswith("experts-L01.safetensors")]
    check("resume: a .part from an earlier run continues at its size", r.returncode == 0 and tree_ok(d) and rng == ["bytes=70000-"], (rng, r.stderr))
    d = os.path.join(work, "dl-resume3")
    os.makedirs(d)
    open(os.path.join(d, "experts-L01.safetensors.part"), "wb").write(b"not the start of that file" * 100)
    s1.ignore_range.add("/m1/r1/experts-L01.safetensors")
    r = fetch("download", *COMMON, "--dest", d)
    check("resume: a server that ignores Range (answers 200) restarts the file; the result is still right", r.returncode == 0 and tree_ok(d), r.stderr)
    s1.ignore_range.clear()
    d = os.path.join(work, "dl-resume4")
    os.makedirs(d)
    open(os.path.join(d, "experts-L01.safetensors.part"), "wb").write(CONTENT["experts-L01.safetensors"])   # complete already
    r = fetch("download", *COMMON, "--dest", d)
    check("resume: a .part that is already the whole file is accepted after its sha256 (416 path)", r.returncode == 0 and tree_ok(d), r.stderr)

    # only the named mirror; opt-in mirrors need asking
    write_mirrors([("m1", t1), ("opt-m2", t2)], token_env=None)
    s1.status["/m1/r1/config.json"] = 404
    d = os.path.join(work, "dl-optin")
    s2.log.clear()
    r = fetch("download", *COMMON, "--dest", d)
    check("an opt-in (third-party) mirror is not used unless asked for", r.returncode == 1 and not s2.log, r.stderr)
    r = fetch("download", *COMMON, "--dest", d, "--mirror", "opt-m2")
    check("--mirror NAME uses that mirror (and only that one)", r.returncode == 0 and tree_ok(d), r.stderr)
    s1.status.clear()
    r = fetch("download", *COMMON, "--dest", os.path.join(work, "dl-nomir"), "--mirror", "nonesuch")
    check("--mirror with an unknown name: exit 2", r.returncode == 2)

    # https only and the Authorization header never follows a redirect to another host
    r = fetch("download", "--data-dir", data, "--target", "t", "--dest", os.path.join(work, "dl-http"), "--url-template", "http://127.0.0.1:%d/x/{path}" % s1.port)
    check("download: a plain http URL is refused without the test flag", r.returncode == 1 and "https" in r.stderr, r.stderr)
    write_mirrors([("m1", t1)], token_env="TESTTOK")
    s1.redirect["/m1/r1/config.json"] = s2.base + "/m2/r1/config.json"
    s1.log.clear()
    s2.log.clear()
    d = os.path.join(work, "dl-redir")
    r = fetch("download", *COMMON, "--dest", d)
    first = [x for x in s1.log if x[0].endswith("config.json")]
    second = [x for x in s2.log if x[0].endswith("config.json")]
    check("a redirect to another host works, and the token is sent to the first host only",
          r.returncode == 0 and first and first[0][2] and second and not second[0][2], (first, second, r.stderr))
    s1.redirect.clear()
    s1.redirect["/m1/r1/config.json"] = "http://127.0.0.1:1/config.json"
    r = fetch("download", *[c for c in COMMON if c != "--test-allow-insecure"], "--dest", os.path.join(work, "dl-redir2"), "--mirror", "m1")
    check("a redirect to plain http is refused", r.returncode == 1 and "https" in r.stderr, r.stderr)
    s1.redirect.clear()

    # a link in the destination is never written through
    d = os.path.join(work, "dl-link")
    os.makedirs(d)
    os.makedirs(os.path.join(work, "elsewhere"))
    os.symlink(os.path.join(work, "elsewhere"), os.path.join(d, "sub"))
    r = fetch("download", *COMMON, "--dest", d, "--mirror", "m1")
    check("a symlinked folder inside the destination is refused, nothing lands outside",
          r.returncode in (1, 2) and not os.listdir(os.path.join(work, "elsewhere")), r.stderr)

# ---- 3 import-local: the mandatory size pre-filter ------------------------------------------------------------------
src = os.path.join(work, "disk")
os.makedirs(os.path.join(src, "hf", "blobs"))
os.makedirs(os.path.join(src, "usb"))
os.makedirs(os.path.join(src, "other"))
# the model's files under other names / a hub cache layout
open(os.path.join(src, "usb", "weights-A.bin"), "wb").write(CONTENT["experts-L00.safetensors"])
open(os.path.join(src, "hf", "blobs", sha(CONTENT["experts-L01.safetensors"])), "wb").write(CONTENT["experts-L01.safetensors"])
open(os.path.join(src, "usb", "cfg.json"), "wb").write(CONTENT["config.json"])
# decoys: same size as a wanted file but other content (these ARE hashed), and wrong-size files (never opened)
open(os.path.join(src, "other", "same-size-decoy"), "wb").write(os.urandom(len(CONTENT["sub/trunk.safetensors"])))
for i in range(30):
    open(os.path.join(src, "other", "noise%02d" % i), "wb").write(os.urandom(1000 + i))
unreadable = os.path.join(src, "other", "unreadable-wrong-size")
open(unreadable, "wb").write(os.urandom(77777))
os.chmod(unreadable, 0)
os.symlink(os.path.join(src, "usb", "weights-A.bin"), os.path.join(src, "other", "a-symlink"))
lfs_ptr = os.path.join(src, "other", "pointer")
open(lfs_ptr, "wb").write(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"1" * 64 + b"\nsize 300000\n")
before = {os.path.join(r, f): (os.stat(os.path.join(r, f)).st_size, os.stat(os.path.join(r, f)).st_mtime_ns)
          for r, _, fs in os.walk(src) for f in fs if not os.path.islink(os.path.join(r, f))}
d = os.path.join(work, "imp")
r = fetch("import-local", "--data-dir", data, "--target", "t", "--dest", d, "--scan", src)
check("import-local: exit 3 (partial), the three files it has are placed, the two it lacks are listed",
      r.returncode == 3 and open(os.path.join(d, "experts-L00.safetensors"), "rb").read() == CONTENT["experts-L00.safetensors"]
      and os.path.isfile(os.path.join(d, "experts-L01.safetensors")) and os.path.isfile(os.path.join(d, "config.json"))
      and "sub/trunk.safetensors" in r.stdout and "tokenizer.json" in r.stdout, r.stdout + r.stderr)
check("import-local: SIZE PRE-FILTER: only files of a wanted size were hashed; the 30 noise files and an unreadable wrong-size file did not matter",
      "skipped by size" in r.stdout and "traceback" not in (r.stdout + r.stderr).lower() and "have the size of a missing file" in r.stdout, r.stdout + r.stderr)
nums = [int(x) for x in __import__("re").findall(r"(\d+) have the size", r.stdout)]
check("import-local: the number hashed is the number of wanted-size files (not the whole disk)", nums and nums[0] <= 6, r.stdout)
check("import-local: a git-LFS pointer is reported and skipped", "git-LFS pointer" in r.stdout and lfs_ptr in r.stdout, r.stdout)
after = {k: (os.stat(k).st_size, os.stat(k).st_mtime_ns) for k in before}
check("import-local: the scanned files are not modified", after == before)
check("import-local: auto mode links on the same disk, and says that links share data",
      os.stat(os.path.join(d, "experts-L00.safetensors")).st_ino == os.stat(os.path.join(src, "usb", "weights-A.bin")).st_ino and "share their data" in r.stdout)
d2 = os.path.join(work, "imp-copy")
r = fetch("import-local", "--data-dir", data, "--target", "t", "--dest", d2, "--scan", src, "--mode", "copy")
check("import-local --mode copy: own bytes (no shared inode), same content",
      os.stat(os.path.join(d2, "experts-L00.safetensors")).st_ino != os.stat(os.path.join(src, "usb", "weights-A.bin")).st_ino
      and open(os.path.join(d2, "experts-L00.safetensors"), "rb").read() == CONTENT["experts-L00.safetensors"] and no_part(d2), r.stdout + r.stderr)
# no sizes list: refused before anything is read
nosz = os.path.join(work, "data-nosizes")
shutil.copytree(data, nosz)
os.remove(os.path.join(nosz, "t.sha256.sizes"))
d3 = os.path.join(work, "imp-nosz")
r = fetch("import-local", "--data-dir", nosz, "--target", "t", "--dest", d3, "--scan", src)
check("import-local without a sizes list: refused (exit 2), says the pre-filter is mandatory, nothing placed",
      r.returncode == 2 and "mandatory" in r.stderr and not (os.path.isdir(d3) and os.listdir(d3)), r.stderr)
r = fetch("import-local", "--data-dir", nosz, "--target", "t", "--dest", d3, "--scan", src, "--sizes-file", sizes_f)
check("import-local --sizes-file supplies the list explicitly", r.returncode == 3 and os.path.isfile(os.path.join(d3, "config.json")), r.stderr)
# a complete import, then download of the rest uses what is there
d4 = os.path.join(work, "imp-full")
os.makedirs(os.path.join(src, "full", "sub"))
for n, b in CONTENT.items():
    open(os.path.join(src, "full", n.replace("/", "_")), "wb").write(b)
r = fetch("import-local", "--data-dir", data, "--target", "t", "--dest", d4, "--scan", os.path.join(src, "full"))
check("import-local: every file found -> exit 0 and the tree is right", r.returncode == 0 and tree_ok(d4), r.stdout + r.stderr)
# a wrong-content file of the right size is never placed
d5 = os.path.join(work, "imp-decoy")
dec = os.path.join(work, "decoyonly")
os.makedirs(dec)
open(os.path.join(dec, "x"), "wb").write(os.urandom(len(CONTENT["experts-L00.safetensors"])))
r = fetch("import-local", "--data-dir", data, "--target", "t", "--dest", d5, "--scan", dec)
check("import-local: a file of the right size but other content is hashed and rejected, not placed",
      r.returncode == 3 and not os.path.exists(os.path.join(d5, "experts-L00.safetensors")), r.stdout)
os.chmod(unreadable, 0o644)

# ---- 3b caps, link re-check ------------------------------------------------------------------------------------------
import importlib.util
sp = importlib.util.spec_from_file_location("blf", FETCH)
blf = importlib.util.module_from_spec(sp)
sp.loader.exec_module(blf)
ns = type("A", (), {"max_file_bytes": None})()
check("file cap: known size wins; unknown weight shard 64 GiB; unknown other file 1 GiB; the flag overrides",
      blf.file_cap("x.bin", 5, ns) == 5 and blf.file_cap("experts-L00.safetensors", None, ns) == 64 << 30
      and blf.file_cap("config.json", None, ns) == 1 << 30 and blf.file_cap("a.safetensors", None, type("A", (), {"max_file_bytes": 99})()) == 99)
nosz2 = os.path.join(work, "data-cap")
shutil.copytree(data, nosz2)
os.remove(os.path.join(nosz2, "t.sha256.sizes"))
with fakeserver.Server(files_for("m1"), cert, key) as sc:
    write_mirrors([("m1", sc.base + "/m1/{rev}/{path}")])
    shutil.copy(os.path.join(data, "mirrors.json"), os.path.join(nosz2, "mirrors.json"))
    dd = os.path.join(work, "dl-cap")
    r = fetch("download", "--data-dir", nosz2, "--target", "t", "--test-allow-insecure", "--backoff", "0", "--retries", "2", "--dest", dd, "--max-file-bytes", "100000")
    check("download without a sizes list: a file bigger than the cap is refused and not kept (big shards named, others ok)",
          r.returncode == 1 and "cap" in r.stderr and not os.path.exists(os.path.join(dd, "experts-L00.safetensors")) and no_part(dd), r.stderr)
    dd = os.path.join(work, "dl-cap2")
    r = fetch("download", "--data-dir", nosz2, "--target", "t", "--test-allow-insecure", "--backoff", "0", "--dest", dd)
    check("download without a sizes list and with the default caps: real files still come through", r.returncode == 0 and tree_ok(dd), r.stderr)
src_f = os.path.join(work, "linksrc")
open(src_f, "wb").write(b"abc" * 100)
dst_f = os.path.join(work, "linkdst")
try:
    blf.place(src_f, dst_f, hashlib.sha256(b"different").hexdigest(), "link")
    check("link mode: the file at the final path is hashed after the link; a mismatch fails and removes it", False)
except blf.FetchError:
    check("link mode: the file at the final path is hashed after the link; a mismatch fails and removes it", not os.path.exists(dst_f))
check("link mode: a matching file is linked", blf.place(src_f, dst_f, hashlib.sha256(b"abc" * 100).hexdigest(), "link") == "linked")

# ---- 4 make-sizes -------------------------------------------------------------------------------------------------
good = os.path.join(work, "goodcopy")
for n, b in CONTENT.items():
    os.makedirs(os.path.dirname(os.path.join(good, n)), exist_ok=True)
    open(os.path.join(good, n), "wb").write(b)
out = os.path.join(work, "made.sizes")
r = fetch("make-sizes", "--manifest", man, "--dir", good, "--out", out)
check("make-sizes: writes the same sizes list from a verified copy", r.returncode == 0 and open(out).read() == open(sizes_f).read(), r.stderr)
open(os.path.join(good, "config.json"), "ab").write(b"x")
r = fetch("make-sizes", "--manifest", man, "--dir", good, "--out", os.path.join(work, "bad.sizes"))
check("make-sizes: refuses a copy that does not match its sha256", r.returncode == 1 and not os.path.exists(os.path.join(work, "bad.sizes")), r.stderr)

# ---- 4b comments and '# blob <git-sha1> <path>' entries (qwen38 manifests) ------------------------------------------
def git_blob_oid(b):
    return hashlib.sha1(("blob %d\0" % len(b)).encode("ascii") + b).hexdigest()


BLOB_CONTENT = {
    "model.safetensors": os.urandom(4096),
    "config.json": b'{"architectures": ["DFlash2DraftModel"], "hidden_size": 2560}\n',
    "README.md": b"# DFlash2 drafter\nApache-2.0\n",
}
bdata = os.path.join(work, "bdata")
os.makedirs(bdata)
bman = os.path.join(bdata, "draft.sha256")
open(bman, "w").write(
    "# header comment\n"
    "%s  model.safetensors\n"
    "# --- non-LFS files ---\n"
    "# blob %s config.json\n"
    "# blob %s README.md\n"
    % (sha(BLOB_CONTENT["model.safetensors"]), git_blob_oid(BLOB_CONTENT["config.json"]),
       git_blob_oid(BLOB_CONTENT["README.md"]))
)
bsizes = os.path.join(bdata, "draft.sha256.sizes")
open(bsizes, "w").write("".join("%d  %s\n" % (len(b), n) for n, b in sorted(BLOB_CONTENT.items())))
with fakeserver.Server({}, cert, key) as bs1, fakeserver.Server({}, cert, key) as bs2:
    bs1.files = {"/d1/r1/" + n: b for n, b in BLOB_CONTENT.items()}
    bs2.files = {"/d2/r1/" + n: b for n, b in BLOB_CONTENT.items()}
    json.dump({"schema_version": 1, "targets": {"d": {"manifest": "draft.sha256", "sums_file": None, "mirrors": [
        {"name": "m1", "url_template": bs1.base + "/d1/{rev}/{path}", "rev": "r1", "auth_env": None},
        {"name": "m2", "url_template": bs2.base + "/d2/{rev}/{path}", "rev": "r1", "auth_env": None},
    ]}}}, open(os.path.join(bdata, "mirrors.json"), "w"))
    bdst = os.path.join(work, "blob-dl")
    r = fetch("download", "--data-dir", bdata, "--target", "d", "--test-allow-insecure", "--backoff", "0", "--dest", bdst)
    check("manifest with # comments and # blob git-sha1: downloads and verifies all files, exit 0",
          r.returncode == 0 and all(open(os.path.join(bdst, n), "rb").read() == b for n, b in BLOB_CONTENT.items())
          and not os.path.exists(os.path.join(bdst, "SHA256SUMS")), r.stderr)
    bs1.files["/d1/r1/config.json"] = b'{"tampered": true}' + b" " * (len(BLOB_CONTENT["config.json"]) - 18)
    bdst2 = os.path.join(work, "blob-fb")
    r = fetch("download", "--data-dir", bdata, "--target", "d", "--test-allow-insecure", "--backoff", "0", "--dest", bdst2)
    check("git-blob sha1 mismatch on mirror 1 falls back to mirror 2 and names mismatch",
          r.returncode == 0 and "git-blob sha1 mismatch" in r.stderr
          and open(os.path.join(bdst2, "config.json"), "rb").read() == BLOB_CONTENT["config.json"], r.stderr)
    bimp_src = os.path.join(work, "blob-src")
    os.makedirs(bimp_src)
    for idx_b, (n, b) in enumerate(BLOB_CONTENT.items()):
        open(os.path.join(bimp_src, "f%d.dat" % idx_b), "wb").write(b)
    bimp_dst = os.path.join(work, "blob-imp")
    r = fetch("import-local", "--data-dir", bdata, "--target", "d", "--dest", bimp_dst, "--scan", bimp_src, "--mode", "copy")
    check("import-local with mixed sha256 and # blob git-sha1: imports all files, exit 0",
          r.returncode == 0 and all(open(os.path.join(bimp_dst, n), "rb").read() == b for n, b in BLOB_CONTENT.items()),
          r.stdout + r.stderr)
    bm_out = os.path.join(work, "blob-made.sizes")
    r = fetch("make-sizes", "--manifest", bman, "--dir", bdst, "--out", bm_out)
    check("make-sizes with mixed sha256 and # blob git-sha1: exit 0 and covers every file",
          r.returncode == 0 and set(blf.load_sizes(bm_out)) == set(BLOB_CONTENT), r.stderr)

# ---- 5 the shipped data -------------------------------------------------------------------------------------------
mj = json.load(open(os.path.join(REPO, "scripts", "data", "mirrors.json")))
check("shipped mirrors.json: covers int4, int8, both drafters, and qwen38-model",
      {"qwen4-35b-a3b-bline-int4", "qwen4-35b-a3b-bline-int8", "qwen4-35b-a3b-dflash2",
       "qwen38-drafter", "qwen38-model"} <= set(mj["targets"]))
check("shipped mirrors.json: every target's manifest exists, every URL is https, tokens only by env name",
      all(os.path.isfile(os.path.join(REPO, "scripts", "data", t["manifest"])) and all(m["url_template"].startswith("https://") and "{rev}" in m["url_template"] and "{path}" in m["url_template"]
                                                                                       for m in t["mirrors"]) for t in mj["targets"].values()))
inst = open(os.path.join(REPO, "scripts", "install.sh")).read() + open(os.path.join(REPO, "scripts", "install-ds41.sh")).read()   # the DeepSeek targets are pinned in install-ds41.sh
def placeholder(t):   # a target whose manifest is still the "# PLACEHOLDER" (the DeepSeek quant before it is published): its revision is not pinned yet
    return open(os.path.join(REPO, "scripts", "data", t["manifest"])).read().startswith("# PLACEHOLDER")
revs = {t["mirrors"][0]["rev"] for t in mj["targets"].values() if not placeholder(t)}
check("shipped mirrors.json: the revisions are the ones install.sh pins", all(r in inst for r in revs), revs)
for tid in mj["targets"]:
    mpath = os.path.join(REPO, "scripts", "data", mj["targets"][tid]["manifest"])
    sz = mpath + ".sizes"
    check("shipped sizes list exists for %s" % tid, os.path.isfile(sz), sz)
    if os.path.isfile(sz):
        listed = set(blf.load_sizes(sz))
        wanted = {rel for _, rel in blf.load_manifest(mpath)}
        check("shipped sizes list for %s covers every file of the checksum list" % tid, listed == wanted,
              "diff: %s" % (listed ^ wanted))

n_ok, n = sum(results), len(results)
print("\n%d passed, %d failed" % (n_ok, n - n_ok))
sys.exit(0 if n_ok == n else 1)
