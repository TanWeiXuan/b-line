#!/usr/bin/env python3
"""Regenerate tests/ds41_conv/testdata (the committed converter fixture, ~0.5 MB): a tiny two-layer DeepSeek-like source (tools/ds41/tests/helpers.make_source),
a tiny GGUF with the Engram arrays, and synth_expected.json = sha256 of every converter output file. Run only when the converter output format changes on
purpose:   python tests/ds41_conv/make_testdata.py [--check]   (host only, no GPU, no torch)."""
import hashlib, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "tools", "ds41"), os.path.join(ROOT, "tools", "ds41", "tests")]
import helpers as h  # noqa: E402
import convert as cv  # noqa: E402

DATA = os.path.join(HERE, "testdata")
ARGS = ["--layers", "0,1", "--engram-dir", "/nonexistent", "--procs", "2", "--top", "embed,norm"]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def convert(src, gguf, out):
    cv.main(["--src", src, "--out", out, "--gguf", gguf, *ARGS])
    return {fn: sha(os.path.join(out, fn)) for fn in sorted(os.listdir(out)) if fn.endswith((".safetensors", ".json")) and fn not in ("manifest.json",)}


if __name__ == "__main__":
    if "--check" not in sys.argv:
        shutil.rmtree(DATA, ignore_errors=True)
        os.makedirs(DATA)
        h.make_source(os.path.join(DATA, "src"))
        h.make_gguf(os.path.join(DATA, "t.gguf"))
    with tempfile.TemporaryDirectory() as d:
        got = convert(os.path.join(DATA, "src"), os.path.join(DATA, "t.gguf"), os.path.join(d, "out"))
    if "--check" in sys.argv:
        with open(os.path.join(DATA, "synth_expected.json")) as f:
            want = json.load(f)["outputs"]
        print("OK" if got == want else "MISMATCH")
        sys.exit(got != want)
    with open(os.path.join(DATA, "synth_expected.json"), "w") as f:
        json.dump({"note": "sha256 of converter outputs for tests/ds41_conv/testdata/{src,t.gguf} with layers 0,1, --top embed,norm (manifest.json excluded: it holds a timestamp)", "outputs": got}, f, indent=1)
    print("wrote", DATA)
