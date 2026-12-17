#!/usr/bin/env python3
"""Check the fine-tap map (fine_taps.tsv, mirrored in tools/ds41_m2/m2_judge.hpp) against the golden files. Host only, stdlib only (reads the safetensors
header, never the data). For every golden file and layer it lists which fine taps have their golden tensor and whether the shapes fit the sizes the
forward emits (R tokens; G finished compressor groups; W keys). Exit 1 when a prefill file lacks a golden tensor or a shape does not fit.
usage: fine_taps_check.py [DATA_DIR] [--layers 0,2] [--files fq1/p0/prefill,...]
DATA_DIR defaults to ~/octoserver-tests/xenithium-upgrades/xen-ds41-data/golden. Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 MIT."""
import glob, json, os, struct, sys

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

def numel(h, k):
    n = 1
    for d in h[k]["shape"]:
        n *= d
    return n

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
    root = args[0] if args else os.path.expanduser("~/octoserver-tests/xenithium-upgrades/xen-ds41-data/golden")
    layers = [int(x) for x in opt("--layers", "0,2").split(",")]
    files = sorted(glob.glob(os.path.join(root, "fq*", "p*", "*.safetensors")))
    want = opt("--files", None)
    if want:
        files = [f for f in files if any(f.endswith(w + ".safetensors") for w in want.split(","))]
    bad = 0
    for path in files:
        rel = os.path.relpath(path, root)[: -len(".safetensors")]
        h = header(path)
        R = numel(h, "embed/ids")
        prefill = R > 1
        for L in layers:
            p = "layers.%d" % L
            g = lambda s: p + s
            comp = g(".attn.compressor.norm/out") in h or g(".attn.compressor.wkv/out") in h
            idx = g(".attn.indexer/out") in h
            # (suffix, required, expected numel of the golden tensor or None)
            G = numel(h, g(".attn.compressor.norm/out")) // 512 if g(".attn.compressor.norm/out") in h else 0
            W = h[g(".attn.indexer/topk.in")]["shape"][-1] if idx else 0
            rows = [(".attn.wq_a/out", True, R * 1280), (".attn.q_norm/out", True, R * 1280), (".attn.wq_b/out", True, R * 32768), (".attn/sparse_attn.q", True, R * 32768),
                    (".attn/rope.out", True, R * 64 * 64), (".attn.wkv/out", True, R * 512), (".attn/fakequant_fp8.out#1", True, R * 32768), (".attn/rope_inv.out", True, R * 64 * 64),
                    (".attn/einsum_wo_a", True, R * 8192), (".ffn.gate/router_logits", True, R * 384), (".ffn.gate/topk.in", True, R * 384), (".ffn.gate/out.1", True, R * 6),
                    (".ffn.gate/out.0", True, R * 6), (".ffn.shared_experts/out", True, R * 5120), (".ffn/out", True, R * 5120)]
            if prefill:
                rows += [(".attn/sparse_attn.kv", True, None), (".attn/rope.out#1", True, R * 64)]
            if comp:
                rows += [(".attn.compressor.wkv/out", True, R * 512), (".attn.compressor.wgate/out", True, R * 512)]
                if G:
                    rows += [(".attn.compressor.norm/out", True, G * 512), (".attn/fakequant_fp4_b16.out", True, G * 512), (".attn/rope.out#2", True, G * 64),
                             (".attn.indexer/fakequant_fp4_b32.out", True, G * 128)]
            if idx:
                rows += [(".attn.indexer.wq_b/out", True, R * 4096), (".attn.indexer.weights_proj/out", True, R * 32), (".attn.indexer/fakequant_fp4_b32.out#1", True, R * 4096),
                         (".attn.indexer/topk.in", True, R * W), (".attn.indexer/out", True, None)]
            miss, wrong = [], []
            for suf, req, n in rows:
                if g(suf) not in h:
                    miss.append(suf)
                elif n is not None and numel(h, g(suf)) != n:
                    wrong.append("%s has %d, forward emits %d" % (suf, numel(h, g(suf)), n))
            # offset sanity of the indexer ids: every valid golden id minus offset lies in [0, W)
            if idx and g(".attn/sparse_attn.kv") in h:
                off = h[g(".attn/sparse_attn.kv")]["shape"][1] - W
                if off < 0:
                    wrong.append("indexer offset negative (%d)" % off)
            routed = {k for k in h if k.startswith(g(".ffn.experts.")) and k.endswith("/out") and ".w" not in k}
            note = "routed sum %s" % ("derivable (%d experts)" % len(routed) if len(routed) >= 6 else "n/a (%d experts kept)" % len(routed))
            ok = not wrong and (not miss or not prefill)
            bad += not ok
            print("%-4s %-22s L%d R=%-5d %2d/%2d golden tensors%s%s; %s" % ("ok" if ok else "BAD", rel, L, R, len(rows) - len(miss), len(rows),
                  (" missing: " + " ".join(miss)) if miss else "", (" WRONG: " + "; ".join(wrong)) if wrong else "", note))
    print("fine_taps_check: %d BAD" % bad)
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
