# Dumps the four fake-quant before/after pairs of the pL golden (layer 2) as raw float32 for fq_golden_check.cpp.
# usage: python -I fq_extract.py GOLDEN_DIR OUT_DIR
import sys
from safetensors import safe_open
G, O = sys.argv[1], sys.argv[2]
f = safe_open(G + "/fq1/pL/prefill.safetensors", "pt")
pairs = {"fp8kv": ("layers.2.attn/fakequant_fp8", ""), "fp8o": ("layers.2.attn/fakequant_fp8", "#1"),
         "fp4c": ("layers.2.attn/fakequant_fp4_b16", ""), "fp4i": ("layers.2.attn.indexer/fakequant_fp4_b32", "#1")}
for n, (b, s) in pairs.items():
    i = f.get_tensor(b + ".in" + s).float().contiguous(); o = f.get_tensor(b + ".out" + s).float().contiguous()
    if n in ("fp8o", "fp4i"): i, o = i[:, :300], o[:, :300]
    i.numpy().tofile(f"{O}/{n}.in"); o.numpy().tofile(f"{O}/{n}.out")
