#!/usr/bin/env python3
"""c676: IQ dir top.safetensors has head.weight.q8_0 (ggml Q8_0 blocks); the engine's upload_top wants head.weight (bf16).
Write OUT/top.safetensors with norm.weight, embed.weight (verbatim) and head.weight = bf16(Q8_0 dequant)."""
import json, struct, sys, numpy as np
src, out = sys.argv[1], sys.argv[2]
f = open(src, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
def raw(name):
    t = h[name]; a, b = t['data_offsets']; f.seek(base + a); return f.read(b - a), t
nb, tn = raw('norm.weight'); eb, te = raw('embed.weight'); hb, th = raw('head.weight.q8_0')
rows, bpr = th['shape']; assert bpr % 34 == 0
q = np.frombuffer(hb, np.uint8).reshape(rows, bpr // 34, 34)
d = np.ascontiguousarray(q[:, :, :2]).view(np.float16).astype(np.float32).reshape(rows, -1, 1)
w = q[:, :, 2:].view(np.int8).astype(np.float32) * d
w = np.ascontiguousarray(w.reshape(rows, -1))
u = w.view(np.uint32); u = (u + 0x7fff + ((u >> 16) & 1)) >> 16   # round to nearest even
bf = u.astype(np.uint16).tobytes()
ents = [('norm.weight', 'BF16', tn['shape'], nb), ('embed.weight', 'BF16', te['shape'], eb), ('head.weight', 'BF16', [rows, w.shape[1]], bf)]
hdr = {'__metadata__': {'format': 'pt', 'c676': 'head dequantized from Q8_0 to bf16'}}; off = 0
for k, dt, sh, b in ents: hdr[k] = {'dtype': dt, 'shape': sh, 'data_offsets': [off, off + len(b)]}; off += len(b)
hj = json.dumps(hdr, separators=(',', ':')).encode(); hj += b' ' * ((8 - len(hj) % 8) % 8)
with open(out, 'wb') as o:
    o.write(struct.pack('<Q', len(hj))); o.write(hj)
    for k, dt, sh, b in ents: o.write(b)
print('wrote', out, [(k, s) for k, _, s, _ in ents])
