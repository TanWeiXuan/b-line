#!/usr/bin/env python3
"""c220 pilot: DeepSeek-V4.1-Flash-1017 routed experts (MXFP4 in I8 + E8M0) -> our int4 g128 GPTQ-style safetensors.

CPU only, numpy only (no torch: the venv's torch is an XPU build, we never import it). Streams one expert at a time
with pread; per-tensor sha256 into a manifest. Mirrors the Xenithium bake rule for `rtn`:
  s = a/8 if a>=b else -b/8 (a=-min(0,wmin), b=max(0,wmax)), fp16-rounded; q = clip(rne(w/s),-8,7); stored q+8;
  qweight I32 [K/8, N] (nibble k%8 of word k/8), qzeros I32 [K/128, N/8] = 0x77777777, scales F16 [K/128, N].
Two modes:
  err   : weight-only relative error of several formats on a few experts (no output written)
  conv  : convert whole layers to an output dir (experts-LNN.safetensors + SHA256SUMS)
Usage (octo):  nice -n 19 taskset -c 49-63,113-127 python3 ds41_pilot.py err
               nice -n 19 taskset -c 49-63,113-127 python3 ds41_pilot.py conv --layers 0,20 --out DIR --procs 12
"""
import sys, os, json, struct, hashlib, argparse, time
import numpy as np

SRC = os.path.expanduser('~/models-deepseek/src-1017')
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
H = 5120
I = 2304
NE = 384
G = 128

_idx = None
_hdr = {}


def index():
    global _idx
    if _idx is None:
        _idx = json.load(open(f'{SRC}/model.safetensors.index.json'))['weight_map']
    return _idx


def shard_header(fn):
    if fn not in _hdr:
        with open(f'{SRC}/{fn}', 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            h = json.loads(f.read(n))
        h.pop('__metadata__', None)
        _hdr[fn] = (8 + n, h)
    return _hdr[fn]


def read_tensor(name):
    fn = index()[name]
    base, h = shard_header(fn)
    t = h[name]
    a, b = t['data_offsets']
    fd = os.open(f'{SRC}/{fn}', os.O_RDONLY)
    try:
        buf = os.pread(fd, b - a, base + a)
    finally:
        os.close(fd)
    return np.frombuffer(buf, np.uint8), t['shape']


def mxfp4_dequant(wname):
    """[N, K/2] int8 + [N, K/32] e8m0 -> float32 [N, K] (low nibble = even index)"""
    w, ws = read_tensor(wname + '.weight')
    s, ss = read_tensor(wname + '.scale')
    n, kh = ws
    w = w.reshape(n, kh)
    lo = E2M1[w & 15]
    hi = E2M1[w >> 4]
    out = np.empty((n, kh * 2), np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    sc = np.exp2(s.reshape(n, kh * 2 // 32).astype(np.float32) - 127.0)
    return (out.reshape(n, -1, 32) * sc[:, :, None]).reshape(n, kh * 2)


def rtn_sym(w, grp, bits):
    """our bake rule generalised: codes in [-2^(b-1), 2^(b-1)-1], s = a/qmax or -b/qmax (fp16). returns q int8 [N,K], s fp16 [N,K/grp]"""
    n, k = w.shape
    qmax = 1 << (bits - 1)
    x = w.reshape(n, k // grp, grp)
    wmin = np.minimum(x.min(axis=2), 0.0)
    wmax = np.maximum(x.max(axis=2), 0.0)
    a, b = -wmin, wmax
    s = np.where(a >= b, a / qmax, -b / qmax).astype(np.float16)
    s = np.where(s == 0, np.float16(5.9604645e-8), s)
    sf = s.astype(np.float32)
    q = np.clip(np.rint(x / sf[:, :, None]), -qmax, qmax - 1).astype(np.int8)
    return q.reshape(n, k), s


def deq(q, s, grp):
    n, k = q.shape
    return (q.reshape(n, k // grp, grp).astype(np.float32) * s.astype(np.float32)[:, :, None]).reshape(n, k)


def relerr(w, wh):
    return float(np.sqrt(((w - wh) ** 2).sum() / (w ** 2).sum()))


def gptq_pack(q, ):
    """q int8 [N,K] codes -4..: stored (q+8); returns uint32 [K/8, N]"""
    n, k = q.shape
    u = (q.astype(np.int16) + 8).astype(np.uint32).reshape(n, k // 8, 8)  # [N, K/8, 8]
    sh = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    words = (u << sh).sum(axis=2, dtype=np.uint32)  # [N, K/8]
    return np.ascontiguousarray(words.T)  # [K/8, N]


def gptq_unpack(qw, n, k):
    r = qw.T  # [N, K/8]
    out = np.empty((n, k // 8, 8), np.int8)
    for i in range(8):
        out[:, :, i] = ((r >> np.uint32(4 * i)) & 15).astype(np.int16).astype(np.int8) - 8
    return out.reshape(n, k)


def proj_tensors(base, w):
    """w float32 [N,K] -> three (name, dtype, shape, bytes) in our order"""
    n, k = w.shape
    q, s = rtn_sym(w, G, 4)
    qw = gptq_pack(q)
    qz = np.full((k // G, n // 8), 0x77777777, np.uint32)
    sc = np.ascontiguousarray(s.T)  # [K/G, N]
    # self-check: unpack == codes
    assert np.array_equal(gptq_unpack(qw, n, k), q)
    err = relerr(w, deq(q, s, G))
    return [(base + 'qweight', 'I32', [k // 8, n], qw.tobytes()),
            (base + 'qzeros', 'I32', [k // G, n // 8], qz.tobytes()),
            (base + 'scales', 'F16', [k // G, n], sc.tobytes())], err


def one_expert(args):
    layer, e = args
    out, errs = [], {}
    pre = f'layers.{layer}.ffn.experts.{e}.'
    for tag, wn in (('gate_proj', 'w1'), ('up_proj', 'w3'), ('down_proj', 'w2')):
        w = mxfp4_dequant(pre + wn)
        t, err = proj_tensors(f'model.language_model.layers.{layer}.mlp.experts.{e}.{tag}.', w)
        out += t
        errs[tag] = err
    return e, out, errs


def mode_err(a):
    rows = []
    for layer, e in ((0, 0), (0, 191), (20, 7), (39, 300)):
        for wn in ('w1', 'w2', 'w3'):
            w = mxfp4_dequant(f'layers.{layer}.ffn.experts.{e}.{wn}')
            r = {'layer': layer, 'expert': e, 'mat': wn}
            for bits, grp in ((4, 128), (4, 64), (4, 32), (3, 128), (3, 64), (3, 32), (2, 64), (2, 32), (2, 16)):
                q, s = rtn_sym(w, grp, bits)
                r[f'int{bits}g{grp}'] = relerr(w, deq(q, s, grp))
            rows.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    keys = [k for k in rows[0] if k.startswith('int')]
    print('MEAN', json.dumps({k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}))


def write_st(path, tensors, meta):
    hdr, off = {'__metadata__': meta}, 0
    for n, dt, sh, b in tensors:
        hdr[n] = {'dtype': dt, 'shape': sh, 'data_offsets': [off, off + len(b)]}
        off += len(b)
    hj = json.dumps(hdr, separators=(',', ':')).encode()
    hj += b' ' * ((8 - len(hj) % 8) % 8)
    sums = {}
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hj)))
        f.write(hj)
        for n, dt, sh, b in tensors:
            f.write(b)
            sums[n] = hashlib.sha256(b).hexdigest()
    return sums


def mode_conv(a):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(a.out, exist_ok=True)
    manifest = {}
    for layer in [int(x) for x in a.layers.split(',')]:
        t0 = time.time()
        res = {}
        with ProcessPoolExecutor(a.procs) as ex:
            for e, t, errs in ex.map(one_expert, [(layer, e) for e in range(NE)], chunksize=4):
                res[e] = (t, errs)
        tensors = [x for e in range(NE) for x in res[e][0]]
        fn = f'experts-L{layer:02d}.safetensors'
        sums = write_st(f'{a.out}/{fn}', tensors, {'format': 'pt', 'xenithium_scheme': 'w4g128-sym-rtn',
                                                   'source': 'DeepSeek-V4.1-Flash-1017 mxfp4 (c220 pilot)'})
        em = np.mean([v for e in range(NE) for v in res[e][1].values()])
        manifest[fn] = {'tensors': len(tensors), 'sha256_by_tensor': sums, 'mean_rel_err_vs_source': round(float(em), 5)}
        sz = os.path.getsize(f'{a.out}/{fn}')
        print(f'layer {layer}: {len(tensors)} tensors, {sz/2**30:.2f} GiB, mean rel err {em:.4f}, {time.time()-t0:.0f} s', flush=True)
        # file-level sum, streamed
        h = hashlib.sha256()
        with open(f'{a.out}/{fn}', 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                h.update(chunk)
        manifest[fn]['file_sha256'] = h.hexdigest()
    json.dump(manifest, open(f'{a.out}/manifest.json', 'w'))
    with open(f'{a.out}/SHA256SUMS', 'w') as f:
        for fn, m in manifest.items():
            f.write(f"{m['file_sha256']}  {fn}\n")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['err', 'conv'])
    ap.add_argument('--layers', default='0')
    ap.add_argument('--out', default=os.path.expanduser('~/models-ds41-pilot/w4g128'))
    ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args()
    {'err': mode_err, 'conv': mode_conv}[a.mode](a)
