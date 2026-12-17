#!/usr/bin/env python3
"""Golden file for the ds41 loader gate (tests/host/ds41_loader.cpp). Host only, numpy only; never opens a GPU.

  loader_golden_gen.py --out tests/data/ds41/loader_golden.tsv DIR [DIR ...]   (converter output dirs, e.g. m1 m2)

Every line is TAB separated. The dequantised values are computed by the CONVERTER's code (tools/ds41/dequant.py, convert.py) from the
SOURCE shards (trunk) or from the converter's written file (experts), not by the loader:
  trunk32  tensor  numel  sha256(float32 LE of exact fp8 x e8m0 dequant of the SOURCE)   first4 float bits (hex)
  trunkraw tensor  nbytes sha256(SOURCE bytes)                                           (tensors copied verbatim)
  expert   layer   expert proj n k  sha256(float32 LE of w[n][k] from qweight/qzeros/scales via convert.gptq_unpack + int_deq)   first4
  top      tensor  nbytes sha256(SOURCE bytes)
Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek weights / formats MIT.
"""
import argparse, hashlib, os, sys

import numpy as np

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools', 'ds41')
sys.path.insert(0, os.path.abspath(TOOLS))
import convert as cv   # noqa: E402
import dequant as dq   # noqa: E402


def first4(a):
    return ','.join('%08x' % int(x) for x in np.ascontiguousarray(a, np.float32).reshape(-1)[:4].view(np.uint32))


def read_tensor(path, hdr, name):
    base, h = hdr
    t = h[name]
    a, b = t['data_offsets']
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.pread(fd, b - a, base + a), t
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--src', default=cv.SRC_DEFAULT)
    ap.add_argument('--experts', default='0,1,127,200,383', help='expert ids to check per layer (and 5 random more are NOT added)')
    a = ap.parse_args()
    src = cv.Src(a.src)
    eids = [int(x) for x in a.experts.split(',')]
    lines = []
    for d in a.dirs:
        for fn in sorted(os.listdir(d)):
            p = f'{d}/{fn}'
            if fn.startswith('trunk-L'):
                L = int(fn[len('trunk-L'):-len('.safetensors')])
                pre = f'layers.{L}.'
                for name, kind, ins in cv.trunk_plan(src, pre):
                    if kind == 'copy':
                        b = src.read(name)[0].tobytes()
                        lines.append(('trunkraw', name, str(len(b)), hashlib.sha256(b).hexdigest(), ''))
                    else:
                        w, _, sh = src.read(ins[0])
                        s, _, ss = src.read(ins[1])
                        f = np.ascontiguousarray(dq.fp8_block_dequant(w.reshape(sh), s.reshape(ss)), np.float32)
                        lines.append(('trunk32', name, str(f.size), hashlib.sha256(f.tobytes()).hexdigest(), first4(f)))
            elif fn.startswith('experts-L'):
                L = int(fn[len('experts-L'):-len('.safetensors')])
                hdr = cv.read_header(p)
                for e in eids:
                    for tag in ('gate_proj', 'up_proj', 'down_proj'):
                        base = f'model.language_model.layers.{L}.mlp.experts.{e}.{tag}.'
                        qb, qt = read_tensor(p, hdr, base + 'qweight')
                        sb, st = read_tensor(p, hdr, base + 'scales')
                        k8, n = qt['shape']
                        k = k8 * 8
                        qw = np.frombuffer(qb, np.uint32).reshape(k8, n)
                        sc = np.frombuffer(sb, np.float16).reshape(k // 128, n)
                        wh = np.ascontiguousarray(cv.int_deq(cv.gptq_unpack(qw, n, k), np.ascontiguousarray(sc.T), 128), np.float32)
                        assert wh.shape == (n, k)
                        lines.append(('expert', str(L), str(e), tag, str(n), str(k), hashlib.sha256(wh.tobytes()).hexdigest(), first4(wh)))
            elif fn == 'top.safetensors':
                hdr = cv.read_header(p)
                for name in sorted(hdr[1]):
                    b = src.read(name)[0].tobytes()
                    lines.append(('top', name, str(len(b)), hashlib.sha256(b).hexdigest(), ''))
    with open(a.out, 'w') as f:
        for l in lines:
            f.write('\t'.join(l) + '\n')
    print(f'{len(lines)} lines -> {a.out}')


if __name__ == '__main__':
    main()
