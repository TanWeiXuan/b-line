#!/usr/bin/env python3
"""ds41 overlay converter (ds-14): the full-xf4 conversion of the OFFICIAL DeepSeek-V4.1-Flash-1017 checkpoint, except that the
edited attention-output tensors (layers.L.attn.wo_b.weight, default L = 11-28) are taken from the production GSQ pack.

convert.py is imported unchanged; every flag of convert.py works as before (run it exactly like the full-xf4 conversion:
--experts-format xf4 --layers 0-39 --mtp 0,1,2 --top embed,norm,head --max-gb 400). Only convert.convert_trunk is swapped for a
version that writes the overlay tensors from the pack: blk.L.attn_output_b.weight (ggml Q8_0) -> exact f32 -> bf16 (the converter's
own round-to-nearest-even, dequant.f32_to_bf16_bits).  Experts stay a byte copy of the official shards.

Extra flags: --overlay-gguf PATH (default: the pack), --overlay-from pack|patch (patch = Q5_K, NOT implemented: refuses),
--overlay-layers 11-28, --overlay-sha-out FILE (default <out>/overlay.sha256.json).
Writes overlay.sha256.json, and adds an "overlay" block to manifest.json and config.json["xenithium"]["overlay"].
Host only, numpy only.  Nothing is written outside --out.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as cv  # noqa: E402
import dequant as dq  # noqa: E402
import gguf_small  # noqa: E402

PATCH_DEFAULT = os.path.expanduser('~/models-deepseek/huihui-patch/Strata-deepseek-v4.1-flash-IST-DAS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS.gguf')
GGML_Q8_0 = 8
Q8_BLOCK, Q8_BYTES = 32, 34

STATE = {'layers': [], 'gguf': None, 'from': 'pack', 'records': {}}


def q8_0_dequant(buf, n_elems):
    """ggml Q8_0 (blocks of 32: f16 scale + 32 int8) -> float32; the product is exact in f32."""
    nb = n_elems // Q8_BLOCK
    assert len(buf) == nb * Q8_BYTES and n_elems % Q8_BLOCK == 0, (len(buf), n_elems)
    b = np.frombuffer(buf, np.uint8).reshape(nb, Q8_BYTES)
    d = np.ascontiguousarray(b[:, :2]).view(np.float16).astype(np.float32).reshape(nb, 1)
    q = np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)


def read_overlay_bf16(gg, gname, shape):
    """-> bf16 bits (uint16, flat C order) of the pack tensor; asserts ggml type Q8_0 and the official shape."""
    ty, ne, off = gg.tensors[gname]
    if ty != GGML_Q8_0:
        raise SystemExit(f'{gname}: ggml type {ty}, expected Q8_0 (8)')
    if tuple(reversed(ne)) != tuple(shape):
        raise SystemExit(f'{gname}: shape {tuple(reversed(ne))} != official {tuple(shape)}')
    n = 1
    for d in shape:
        n *= d
    size = n // Q8_BLOCK * Q8_BYTES
    fd = os.open(gg.path, os.O_RDONLY)
    try:
        buf = os.pread(fd, size, off)
    finally:
        os.close(fd)
    assert len(buf) == size, gname
    return dq.f32_to_bf16_bits(q8_0_dequant(buf, n)), {'gguf_tensor': gname, 'ggml_type': 'Q8_0', 'gguf_offset': off}


def convert_trunk_overlay(src, src_prefix, fname, outdir, log):
    """cv.convert_trunk, plus: layers.L.attn.wo_b.weight of the overlay layers comes from the pack."""
    plan = cv.trunk_plan(src, src_prefix)
    specs = cv.trunk_specs(src, plan)
    errs = {}
    over = set()
    if src_prefix.startswith('layers.'):
        L = int(src_prefix.split('.')[1])
        if L in STATE['layers']:
            over = {f'layers.{L}.attn.wo_b.weight'}
            if not any(p[0] in over for p in plan):
                raise SystemExit(f'{fname}: overlay tensor {sorted(over)} not in the trunk plan')

    def gen():
        for out, kind, ins in plan:
            if out in over:
                _, _, sh = src.read(ins[0])
                L_ = int(out.split('.')[1])
                bits, rec = read_overlay_bf16(STATE['gg'], f'blk.{L_}.attn_output_b.weight', sh)
                b = bits.tobytes()
                rec.update({'file': fname, 'shape': list(sh), 'overlay_from': STATE['from'], 'sha256': hashlib.sha256(b).hexdigest()})
                STATE['records'][out] = rec
                yield b
            elif kind == 'copy':
                yield src.read(ins[0])[0].tobytes()
            else:
                w, _, sh = src.read(ins[0])
                s, _, ss = src.read(ins[1])
                f = dq.fp8_block_dequant(w.reshape(sh), s.reshape(ss))
                b = dq.f32_to_bf16_bits(f)
                errs[out] = dq.relerr(f, dq.bf16_bits_to_f32(b))
                yield b.tobytes()
    t0 = time.time()
    sums, fsha, nbytes = cv.write_st_stream(f'{outdir}/{fname}', specs, {'format': 'pt', 'xenithium_scheme': cv.SCHEME_TRUNK}, gen())
    worst = max(errs.values()) if errs else 0.0
    log(f'{fname}: {len(specs)} tensors, {nbytes/2**20:.1f} MiB, fp8->bf16 tensors {len(errs)}, overlay tensors {len(over)}, worst bf16 rel err {worst:.2e}, {time.time()-t0:.0f} s')
    st = {'fp8_to_bf16_tensors': len(errs), 'worst_bf16_rel_err': worst, 'overlay_tensors': sorted(over)}
    return {'bytes': nbytes, 'sha256': fsha, 'scheme': cv.SCHEME_TRUNK, 'source_shards': sorted({src.map[i] for _, _, ins in plan for i in ins}),
            'stats': st, 'tensors': {n: {'dtype': dt, 'shape': sh, 'sha256': sums[n]} for n, dt, sh, _ in specs}}


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--overlay-gguf')
    ap.add_argument('--overlay-from', choices=('pack', 'patch'), default='pack')
    ap.add_argument('--overlay-layers', default='11-28')
    ap.add_argument('--overlay-sha-out')
    ap.add_argument('-h', '--help', action='store_true')
    a, rest = ap.parse_known_args(argv)
    if a.help:
        print(__doc__)
        return
    if a.overlay_from == 'patch':
        raise SystemExit('--overlay-from patch (Q5_K) is not implemented; use the default pack source')
    cp = argparse.ArgumentParser(add_help=False)
    cp.add_argument('--out')
    cp.add_argument('--gguf', default=cv.GGUF_DEFAULT)
    cp.add_argument('--resume', action='store_true')
    c, _ = cp.parse_known_args(rest)
    if not c.out:
        raise SystemExit('--out is required')
    ogguf = a.overlay_gguf or c.gguf
    layers = cv.parse_layers(a.overlay_layers)
    STATE.update(layers=layers, gg=gguf_small.Gguf(ogguf), gguf=ogguf, **{'from': a.overlay_from})
    for L in layers:
        if f'blk.{L}.attn_output_b.weight' not in STATE['gg'].tensors:
            raise SystemExit(f'overlay GGUF has no blk.{L}.attn_output_b.weight')
    cv.convert_trunk = convert_trunk_overlay
    cv.main(rest)
    # --- post: overlay record (only when this run wrote the overlay tensors; --resume reuses recorded stats from .parts)
    recs = dict(STATE['records'])
    if c.resume and len(recs) < len(layers):
        for L in layers:
            fn = f'trunk-L{L:02d}.safetensors'
            nm = f'layers.{L}.attn.wo_b.weight'
            if nm not in recs:
                m = cv.jload(f'{c.out}/.parts/{fn}.json')
                recs[nm] = {'file': fn, 'sha256': m['tensors'][nm]['sha256'], 'note': 'resumed: source details not re-read'}
    if len(recs) != len(layers):
        raise SystemExit(f'overlay wrote {len(recs)} tensors, expected {len(layers)}')
    ov = {'source': 'pack', 'gguf': ogguf, 'conversion': 'ggml Q8_0 -> exact f32 -> bf16 (dequant.f32_to_bf16_bits, round-to-nearest-even)',
          'layers': layers, 'tensors': recs}
    sha_out = a.overlay_sha_out or f'{c.out}/overlay.sha256.json'
    cv.jdump(ov, sha_out, indent=1)
    man = cv.jload(f'{c.out}/manifest.json')
    man['overlay'] = {'source': ogguf, 'overlay_from': a.overlay_from, 'layers': layers, 'tensors': {n: r['sha256'] for n, r in recs.items()}}
    cv.jdump(man, f'{c.out}/manifest.json')
    cfg = cv.jload(f'{c.out}/config.json')
    cfg.setdefault('xenithium', {})['overlay'] = True
    cfg['xenithium']['converter'] = 'tools/ds41/convert_overlay.py'
    cv.jdump(cfg, f'{c.out}/config.json', indent=1)
    print(time.strftime('%H:%M:%S'), f'overlay: {len(recs)} wo_b tensors written from {os.path.basename(ogguf)}; record {sha_out}', flush=True)


if __name__ == '__main__':
    main()
