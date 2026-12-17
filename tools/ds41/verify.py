#!/usr/bin/env python3
"""Verify a ds41 converter output dir (host only): header audit, sha256 re-hash, round-trip dequant error vs the source,
exactness of trunk BF16, engram-small vs GGUF, and (optional) bit-exact comparison with the c220 pilot output.

  verify.py DIR [--src SRC] [--pilot DIR] [--per-layer 8] [--no-hash] [--report out.json]
Exit code 0 only if every check passes.
"""
import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as cv  # noqa: E402
import dequant as dq  # noqa: E402
import gguf_small  # noqa: E402

FIT_REL_ERR = 0.0705      # FIT.md: mean weight error of int4 g128 re-rounded from FP4
FIT_TOL = 1.01


def audit_headers(out, man):
    """shape/dtype/scheme audit of every tensor the manifest lists; returns list of problems."""
    bad = []
    for fn, m in man['files'].items():
        base, h = cv.read_header(f'{out}/{fn}')
        with open(f'{out}/{fn}', 'rb') as f:
            import struct
            n = struct.unpack('<Q', f.read(8))[0]
            meta = json.loads(f.read(n)).get('__metadata__', {})
        if meta.get('xenithium_scheme') != m['scheme']:
            bad.append(f'{fn}: scheme {meta.get("xenithium_scheme")} != {m["scheme"]}')
        if set(h) != set(m['tensors']):
            bad.append(f'{fn}: tensor set differs from manifest')
            continue
        end = 0
        for n_, t in h.items():
            mt = m['tensors'][n_]
            if t['dtype'] != mt['dtype'] or t['shape'] != mt['shape']:
                bad.append(f'{fn}:{n_}: header {t["dtype"]}{t["shape"]} != manifest {mt["dtype"]}{mt["shape"]}')
            end = max(end, t['data_offsets'][1])
            cnt = 1
            for d in t['shape']:
                cnt *= d
            if t['data_offsets'][1] - t['data_offsets'][0] != cnt * cv.ST_DT[t['dtype']]:
                bad.append(f'{fn}:{n_}: byte length does not match shape x dtype')
            if m['scheme'] == cv.SCHEME_EXPERT:
                k = n_.rsplit('.', 1)[1]
                if k not in ('qweight', 'qzeros', 'scales') or t['dtype'] != {'qweight': 'I32', 'qzeros': 'I32', 'scales': 'F16'}[k]:
                    bad.append(f'{fn}:{n_}: unexpected expert tensor')
        if base + end != os.path.getsize(f'{out}/{fn}'):
            bad.append(f'{fn}: file size {os.path.getsize(f"{out}/{fn}")} != header end {base+end}')
    return bad


def rehash(out, man):
    bad = []
    for fn, m in man['files'].items():
        base, h = cv.read_header(f'{out}/{fn}')
        fd = os.open(f'{out}/{fn}', os.O_RDONLY)
        fh = hashlib.sha256()
        try:
            fh.update(os.pread(fd, base, 0))
            for n, t in h.items():
                a, b = t['data_offsets']
                buf = os.pread(fd, b - a, base + a)
                fh.update(buf)
                if hashlib.sha256(buf).hexdigest() != m['tensors'][n]['sha256']:
                    bad.append(f'{fn}:{n}: sha256 mismatch')
        finally:
            os.close(fd)
        if fh.hexdigest() != m['sha256']:
            bad.append(f'{fn}: file sha256 mismatch')
    return bad


def read_out(out, fn, name, cache={}):
    if (out, fn) not in cache:
        cache[(out, fn)] = cv.read_header(f'{out}/{fn}')
    base, h = cache[(out, fn)]
    t = h[name]
    a, b = t['data_offsets']
    fd = os.open(f'{out}/{fn}', os.O_RDONLY)
    try:
        return os.pread(fd, b - a, base + a), t
    finally:
        os.close(fd)


def roundtrip_experts(out, man, src, per_layer, seed):
    """re-read output experts, dequantise, compare with a fresh dequant of the source: error per tensor + SQNR."""
    rng = random.Random(seed)
    rows, bad = [], []
    for fn, m in man['files'].items():
        if m['scheme'] != cv.SCHEME_EXPERT:
            continue
        pre = fn[len('experts-'):-len('.safetensors')]
        if pre.startswith('mtp'):
            srcp, outp = f'mtp.{pre[3:]}.', f'model.language_model.mtp.{pre[3:]}'
        else:
            L = int(pre[1:])
            srcp, outp = f'layers.{L}.', f'model.language_model.layers.{L}'
        ne = m['stats']['experts']
        for e in sorted(rng.sample(range(ne), min(per_layer, ne))):
            for tag, wn in cv.EXP_TAGS:
                w = cv.load_mxfp4(src, f'{srcp}ffn.experts.{e}.{wn}')
                n, k = w.shape
                base = f'{outp}.mlp.experts.{e}.{tag}.'
                qw = np.frombuffer(read_out(out, fn, base + 'qweight')[0], np.uint32).reshape(k // 8, n)
                qz = np.frombuffer(read_out(out, fn, base + 'qzeros')[0], np.uint32).reshape(k // 128, n // 8)
                sc = np.frombuffer(read_out(out, fn, base + 'scales')[0], np.float16).reshape(k // 128, n)
                if not (qz == 0x77777777).all():
                    bad.append(f'{fn} e{e} {tag}: qzeros not 0x77777777')
                q = cv.gptq_unpack(qw, n, k)
                wh = cv.int_deq(q, np.ascontiguousarray(sc.T), 128)
                rows.append({'file': fn, 'expert': e, 'mat': tag, 'rel_err': dq.relerr(w, wh), 'sqnr_db': dq.sqnr_db(w, wh)})
    return rows, bad


def check_trunk(out, man, src):
    """FP8 tensors: output BF16 must equal the exact f32 dequant (no rounding); verbatim tensors: byte-equal."""
    bad, n_fp8, n_copy = [], 0, 0
    for fn, m in man['files'].items():
        if m['scheme'] != cv.SCHEME_TRUNK:
            continue
        pre = 'mtp.%s.' % fn[len('trunk-mtp'):-len('.safetensors')] if fn.startswith('trunk-mtp') else 'layers.%d.' % int(fn[len('trunk-L'):-len('.safetensors')])
        for name, kind, ins in cv.trunk_plan(src, pre):
            buf, t = read_out(out, fn, name)
            if kind == 'copy':
                n_copy += 1
                if buf != src.read(name)[0].tobytes():
                    bad.append(f'{fn}:{name}: not byte-equal to source')
            else:
                n_fp8 += 1
                w, _, sh = src.read(ins[0])
                s, _, ss = src.read(ins[1])
                f = dq.fp8_block_dequant(w.reshape(sh), s.reshape(ss))
                got = dq.bf16_bits_to_f32(np.frombuffer(buf, np.uint16)).reshape(sh)
                if not np.array_equal(f.view(np.uint32), got.view(np.uint32)):
                    bad.append(f'{fn}:{name}: bf16 differs from exact fp8 dequant (max abs {np.abs(f-got).max():.3g})')
    return n_fp8, n_copy, bad


def check_engram_small(out, man, gguf):
    bad = []
    m = man['files'].get('engram-small.safetensors')
    if not m:
        return 0, bad
    gg = gguf_small.Gguf(gguf)
    for name, t in m['tensors'].items():
        L = int(name.split('.')[1])
        gn = {'wkv.weight': f'blk.{L}.engram_kv.weight', 'q_weight': f'blk.{L}.engram_q_norm.weight', 'k_weight': f'blk.{L}.engram_k_norm.weight'}[name.split('engram.')[1]]
        a = gg.read(gn)
        buf, _ = read_out(out, 'engram-small.safetensors', name)
        if t['dtype'] == 'BF16':
            got = dq.bf16_bits_to_f32(np.frombuffer(buf, np.uint16)).reshape(a.shape)
            ok = np.array_equal(got, a.astype(np.float32))
        else:
            ok = buf == a.tobytes()
        if not ok:
            bad.append(f'{name}: differs from GGUF {gn}')
    return len(m['tensors']), bad


def compare_pilot(out, man, pilot):
    pm = cv.jload(f'{pilot}/manifest.json')
    res = {}
    for fn, pf in pm.items():
        if fn not in man['files']:
            continue
        mine = man['files'][fn]
        ps = pf['sha256_by_tensor']
        ms = {n: t['sha256'] for n, t in mine['tensors'].items()}
        res[fn] = {'tensors': len(ps), 'tensor_mismatches': sum(1 for n in ps if ms.get(n) != ps[n]), 'file_sha_equal': mine['sha256'] == pf['file_sha256']}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out')
    ap.add_argument('--src', default=cv.SRC_DEFAULT)
    ap.add_argument('--gguf', default=cv.GGUF_DEFAULT)
    ap.add_argument('--pilot')
    ap.add_argument('--per-layer', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--no-hash', action='store_true')
    ap.add_argument('--report')
    ap.add_argument('--max-rel-err', type=float, default=FIT_REL_ERR * FIT_TOL, help='mean round-trip error limit (default 1.01 x FIT 0.0705)')
    a = ap.parse_args(argv)
    man = cv.jload(f'{a.out}/manifest.json')
    src = cv.Src(a.src)
    rep, fails = {}, []
    b = audit_headers(a.out, man)
    rep['header_audit_problems'] = b
    fails += b
    print('header audit:', 'PASS' if not b else f'FAIL {b[:3]}', flush=True)
    if not a.no_hash:
        b = rehash(a.out, man)
        rep['rehash_problems'] = b
        fails += b
        print('sha256 re-hash of every tensor and file:', 'PASS' if not b else f'FAIL {b[:3]}', flush=True)
    rows, b = roundtrip_experts(a.out, man, src, a.per_layer, a.seed)
    fails += b
    if rows:
        mean = float(np.mean([r['rel_err'] for r in rows]))
        rep['roundtrip'] = {'tensors_checked': len(rows), 'mean_rel_err': mean, 'max_rel_err': max(r['rel_err'] for r in rows),
                            'mean_sqnr_db': float(np.mean([r['sqnr_db'] for r in rows])), 'min_sqnr_db': min(r['sqnr_db'] for r in rows)}
        ok = mean <= a.max_rel_err
        print(f'round-trip dequant vs source: {len(rows)} tensors, mean rel err {mean:.5f} (limit {a.max_rel_err:.5f}), '
              f'SQNR mean {rep["roundtrip"]["mean_sqnr_db"]:.2f} dB min {rep["roundtrip"]["min_sqnr_db"]:.2f} dB:', 'PASS' if ok else 'FAIL', flush=True)
        if not ok:
            fails.append('round-trip error above limit')
        for fn, m in man['files'].items():
            if m['scheme'] == cv.SCHEME_EXPERT and m['stats']['mean_rel_err_vs_source'] > a.max_rel_err:
                fails.append(f'{fn}: recorded mean rel err {m["stats"]["mean_rel_err_vs_source"]} above limit')
    n8, nc, b = check_trunk(a.out, man, src)
    fails += b
    print(f'trunk: {n8} fp8->bf16 tensors exact, {nc} verbatim tensors byte-equal:', 'PASS' if not b else f'FAIL {b[:3]}', flush=True)
    if os.path.exists(a.gguf):
        n, b = check_engram_small(a.out, man, a.gguf)
        fails += b
        print(f'engram-small: {n} tensors equal to GGUF:', 'PASS' if not b else f'FAIL {b[:3]}', flush=True)
    if a.pilot:
        r = compare_pilot(a.out, man, a.pilot)
        rep['pilot'] = r
        for fn, v in r.items():
            ok = v['tensor_mismatches'] == 0 and v['file_sha_equal']
            print(f'pilot {fn}: {v["tensors"]} tensors, mismatches {v["tensor_mismatches"]}, file sha equal {v["file_sha_equal"]}:', 'PASS' if ok else 'FAIL')
            if not ok:
                fails.append(f'pilot compare {fn}')
        if not r:
            fails.append('pilot: no common files')
    rep['fails'] = fails
    if a.report:
        cv.jdump(rep, a.report, indent=1)
    print('RESULT:', 'PASS' if not fails else f'FAIL ({len(fails)})')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
