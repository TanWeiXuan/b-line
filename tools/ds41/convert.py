#!/usr/bin/env python3
"""ds41 converter (M1 part A): DeepSeek-V4.1-Flash-1017 safetensors -> Xenithium "ds41-w4" on-disk format.

Host only, numpy only (torch is never imported), streaming (one expert / one tensor at a time via pread).
Format contract: docs/ds41/FORMAT.md.  Seeded by the c220 pilot (ds41_pilot.py), whose expert output it reproduces bit-exactly.

  experts-LNN.safetensors   routed experts: MXFP4(e2m1 x e8m0/32) -> exact f32 -> int4 g128 sym RTN, GPTQ-layout
                            (qweight I32 [K/8,N], qzeros I32 [K/128,N/8] = 0x77777777, scales F16 [K/128,N]), scheme w4g128-sym-rtn
  experts-xf4-LNN.safetensors  (--experts-format xf4|both, c220 m6) routed experts in DeepSeek's own mxfp4, NOT re-rounded: per expert and
                            projection fp4_weight I8 [n][k/2] (E2M1 x2, low nibble = even k) + fp4_scale F8_E8M0 [n][k/32], a byte copy of src-1017
                            (scheme xf4-e2m1-e8m0g32). The loader repacks it into the XF4 tiles on upload; names carry fp4_ so it can sit beside int4.
  trunk-LNN.safetensors     everything else of the layer: FP8 e4m3 x e8m0 (32x32 blocks) -> exact f32 -> BF16; BF16/F32 verbatim
  top.safetensors           embed.weight, norm.weight (+ head.weight with --top embed,norm,head)
  engram-small.safetensors  wkv / q_weight / k_weight from the GSQ GGUF (only copy on disk; shards 47-48 are missing)
  engram.json               token map, primes, multipliers, table refs (tables stay in place, symlinked)
  manifest.json SHA256SUMS config.json tokenizer files

Usage (octo):  nice -n 19 taskset -c 49-63,113-127 ~/qwen4-ref/venv/bin/python tools/ds41/convert.py --layers 0,1 --out DIR
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dequant as dq  # noqa: E402
import gguf_small  # noqa: E402

SRC_DEFAULT = os.path.expanduser('~/models-deepseek/src-1017')
GGUF_DEFAULT = os.path.expanduser('~/models-deepseek/gsq1017-huihui/V41-GSQ-1017.gguf')
ENGRAM_DIR_DEFAULT = os.path.expanduser('~/models-deepseek/gsq1017-huihui')
G = 128
SCHEME_EXPERT = 'w4g128-sym-rtn'
SCHEME_TRUNK = 'trunk-bf16'
SCHEME_XF4 = 'xf4-e2m1-e8m0g32'
XF4_META = {'format': 'pt', 'xenithium_scheme': SCHEME_XF4, 'source': 'DeepSeek-V4.1-Flash-1017 mxfp4, byte copy (c220 m6 xf4)'}
EXPERT_META = {'format': 'pt', 'xenithium_scheme': SCHEME_EXPERT, 'source': 'DeepSeek-V4.1-Flash-1017 mxfp4 (c220 pilot)'}
ST_DT = {'F8_E4M3': 1, 'I8': 1, 'F8_E8M0': 1, 'BF16': 2, 'F16': 2, 'F32': 4, 'I32': 4}


# ---------------------------------------------------------------- safetensors in/out


def jload(path):
    with open(path) as f:
        return json.load(f)


def jdump(obj, path, **kw):
    with open(path, "w") as f:
        json.dump(obj, f, **kw)


class Src:
    def __init__(self, root):
        self.root = root
        self.map = jload(f'{root}/model.safetensors.index.json')['weight_map']
        self._hdr = {}

    def header(self, fn):
        if fn not in self._hdr:
            self._hdr[fn] = read_header(f'{self.root}/{fn}')
        return self._hdr[fn]

    def meta(self, name):
        fn = self.map[name]
        base, h = self.header(fn)
        return fn, base, h[name]

    def read(self, name):
        """-> (uint8 buffer, dtype string, shape)"""
        fn, base, t = self.meta(name)
        a, b = t['data_offsets']
        fd = os.open(f'{self.root}/{fn}', os.O_RDONLY)
        try:
            buf = os.pread(fd, b - a, base + a)
        finally:
            os.close(fd)
        assert len(buf) == b - a, name
        return np.frombuffer(buf, np.uint8), t['dtype'], t['shape']


def read_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop('__metadata__', None)
    return 8 + n, h


def write_st_stream(path, specs, meta, gen):
    """specs [(name, dtype, shape, nbytes)], gen yields bytes per tensor in the same order. Header layout identical to the pilot's.
    Returns (per-tensor sha256 dict, file sha256, total bytes). Written to path + '.tmp' then renamed."""
    hdr, off = {'__metadata__': meta}, 0
    for n, dt, sh, nb in specs:
        hdr[n] = {'dtype': dt, 'shape': list(sh), 'data_offsets': [off, off + nb]}
        off += nb
    hj = json.dumps(hdr, separators=(',', ':')).encode()
    hj += b' ' * ((8 - len(hj) % 8) % 8)
    fh = hashlib.sha256()
    sums = {}
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        head = struct.pack('<Q', len(hj)) + hj
        f.write(head)
        fh.update(head)
        for (n, dt, sh, nb), b in zip(specs, gen):
            assert len(b) == nb, (n, len(b), nb)
            f.write(b)
            fh.update(b)
            sums[n] = hashlib.sha256(b).hexdigest()
    os.replace(tmp, path)
    return sums, fh.hexdigest(), len(head) + off


# ---------------------------------------------------------------- int4 g128 (pilot rule, unchanged)
def rtn_sym(w, grp, bits):
    """codes in [-2^(b-1), 2^(b-1)-1], s = a/qmax if a>=b else -b/qmax (fp16), a=-min(0,wmin), b=max(0,wmax)."""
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


def int_deq(q, s, grp):
    n, k = q.shape
    return (q.reshape(n, k // grp, grp).astype(np.float32) * s.astype(np.float32)[:, :, None]).reshape(n, k)


def gptq_pack(q):
    n, k = q.shape
    u = (q.astype(np.int16) + 8).astype(np.uint32).reshape(n, k // 8, 8)
    sh = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    words = (u << sh).sum(axis=2, dtype=np.uint32)
    return np.ascontiguousarray(words.T)  # [K/8, N]


def gptq_unpack(qw, n, k):
    r = qw.T
    out = np.empty((n, k // 8, 8), np.int8)
    for i in range(8):
        out[:, :, i] = ((r >> np.uint32(4 * i)) & 15).astype(np.int16).astype(np.int8) - 8
    return out.reshape(n, k)


def int4_tensors(base, w):
    """float32 [N,K] -> ([(name, dtype, shape, bytes)], relerr, sqnr_db)"""
    n, k = w.shape
    assert k % G == 0 and n % 8 == 0, (n, k)
    q, s = rtn_sym(w, G, 4)
    qw = gptq_pack(q)
    qz = np.full((k // G, n // 8), 0x77777777, np.uint32)
    sc = np.ascontiguousarray(s.T)
    assert np.array_equal(gptq_unpack(qw, n, k), q)
    wh = int_deq(q, s, G)
    return ([(base + 'qweight', 'I32', [k // 8, n], qw.tobytes()),
             (base + 'qzeros', 'I32', [k // G, n // 8], qz.tobytes()),
             (base + 'scales', 'F16', [k // G, n], sc.tobytes())], dq.relerr(w, wh), dq.sqnr_db(w, wh))


def int4_shapes(base, n, k):
    return [(base + 'qweight', 'I32', [k // 8, n], k // 8 * n * 4),
            (base + 'qzeros', 'I32', [k // G, n // 8], k // G * (n // 8) * 4),
            (base + 'scales', 'F16', [k // G, n], k // G * n * 2)]


# ---------------------------------------------------------------- experts
_SRC = None
EXP_TAGS = (('gate_proj', 'w1'), ('up_proj', 'w3'), ('down_proj', 'w2'))


def _init(root):
    global _SRC
    _SRC = Src(root)


def load_mxfp4(src, wname):
    w, dt, ws = src.read(wname + '.weight')
    s, sdt, ss = src.read(wname + '.scale')
    assert dt == 'I8' and sdt == 'F8_E8M0', (wname, dt, sdt)
    return dq.mxfp4_dequant(w.reshape(ws[0], ws[1]), s.reshape(ss[0], ss[1]))


def one_expert(a):
    src_prefix, out_prefix, e = a
    out, errs = [], {}
    for tag, wn in EXP_TAGS:
        w = load_mxfp4(_SRC, f'{src_prefix}ffn.experts.{e}.{wn}')
        t, er, sq = int4_tensors(f'{out_prefix}.mlp.experts.{e}.{tag}.', w)
        out += t
        errs[tag] = (er, sq)
    return e, out, errs


def xf4_specs(src, src_prefix, out_prefix, n_exp):
    """[(name, dtype, shape, nbytes)] for the XF4 expert file: per expert gate, up, down; each fp4_weight then fp4_scale."""
    specs = []
    for e in range(n_exp):
        for tag, wn in EXP_TAGS:
            _, _, tw = src.meta(f'{src_prefix}ffn.experts.{e}.{wn}.weight')
            _, _, ts = src.meta(f'{src_prefix}ffn.experts.{e}.{wn}.scale')
            n, kh = tw['shape']
            assert tw['dtype'] == 'I8' and ts['dtype'] == 'F8_E8M0', (wn, tw['dtype'], ts['dtype'])
            assert ts['shape'] == [n, kh * 2 // 32] and (kh * 2) % 128 == 0 and n % 16 == 0, (wn, tw['shape'], ts['shape'])
            specs += [(f'{out_prefix}.mlp.experts.{e}.{tag}.fp4_weight', 'I8', [n, kh], n * kh),
                      (f'{out_prefix}.mlp.experts.{e}.{tag}.fp4_scale', 'F8_E8M0', [n, kh * 2 // 32], n * kh * 2 // 32)]
    return specs


def convert_experts_xf4(src, src_prefix, out_prefix, fname, outdir, procs, log):
    """DeepSeek's fp4 experts, copied byte for byte (no dequant, no re-round). Threads only pread, so this is disk bound."""
    from concurrent.futures import ThreadPoolExecutor
    n_exp = count_experts(src, src_prefix)
    specs = xf4_specs(src, src_prefix, out_prefix, n_exp)
    t0 = time.time()

    def one(e):
        return [src.read(f'{src_prefix}ffn.experts.{e}.{wn}.{part}')[0].tobytes() for _, wn in EXP_TAGS for part in ('weight', 'scale')]

    def gen():
        with ThreadPoolExecutor(max(1, min(procs, 8))) as ex:
            for blobs in ex.map(one, range(n_exp)):
                for b in blobs:
                    yield b
    sums, fsha, nbytes = write_st_stream(f'{outdir}/{fname}', specs, dict(XF4_META), gen())
    log(f'{fname}: {len(specs)} tensors, {nbytes/2**30:.2f} GiB, {n_exp} experts, byte copy, {time.time()-t0:.0f} s')
    shard = sorted({src.map[f'{src_prefix}ffn.experts.0.w1.weight']})
    return {'bytes': nbytes, 'sha256': fsha, 'scheme': SCHEME_XF4, 'source_shards': shard, 'stats': {'experts': n_exp},
            'tensors': {n: {'dtype': dt, 'shape': sh, 'sha256': sums[n]} for n, dt, sh, _ in specs}}


def count_experts(src, src_prefix):
    n = 0
    while f'{src_prefix}ffn.experts.{n}.w1.weight' in src.map:
        n += 1
    return n


def expert_specs(src, src_prefix, out_prefix, n_exp):
    specs = []
    for e in range(n_exp):
        for tag, wn in EXP_TAGS:
            _, _, t = src.meta(f'{src_prefix}ffn.experts.{e}.{wn}.weight')
            n, kh = t['shape']
            specs += int4_shapes(f'{out_prefix}.mlp.experts.{e}.{tag}.', n, kh * 2)
    return specs


def convert_experts(src, src_prefix, out_prefix, fname, outdir, procs, log):
    from concurrent.futures import ProcessPoolExecutor
    n_exp = count_experts(src, src_prefix)
    specs = expert_specs(src, src_prefix, out_prefix, n_exp)
    t0 = time.time()
    errs = []

    def gen():
        with ProcessPoolExecutor(procs, initializer=_init, initargs=(src.root,)) as ex:
            for e, tens, er in ex.map(one_expert, [(src_prefix, out_prefix, e) for e in range(n_exp)], chunksize=2):
                errs.append(er)
                for t in tens:
                    yield t[3]
    sums, fsha, nbytes = write_st_stream(f'{outdir}/{fname}', specs, dict(EXPERT_META), gen())
    rel = [v[0] for er in errs for v in er.values()]
    sq = [v[1] for er in errs for v in er.values()]
    stats = {'experts': n_exp, 'mean_rel_err_vs_source': round(float(np.mean(rel)), 5), 'max_rel_err_vs_source': round(float(np.max(rel)), 5),
             'mean_sqnr_db': round(float(np.mean(sq)), 3), 'min_sqnr_db': round(float(np.min(sq)), 3)}
    log(f'{fname}: {len(specs)} tensors, {nbytes/2**30:.2f} GiB, {stats}, {time.time()-t0:.0f} s')
    shard = sorted({src.map[f'{src_prefix}ffn.experts.0.w1.weight']})
    return {'bytes': nbytes, 'sha256': fsha, 'scheme': SCHEME_EXPERT, 'source_shards': shard, 'stats': stats,
            'tensors': {n: {'dtype': dt, 'shape': sh, 'sha256': sums[n]} for n, dt, sh, _ in specs}}


# ---------------------------------------------------------------- trunk (dense) tensors
def trunk_plan(src, src_prefix):
    """-> list of (out_name, kind, [source names]) in sorted source order. kind: 'copy' | 'fp8'"""
    names = sorted(n for n in src.map if n.startswith(src_prefix) and '.ffn.experts.' not in n and '.engram.' not in n)
    names = [n for n in names if not n.startswith(src_prefix + 'ffn.experts.')]
    plan, used = [], set()
    for n in names:
        if n.endswith('.scale'):
            continue
        fn, base, t = src.meta(n)
        if t['dtype'] == 'F8_E4M3':
            sn = n[:-len('.weight')] + '.scale'
            assert sn in src.map, f'{n}: FP8 weight without scale'
            plan.append((n, 'fp8', [n, sn]))
            used.add(sn)
        else:
            assert t['dtype'] in ('BF16', 'F32'), (n, t['dtype'])
            plan.append((n, 'copy', [n]))
    orphan = [n for n in names if n.endswith('.scale') and n not in used]
    assert not orphan, f'scale tensors without an fp8 weight: {orphan}'
    return plan


def trunk_specs(src, plan):
    specs = []
    for out, kind, ins in plan:
        _, _, t = src.meta(ins[0])
        sh = t['shape']
        n = 1
        for d in sh:
            n *= d
        if kind == 'fp8':
            specs.append((out, 'BF16', sh, n * 2))
        else:
            specs.append((out, t['dtype'], sh, n * ST_DT[t['dtype']]))
    return specs


def convert_trunk(src, src_prefix, fname, outdir, log):
    plan = trunk_plan(src, src_prefix)
    specs = trunk_specs(src, plan)
    errs = {}

    def gen():
        for out, kind, ins in plan:
            if kind == 'copy':
                yield src.read(ins[0])[0].tobytes()
            else:
                w, _, sh = src.read(ins[0])
                s, _, ss = src.read(ins[1])
                f = dq.fp8_block_dequant(w.reshape(sh), s.reshape(ss))
                b = dq.f32_to_bf16_bits(f)
                errs[out] = dq.relerr(f, dq.bf16_bits_to_f32(b))  # BF16 rounding of an exact product: expected 0
                yield b.tobytes()
    t0 = time.time()
    sums, fsha, nbytes = write_st_stream(f'{outdir}/{fname}', specs, {'format': 'pt', 'xenithium_scheme': SCHEME_TRUNK}, gen())
    worst = max(errs.values()) if errs else 0.0
    log(f'{fname}: {len(specs)} tensors, {nbytes/2**20:.1f} MiB, fp8->bf16 tensors {len(errs)}, worst bf16 rel err {worst:.2e}, {time.time()-t0:.0f} s')
    return {'bytes': nbytes, 'sha256': fsha, 'scheme': SCHEME_TRUNK, 'source_shards': sorted({src.map[i] for _, _, ins in plan for i in ins}),
            'stats': {'fp8_to_bf16_tensors': len(errs), 'worst_bf16_rel_err': worst},
            'tensors': {n: {'dtype': dt, 'shape': sh, 'sha256': sums[n]} for n, dt, sh, _ in specs}}


# ---------------------------------------------------------------- top level, engram
def convert_top(src, names, outdir, log):
    specs = []
    for n in names:
        _, _, t = src.meta(n)
        nb = t['data_offsets'][1] - t['data_offsets'][0]
        specs.append((n, t['dtype'], t['shape'], nb))
    t0 = time.time()
    sums, fsha, nbytes = write_st_stream(f'{outdir}/top.safetensors', specs, {'format': 'pt', 'xenithium_scheme': 'top-verbatim'},
                                         (src.read(n)[0].tobytes() for n in names))
    log(f'top.safetensors: {names}, {nbytes/2**30:.2f} GiB, {time.time()-t0:.0f} s')
    return {'bytes': nbytes, 'sha256': fsha, 'scheme': 'top-verbatim', 'source_shards': sorted({src.map[n] for n in names}),
            'tensors': {n: {'dtype': dt, 'shape': sh, 'sha256': sums[n]} for n, dt, sh, _ in specs}}


def engram_json(gg, engram_dir, outdir):
    kv = gg.kv
    ids = [int(x) for x in kv['deepseek41.engram.layer_ids']]
    rows = [int(x) for x in kv['deepseek41.engram.rows']]
    tabs = {}
    for L, r in zip(ids, rows):
        p = f'{engram_dir}/engram-layers.{L}/engram-L{L}.safetensors'
        if os.path.exists(p):
            base, h = read_header(p)
            tabs[str(L)] = {'path': p, 'rows': r, 'header_bytes': base, 'size_bytes': os.path.getsize(p),
                            'tensors': {n: {'dtype': t['dtype'], 'shape': t['shape'], 'data_offsets': t['data_offsets']} for n, t in h.items()}}
            for part, cols in (('weight', 256), ('scale', 8)):
                assert h[f'layers.{L}.engram.embed.{part}']['shape'] == [r, cols], (L, part, h[f'layers.{L}.engram.embed.{part}']['shape'], r)
            link = f'{outdir}/engram-tables/engram-L{L}.safetensors'
            os.makedirs(os.path.dirname(link), exist_ok=True)
            if not os.path.islink(link):
                os.symlink(p, link)
        else:
            tabs[str(L)] = {'path': p, 'rows': r, 'missing': True}
    j = {'format': 'ds41-engram-v1', 'encoding': str(kv['deepseek41.engram.encoding']), 'layer_ids': ids, 'rows': rows,
         'row_bytes': 264, 'compressed_vocab_size': int(kv['deepseek41.engram.compressed_vocab_size']),
         'pad_id': int(kv['deepseek41.engram.pad_id']),
         'token_map': [int(x) for x in kv['deepseek41.engram.token_map']],
         'primes': [int(x) for x in kv['deepseek41.engram.primes']],
         'multipliers': [int(x) for x in kv['deepseek41.engram.multipliers']],
         'tables_in_place': tabs, 'source': 'GSQ GGUF header (deepseek41.engram.*) + table safetensors headers; tables are not copied'}
    with open(f'{outdir}/engram.json', 'w') as f:
        json.dump(j, f)
    return j


def convert_engram_small(gg, layers, outdir, log):
    specs, arrs, notes = [], [], {}
    for L in layers:
        for out, gn, kind in ((f'layers.{L}.engram.wkv.weight', f'blk.{L}.engram_kv.weight', 'wkv'),
                              (f'layers.{L}.engram.q_weight', f'blk.{L}.engram_q_norm.weight', 'q'),
                              (f'layers.{L}.engram.k_weight', f'blk.{L}.engram_k_norm.weight', 'k')):
            a = gg.read(gn)
            if a.dtype == np.float16:
                bits, exact = dq.f16_to_bf16_exact(a)
                notes[out] = {'from': 'F16', 'bf16_exact': exact}
                if exact:
                    arrs.append((out, 'BF16', list(a.shape), bits.tobytes()))
                    continue
                arrs.append((out, 'F16', list(a.shape), a.tobytes()))   # inexact: keep the source bits, report it
                notes[out]['stored'] = 'F16'
            else:
                bits, exact = dq.f32_to_bf16_bits(a), None
                exact = bool(np.array_equal(dq.bf16_bits_to_f32(bits).view(np.uint32), a.view(np.uint32)))
                notes[out] = {'from': 'F32', 'bf16_exact': exact}
                arrs.append((out, 'F32', list(a.shape), a.tobytes()))   # small: keep F32
                notes[out]['stored'] = 'F32'
    specs = [(n, dt, sh, len(b)) for n, dt, sh, b in arrs]
    sums, fsha, nbytes = write_st_stream(f'{outdir}/engram-small.safetensors', specs,
                                         {'format': 'pt', 'xenithium_scheme': 'engram-small', 'source': 'GSQ GGUF (shards 47-48 absent)'},
                                         (b for _, _, _, b in arrs))
    log(f'engram-small.safetensors: {len(specs)} tensors, {nbytes/2**20:.1f} MiB, bf16-exact: {dict((k, v["bf16_exact"]) for k, v in notes.items())}')
    return {'bytes': nbytes, 'sha256': fsha, 'scheme': 'engram-small', 'source_shards': ['V41-GSQ-1017.gguf'], 'stats': {'notes': notes},
            'tensors': {n: {'dtype': dt, 'shape': sh, 'sha256': sums[n]} for n, dt, sh, _ in specs}}


# ---------------------------------------------------------------- driver
def parse_layers(s):
    out = []
    for p in s.split(','):
        p = p.strip()
        if not p:
            continue
        if '-' in p:
            a, b = p.split('-')
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(p))
    return out


def estimate_bytes(src, layers, mtp, top, with_experts, fmt='int4', with_trunk=True):
    est = 0

    def experts(pre, outp):
        n = count_experts(src, pre)
        e = 0
        if fmt in ('int4', 'both'):
            e += sum(s[3] for s in expert_specs(src, pre, outp, n))
        if fmt in ('xf4', 'both'):
            e += sum(s[3] for s in xf4_specs(src, pre, outp, n))
        return e
    for L in layers:
        pre = f'layers.{L}.'
        if with_trunk:
            est += sum(s[3] for s in trunk_specs(src, trunk_plan(src, pre)))
        if with_experts:
            est += experts(pre, f'model.language_model.layers.{L}')
    for i in mtp:
        pre = f'mtp.{i}.'
        if with_trunk:
            est += sum(s[3] for s in trunk_specs(src, trunk_plan(src, pre)))
        if with_experts:
            est += experts(pre, f'model.language_model.mtp.{i}')
    for n in top:
        t = src.meta(n)[2]
        est += t['data_offsets'][1] - t['data_offsets'][0]
    return est


def emit_tensor_manifest(src, path):
    """Expected output tensors of a FULL conversion, from safetensors headers only (no data read). Part B reads this."""
    m = {'format': 'ds41-w4', 'version': 1, 'generated_from': 'src-1017 safetensors headers', 'files': {}, 'expert_template': {}}
    def trunk(pre):
        return [{'name': n, 'dtype': dt, 'shape': sh} for n, dt, sh, _ in trunk_specs(src, trunk_plan(src, pre))]
    for L in range(40):
        m['files'][f'trunk-L{L:02d}.safetensors'] = {'scheme': SCHEME_TRUNK, 'tensors': trunk(f'layers.{L}.')}
        m['files'][f'experts-L{L:02d}.safetensors'] = {'scheme': SCHEME_EXPERT, 'experts': count_experts(src, f'layers.{L}.'),
                                                       'name_prefix': f'model.language_model.layers.{L}'}
    for i in range(3):
        m['files'][f'trunk-mtp{i}.safetensors'] = {'scheme': SCHEME_TRUNK, 'tensors': trunk(f'mtp.{i}.')}
        m['files'][f'experts-mtp{i}.safetensors'] = {'scheme': SCHEME_EXPERT, 'experts': count_experts(src, f'mtp.{i}.'),
                                                     'name_prefix': f'model.language_model.mtp.{i}'}
    sp = expert_specs(src, 'layers.0.', 'P', 1)
    m['expert_template'] = {'per_expert': [{'suffix': n[len('P.mlp.experts.0.'):], 'dtype': dt, 'shape': sh} for n, dt, sh, _ in sp],
                            'order': 'for e in 0..E-1: gate_proj, up_proj, down_proj; each qweight, qzeros, scales; name = <name_prefix>.mlp.experts.<e>.<suffix>',
                            'note': 'shapes are [K/8,N], [K/128,N/8], [K/128,N]; gate/up: N=2304 K=5120; down: N=5120 K=2304'}
    m['files']['top.safetensors'] = {'scheme': 'top-verbatim', 'tensors': [{'name': n, 'dtype': src.meta(n)[2]['dtype'], 'shape': src.meta(n)[2]['shape']}
                                                                         for n in ('embed.weight', 'norm.weight', 'head.weight')]}
    m['files']['engram-small.safetensors'] = {'scheme': 'engram-small', 'tensors': [
        {'name': f'layers.{L}.engram.{k}', 'dtype': dt, 'shape': sh} for L in (1, 14) for k, dt, sh in
        (('wkv.weight', 'BF16', [25600, 6144]), ('q_weight', 'F32', [4, 5120]), ('k_weight', 'F32', [4, 5120]))]}
    with open(path, 'w') as f:
        json.dump(m, f, indent=1)
    return m


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == '--emit-tensor-manifest':
        m = emit_tensor_manifest(Src(os.environ.get('DS41_SRC', SRC_DEFAULT)), argv[1])
        print(f'{argv[1]}: {len(m["files"])} files')
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default=SRC_DEFAULT)
    ap.add_argument('--out', required=True)
    ap.add_argument('--layers', default='0,1', help='e.g. 0,1 or 0-3')
    ap.add_argument('--mtp', default='', help='MTP layers, e.g. 0 (experts: 128 per layer)')
    ap.add_argument('--top', default='embed,norm', help='comma list from embed,norm,head')
    ap.add_argument('--gguf', default=GGUF_DEFAULT)
    ap.add_argument('--engram-dir', default=ENGRAM_DIR_DEFAULT)
    ap.add_argument('--no-experts', action='store_true')
    ap.add_argument('--experts-format', choices=('int4', 'xf4', 'both'), default='int4',
                    help='int4 = w4g128 re-round (default, unchanged); xf4 = DeepSeek mxfp4 byte copy (experts-xf4-LNN.safetensors); both')
    ap.add_argument('--only-experts', action='store_true', help='write only the expert files + config.json + manifest (no trunk, top, engram, tokenizer): an add-on directory for the Store')
    ap.add_argument('--procs', type=int, default=12, help='worker processes, max 16')
    ap.add_argument('--max-gb', type=float, default=40.0, help='refuse if the output estimate exceeds this (decimal GB)')
    ap.add_argument('--resume', action='store_true', help='skip output files already finished (listed in .parts/)')
    a = ap.parse_args(argv)
    if not 1 <= a.procs <= 16:
        sys.exit('--procs must be 1..16')
    log = lambda m: print(time.strftime('%H:%M:%S'), m, flush=True)
    src = Src(a.src)
    layers, mtp = parse_layers(a.layers), parse_layers(a.mtp)
    topmap = {'embed': 'embed.weight', 'norm': 'norm.weight', 'head': 'head.weight'}
    top = [topmap[x] for x in a.top.split(',') if x]
    for pre in [f'layers.{L}.' for L in layers] + [f'mtp.{i}.' for i in mtp]:
        if not any(n.startswith(pre) for n in src.map):
            sys.exit(f'source {a.src} has no tensors for {pre[:-1]}')
    if a.only_experts:
        top = []
        if a.no_experts:
            sys.exit('--only-experts with --no-experts writes nothing')
    est = estimate_bytes(src, layers, mtp, top, not a.no_experts, a.experts_format, not a.only_experts)
    log(f'estimated output {est/1e9:.2f} GB')
    if est > a.max_gb * 1e9:
        sys.exit(f'estimate {est/1e9:.1f} GB exceeds --max-gb {a.max_gb}')
    os.makedirs(a.out, exist_ok=True)
    free = shutil.disk_usage(a.out).free
    if free < 2 * est:
        sys.exit(f'free disk {free/1e9:.0f} GB < 2 x estimate {est/1e9:.1f} GB')
    parts = f'{a.out}/.parts'
    os.makedirs(parts, exist_ok=True)

    def run(fname, fn):
        pj = f'{parts}/{fname}.json'
        if a.resume and os.path.exists(pj) and os.path.exists(f'{a.out}/{fname}'):
            log(f'{fname}: resume, already done')
            return jload(pj)
        if os.path.exists(f'{a.out}/{fname}') and not a.resume:
            sys.exit(f'{a.out}/{fname} exists; use --resume or a new --out')
        m = fn()
        jdump(m, pj)
        return m

    files = {}
    do_int4, do_xf4 = a.experts_format in ('int4', 'both'), a.experts_format in ('xf4', 'both')

    def expert_files(pre, stem, outp):
        if a.no_experts:
            return
        if do_int4:
            fn = f'experts-{stem}.safetensors'
            files[fn] = run(fn, lambda: convert_experts(src, pre, outp, fn, a.out, a.procs, log))
        if do_xf4:
            fn = f'experts-xf4-{stem}.safetensors'
            files[fn] = run(fn, lambda: convert_experts_xf4(src, pre, outp, fn, a.out, a.procs, log))
    for L in layers:
        pre = f'layers.{L}.'
        if not a.only_experts:
            files[f'trunk-L{L:02d}.safetensors'] = run(f'trunk-L{L:02d}.safetensors', lambda: convert_trunk(src, pre, f'trunk-L{L:02d}.safetensors', a.out, log))
        expert_files(pre, f'L{L:02d}', f'model.language_model.layers.{L}')
    for i in mtp:
        pre = f'mtp.{i}.'
        if not a.only_experts:
            files[f'trunk-mtp{i}.safetensors'] = run(f'trunk-mtp{i}.safetensors', lambda: convert_trunk(src, pre, f'trunk-mtp{i}.safetensors', a.out, log))
        expert_files(pre, f'mtp{i}', f'model.language_model.mtp.{i}')
    if top:
        files['top.safetensors'] = run('top.safetensors', lambda: convert_top(src, top, a.out, log))
    ej = None
    if not a.only_experts and os.path.exists(a.gguf):
        gg = gguf_small.Gguf(a.gguf)
        ej = engram_json(gg, a.engram_dir, a.out)
        el = [L for L in layers if L in ej['layer_ids']]
        if el:
            files['engram-small.safetensors'] = run('engram-small.safetensors', lambda: convert_engram_small(gg, el, a.out, log))
    for fn in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        if a.only_experts and fn != 'config.json':
            continue
        if os.path.exists(f'{a.src}/{fn}'):
            if fn == 'config.json':
                c = jload(f'{a.src}/{fn}')
                c['xenithium'] = {'format': 'ds41-w4', 'expert_scheme': SCHEME_EXPERT if do_int4 else SCHEME_XF4, 'expert_formats': a.experts_format, 'trunk_scheme': SCHEME_TRUNK,
                                  'converted_layers': layers, 'converted_mtp': mtp, 'converter': 'tools/ds41/convert.py'}
                jdump(c, f'{a.out}/{fn}', indent=1)
            else:
                shutil.copy(f'{a.src}/{fn}', f'{a.out}/{fn}')
    man = {'format': 'ds41-w4', 'version': 1, 'source': a.src, 'layers': layers, 'mtp': mtp, 'files': files,
           'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    jdump(man, f'{a.out}/manifest.json')
    with open(f'{a.out}/SHA256SUMS', 'w') as f:
        for fn, m in files.items():
            f.write(f"{m['sha256']}  {fn}\n")
    total = sum(m['bytes'] for m in files.values())
    log(f'done: {len(files)} files, {total/2**30:.2f} GiB, {sum(len(m["tensors"]) for m in files.values())} tensors')


if __name__ == '__main__':
    main()
