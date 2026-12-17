#!/usr/bin/env python3
"""Overlay-aware verify for convert_overlay.py output (host only). verify.py is unchanged and is reused for the shared checks.

  verify_overlay.py DIR --src SRC --gguf PACK [--base full-xf4-dir] [--report out.json]
Checks (exit 0 only if all pass):
 1 header audit + sha256 re-hash of every tensor and file vs manifest.json (verify.audit_headers / rehash)
 2 experts: every tensor of every experts-xf4 file is a byte copy of the official src shard (sha256 of the src bytes == manifest), and
   (with --base) the file sha equals the existing full-xf4's
 3 trunk: all tensors as verify.check_trunk (fp8->bf16 exact, verbatim byte-equal) EXCEPT the overlay wo_b tensors, which must equal
   the bf16 of the pack's Q8_0 values (fresh re-dequant) and match overlay.sha256.json; and (with --base) every non-overlay trunk tensor
   sha equals full-xf4's, overlay tensors differ
 4 engram-small vs GGUF, engram.json equals --base's (if given)
 5 file count and size sums (manifest vs on disk; vs --base)
"""
import argparse
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as cv  # noqa: E402
import convert_overlay as co  # noqa: E402
import dequant as dq  # noqa: E402
import gguf_small  # noqa: E402
import verify as vf  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--src', default=cv.SRC_DEFAULT)
    ap.add_argument('--gguf', default=cv.GGUF_DEFAULT)
    ap.add_argument('--base')
    ap.add_argument('--report')
    a = ap.parse_args(argv)
    out = a.out
    man = cv.jload(f'{out}/manifest.json')
    ov = cv.jload(f'{out}/overlay.sha256.json')
    src = cv.Src(a.src)
    gg = gguf_small.Gguf(a.gguf)
    fails, rep = [], {}
    over_names = set(ov['tensors'])

    def say(name, bad, extra=''):
        fails.extend(f'{name}: {x}' for x in bad)
        print(f'{name}{(" " + extra) if extra else ""}:', 'PASS' if not bad else f'FAIL {bad[:3]}', flush=True)

    say('1a header audit', vf.audit_headers(out, man))
    say('1b sha256 re-hash of every tensor and file', vf.rehash(out, man))
    # 2 experts byte copy vs official
    bad, nt = [], 0
    for fn, m in man['files'].items():
        if m['scheme'] != cv.SCHEME_XF4:
            continue
        pre = fn[len('experts-xf4-'):-len('.safetensors')]
        if pre.startswith('mtp'):
            sp, op = f'mtp.{pre[3:]}.', f'model.language_model.mtp.{pre[3:]}'
        else:
            sp, op = f'layers.{int(pre[1:])}.', f'model.language_model.layers.{int(pre[1:])}'
        for e in range(m['stats']['experts']):
            for tag, wn in cv.EXP_TAGS:
                for part, oname in (('weight', 'fp4_weight'), ('scale', 'fp4_scale')):
                    b = src.read(f'{sp}ffn.experts.{e}.{wn}.{part}')[0]
                    nt += 1
                    if hashlib.sha256(b).hexdigest() != m['tensors'][f'{op}.mlp.experts.{e}.{tag}.{oname}']['sha256']:
                        bad.append(f'{fn} e{e} {tag}.{oname} differs from official')
    say('2a experts byte copy of official src', bad, f'({nt} tensors)')
    rep['expert_tensors_checked'] = nt
    # 3 trunk
    bad, n8, nc, no = [], 0, 0, 0
    for fn, m in man['files'].items():
        if m['scheme'] != cv.SCHEME_TRUNK:
            continue
        pre = 'mtp.%s.' % fn[len('trunk-mtp'):-len('.safetensors')] if fn.startswith('trunk-mtp') else 'layers.%d.' % int(fn[len('trunk-L'):-len('.safetensors')])
        for name, kind, ins in cv.trunk_plan(src, pre):
            buf, t = vf.read_out(out, fn, name)
            if name in over_names:
                no += 1
                L = int(name.split('.')[1])
                bits, _ = co.read_overlay_bf16(gg, f'blk.{L}.attn_output_b.weight', t['shape'])
                if buf != bits.tobytes():
                    bad.append(f'{name}: differs from pack Q8_0 -> bf16')
                if hashlib.sha256(buf).hexdigest() != ov['tensors'][name]['sha256']:
                    bad.append(f'{name}: differs from overlay.sha256.json')
            elif kind == 'copy':
                nc += 1
                if buf != src.read(name)[0].tobytes():
                    bad.append(f'{fn}:{name}: not byte-equal to source')
            else:
                n8 += 1
                w, _, sh = src.read(ins[0])
                s, _, ss = src.read(ins[1])
                f = dq.fp8_block_dequant(w.reshape(sh), s.reshape(ss))
                got = dq.bf16_bits_to_f32(np.frombuffer(buf, np.uint16)).reshape(sh)
                if not np.array_equal(f.view(np.uint32), got.view(np.uint32)):
                    bad.append(f'{fn}:{name}: bf16 differs from exact fp8 dequant')
    if no != len(ov['layers']):
        bad.append(f'{no} overlay tensors found, expected {len(ov["layers"])}')
    say('3a trunk', bad, f'({n8} fp8->bf16 exact, {nc} verbatim equal, {no} overlay == pack)')
    # 4 engram
    n, bad = vf.check_engram_small(out, man, a.gguf)
    say('4a engram-small vs GGUF', bad, f'({n} tensors)')
    # 5 sums, base compare
    bad = []
    tot = 0
    for fn, m in man['files'].items():
        sz = os.path.getsize(f'{out}/{fn}')
        tot += sz
        if sz != m['bytes']:
            bad.append(f'{fn}: size {sz} != manifest {m["bytes"]}')
    nfiles_disk = len([f for f in os.listdir(out) if f.endswith('.safetensors')])
    if nfiles_disk != len(man['files']):
        bad.append(f'{nfiles_disk} safetensors on disk != {len(man["files"])} in manifest')
    rep.update({'files': len(man['files']), 'total_bytes': tot})
    if a.base:
        bm = cv.jload(f'{a.base}/manifest.json')
        if set(bm['files']) != set(man['files']):
            bad.append('file set differs from base')
        btot = sum(m['bytes'] for m in bm['files'].values())
        rep['base_total_bytes'] = btot
        if btot != tot:
            bad.append(f'total bytes {tot} != base {btot}')
        diff_files, diff_tensors = [], []
        for fn, m in man['files'].items():
            b = bm['files'].get(fn)
            if not b:
                continue
            if m['sha256'] != b['sha256']:
                diff_files.append(fn)
                for tn, tm in m['tensors'].items():
                    if b['tensors'].get(tn, {}).get('sha256') != tm['sha256']:
                        diff_tensors.append(tn)
        rep['files_differing_from_base'] = diff_files
        rep['tensors_differing_from_base'] = diff_tensors
        if set(diff_tensors) != over_names:
            bad.append(f'tensors differing from base ({len(diff_tensors)}) != overlay set ({len(over_names)})')
        if any(not f.startswith('trunk-L') for f in diff_files):
            bad.append('a non-trunk file differs from base')
        for fn in bm['files']:
            if fn.startswith('experts-') and man['files'][fn]['sha256'] != bm['files'][fn]['sha256']:
                bad.append(f'{fn}: differs from base')
        for fn in ('engram.json',):
            if cv.jload(f'{out}/{fn}')['tables_in_place'] != cv.jload(f'{a.base}/{fn}')['tables_in_place']:
                bad.append(f'{fn}: tables_in_place differs from base')
    say('5 file count and size sums', bad, f'({len(man["files"])} files, {tot/2**30:.2f} GiB' + (f', base {rep.get("base_total_bytes", 0)/2**30:.2f} GiB)' if a.base else ')'))
    rep['fails'] = fails
    if a.report:
        cv.jdump(rep, a.report, indent=1)
    print('RESULT:', 'PASS' if not fails else f'FAIL ({len(fails)})')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
