#!/usr/bin/env python3
"""c676: assemble the engine-loadable model dir from the IQ quant dir (idempotent; the IQ dir is never modified).
  trunk-fp8-LXX.safetensors (mixed) -> trunk-LXX.safetensors (BF16/F32 tensors) + trunk-fp8-LXX.safetensors (F8 tensors only), the layout Loader::load_trunk wants
  top.safetensors: head.weight.q8_0 -> bf16 head.weight (embed/norm verbatim)
  engram-small-fp8.safetensors (wkv F8_E4M3 + e8m0 scale) -> engram-small.safetensors with wkv BF16 and q/k F32 (what the engine's Engram path reads;
  the engine refuses a folder that holds both, so the fp8 file is not linked)
  everything else (experts-iq-*, engram.json, tier_map, ...) symlinked; manifest.json / SHA256SUMS stay in the IQ dir; config.json from src-1214 if the IQ dir has none.
  c769: the engram-small conversion and the skip list come from the kit copy every c680..c757 card window loaded the model with; dequant is tools/ds41/dequant.py."""
import json, os, struct, sys, glob, shutil, subprocess
src, dst = sys.argv[1], sys.argv[2]
cfgsrc = os.path.expanduser('~/models-deepseek/src-1214/config.json')
os.makedirs(dst, exist_ok=True)
def hdr(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; return f, json.loads(f.read(n)), 8 + n
def write_st(path, items, f, base, meta):
    h = {'__metadata__': meta}; off = 0
    for k, t in items: ln = t['data_offsets'][1] - t['data_offsets'][0]; h[k] = {'dtype': t['dtype'], 'shape': t['shape'], 'data_offsets': [off, off + ln]}; off += ln
    hj = json.dumps(h, separators=(',', ':')).encode(); hj += b' ' * ((8 - len(hj) % 8) % 8)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as o:
        o.write(struct.pack('<Q', len(hj))); o.write(hj)
        for k, t in items:
            a, b = t['data_offsets']; f.seek(base + a); rem = b - a
            while rem: d = f.read(min(rem, 64 << 20)); o.write(d); rem -= len(d)
    os.replace(tmp, path)
n_split = 0
for p in sorted(glob.glob(src + '/trunk-fp8-L*.safetensors')):
    stem = os.path.basename(p)[len('trunk-fp8-'):-len('.safetensors')]
    out_b, out_f = f'{dst}/trunk-{stem}.safetensors', f'{dst}/trunk-fp8-{stem}.safetensors'
    if os.path.exists(out_b) and os.path.exists(out_f) and os.path.getmtime(out_b) >= os.path.getmtime(p): continue
    f, h, base = hdr(p); h.pop('__metadata__', None)
    big = [(k, t) for k, t in h.items() if t['dtype'] in ('BF16', 'F32')]
    f8 = [(k, t) for k, t in h.items() if t['dtype'].startswith('F8')]
    assert len(big) + len(f8) == len(h), 'unexpected trunk dtype in ' + p
    write_st(out_f, f8, f, base, {'format': 'pt', 'c676': 'fp8 trunk set'}); write_st(out_b, big, f, base, {'format': 'pt', 'c676': 'bf16/f32 trunk set'}); n_split += 1
print('trunk split', n_split)
topd = f'{dst}/top.safetensors'
if not os.path.exists(topd) or os.path.islink(topd) or os.path.getmtime(topd) < os.path.getmtime(src + '/top.safetensors'):
    if os.path.lexists(topd): os.remove(topd)
    subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mktop_bf16.py'), src + '/top.safetensors', topd])
# engram-small-fp8 (wkv F8_E4M3 + e8m0 scale) -> engram-small.safetensors with wkv BF16 (what the engine's Engram path reads)
es_out = f'{dst}/engram-small.safetensors'; es_in = src + '/engram-small-fp8.safetensors'
if os.path.exists(es_in) and (not os.path.exists(es_out) or os.path.islink(es_out) or os.environ.get('C676_REDO_ENGRAM') or os.path.getmtime(es_out) < os.path.getmtime(es_in)):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), 'tools', 'ds41'))
    import dequant as dq, numpy as np
    f, h, base = hdr(es_in); h.pop('__metadata__', None)
    def rd(k):
        t = h[k]; a, b = t['data_offsets']; f.seek(base + a); return np.frombuffer(f.read(b - a), np.uint8).reshape(t['shape'] if t['dtype'].startswith('F8') else (b - a,))
    ents = []
    for k, t in h.items():
        if k.endswith('.engram.wkv.scale'): continue
        if t['dtype'] == 'F8_E4M3':
            w = rd(k); sc = rd(k[:-len('.weight')] + '.scale'); fl = dq.fp8_block_dequant(w, sc.reshape(h[k[:-len('.weight')] + '.scale']['shape']))
            ents.append((k, 'BF16', t['shape'], dq.f32_to_bf16_bits(fl).tobytes()))
        elif t['dtype'] == 'BF16':  # q_weight / k_weight: the engine wants F32 (exact widening)
            u = rd(k).view(np.uint16).astype(np.uint32) << 16
            ents.append((k, 'F32', t['shape'], u.view(np.float32).tobytes()))
        else:
            ents.append((k, t['dtype'], t['shape'], rd(k).tobytes()))
    hh = {'__metadata__': {'format': 'pt', 'c676': 'engram small, wkv fp8->bf16'}}; off = 0
    for k, dt, sh, b in ents: hh[k] = {'dtype': dt, 'shape': sh, 'data_offsets': [off, off + len(b)]}; off += len(b)
    hj = json.dumps(hh, separators=(',', ':')).encode(); hj += b' ' * ((8 - len(hj) % 8) % 8)
    if os.path.lexists(es_out) and os.path.islink(es_out): os.remove(es_out)
    with open(es_out + '.tmp', 'wb') as o:
        o.write(struct.pack('<Q', len(hj))); o.write(hj)
        for k, dt, sh, b in ents: o.write(b)
    os.replace(es_out + '.tmp', es_out); print('engram-small bf16 written')
for p in sorted(os.listdir(src)):
    if p.startswith('.') or p.startswith('trunk-') or p in ('top.safetensors', 'manifest.json', 'SHA256SUMS', 'engram-small-fp8.safetensors'): continue
    d = f'{dst}/{p}'
    if not os.path.lexists(d): os.symlink(os.path.join(src, p), d)
if not os.path.exists(dst + '/config.json'):
    if not os.path.exists(cfgsrc): sys.exit('iq_prep_model: no config.json in ' + src + ' and none at ' + cfgsrc)
    os.symlink(cfgsrc, dst + '/config.json')
print('prepared', dst, len(os.listdir(dst)), 'entries')
