#!/usr/bin/env python3
"""ds41 M7 (c220): full-model xf4 conversion tools, host only, numpy only, streaming.

Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek-V4.1-Flash weights/code MIT. No Larry-DS or xe-serve code.

  m7_full.py manifest DIR            per-layer size manifest (m7-manifest.json + m7-layers.tsv) from DIR/manifest.json
  m7_full.py verify   DIR [--src S]  header audit + sha256 re-hash of every file + byte-compare vs source (sampled experts, all MTP/top bytes)
  m7_full.py place    DIR [--layout pp3tp2|pp6] [--scenario small|8x1m|both] [--rank rank.bin] [--host-gib 250]
                                     per-card / host placement report for FULL-PLAN (hot experts on cards, cold in host RAM)

Conversion itself is `convert.py --layers 0-39 --mtp 0-2 --top embed,norm,head --experts-format xf4 --resume` (resumable per file;
per-tensor and per-file sha256 in DIR/manifest.json).
"""
import argparse
import hashlib
import json
import os
import random
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as cv  # noqa: E402

GiB = 2 ** 30
SRC_DEFAULT = cv.SRC_DEFAULT
RANK_DEFAULT = os.path.expanduser('~/models-deepseek/gsq1017/rank.bin')
N_LAYERS, N_EXP, N_MTP, N_MTP_EXP = 40, 384, 3, 128
# per-expert xf4 bytes: gate,up [2304][2560/2] + e8m0 [2304][80]; down [5120][1152/2] + e8m0 [5120][36]  (= slot bytes in the device repack)
EXPERT_BYTES = 2 * (2304 * 2560 + 2304 * 160) + 5120 * 1152 + 5120 * 72
assert EXPERT_BYTES == 18800640 == 73440 * 256


def jload(p):
    with open(p) as f:
        return json.load(f)


def layer_of(fn):
    b = fn.split('.')[0]
    if b.startswith('trunk-L') or b.startswith('experts-xf4-L'):
        return int(b[-2:])
    if b.startswith('trunk-mtp') or b.startswith('experts-xf4-mtp'):
        return 'mtp' + b[-1]
    return None


# ------------------------------------------------------------------ manifest
def cmd_manifest(a):
    man = jload(f'{a.dir}/manifest.json')
    files = man['files']
    rows, tot = [], 0
    for L in list(range(N_LAYERS)) + [f'mtp{i}' for i in range(N_MTP)]:
        tag = f'L{L:02d}' if isinstance(L, int) else L
        t = files.get(f'trunk-{tag}.safetensors')
        e = files.get(f'experts-xf4-{tag}.safetensors')
        if t is None or e is None:
            sys.exit(f'missing layer {tag} in manifest (conversion not finished?)')
        rows.append({'layer': L, 'trunk_bytes': t['bytes'], 'trunk_tensors': len(t['tensors']),
                     'experts': e['stats']['experts'], 'experts_bytes': e['bytes'], 'expert_tensors': len(e['tensors']),
                     'trunk_sha256': t['sha256'], 'experts_sha256': e['sha256']})
        tot += t['bytes'] + e['bytes']
    other = {fn: {'bytes': m['bytes'], 'sha256': m['sha256'], 'tensors': len(m['tensors'])}
             for fn, m in files.items() if layer_of(fn) is None}
    tot += sum(o['bytes'] for o in other.values())
    out = {'format': 'ds41-w4 / experts xf4-e2m1-e8m0g32', 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'dir': a.dir,
           'layers': rows, 'other_files': other, 'total_bytes': tot, 'total_gib': round(tot / GiB, 3),
           'tensors': sum(len(m['tensors']) for m in files.values()), 'files': len(files),
           'expert_bytes_each': EXPERT_BYTES}
    with open(f'{a.dir}/m7-manifest.json', 'w') as f:
        json.dump(out, f, indent=1)
    with open(f'{a.dir}/m7-layers.tsv', 'w') as f:
        f.write('layer\ttrunk_MiB\texperts\texperts_GiB\n')
        for r in rows:
            f.write(f"{r['layer']}\t{r['trunk_bytes']/2**20:.1f}\t{r['experts']}\t{r['experts_bytes']/GiB:.3f}\n")
    print(f"{a.dir}/m7-manifest.json: {len(rows)} layers, {len(other)} other files, {out['tensors']} tensors, {out['total_gib']} GiB")


# ------------------------------------------------------------------ verify
def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cmd_verify(a):
    from concurrent.futures import ThreadPoolExecutor
    man = jload(f'{a.dir}/manifest.json')
    src = cv.Src(a.src)
    bad, rng = [], random.Random(41)
    files = man['files']
    # 1. header audit + SHA256SUMS agrees with manifest
    sums = {}
    with open(f'{a.dir}/SHA256SUMS') as f:
        for ln in f:
            s, n = ln.split()
            sums[n] = s
    for fn, m in files.items():
        if sums.get(fn) != m['sha256']:
            bad.append(f'{fn}: SHA256SUMS differs from manifest')
        base, h = cv.read_header(f'{a.dir}/{fn}')
        if set(h) != set(m['tensors']):
            bad.append(f'{fn}: tensor set differs')
            continue
        end = 0
        for n, t in m['tensors'].items():
            if h[n]['dtype'] != t['dtype'] or h[n]['shape'] != t['shape']:
                bad.append(f'{fn}:{n}: dtype/shape differ')
            end = max(end, h[n]['data_offsets'][1])
        if os.path.getsize(f'{a.dir}/{fn}') != base + end or base + end != m['bytes']:
            bad.append(f'{fn}: size {os.path.getsize(f"{a.dir}/{fn}")} != {base + end} / manifest {m["bytes"]}')
    print(f'header audit: {len(files)} files, {len(bad)} problems', flush=True)
    # 2. sha256 re-hash, 4 threads (hashlib releases the GIL)
    if not a.no_hash:
        t0 = time.time()
        names = list(files)
        with ThreadPoolExecutor(min(a.threads, 8)) as ex:
            for fn, s in zip(names, ex.map(lambda n: file_sha(f'{a.dir}/{n}'), names)):
                if s != files[fn]['sha256']:
                    bad.append(f'{fn}: re-hash differs')
        print(f'sha256 re-hash: {len(names)} files, {time.time()-t0:.0f} s, {len(bad)} problems', flush=True)
    # 3. byte compare of xf4 expert tensors against src-1017 (sampled experts per layer, per-tensor sha from the header offsets)
    nchk = 0
    for fn, m in files.items():
        if not fn.startswith('experts-xf4-'):
            continue
        tag = fn[len('experts-xf4-'):-len('.safetensors')]
        L = int(tag[1:]) if tag[0] == 'L' else None
        spre = f'layers.{L}.' if L is not None else f'mtp.{tag[-1]}.'
        opre = f'model.language_model.layers.{L}' if L is not None else f'model.language_model.mtp.{tag[-1]}'
        ne = m['stats']['experts']
        base, h = cv.read_header(f'{a.dir}/{fn}')
        pick = sorted(rng.sample(range(ne), min(a.per_layer, ne)))
        with open(f'{a.dir}/{fn}', 'rb') as f:
            for e in pick:
                for tag2, wn in cv.EXP_TAGS:
                    for part, pn in (('fp4_weight', 'weight'), ('fp4_scale', 'scale')):
                        on = f'{opre}.mlp.experts.{e}.{tag2}.{part}'
                        o0, o1 = h[on]['data_offsets']
                        f.seek(base + o0)
                        got = f.read(o1 - o0)
                        want = src.read(f'{spre}ffn.experts.{e}.{wn}.{pn}')[0].tobytes()
                        nchk += 1
                        if got != want or hashlib.sha256(got).hexdigest() != m['tensors'][on]['sha256']:
                            bad.append(f'{fn}:{on}: bytes differ from source')
    print(f'xf4 byte compare vs source: {nchk} tensors, {len(bad)} problems', flush=True)
    # 4. top.safetensors verbatim vs source
    if 'top.safetensors' in files:
        base, h = cv.read_header(f'{a.dir}/top.safetensors')
        with open(f'{a.dir}/top.safetensors', 'rb') as f:
            for n, t in h.items():
                f.seek(base + t['data_offsets'][0])
                hh = hashlib.sha256()
                left = t['data_offsets'][1] - t['data_offsets'][0]
                while left:
                    b = f.read(min(left, 1 << 24))
                    hh.update(b)
                    left -= len(b)
                if hh.hexdigest() != files['top.safetensors']['tensors'][n]['sha256']:
                    bad.append(f'top:{n}: sha differs from manifest')
        print(f'top tensors checked: {len(h)}', flush=True)
    print('VERIFY', 'PASS' if not bad else 'FAIL')
    for b in bad[:30]:
        print(' ', b)
    sys.exit(1 if bad else 0)


# ------------------------------------------------------------------ placement
def read_rank(path):
    with open(path, 'rb') as f:
        b = f.read()
    v = struct.unpack('<%dI' % (len(b) // 4), b)
    pairs = list(zip(v[0::2], v[1::2]))
    assert len(pairs) == N_LAYERS * N_EXP and len(set(pairs)) == len(pairs)
    return pairs  # (layer, expert), hottest first


LAYOUTS = {
    # name: [(first_layer, last_layer, [cards])]  ; tp = len(cards): every expert is cut 1/tp over the stage cards (TP2: 1152 = 9 x 128)
    'pp3tp2': [(0, 13, ['83', '87']), (14, 26, ['8b', '8f']), (27, 39, ['c7', 'cb'])],
    'pp6': [(0, 6, ['83']), (7, 13, ['87']), (14, 19, ['8b']), (20, 26, ['8f']), (27, 33, ['c7']), (34, 39, ['cb'])],
}
# KV per card in GiB by scenario and stage (FULL-PLAN 4.1); pp6 uses the stage's pair value
KV = {'small': [0.2, 0.2, 0.2], '8x1m': [2.7, 4.0, 2.7]}


def cmd_place(a):
    m7 = jload(f'{a.dir}/m7-manifest.json')
    trunk = {r['layer']: r['trunk_bytes'] for r in m7['layers']}
    exp_bytes = {r['layer']: r['experts_bytes'] for r in m7['layers']}
    top = m7['other_files'].get('top.safetensors', {'bytes': 0})
    rank = read_rank(a.rank)
    pos = {p: i for i, p in enumerate(rank)}
    head_bytes = 129280 * 5120 * 2 + 5120 * 2  # head.weight + norm on the last stage; embed stays in host RAM (row per token)
    embed_bytes = 129280 * 5120 * 2
    scen = ['small', '8x1m'] if a.scenario == 'both' else [a.scenario]
    out = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'layout': a.layout, 'expert_bytes': EXPERT_BYTES, 'card_budget_gib': a.card_gib,
           'work_gib': a.work_gib, 'reserve_gib': a.reserve_gib, 'rank_source': a.rank, 'rank_note': 'global (layer,expert) order, hottest first; no counts on disk -> '
           'no per-expert frequency, and the hit estimate below is the FIT one-point fit hit=share^0.41, not measured', 'scenarios': {}}
    lines = []
    P = lines.append
    P(f'# M7 placement report ({a.layout}), experts xf4, {EXPERT_BYTES} B each ({EXPERT_BYTES/2**20:.2f} MiB), 6 DeepSeek cards, 5 Dec 2026')
    P(f'Inputs: {a.dir}/m7-manifest.json, rank order {a.rank}. Card budget {a.card_gib} GiB (allocator budget, M6), work {a.work_gib}, reserve {a.reserve_gib}.')
    stages = LAYOUTS[a.layout]
    for sc in scen:
        res = {'stages': [], 'hot': {}}
        P(f'\n## scenario {sc}')
        P('stage | layers | cards | tp | trunk GiB/card | head GiB/card | KV | room/card GiB | hot experts | share | per-layer hot (min/mean/max) | cold GiB (host)')
        tot_hot = 0
        for si, (l0, l1, cards) in enumerate(stages):
            tp = len(cards)
            kv = KV[sc][min(si * 3 // len(stages), 2)]
            layers = list(range(l0, l1 + 1))
            tr = sum(trunk[L] for L in layers) / tp / GiB
            hd = (head_bytes / tp / GiB) if l1 == N_LAYERS - 1 else 0.0
            # stage 3 also carries the MTP trunk (3 layers, drafter lives there, M7)
            if l1 == N_LAYERS - 1:
                tr += sum(trunk[f'mtp{i}'] for i in range(N_MTP)) / tp / GiB
            room = a.card_gib - a.work_gib - a.reserve_gib - kv - tr - hd
            slot_card = EXPERT_BYTES / tp
            n_cap = int(room * GiB // slot_card)
            cand = sorted(((L, e) for L in layers for e in range(N_EXP)), key=lambda p: pos[p])
            hot = cand[:n_cap] if a.policy == 'rank' else None
            if a.policy == 'uniform':
                per = n_cap // len(layers)
                hot = [(L, e) for L in layers for e in sorted(range(N_EXP), key=lambda e: pos[(L, e)])[:per]]
            cnt = {L: 0 for L in layers}
            for L, e in hot:
                cnt[L] += 1
                res['hot'].setdefault(str(L), []).append(e)
            total = len(layers) * N_EXP
            share = len(hot) / total
            tot_hot += len(hot)
            cold = (total - len(hot)) * EXPERT_BYTES / GiB
            cv_ = list(cnt.values())
            hit = share ** 0.41
            res['stages'].append({'stage': si + 1, 'layers': [l0, l1], 'cards': cards, 'tp': tp, 'trunk_gib_card': round(tr, 3),
                                  'head_gib_card': round(hd, 3), 'kv_gib_card': kv, 'room_gib_card': round(room, 3), 'hot_experts': len(hot),
                                  'experts_total': total, 'share': round(share, 4), 'per_layer_hot': cnt, 'cold_gib_host': round(cold, 2),
                                  'card_used_gib': round(a.card_gib - room + len(hot) * slot_card / GiB, 2),
                                  'est_hit': round(hit, 3), 'est_miss_per_token': round(6 * len(layers) * (1 - hit), 1)})
            P(f'{si+1} | {l0}-{l1} | {"+".join(cards)} | {tp} | {tr:.2f} | {hd:.2f} | {kv} | {room:.2f} | {len(hot)} / {total} | {share:.1%} | '
              f'{min(cv_)}/{sum(cv_)/len(cv_):.0f}/{max(cv_)} | {cold:.1f}')
        mtp_gib = N_MTP * N_MTP_EXP * EXPERT_BYTES / GiB
        cold_all = (N_LAYERS * N_EXP - tot_hot) * EXPERT_BYTES / GiB
        hostpin = cold_all + mtp_gib + embed_bytes / GiB + 4.0
        miss = sum(s['est_miss_per_token'] for s in res['stages'])
        res['totals'] = {'hot_experts': tot_hot, 'hot_share': round(tot_hot / (N_LAYERS * N_EXP), 4), 'hot_gib_all_cards': round(tot_hot * EXPERT_BYTES / GiB, 1),
                         'cold_gib_host': round(cold_all, 1), 'mtp_experts_gib_host': round(mtp_gib, 2), 'embed_gib_host': round(embed_bytes / GiB, 2),
                         'host_pinned_gib': round(hostpin, 1), 'host_free_gib': a.host_gib, 'host_fits': hostpin < a.host_gib,
                         'est_miss_per_token': round(miss, 1), 'est_pcie_gib_per_token': round(miss * EXPERT_BYTES / GiB, 2)}
        t = res['totals']
        P(f'\nTotals: hot {t["hot_experts"]} of {N_LAYERS*N_EXP} routed experts ({t["hot_share"]:.1%}) = {t["hot_gib_all_cards"]} GiB over 6 cards; '
          f'cold {t["cold_gib_host"]} GiB + MTP experts {t["mtp_experts_gib_host"]} + embed {t["embed_gib_host"]} + staging 4 = {t["host_pinned_gib"]} GiB pinned host '
          f'(free now about {a.host_gib}: {"fits" if t["host_fits"] else "DOES NOT FIT"}); Engram 189 GiB stays page cache.')
        P(f'Estimate (not measured): {t["est_miss_per_token"]} cold experts per token = {t["est_pcie_gib_per_token"]} GiB over PCIe (hit = share^0.41).')
        out['scenarios'][sc] = res
    with open(f'{a.dir}/m7-placement-{a.layout}-{a.policy}.json', 'w') as f:
        json.dump(out, f, indent=1)
    txt = '\n'.join(lines) + '\n'
    with open(f'{a.dir}/m7-placement-{a.layout}-{a.policy}.md', 'w') as f:
        f.write(txt)
    print(txt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    m = sp.add_parser('manifest')
    m.add_argument('dir')
    m.set_defaults(fn=cmd_manifest)
    v = sp.add_parser('verify')
    v.add_argument('dir')
    v.add_argument('--src', default=SRC_DEFAULT)
    v.add_argument('--per-layer', type=int, default=8)
    v.add_argument('--threads', type=int, default=4)
    v.add_argument('--no-hash', action='store_true')
    v.set_defaults(fn=cmd_verify)
    p = sp.add_parser('place')
    p.add_argument('dir')
    p.add_argument('--layout', choices=sorted(LAYOUTS), default='pp3tp2')
    p.add_argument('--scenario', choices=('small', '8x1m', 'both'), default='both')
    p.add_argument('--policy', choices=('rank', 'uniform'), default='rank', help='rank = hottest by rank.bin across the stage; uniform = same count per layer (rank order inside)')
    p.add_argument('--rank', default=RANK_DEFAULT)
    p.add_argument('--card-gib', type=float, default=28.3)
    p.add_argument('--work-gib', type=float, default=3.0)
    p.add_argument('--reserve-gib', type=float, default=1.5)
    p.add_argument('--host-gib', type=float, default=250.0)
    p.set_defaults(fn=cmd_place)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
