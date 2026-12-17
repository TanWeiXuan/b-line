#!/usr/bin/env python3
"""Byte / size projections for DeepSeek-V4.1-Flash on 6 x B70 (host only, no device access).

Reproduces the FIT numbers (GiB = 2^30): experts int4 g128 261.0, MXFP4 268.9, GSQ pack 153.0, 6 cards 191.1 (6 x 31.85).
`--measured DIR` adds what a real converted directory (manifest.json) measures and projects it to the full model.
"""
import argparse
import json
import os
import sys

GiB = 2 ** 30
NL, NE, H, I, MTP_L, MTP_E = 40, 384, 5120, 2304, 3, 128
CARD = 31.85          # GiB free per B70 (FIT.md)
NCARD = 6
P_EXP = NL * NE * 3 * H * I
P_MTP = MTP_L * MTP_E * 3 * H * I
GSQ_MEASURED_GIB = 153.0

FORMATS = [  # name, bits per weight incl. scales
    ('MXFP4 native (e2m1 + e8m0/32)', 4.25),
    ('int4 g128 fp16 scale (ds41-w4, chosen v1)', 4 + 16 / 128),
    ('ds41-w4 as stored (adds qzeros I32 0.031 bpw)', 4 + 16 / 128 + 4 / 128),
    ('int3 g128 fp16 scale', 3 + 16 / 128),
    ('int3 g64 fp16', 3 + 16 / 64),
    ('Q3_K class', 3.4375),
    ('int2 g32 fp16 scale', 2.5),
    ('GSQ mixed pack (measured 153.0 GiB)', GSQ_MEASURED_GIB * GiB * 8 / P_EXP),
    ('Q2_0 / int2 g64', 2.25),
]


def gib(b):
    return b / GiB


def trunk_bytes_bf16():
    """Dense trunk of the 40 layers + MTP, stored as ds41-w4 trunk (FP8 dequantised to BF16), from known shapes (SPEC 2)."""
    attn = 1280 * 5120 + 32768 * 1280 + 512 * 5120 + 8192 * 4096 + 5120 * 8192
    shared = 3 * H * I
    gate = NE * H
    hc = 2 * 24 * 20480 * 4 + 2 * 24 * 4 + 2 * 3 * 4          # f32
    small = 2 * H * 2 + 1280 * 2 + 512 * 2 + 64 * 4 + NE * 4 * 2  # norms, sink, bias, bias_vl
    comp = 4 * 512 * 5120 * 2 + 3 * 512 * 5120 * 2 + 4 * 512 * 2   # compressor wkv(4 layers) wgate(3) norm
    idx = 8 * (4096 * 1280 + 32 * 5120 * 2) + 4 * (128 * 512 * 2 + 128 * 2)  # wq_b bf16, weights_proj, owners wk+norm
    per_layer = (attn + shared) * 2 + gate * 2 + hc + small
    total = NL * per_layer + comp + idx
    return total


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--measured', help='converted output dir with manifest.json')
    ap.add_argument('--json', action='store_true')
    return ap.parse_args()


def main():
    a = parse()
    out = {'routed_params_B': P_EXP / 1e9, 'cards': {'per_card_gib': CARD, 'n': NCARD, 'total_gib': CARD * NCARD}, 'formats': []}
    print(f'routed expert params {P_EXP/1e9:.1f} B (main stack), MTP experts {P_MTP/1e9:.2f} B')
    print(f'cards: {NCARD} x {CARD} GiB = {CARD*NCARD:.1f} GiB')
    print(f'{"format":44s} {"bpw":>6s} {"experts GiB":>12s} {"per layer":>10s} {"per card (TP6)":>15s} {"MTP exp GiB":>12s} (experts only, before KV/work space)')
    for n, b in FORMATS:
        g = P_EXP * b / 8 / GiB
        m = P_MTP * b / 8 / GiB
        out['formats'].append({'name': n, 'bpw': b, 'experts_gib': g, 'per_layer_gib': g / NL, 'per_card_gib': g / NCARD, 'mtp_gib': m})
        print(f'{n:44s} {b:6.3f} {g:12.1f} {g/NL:10.2f} {g/NCARD:15.2f} {m:12.2f} {"experts-only share < 1 card" if g/NCARD < CARD else "NO (> 1 card)"}')
    tr = trunk_bytes_bf16() / GiB
    emb = 129280 * 5120 * 2 / GiB
    print(f'\ndense trunk bf16 (40 layers, ~): {tr:.2f} GiB; embed bf16 {emb:.2f}; head bf16 {emb:.2f}; engram tables referenced in place 2 x 94.4')
    v1 = P_EXP * (4 + 16 / 128 + 4 / 128) / 8 / GiB
    print('\nv1 (ds41-w4 as stored): experts int4 g128 + qzeros =', f'{v1:.1f} GiB; per card if TP6: {v1/NCARD:.1f} GiB + trunk/6 {tr/NCARD:.1f} + head/6 {emb/NCARD:.2f}'
          f' = {v1/NCARD+tr/NCARD+emb/NCARD:.1f} GiB vs {CARD} per card')
    print('   -> before KV (7.0 GiB/card for 8 x 1M fp4), work space (3.0) and drafter: does NOT fit; cold experts in host RAM (D4)')
    room = 15.6 * NCARD
    print(f'   FIT scenario A (KV 8 x 1M fp4 replicated, drafter int4): room for experts {room:.1f} GiB = {room/v1*100:.0f}% of v1 experts on cards, rest in host RAM;'
          f' GSQ-class 2.4 bpw tiers (v3) = {GSQ_MEASURED_GIB:.0f} GiB -> {min(1.0, room/GSQ_MEASURED_GIB)*100:.0f}% on cards (C: KV spill 130 GiB room -> 85%)')
    out['v1'] = {'experts_gib': v1, 'per_card_gib': v1 / NCARD, 'trunk_gib': tr, 'head_gib': emb}
    if a.measured:
        with open(os.path.join(a.measured, 'manifest.json')) as f:
            mf = json.load(f)
        ex = {k: v for k, v in mf['files'].items() if k.startswith('experts-L')}
        if ex:
            sz = sum(v['bytes'] for v in ex.values())
            n = len(ex)
            print(f'\nmeasured: {n} converted expert layers = {gib(sz):.3f} GiB ({gib(sz)/n:.3f} GiB/layer) -> x{NL} = {gib(sz)/n*NL:.1f} GiB;'
                  f' per card TP6 {gib(sz)/n*NL/NCARD:.2f} GiB')
            out['measured'] = {'layers': n, 'gib': gib(sz), 'projected_full_gib': gib(sz) / n * NL, 'projected_per_card_gib': gib(sz) / n * NL / NCARD}
        tr_ = {k: v for k, v in mf['files'].items() if k.startswith('trunk-')}
        if tr_:
            sz = sum(v['bytes'] for v in tr_.values())
            n = len(tr_)
            print(f'measured: {n} trunk layers = {gib(sz):.3f} GiB ({gib(sz)/n:.3f}/layer) -> x{NL} ~ {gib(sz)/n*NL:.1f} GiB (model with compressors/indexers differs slightly)')
    if a.json:
        print(json.dumps(out))


if __name__ == '__main__':
    main()
