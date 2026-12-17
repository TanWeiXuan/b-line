#!/usr/bin/env python3
# c220 fit arithmetic. All GiB = 2^30. Inputs from safetensors headers (headers-summary.txt), config.json, GSQ gguf summary.
GiB = 2**30
NL, NE, H, I = 40, 384, 5120, 2304
P_EXP = NL*NE*3*H*I                      # routed expert weights, main stack
P_MTP = 3*128*3*H*I                      # DSpark layers: 128 experts each
print('routed params %.1fB, per expert %.2fM, per layer-expert-set %.2fM' % (P_EXP/1e9, 3*H*I/1e6, NE*3*H*I/1e6))
fmts = {  # bits per weight (incl. scales)
 'MXFP4 native (e2m1 + e8m0/32)': 4.25,
 'int4 g128 fp16 scale (our W4)': 4.125,
 'int3 g32 (RTN-class, ~Q3_K)': 3.5,
 'Q3_K (GSQ hot tier)': 3.4375,
 'int3 g64': 3.25,
 'int3 g128 fp16 scale': 3.125,
 'int2 g32 fp16 scale': 2.5,
 'GSQ mixed pack (measured 153.0 GiB)': None,
 'Q2_0 / int2 g64': 2.25,
 'ternary PTQ1_0': 1.6875,
}
GSQ_EXP = 153.0*GiB*8/P_EXP
exp_gib = {}
for k,b in fmts.items():
    b = GSQ_EXP if b is None else b
    exp_gib[k] = P_EXP*b/8/GiB
    print('%-40s %5.3f bpw  experts %7.1f GiB  per layer %5.2f GiB  MTP experts %5.2f GiB' % (k,b,exp_gib[k],exp_gib[k]/NL,P_MTP*b/8/GiB))
# cards
CARD = 32e9/GiB            # 32 GB decimal = 29.8 GiB (live log: free 27.80 + 2.02 loaded = 29.82)
RES = 1.5
print('card %.2f GiB; 6 cards %.1f GiB (192 GB decimal)' % (CARD, 6*CARD))
# KV per 1M slot (config: kv sources 2,8,14 ratio 2; 20 ratio 1; index keys at the 4 sources; window ring 128 x 40 layers)
N = 1<<20
ent = 3*(N//2) + N
kv_fp4  = ent*288/GiB; ix = ent*68/GiB
ring_bf16 = 43*128*512*2/GiB
kv_bf16 = ent*1024/GiB
print('KV per 1M slot: comp fp4 %.3f + idx %.3f + ring %.4f = %.3f GiB ; bf16 comp %.2f GiB' % (kv_fp4, ix, ring_bf16, kv_fp4+ix+ring_bf16, kv_bf16+ix+ring_bf16))
kv1 = kv_fp4+ix+ring_bf16
print('8 slots: %.2f GiB (fp4) / Larry per-layer layout measured 55.75 GiB (6 cards log, 8 x 1M)' % (8*kv1))
# fixed per card
dense_total = 6.4        # attn FP8 4.8 + shared 1.32 + router .146 + hc .146 (+scales/norms)
head = 1.233             # bf16 head; embed 1.233 stays on host
mtp_nonexp = 0.75
def overhead(kv_total_per_card, drafter_exp_gib, ws=3.0):
    return dense_total/6 + 0.29*5/6 + head/6 + (mtp_nonexp+drafter_exp_gib)/6 + ws + RES + kv_total_per_card
print('\nPer-card overhead (everything but routed experts):')
scen = {
 'A  KV replicated on every card (MQA, 8x1M fp4), drafter int4': overhead(8*kv1, P_MTP*4.125/8/GiB),
 'B  KV bf16 comp (no fp4), drafter int4': overhead(8*(kv_bf16+ix+ring_bf16), P_MTP*4.125/8/GiB),
 'C  KV 8x1M spilled to host RAM (only 128K/slot resident)': overhead(8*kv1/8, P_MTP*4.125/8/GiB),
 'D  C + drafter experts 2.25 bpw': overhead(8*kv1/8, P_MTP*2.25/8/GiB),
}
for k,v in scen.items(): print('  %-62s %5.2f GiB  -> expert room %5.1f GiB/card, %6.1f GiB total' % (k,v,CARD-v,6*(CARD-v)))
print('\nExperts resident (share of all routed experts) and hot layers, by format and scenario')
cov = lambda f: min(1.0, f**0.41)   # fit to GSQ census: first 8 GiB of 153 (5.2%) = 29.9% of routed tokens
print('coverage fit: 5.2%% -> %.1f%% (census 29.9%%)' % (100*cov(8/153)))
step_bytes_exp = 40*6   # expert calls per token
for sk, ov in scen.items():
    room = 6*(CARD-ov)
    print('\n' + sk + '  (room %.0f GiB)' % room)
    for k in exp_gib:
        g = exp_gib[k]; f = min(1.0, room/g)
        miss = (1-cov(f))
        blob_mib = g*1024/15360
        gib_tok = miss*step_bytes_exp*blob_mib/1024
        print('   %-40s resident %5.1f%%  layers %4.1f  hit(rank-hot) %5.1f%%  host->card %5.2f GiB/token' % (k,100*f,f*40,100*cov(f),gib_tok))
# all-resident bpw
print()
for sk, ov in scen.items():
    room = 6*(CARD-ov)
    print('all-resident bpw allowed, %-60s %.2f bpw' % (sk, room*GiB*8/P_EXP))
# cards needed all-resident, int4 and MXFP4, KV sharded (total 8*kv1 once) 
for k in ('int4 g128 fp16 scale (our W4)','MXFP4 native (e2m1 + e8m0/32)'):
    for kvmode,kvtot in (('KV replicated',None),('KV sharded once',8*kv1)):
        for n in range(6,40):
            per_fixed = dense_total/n + head/n + (mtp_nonexp+P_MTP*4.125/8/GiB)/n + 3.0 + RES + (8*kv1 if kvtot is None else kvtot/n)
            if n*(CARD-per_fixed) >= exp_gib[k]:
                print('%s all-resident needs %d cards (%s)' % (k,n,kvmode)); break
# host RAM
eng = 2*(384006168*264)/GiB
print('\nengram tables: %.1f GiB on disk (2 x 384M rows x 264 B), 48 row reads/token = %.1f KB/token' % (eng, 48*264/1024))

# ---- two-tier designs: hottest experts int4 g128 in VRAM, the rest 2-bit-class in host RAM (read over PCIe on a miss)
print('\nTwo-tier (hot int4 g128 in VRAM, cold int2 in host) vs uniform, mass-weighted weight error (hit-share x err)')
E4, E3g32, E2g32, E2g64 = 0.0707, 0.1875, 0.3787, 0.4152
B4 = P_EXP*4.125/8/GiB/15360*1024   # MiB per expert
for sk in ('A  KV replicated on every card (MQA, 8x1M fp4), drafter int4', 'C  KV 8x1M spilled to host RAM (only 128K/slot resident)'):
    room = 6*(CARD-scen[sk])
    nhot = room*1024/B4; f = nhot/15360; c = cov(f)
    for cold_name, cold_bpw, cold_err in (('int2 g32 2.5bpw', 2.5, E2g32), ('Q2_0/int2 g64 2.25bpw', 2.25, E2g64)):
        blob = P_EXP*cold_bpw/8/GiB/15360*1024
        tr = (1-c)*240*blob/1024
        err = c*E4 + (1-c)*cold_err
        host = (15360-nhot)*blob/1024
        print('%-58s hot %5.0f experts (%.1f%%) hit %.1f%%  cold %-22s traffic %.2f GiB/tok  err %.3f  host pool %.0f GiB' % (sk[:58], nhot, 100*f, 100*c, cold_name, tr, err, host))
print('uniform references: int3 g32 err %.3f, int2 g32 %.3f; int4 g128 %.3f' % (E3g32, E2g32, E4))
