# Byte budget for DeepSeek-V4.1-Flash-1017 on 6 x B70 (31.85 GiB free each). No device access.
GiB=2**30
D=5120; I=2304; E=384; L=40; K=6
exp_params=L*E*3*D*I
print("routed expert params",exp_params/1e9,"B")
fmts={ "fp4 e2m1 g32 e8m0 (source, lossless)":4.25,
       "int4 g128 fp16 scale (engine today)":4+16/128,
       "int4 g128 fp8-e8m0-ish 8-bit scale":4+8/128,
       "int3 g128 fp16":3+16/128,
       "int3 g64 fp16":3+16/64,
       "live GSQ mix (Q3_K/Q2_0/PTQ1_0)":2.3961480034722222,
       "int2 g64 fp16":2+16/64,
       "int2 g128 fp16":2+16/128}
tot=6*31.85
for n,b in fmts.items():
    g=exp_params*b/8/GiB
    print(f"{n:42s} {b:6.3f} bpw {g:7.1f} GiB  ({g/tot*100:5.1f}% of 6 cards)  cards needed @26 GiB usable: {g/26:.1f}")
# dense per layer (1 byte/param fp8 or int8)
dense_attn=(1280*5120)+(32768*1280)+(512*5120)+(8192*4096)+(5120*8192)
shared=3*D*I
gate=384*D*2
hc=2*24*20480*4
print("attention params/layer",dense_attn/1e6,"M","shared",shared/1e6,"M")
dense_total_8bit=(dense_attn+shared)*L/GiB
print("dense attn+shared 8-bit",dense_total_8bit,"GiB; gates",gate*L/GiB,"hc",hc*L/GiB)
idx=4096*1280+32*5120*2 # per index layer approx
comp=512*5120*2*3+512*5120*2
emb=129280*5120*2/GiB
print("embed bf16",emb,"head bf16",emb,"head int8",emb/2)
dense_card_total=dense_total_8bit+gate*L/GiB+hc*L/GiB+ (8*(4096*1280)+8*32*5120*2+4*(128*512*2)+3*512*5120*2+4*512*5120*2)/GiB + emb/2 
print("trunk non-expert (8-bit, head int8, embed host)",dense_card_total)
# KV per sequence at 1M
N=1048576
kv_c=(3*(N//2)+N)*288
kv_i=(3*(N//2)+N)*68
win=40*128*(512+16)
print("KV 1M: compressed",kv_c/GiB,"index",kv_i/GiB,"window",win/GiB,"total",(kv_c+kv_i+win)/GiB,"GiB per sequence")
print("8 x 1M",8*(kv_c+kv_i+win)/GiB,"GiB total")
# MTP/DSpark
mtp_dense=3*(dense_attn+shared)/GiB
mtp_exp=3*128*3*D*I
print("MTP dense 8bit",mtp_dense,"GiB; MTP experts",mtp_exp/1e9,"B params; int4",mtp_exp*4.125/8/GiB,"GiB; 2.4bpw",mtp_exp*2.4/8/GiB)
# per-token decode bytes
for n,b in [("int4g128",4.125),("fp4src",4.25),("2.4",2.396)]:
    ex=L*K*3*D*I*b/8
    print(n,"routed bytes/token/row",ex/1e9,"GB")
print("dense/token", (dense_attn+shared)*L/1e9,"GB (8-bit) + head",129280*5120/1e9)
