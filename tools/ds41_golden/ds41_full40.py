#!/usr/bin/env python3
"""Evidence run: ALL 40 layers of DeepSeek's reference code (CPU, prefill only, streamed layer by layer) on a short
chat prompt, to see whether the next token is sensible. Settles the FP4 nibble order on a real forward: a wrong
order would give garbage. Host only, no GPU.

Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek code and weights are MIT (see NOTICE).

Differences from the 2-layer golden run, all forced by the files we have on this box:
  * experts are loaded lazily (only the routed ones are read and dequantised),
  * Engram layers 1 and 14: shards 47-48 of src-1017 are absent, so wkv/q_weight/k_weight come from the converter's
    engram-small.safetensors (bf16, from the GSQ GGUF) and the two 95 GiB tables are read row by row from
    m1/engram-tables (symlinks to the huihui GSQ copy). wkv runs as a plain bf16 matmul (no fp8 activation quant).
    These come from a different checkpoint family than src-1017, so tiny differences are expected.
  usage: ds41_full40.py --out DIR --nibble lo|hi [--prompts p0,p3]
"""
import argparse, gc, json, math, os, struct, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
import ds41_golden as G      # also sets sys.path for shim / vendor
import numpy as np
import torch
import torch.nn as nn
import kernel as KS
import model as M
import engram as EG

M1 = os.environ.get("DS41_M1", os.path.expanduser("~/octoserver-tests/xenithium-upgrades/xen-ds41-data/m1"))


class OneFile:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.base = 8 + n

    def get(self, name):
        e = self.h[name]
        a, b = e["data_offsets"]
        buf = np.fromfile(self.path, dtype=np.uint8, count=b - a, offset=self.base + a)
        return torch.from_numpy(buf).view(G.DT[e["dtype"]]).reshape(e["shape"])

    def has(self, name):
        return name in self.h


class SmallSrc:
    """engram wkv / q_weight / k_weight: the converter's engram-small.safetensors (layer 1 only on disk today), the rest
    straight from the GSQ GGUF header with part A's minimal reader (F16/F32 only)."""
    def __init__(self, path, gguf_path, reader_py):
        self.f = OneFile(path)
        import importlib.util
        sp = importlib.util.spec_from_file_location("gguf_small", reader_py)
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        self.gg = m.Gguf(gguf_path)

    def get(self, key):
        if self.f.has(key):
            return self.f.get(key)
        L = int(key.split(".")[1])
        gn = {"wkv.weight": f"blk.{L}.engram_kv.weight", "q_weight": f"blk.{L}.engram_q_norm.weight",
              "k_weight": f"blk.{L}.engram_k_norm.weight"}[key.split(".engram.")[1]]
        return torch.from_numpy(self.gg.read(gn).astype(np.float32)).contiguous()


class LazyEngramEmbedding(nn.Module):
    """Same maths as ParallelEngramEmbedding.forward, rows read from the table file on demand."""
    tables = {}

    def __init__(self, num_embeddings, dim):
        super().__init__()
        self.num_embeddings, self.dim, self.block_size = num_embeddings, dim, 32
        self.mm = None

    def attach(self, path, lid):
        f = OneFile(path)
        w = f.h[f"layers.{lid}.engram.embed.weight"]["data_offsets"]
        s = f.h[f"layers.{lid}.engram.embed.scale"]["data_offsets"]
        self.w = np.memmap(path, dtype=np.uint8, mode="r", offset=f.base + w[0], shape=(self.num_embeddings, self.dim))
        self.s = np.memmap(path, dtype=np.uint8, mode="r", offset=f.base + s[0], shape=(self.num_embeddings, self.dim // 32))

    def forward(self, indices):
        flat = indices.reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        u = uniq.numpy()
        wv = torch.from_numpy(np.ascontiguousarray(self.w[u])).view(torch.float8_e4m3fn).float()
        sv = torch.from_numpy(np.ascontiguousarray(self.s[u])).view(torch.float8_e8m0fnu).float()
        vals = (wv.unflatten(-1, (-1, 32)) * sv.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return vals[inv].reshape(*indices.shape, self.dim)


class LazyExperts(nn.Module):
    def __init__(self, src, lid, args):
        super().__init__()
        self.src, self.lid, self.args, self.cache = src, lid, args, {}

    def __getitem__(self, i):
        if i in self.cache:
            return self.cache[i]
        a = self.args
        e = M.Expert(a.dim, a.moe_inter_dim, dtype=torch.float4_e2m1fn_x2, swiglu_limit=a.swiglu_limit)
        for w in ("w1", "w2", "w3"):
            t, _ = self.src.get(f"layers.{self.lid}.ffn.experts.{i}.{w}.weight")
            getattr(e, w).weight.data.view(torch.uint8).copy_(t)
            s, _ = self.src.get(f"layers.{self.lid}.ffn.experts.{i}.{w}.scale")
            getattr(e, w).scale.data.view(torch.uint8).copy_(s.view(torch.uint8))
        self.cache[i] = e
        return e


def build_layer(lid, args, layout, src, small):
    blk = M.Block(lid, args, layout)
    if blk.engram is not None:  # wkv comes from the small file as bf16: plain matmul, no fp8 activation quant
        w = blk.engram.wkv
        blk.engram.wkv = M.Linear(w.in_features, w.out_features, dtype=torch.bfloat16)
    for n, p in blk.named_parameters():
        if ".experts." in n:
            continue
        key = f"layers.{lid}.{n}"
        if n.startswith("engram."):
            t = small.get(key)
            if n.endswith("_weight"):
                p.data = t.float().clone()  # keep fp32 (the reference multiplies them in fp32)
            else:
                p.data.copy_(t.to(p.dtype))
            continue
        if n == "attn.wo_a.weight":
            w, _ = src.get(key); s, _ = src.get(f"layers.{lid}.attn.wo_a.scale")
            p.data.copy_(G.deq_fp8(w, s).to(torch.bfloat16))
            continue
        t, _ = src.get(key)
        if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            p.data.view(torch.uint8).copy_(t.view(torch.uint8))
        else:
            p.data.copy_(t.to(p.dtype))
    blk.ffn.experts = LazyExperts(src, lid, args)
    return blk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nibble", default="lo")
    ap.add_argument("--prompts", default="p0,p3")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--mscale", action="store_true", help="experiment: multiply softmax_scale by the YaRN mscale^2 on compressed layers")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(min(a.threads, 16)); torch.set_num_interop_threads(1)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "full40.log"), "a")
    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()

    KS.FAKEQUANT = True; KS.NIBBLE_ORDER = a.nibble
    torch.set_default_dtype(torch.bfloat16)
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn
    cfg = json.load(open(os.path.join(G.SRC, "config.json")))
    args = G.make_args(cfg, max_seq=1024)
    src = G.Src(G.SRC)
    small = SmallSrc(os.path.join(M1, "engram-small.safetensors"),
                     os.path.expanduser("~/models-deepseek/gsq1017-huihui/V41-GSQ-1017.gguf"),
                     os.path.expanduser("~/octoserver-tests/xenithium-upgrades/xen-ds41/tools/ds41/gguf_small.py"))
    M.ParallelEngramEmbedding = LazyEngramEmbedding
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(G.SRC, "tokenizer.json"))
    prompts = {p["id"]: p for p in G.build_prompts(tok)}
    layout = EG.EngramLayout.from_args(args)
    hs = EG.NgramHashState(args, layout, tok)
    emb = M.ParallelEmbedding(args.vocab_size, args.dim)
    emb.weight.data.copy_(src.get("embed.weight")[0])
    norm = M.RMSNorm(args.dim, args.norm_eps); norm.weight.data.copy_(src.get("norm.weight")[0])
    head = M.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
    head.weight.data.copy_(src.get("head.weight")[0].float())
    res = {}
    for pid in a.prompts.split(","):
        p = prompts[pid]
        ids = torch.tensor([p["ids"]])
        log(f"== {pid} nibble={a.nibble} tokens={ids.size(1)}")
        M.shared_attn.compress_kv = M.shared_attn.index_k = M.shared_attn.topk_idxs = M.shared_attn.candidates = None
        M.get_window_topk_idxs.cache_clear()
        with torch.inference_mode():
            hashes = hs(ids, 0)
            h = emb(ids).unsqueeze(2).repeat(1, 1, 4, 1)
            pre_mix = M.make_identity_pre_mix(h, 4)
            for lid in range(a.layers):
                t0 = time.time()
                blk = build_layer(lid, args, layout, src, small)
                if a.mscale and args.compress_ratios[lid] > 0:
                    ms = 0.1 * math.log(args.rope_factor) + 1.0
                    blk.attn.softmax_scale *= ms * ms
                if blk.engram is not None:
                    blk.engram.embed.attach(os.path.join(M1, "engram-tables", f"engram-L{lid}.safetensors"), lid)
                    h = blk.engram(h, hashes[:, :, blk.engram.layer_hash_index, :], None)
                h, pre_mix = blk(h, 0, pre_mix, None)
                bad = not torch.isfinite(h.float()).all()
                log(f"  layer {lid:2d} ratio {args.compress_ratios[lid]} experts_loaded {len(blk.ffn.experts.cache):3d} "
                    f"|h|max {float(h.float().abs().max()):.3g} finite={not bad} {time.time()-t0:.0f}s")
                last_blk = blk
                if bad:
                    break
                del blk; gc.collect()
            h = last_blk.hc_pre(h, pre_mix)
            logits = head(norm(h))[0].float()
        top = torch.topk(logits, 10)
        res[pid] = dict(prompt=p["messages"], top10=[[int(i), float(x), tok.decode([int(i)])] for i, x in zip(top.indices, top.values)])
        log(f"  {pid} top10: " + " | ".join(f"{t[2]!r} {t[1]:.2f}" for t in res[pid]["top10"]))
        json.dump(res, open(os.path.join(a.out, f"full40-{a.nibble}{a.tag}.json"), "w"), indent=1, ensure_ascii=False)
    log("done")


if __name__ == "__main__":
    main()
