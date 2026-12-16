#!/usr/bin/env python3
"""c537: the full40 evidence run (ds41_full40.py: ALL 40 layers of DeepSeek's reference code on the CPU, prefill, nibble lo, fake quant on)
with the per-layer taps the m3 card runner dumps: the 4 hyper-connection streams after every layer ("layers.L/out_h", bf16 [T][4*D]),
the unique routed experts of every layer, and the final logits of the last token. Host only, no GPU. Writes one safetensors per prompt:
  OUT/full40-taps-<prompt>.safetensors   embed/ids I64 [T], layers.L/out_h BF16 [T, 4*D], layers.L/pre_mix F32 [T, 4], layers.L/experts I64 [n_unique],
                                         final/logits F32 [vocab]
usage (octo, CPU, pinned): ds41_full40_taps.py --out DIR --prompts p0,p3
Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek code and weights are MIT (see NOTICE)."""
import argparse, json, os, struct, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ds41_full40 as F  # noqa: E402  (also imports ds41_golden, which sets the vendor / shim path)
G, M, KS, EG = F.G, F.M, F.KS, F.EG
import numpy as np  # noqa: E402
import torch  # noqa: E402


def write_st(path, tensors):
    """tensors: name -> (dtype string, shape list, raw bytes). Plain safetensors writer (header, 8-byte aligned)."""
    header, off, blobs = {}, 0, []
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--max-seq", type=int, default=1024, help="the reference's max_seq_len (ds41_full40.py uses 1024; pL has 1,724 tokens: 2048)")
    a = ap.parse_args()
    torch.set_num_threads(min(a.threads, 16)); torch.set_num_interop_threads(1)
    os.makedirs(a.out, exist_ok=True)

    def log(s):
        print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)

    KS.FAKEQUANT = True; KS.NIBBLE_ORDER = "lo"
    torch.set_default_dtype(torch.bfloat16)
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn
    cfg = json.load(open(os.path.join(G.SRC, "config.json")))
    args = G.make_args(cfg, max_seq=a.max_seq)
    src = G.Src(G.SRC)
    small = F.SmallSrc(os.path.join(F.M1, "engram-small.safetensors"),
                       os.path.expanduser("~/models-deepseek/gsq1017-huihui/V41-GSQ-1017.gguf"),
                       os.path.expanduser("~/octoserver-tests/xenithium-upgrades/xen-ds41/tools/ds41/gguf_small.py"))
    M.ParallelEngramEmbedding = F.LazyEngramEmbedding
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
    for pid in a.prompts.split(","):
        p = prompts[pid]
        ids = torch.tensor([p["ids"]])
        T = ids.size(1)
        log(f"== {pid} nibble=lo tokens={T}")
        out = {"embed/ids": ("I64", [T], np.asarray(p["ids"], dtype=np.int64).tobytes())}
        M.shared_attn.compress_kv = M.shared_attn.index_k = M.shared_attn.topk_idxs = M.shared_attn.candidates = None
        M.get_window_topk_idxs.cache_clear()
        with torch.inference_mode():
            hashes = hs(ids, 0)
            h = emb(ids).unsqueeze(2).repeat(1, 1, 4, 1)
            pre_mix = M.make_identity_pre_mix(h, 4)
            for lid in range(a.layers):
                t0 = time.time()
                blk = F.build_layer(lid, args, layout, src, small)
                if blk.engram is not None:
                    blk.engram.embed.attach(os.path.join(F.M1, "engram-tables", f"engram-L{lid}.safetensors"), lid)
                    h = blk.engram(h, hashes[:, :, blk.engram.layer_hash_index, :], None)
                h, pre_mix = blk(h, 0, pre_mix, None)
                hb = h.to(torch.bfloat16).reshape(T, -1).contiguous()
                out[f"layers.{lid}/out_h"] = ("BF16", list(hb.shape), hb.view(torch.int16).numpy().tobytes())
                pm = pre_mix.float().reshape(T, -1).contiguous()  # the carried pre mix [T][hc] (what the next block's hc_pre reads)
                out[f"layers.{lid}/pre_mix"] = ("F32", list(pm.shape), pm.numpy().tobytes())
                ex = np.asarray(sorted(int(k) for k in blk.ffn.experts.cache.keys()), dtype=np.int64)
                out[f"layers.{lid}/experts"] = ("I64", [len(ex)], ex.tobytes())
                log(f"  layer {lid:2d} experts_loaded {len(ex):3d} |h|max {float(h.float().abs().max()):.4g} {time.time()-t0:.0f}s")
                last_blk = blk
                del blk
            h = last_blk.hc_pre(h, pre_mix)
            logits = head(norm(h))[0].float()
        lg = logits.reshape(-1, logits.size(-1))[-1].contiguous()
        out["final/logits"] = ("F32", [lg.numel()], lg.numpy().tobytes())
        top = torch.topk(lg, 10)
        log(f"  {pid} top10: " + " | ".join(f"{tok.decode([int(i)])!r} {float(x):.2f}" for i, x in zip(top.indices, top.values)))
        write_st(os.path.join(a.out, f"full40-taps-{pid}.safetensors"), out)
    log("done")


if __name__ == "__main__":
    main()
