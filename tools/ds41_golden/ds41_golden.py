#!/usr/bin/env python3
"""Golden tensors from DeepSeek's own reference code (vendor/deepseek_ref/model.py) on CPU.

Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek code and weights are MIT (see NOTICE).
Host only. No GPU, no SYCL, no Level Zero: plain PyTorch CPU (the tilelang kernels are replaced by shim/kernel.py).

Truncated model = layers 0 and 2 + final norm + head, run exactly as Transformer.forward does it
(embed -> 4 hc copies -> blocks -> hc_pre with the last pre_mix -> norm -> head), in default dtype bf16.
Every op input/output is recorded and saved with sha256.

  python ds41_golden.py --out DIR [--prompts all|p0,p1] [--variants fq1,fq0,nib_hi] [--detail full|block]
"""
import argparse, hashlib, json, os, struct, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "shim"))
sys.path.insert(0, os.path.join(HERE, "vendor", "deepseek_ref"))

import numpy as np
import torch
import torch.nn.functional as F

import kernel as KS          # our CPU shim (flags FAKEQUANT / NIBBLE_ORDER / GEMM_ACC live here)
import model as M            # DeepSeek reference, unmodified
import engram as EG
import dsv41_encoding as ENC

SRC = os.environ.get("DS41_SRC", os.path.expanduser("~/models-deepseek/src-1017"))
LAYERS = (0, 2)
MAX_SEQ = 2048

DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn,
      "F8_E8M0": torch.float8_e8m0fnu, "I8": torch.uint8, "F16": torch.float16}


# ----------------------------------------------------------------------------------------------------------
# checkpoint reader (own, header + pread; no framework dtype limits)
class Src:
    def __init__(self, d):
        self.d = d
        self.wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}

    def _h(self, shard):
        if shard not in self.hdr:
            with open(os.path.join(self.d, shard), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.hdr[shard] = (json.loads(f.read(n)), 8 + n)
        return self.hdr[shard]

    def has(self, name):
        return name in self.wm

    def get(self, name):
        shard = self.wm[name]
        h, base = self._h(shard)
        e = h[name]
        a, b = e["data_offsets"]
        buf = np.fromfile(os.path.join(self.d, shard), dtype=np.uint8, count=b - a, offset=base + a)
        t = torch.from_numpy(buf)
        dt = DT[e["dtype"]]
        return t.view(dt).reshape(e["shape"]), e["dtype"]


def deq_fp8(w, s, block=32):
    N, K = w.shape
    sf = s.float().repeat_interleave(block, 0)[:N].repeat_interleave(block, 1)[:, :K]
    return w.float() * sf


# ----------------------------------------------------------------------------------------------------------
def make_args(cfg, max_seq=MAX_SEQ):
    t = cfg["text_config"]
    rs = t["rope_scaling"]
    return M.ModelArgs(
        max_batch_size=1, max_seq_len=max_seq, dtype="fp8", expert_dtype="fp4",
        vocab_size=t["vocab_size"], dim=t["hidden_size"], moe_inter_dim=t["moe_intermediate_size"],
        n_layers=t["num_hidden_layers"], n_mtp_layers=0, n_heads=t["num_attention_heads"],
        n_routed_experts=t["n_routed_experts"], n_shared_experts=t["n_shared_experts"],
        n_activated_experts=t["num_experts_per_tok"], score_func=t["scoring_func"], gate_temp=1.0,
        norm_topk_prob=t["norm_topk_prob"], route_scale=t["routed_scaling_factor"],
        swiglu_limit=t["swiglu_limit"], q_lora_rank=t["q_lora_rank"], head_dim=t["head_dim"],
        rope_head_dim=t["qk_rope_head_dim"], norm_eps=t["rms_norm_eps"], o_groups=t["o_groups"],
        o_lora_rank=t["o_lora_rank"], window_size=t["sliding_window"],
        compress_ratios=tuple(t["compress_ratios"]),
        kv_source_layers=tuple(t["kv_source_layer_ids"]), index_source_layers=tuple(t["index_source_layer_ids"]),
        compress_rope_theta=float(t["compress_rope_theta"]), original_seq_len=rs["original_max_position_embeddings"],
        rope_theta=float(t["rope_theta"]), rope_factor=rs["factor"], beta_fast=rs["beta_fast"], beta_slow=rs["beta_slow"],
        index_n_heads=t["index_n_heads"], index_head_dim=t["index_head_dim"], index_topk=t["index_topk"],
        candidate_source_layer=t["candidate_source_layer_id"], candidate_topk_blocks=t["candidate_topk_blocks"],
        candidate_block_size=t["candidate_block_size"], hc_mult=t["hc_mult"], hc_sinkhorn_iters=t["hc_sinkhorn_iters"],
        hc_eps=t["hc_eps"], engram_layer_ids=tuple(t["engram_layer_ids"]),
        engram_num_embeddings=tuple(t["engram_num_embeddings"]), engram_max_ngram_size=t["engram_max_ngram_size"],
        engram_vocab_size=t["engram_vocab_size"], engram_n_heads=t["engram_n_heads"],
        engram_head_dim=t["engram_head_dim"], engram_pad_id=t["engram_pad_token_id"],
        engram_compressed_vocab_size=t["engram_compressed_vocab_size"],
        vision_n_layers=0, image_token_id=cfg.get("image_token_id", 129264),
        dspark_block_size=0,
    )


def check_config_refusals(cfg):
    """The things the reference reads from ModelArgs but the HF config may or may not carry."""
    t = cfg["text_config"]
    notes = []
    gt = t.get("gate_temp", None)
    notes.append(f"gate_temp in config: {gt!r} (reference default 1.0 used)")
    if gt not in (None, 1.0):
        raise SystemExit("config has gate_temp != 1; refusing")
    notes.append("yarn attention factor (mscale): not in reference model.py; softmax_scale = head_dim**-0.5")
    return notes


def load_block(blk, lid, src, log):
    """Fill one Block from the checkpoint. Returns the set of param names loaded."""
    done = set()
    t0 = time.time()
    for n, p in blk.named_parameters():
        key = f"layers.{lid}.{n}"
        if n == "attn.wo_a.weight":  # bf16 in the model, fp8 + 32x32 scale in the checkpoint (convert.py dequantises)
            w, _ = src.get(key)
            s, _ = src.get(f"layers.{lid}.attn.wo_a.scale")
            p.data.copy_(deq_fp8(w, s).to(torch.bfloat16))
        else:
            if not src.has(key):
                raise RuntimeError(f"missing in checkpoint: {key}")
            t, dts = src.get(key)
            if p.dtype == torch.float4_e2m1fn_x2:
                assert dts == "I8" and tuple(t.shape) == tuple(p.shape), (key, dts, t.shape, p.shape)
                p.data.view(torch.uint8).copy_(t)
            elif p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                assert tuple(t.shape) == tuple(p.shape), (key, t.shape, p.shape)
                assert t.dtype == p.dtype, (key, t.dtype, p.dtype)
                p.data.view(torch.uint8).copy_(t.view(torch.uint8))
            else:
                assert tuple(t.shape) == tuple(p.shape), (key, t.shape, p.shape)
                p.data.copy_(t.to(p.dtype))
        done.add(n)
    allp = {n for n, _ in blk.named_parameters()}
    assert done == allp
    log(f"loaded layer {lid}: {len(done)} params in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------------------
class Recorder:
    """Collects tensors of ONE forward pass. Names are '<layer>/<path>/<what>', repeated names get '#k'."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = {}
        self.counts = {}
        self.scope = []
        self.on = False
        self.detail = "full"

    def top(self):
        return self.scope[-1] if self.scope else ""

    def add(self, name, x):
        if not self.on or x is None:
            return
        if self.detail == "block" and ".experts." in name:
            return
        if isinstance(x, (tuple, list)):
            for i, y in enumerate(x):
                self.add(f"{name}.{i}", y)
            return
        if not torch.is_tensor(x):
            return
        k = self.counts.get(name, 0)
        self.counts[name] = k + 1
        nm = name if k == 0 else f"{name}#{k}"
        self.t[nm] = x.detach().clone().cpu().contiguous()


REC = Recorder()


def sha_tensor(t):
    u8 = t.contiguous().reshape(-1).view(torch.uint8) if t.dtype != torch.uint8 else t.reshape(-1)
    return hashlib.sha256(u8.numpy().tobytes()).hexdigest()


def tensor_for_st(t):
    """safetensors torch saver: keep float/int types, store fp8/e8m0 as uint8 (dtype goes in the manifest)."""
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        return t.view(torch.uint8)
    return t


def save_pass(path, tensors):
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: tensor_for_st(v) for k, v in tensors.items()}, path)
    man = {k: {"dtype": str(v.dtype).replace("torch.", ""), "shape": list(v.shape), "sha256": sha_tensor(v)}
           for k, v in tensors.items()}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 24), b""):
            h.update(ch)
    return man, h.hexdigest(), os.path.getsize(path)


# ---- instrumentation ---------------------------------------------------------------------------------------
_orig = {}


def install_instrumentation():
    """Wrap the module-level functions of model.py and torch bits so op inputs/outputs are recorded.
    The wrapped functions call the originals unchanged."""
    _orig.update(dict(rope=M.apply_rotary_emb, aq=M.act_quant, fq=M.fp4_act_quant, sa=M.sparse_attn,
                      hs=M.hc_split_sinkhorn, lin=M.linear, topk=torch.Tensor.topk, einsum=torch.einsum,
                      sel=M.select_candidate_blocks))

    def rope(x, freqs_cis, inverse=False):
        tag = f"{REC.top()}/rope{'_inv' if inverse else ''}"
        REC.add(tag + ".in", x)
        out = _orig["rope"](x, freqs_cis, inverse)
        REC.add(tag + ".out", out)
        return out

    def aq(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        if inplace:
            tag = f"{REC.top()}/fakequant_fp8"
            REC.add(tag + ".in", x)
            out = _orig["aq"](x, block_size, scale_fmt, scale_dtype, inplace)
            REC.add(tag + ".out", out)
            return out
        return _orig["aq"](x, block_size, scale_fmt, scale_dtype, inplace)

    def fq(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
        tag = f"{REC.top()}/fakequant_fp4_b{block_size}"
        REC.add(tag + ".in", x)
        out = _orig["fq"](x, block_size, inplace, scale_dtype)
        REC.add(tag + ".out", out)
        return out

    def sa(q, kv, attn_sink, topk_idxs, softmax_scale):
        tag = f"{REC.top()}/sparse_attn"
        REC.add(tag + ".q", q)
        REC.add(tag + ".kv", kv)
        REC.add(tag + ".idxs", topk_idxs)
        out = _orig["sa"](q, kv, attn_sink, topk_idxs, softmax_scale)
        REC.add(tag + ".out", out)
        return out

    def hs(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        tag = f"{REC.top()}/hc_split_sinkhorn"
        REC.add(tag + ".mixes", mixes)
        out = _orig["hs"](mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)
        REC.add(tag + ".out", out)  # .0 pre .1 post .2 comb
        return out

    def lin(x, weight, bias=None):
        out = _orig["lin"](x, weight, bias)
        # router logits: Gate calls linear() with a fp32 weight; record it there (Linear modules are hooked)
        if REC.top().endswith("ffn.gate"):
            REC.add(f"{REC.top()}/router_logits", out)
        return out

    def topk(self, k, dim=-1, largest=True, sorted=True):
        sc = REC.top()
        if sc.endswith("indexer") or sc.endswith("ffn.gate"):
            REC.add(f"{sc}/topk.in", self)
        return _orig["topk"](self, k, dim, largest, sorted)

    def einsum(eq, *ops):
        out = _orig["einsum"](eq, *ops)
        sc = REC.top()
        if sc.endswith("indexer"):
            REC.add(f"{sc}/einsum_scores", out)  # raw q.k scores before relu / weights
        elif sc.endswith(".attn"):
            REC.add(f"{sc}/einsum_wo_a", out)
        return out

    M.apply_rotary_emb, M.act_quant, M.fp4_act_quant, M.sparse_attn = rope, aq, fq, sa
    M.hc_split_sinkhorn, M.linear = hs, lin
    torch.Tensor.topk = topk
    torch.einsum = einsum


def hook_block(blk, prefix, detail):
    """Module hooks: scope stack + in/out of every interesting module."""
    def mk(path):
        def pre(m, args, kwargs):
            REC.scope.append(path)
            for i, a in enumerate(args):
                REC.add(f"{path}/in{i}", a)
        def post(m, args, kwargs, out):
            REC.add(f"{path}/out", out)
            REC.scope.pop()
        return pre, post

    for name, m in blk.named_modules():
        path = f"{prefix}.{name}" if name else prefix
        if ".experts." in path and detail != "full":
            continue
        if name == "":
            continue
        pre, post = mk(path)
        m.register_forward_pre_hook(pre, with_kwargs=True)
        m.register_forward_hook(post, with_kwargs=True)

    # Block-level methods (hc mixes / pre / post) and block in/out
    def wrap(meth, tag, ins):
        f = getattr(blk, meth)
        def g(*a, **k):
            REC.scope.append(f"{prefix}")
            for nm, x in zip(ins, a):
                REC.add(f"{prefix}/{tag}.{nm}", x)
            out = f(*a, **k)
            REC.add(f"{prefix}/{tag}.out", out)
            REC.scope.pop()
            return out
        setattr(blk, meth, g)
    wrap("hc_mixes", "hc_mixes", ["x"])
    wrap("hc_pre", "hc_pre", ["x", "pre_mix"])
    wrap("hc_post", "hc_post", ["x", "residual", "post", "comb"])


# ----------------------------------------------------------------------------------------------------------
def reset_state(blocks):
    for b in blocks:
        a = b.attn
        a.window_kv_cache.zero_()
        if getattr(a, "compress_kv_cache", None) is not None:
            a.compress_kv_cache.zero_()
        c = a.compressor
        if c is not None and c.compress_ratio > 1:
            c.kv_state.zero_()
            c.score_state.fill_(-torch.inf)
        ix = a.indexer
        if ix is not None and ix.owns_k:
            ix.k_cache.zero_()
    M.shared_attn.compress_kv = M.shared_attn.index_k = M.shared_attn.topk_idxs = M.shared_attn.candidates = None
    M.get_window_topk_idxs.cache_clear()


def forward(blocks, embed, norm, head, ids, start_pos, full_logits):
    """The body of Transformer.forward for a truncated stack (no engram layers in 0/2, no mtp, text only)."""
    REC.add("embed/ids", ids)
    h = embed(ids)
    REC.add("embed/out", h)
    h = h.unsqueeze(2).repeat(1, 1, 4, 1)
    pre_mix = M.make_identity_pre_mix(h, 4)
    for lid, layer in zip(LAYERS, blocks):
        REC.add(f"layers.{lid}/in_h", h)
        REC.add(f"layers.{lid}/in_pre_mix", pre_mix)
        h, pre_mix = layer(h, start_pos, pre_mix, None)
        REC.add(f"layers.{lid}/out_h", h)
        REC.add(f"layers.{lid}/out_pre_mix", pre_mix)
    h = blocks[-1].hc_pre(h, pre_mix)
    REC.add("final/hc_pre", h)
    xn = norm(h)
    REC.add("final/norm", xn)
    logits = head(xn, full_logits=full_logits)
    REC.add("final/logits", logits)
    return logits


# ----------------------------------------------------------------------------------------------------------
def build_prompts(tok):
    P = []

    def add(pid, messages, mode="chat"):
        text = ENC.encode_messages(messages, thinking_mode=mode)
        ids = tok.encode(text, add_special_tokens=False)
        P.append(dict(id=pid, mode=mode, messages=messages, text=text, ids=ids))

    add("p0", [{"role": "user", "content": "What is the capital of France? Answer in one word."}])
    add("p1", [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}])
    add("p2", [{"role": "system", "content": "You are a concise science tutor."},
               {"role": "user", "content": "Explain in two sentences why the sky is blue."}])
    add("p3", [{"role": "user", "content": "Hi!"}, {"role": "assistant", "content": "Hello! How can I help you today?"},
               {"role": "user", "content": "Translate 'good morning' into Spanish."}])
    add("p4", [{"role": "user", "content": "Résumé: 東京は日本の首都です。この文を英語に翻訳してください。"}])
    add("p5", [{"role": "user", "content": "Compute 17 * 23 and show the steps."}], mode="thinking")
    doc = open(os.path.join(SRC, "README.md"), encoding="utf-8").read()
    extra = open(os.path.join(SRC, "chat_template.jinja"), encoding="utf-8").read()
    body = doc
    n = 0
    while len(tok.encode(body, add_special_tokens=False)) < 1450 and n < 20:
        body += "\n\n" + extra[n * 1500:(n + 1) * 1500]
        n += 1
    body = body.replace("<｜", "< ｜")  # keep special-token strings out of the document body
    add("pL", [{"role": "user", "content": "Summarise the following document in three bullet points.\n\n" + body}])
    return P


# ----------------------------------------------------------------------------------------------------------
def run_pass(tag, outdir, blocks, embed, norm, head, ids, start_pos, full_logits, manifest, log, rec_detail):
    REC.reset()
    REC.on = True
    REC.detail = rec_detail
    t0 = time.time()
    with torch.inference_mode():
        logits = forward(blocks, embed, norm, head, ids, start_pos, full_logits)
    REC.on = False
    path = os.path.join(outdir, tag + ".safetensors")
    man, fsha, fsz = save_pass(path, REC.t)
    manifest["files"][os.path.relpath(path, manifest["_root"])] = dict(sha256=fsha, bytes=fsz, tensors=man)
    log(f"  {tag}: {len(REC.t)} tensors, {fsz / 1e6:.0f} MB, {time.time() - t0:.0f}s")
    REC.t = {}
    return logits.detach().clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="all")
    ap.add_argument("--variants", default="fq1,fq0")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--decode-steps", type=int, default=3)
    ap.add_argument("--acc", default="f32", choices=["f32", "f64"])
    ap.add_argument("--no-engram-ids", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(min(a.threads, 16))
    torch.set_num_interop_threads(1)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "run.log"), "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"torch {torch.__version__} threads {torch.get_num_threads()} src {SRC}")
    cfg = json.load(open(os.path.join(SRC, "config.json")))
    notes = check_config_refusals(cfg)
    for n in notes:
        log("config: " + n)
    KS.GEMM_ACC = torch.float64 if a.acc == "f64" else torch.float32

    torch.set_default_dtype(torch.bfloat16)
    M.world_size, M.rank = 1, 0
    M.default_dtype = torch.float8_e4m3fn
    args = make_args(cfg)
    src = Src(SRC)

    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(SRC, "tokenizer.json"))
    prompts = build_prompts(tok)
    if a.prompts != "all":
        keep = set(a.prompts.split(","))
        prompts = [p for p in prompts if p["id"] in keep]
    for p in prompts:
        assert len(p["ids"]) + a.decode_steps < MAX_SEQ - 8, (p["id"], len(p["ids"]))
        log(f"prompt {p['id']}: {len(p['ids'])} tokens, mode {p['mode']}")

    manifest = dict(_root=a.out, tool="ds41_golden", torch=torch.__version__, files={},
                    prompts={}, config_notes=notes, acc=a.acc, layers=list(LAYERS), max_seq=MAX_SEQ,
                    default_dtype="bfloat16", reference="vendor/deepseek_ref/model.py (DeepSeek, MIT)",
                    src_sha_model=hashlib.sha256(open(os.path.join(HERE, "vendor/deepseek_ref/model.py"), "rb").read()).hexdigest(),
                    summaries={})

    # ---- engram hash ids (needs no tables: only tokenizer + primes + multipliers) --------------------------------
    if not a.no_engram_ids:
        t0 = time.time()
        lay = EG.EngramLayout.from_args(args)
        hs = EG.NgramHashState(args, lay, tok)
        eng = {}
        for p in prompts:
            ids = torch.tensor([p["ids"]])
            with torch.inference_mode():
                hid = hs(ids, 0)
            eng[f"{p['id']}/compressed_ids"] = hs.token_map[ids].clone()
            eng[f"{p['id']}/hash_ids"] = hid.clone()
        eng["multipliers"] = hs.multipliers.clone()
        eng["primes"] = hs.primes.clone()
        eng["offsets"] = hs.offsets.clone()
        # int64 overflow guard evidence: largest |token * multiplier| as exact python int
        mx = int(hs.token_map.max()) * int(hs.multipliers.max())
        manifest["engram"] = dict(compressed_vocab=int(hs.token_map.max()) + 1, max_product=mx,
                                  int64_max=2 ** 63 - 1, no_overflow=mx <= 2 ** 63 - 1,
                                  multipliers=hs.multipliers.tolist(), primes_layer0_first=hs.primes[0].flatten()[:4].tolist())
        man, fsha, fsz = save_pass(os.path.join(a.out, "engram_hash_ids.safetensors"), eng)
        manifest["files"]["engram_hash_ids.safetensors"] = dict(sha256=fsha, bytes=fsz, tensors=man)
        log(f"engram hash ids: {len(eng)} tensors, max |token*mult| = {mx} (int64 max {2**63-1}), {time.time() - t0:.0f}s")
        del hs

    # ---- build + load the truncated model -----------------------------------------------------------------------
    t0 = time.time()
    blocks = []
    for lid in LAYERS:
        blk = M.Block(lid, args, None)
        load_block(blk, lid, src, log)
        blocks.append(blk)
    embed = M.ParallelEmbedding(args.vocab_size, args.dim)
    w, _ = src.get("embed.weight"); embed.weight.data.copy_(w)
    norm = M.RMSNorm(args.dim, args.norm_eps)
    w, _ = src.get("norm.weight"); norm.weight.data.copy_(w)
    head = M.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
    w, _ = src.get("head.weight"); head.weight.data.copy_(w.float())
    log(f"model ready in {time.time() - t0:.0f}s (layers {LAYERS}, embed, norm, head)")
    # rope tables as the reference builds them (float32 angles; layer 0 plain theta 1e4, layer 2 YaRN theta 160000)
    rt = {f"layers.{lid}/freqs_cis": torch.view_as_real(b_.attn.freqs_cis).contiguous() for b_, lid in zip(blocks, LAYERS)}
    man, fsha, fsz = save_pass(os.path.join(a.out, "rope_tables.safetensors"), rt)
    manifest["files"]["rope_tables.safetensors"] = dict(sha256=fsha, bytes=fsz, tensors=man)
    install_instrumentation()
    for blk, lid in zip(blocks, LAYERS):
        hook_block(blk, f"layers.{lid}", "full")
    # the embed / norm / head are not hooked: forward() records their tensors itself

    variants = a.variants.split(",")
    for v in variants:
        KS.FAKEQUANT = v != "fq0"
        KS.NIBBLE_ORDER = "hi" if v == "nib_hi" else "lo"
        log(f"== variant {v}: FAKEQUANT={KS.FAKEQUANT} NIBBLE_ORDER={KS.NIBBLE_ORDER} acc={a.acc}")
        for p in prompts:
            ids = torch.tensor([p["ids"]])
            L = ids.size(1)
            detail = "block" if p["id"] == "pL" else "full"
            outdir = os.path.join(a.out, v, p["id"])
            full_logits = p["id"] != "pL"
            reset_state(blocks)
            logits = run_pass(f"prefill", outdir, blocks, embed, norm, head, ids, 0, full_logits, manifest, log, detail)
            last = logits[0, -1] if full_logits else logits[0]
            top = torch.topk(last.float(), 5)
            summ = dict(n_tokens=L, argmax=int(top.indices[0]),
                        top5=[[int(i), float(x)] for i, x in zip(top.indices, top.values)],
                        top5_text=[tok.decode([int(i)]) for i in top.indices],
                        logits_sha256=sha_tensor(last.float().contiguous()))
            # decode path: prefill L-k tokens, then k single-token steps (teacher forced on the prompt itself)
            if p["id"] != "pL" and a.decode_steps > 0:
                k = a.decode_steps
                reset_state(blocks)
                run_pass("prefill_part", outdir, blocks, embed, norm, head, ids[:, : L - k], 0, False, manifest, log, detail)
                dec_last = None
                for j in range(k):
                    pos = L - k + j
                    dec_last = run_pass(f"decode{j}", outdir, blocks, embed, norm, head, ids[:, pos:pos + 1], pos, False,
                                        manifest, log, detail)
                d = dec_last[0].float() - last.float()
                summ["decode_vs_prefill_last_logits"] = dict(
                    max_abs=float(d.abs().max()), rel_l2=float(d.norm() / last.float().norm()),
                    cos=float(F.cosine_similarity(dec_last[0].float(), last.float(), dim=0)),
                    same_argmax=bool(int(dec_last[0].argmax()) == int(last.argmax())))
            manifest["summaries"][f"{v}/{p['id']}"] = summ
            log(f"   {v}/{p['id']}: argmax {summ['argmax']} {summ['top5_text']} " +
                (f"decode-vs-prefill cos {summ['decode_vs_prefill_last_logits']['cos']:.6f}" if "decode_vs_prefill_last_logits" in summ else ""))
            json.dump({k: v_ for k, v_ in manifest.items() if k != "_root"}, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)

    for p in prompts:
        manifest["prompts"][p["id"]] = dict(mode=p["mode"], messages=p["messages"], n_tokens=len(p["ids"]), ids=p["ids"],
                                            text_sha256=hashlib.sha256(p["text"].encode()).hexdigest(),
                                            text=p["text"] if p["id"] != "pL" else p["text"][:300] + " ...")
    m2 = {k: v for k, v in manifest.items() if k != "_root"}
    json.dump(m2, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for rel, e in sorted(manifest["files"].items()):
            f.write(f"{e['sha256']}  {rel}\n")
    log("done")


if __name__ == "__main__":
    main()
