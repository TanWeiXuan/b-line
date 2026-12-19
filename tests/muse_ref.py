#!/usr/bin/env python3
# Copyright 2026 nxtlvltech. Added for an unofficial Muse-Glimmer-1.5-30B / B-Line port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Independent NumPy reference for the muse arch (Muse-Glimmer-1.5-30B text graph), the tiny fixture, and the
logit-dump comparison.

The math is the vendored HF `modeling_muse_glimmer.py` graph: a weight-less RMSNorm on the embeddings; per layer
four CenteredRMSNorm (1 + weight) norms (eps 1e-5 around the attention/FFN inputs, 1e-8 after them), gated GQA
attention (per-head scaleless RMSNorm on Q scaled by qk_scale_factor, on K unscaled; half-split RoPE with theta
500000 on the local layers only; sliding window 2048 on the local layers), SwiGLU, final RMSNorm, lm_head with
`20 * tanh(logits * output_multiplier / 20)`.

  --gen-tiny DIR        write tests/data/muse: config-real.json, tiny-int4/, tiny-bf16/, golden.json
  --check DIR           recompute golden.json from the tiny fixture (the Python reference's own consistency)
  --compare-ref OURS REF  compare one of our dumps with a reference dump (same schema)
  --report OURS_DIR REF_DIR [--tf TF_DIR]  per-prompt table over a batch (optional teacher-forced dumps)

Dump schema (both sides): {prompt:[ids incl BOS], generated:[ids], n_vocab,
  steps:[{step, token, logit, full_row, top:[[id,logit]...]}], full_logits_file, full_logits_rows}
row s = logits after prompt[0..s] for s < P, else after prompt + generated[0..s-P]; the last generated token has
its row too. Teacher-forced dumps (`xenithium-muse-forward --batch REF/batch.tsv --ref-dir REF`) feed the
reference's prompt + generated tokens, so every row's context matches the reference's.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

# ---------------------------------------------------------------------------------------------
# helpers


def bf16_round(x):
    """Round float32 to bf16 (nearest even), returned as float32 (the values in a BF16/INT4 checkpoint)."""
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (u.astype(np.uint32)).view(np.float32)


def bf16_bits(x):
    """float32 -> raw BF16 uint16 (nearest even)."""
    return (bf16_round(x).view(np.uint32) >> 16).astype(np.uint16)


def f16_bits(x):
    return np.asarray(x, dtype=np.float16).view(np.uint16)


def f16_from_bits(u):
    return np.asarray(u, dtype=np.uint16).view(np.float16).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def rmsnorm(x, eps, gain=None):
    x = np.asarray(x, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(np.float32(np.mean(x * x)) + np.float32(eps))
    y = x * inv
    if gain is not None:
        y = y * gain
    return y.astype(np.float32)


def centered_norm(x, eps, raw_weight):
    return rmsnorm(x, eps, (np.float32(1.0) + raw_weight).astype(np.float32))


# ---------------------------------------------------------------------------------------------
# NumPy reference of the text graph


class Ref:
    def __init__(self, cfg, w):
        self.cfg = cfg
        self.w = w  # dequantized BF16 values as float32 arrays
        self.reset()

    def reset(self):
        self.pos = 0
        c = self.cfg
        self.kv = [{"k": np.zeros((0, c["kv_heads"], c["head_dim"]), np.float32),
                    "v": np.zeros((0, c["kv_heads"], c["head_dim"]), np.float32)} for _ in range(c["layers"])]

    def step(self, token):
        c = self.cfg
        w = self.w
        D, H, KVH, HD = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        q_dim, kv_dim = H * HD, KVH * HD
        pos = self.pos
        inv_freq = (1.0 / np.power(np.float32(c["rope_theta"]), (np.arange(0, HD, 2, dtype=np.float32) / np.float32(HD)))).astype(np.float32)

        h = rmsnorm(w["embed"][token], c["rms_eps"])  # MuseGlimmerTextNormedEmbedding
        for il in range(c["layers"]):
            local = c["local"][il] == 1
            lw = w["layers"][il]
            resid = h
            x = centered_norm(h, c["rms_eps"], lw["input_norm"])
            q = lw["q"] @ x
            k = lw["k"] @ x
            v = lw["v"] @ x
            gate = lw["gate"] @ x
            q = q.reshape(H, HD).copy()
            k = k.reshape(KVH, HD).copy()
            for hh in range(H):
                q[hh] = rmsnorm(q[hh], c["rms_eps"]) * np.float32(c["qk_scale"])
            for hh in range(KVH):
                k[hh] = rmsnorm(k[hh], c["rms_eps"])
            if local:
                ang = np.float32(pos) * inv_freq
                cs = np.cos(ang).astype(np.float32)
                sn = np.sin(ang).astype(np.float32)
                for mat in (q, k):
                    a = mat[:, : HD // 2].copy()
                    b = mat[:, HD // 2:].copy()
                    mat[:, : HD // 2] = a * cs - b * sn
                    mat[:, HD // 2:] = b * cs + a * sn
            v = v.reshape(KVH, HD)
            self.kv[il]["k"] = np.concatenate([self.kv[il]["k"], k[None]], axis=0)
            self.kv[il]["v"] = np.concatenate([self.kv[il]["v"], v[None]], axis=0)
            K, V = self.kv[il]["k"], self.kv[il]["v"]
            j0 = max(0, pos - (c["sliding_window"] - 1)) if local else 0
            Kc, Vc = K[j0: pos + 1], V[j0: pos + 1]
            attn = np.zeros((H, HD), np.float32)
            rep = H // KVH
            scale = np.float32(1.0 / np.sqrt(HD))
            for hh in range(H):
                kvh = hh // rep
                scores = (Kc[:, kvh, :] @ q[hh]) * scale
                m = scores.max()
                e = np.exp(scores - m)
                p = e / e.sum()
                attn[hh] = p @ Vc[:, kvh, :]
            attn = (attn.reshape(q_dim) * sigmoid(gate)).astype(np.float32)
            o = lw["o"] @ attn
            h = (resid + centered_norm(o, c["post_norm_eps"], lw["post_attn_norm"])).astype(np.float32)

            resid = h
            x = centered_norm(h, c["rms_eps"], lw["pre_ffn_norm"])
            g = lw["mlp_gate"] @ x
            u = lw["mlp_up"] @ x
            act = (silu(g) * u).astype(np.float32)
            d = lw["mlp_down"] @ act
            h = (resid + centered_norm(d, c["post_norm_eps"], lw["post_ffn_norm"])).astype(np.float32)
        x = rmsnorm(h, c["rms_eps"], w["final_norm"])
        logits = (w["head"] @ x).astype(np.float32)
        logits = (np.tanh((logits * np.float32(c["output_multiplier"])) / np.float32(c["logit_softcap"])) * np.float32(c["logit_softcap"])).astype(np.float32)
        self.pos += 1
        return logits


# ---------------------------------------------------------------------------------------------
# tiny fixture


TINY_CFG = {
    "hidden": 256, "layers": 4, "heads": 8, "kv_heads": 2, "head_dim": 32, "intermediate": 512, "vocab": 320,
    "sliding_window": 8, "local": [1, 1, 0, 1], "rope_theta": 10000.0, "rms_eps": 1e-5, "post_norm_eps": 1e-8,
    "qk_scale": 3.87, "logit_softcap": 20.0, "output_multiplier": 0.19611613513818404,
    "bos_token_id": 319, "eos_token_id": 318, "pad_token_id": 317, "tied_embeddings": False,
}

TINY_TOKENS = [3, 17, 42, 7, 255, 1, 300, 12, 99, 5, 64, 200, 33, 111, 88, 2, 19, 250, 44, 150]
TINY_PROMPT = TINY_TOKENS[:10]
TINY_MAX_NEW = 8


def tiny_config_json(cfg):
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": cfg["hidden"], "num_hidden_layers": cfg["layers"], "num_attention_heads": cfg["heads"],
            "num_key_value_heads": cfg["kv_heads"], "head_dim": cfg["head_dim"], "intermediate_size": cfg["intermediate"],
            "vocab_size": cfg["vocab"], "sliding_window": cfg["sliding_window"],
            "layer_types": ["sliding_attention" if l else "full_attention" for l in cfg["local"]],
            "layer_rope_theta": [cfg["rope_theta"] if l else 0 for l in cfg["local"]],
            "rope_parameters": {"rope_theta": cfg["rope_theta"], "rope_type": "default"},
            "rms_norm_eps": cfg["rms_eps"], "post_norm_eps": cfg["post_norm_eps"], "qk_scale_factor": cfg["qk_scale"],
            "final_logit_softcapping": cfg["logit_softcap"], "output_multiplier": cfg["output_multiplier"],
            "tie_word_embeddings": cfg["tied_embeddings"], "bos_token_id": cfg["bos_token_id"],
            "eos_token_id": cfg["eos_token_id"], "pad_token_id": cfg["pad_token_id"],
        },
    }


def write_safetensors(path, tensors):
    """tensors: {name: (dtype_str, np.ndarray)} with uint16 raw for BF16/F16 and uint8 for U8."""
    header = {}
    off = 0
    blobs = []
    for name in sorted(tensors):
        dtype, arr = tensors[name]
        b = arr.tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def quantize_int4(w):
    """fractional_q4 (group 256, fp16 scale + fp16 fractional offset, rtne) of a [N,K] float matrix -> packed, scale, offset."""
    N, K = w.shape
    ww = w.reshape(N, K // 256, 256).astype(np.float32)
    lo = ww.min(axis=-1)
    hi = ww.max(axis=-1)
    span = hi - lo
    span = np.where(span > 0, span, np.abs(hi))
    scale = np.float16(np.maximum(span / 15.0, 2.0 ** -24))
    offset = np.float16(lo / scale.astype(np.float32))
    s = scale.astype(np.float32)[..., None]
    o = offset.astype(np.float32)[..., None]
    q = np.clip(np.rint(ww / s - o), 0, 15).astype(np.uint8)
    deq = bf16_round((q.astype(np.float32) + o) * s).reshape(N, K).astype(np.float32)
    flat = q.reshape(N, K)
    packed = (flat[:, 0::2] | (flat[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale.view(np.uint16), offset.view(np.uint16), deq


def make_tiny_weights(seed=7):
    rng = np.random.default_rng(seed)
    c = TINY_CFG
    D, I, V, HD, H, KVH = c["hidden"], c["intermediate"], c["vocab"], c["head_dim"], c["heads"], c["kv_heads"]

    def mat(n, k, scale=1.0):
        return (rng.standard_normal((n, k)) * (scale / np.sqrt(k))).astype(np.float32)

    w = {"embed": (rng.standard_normal((V, D)) * 0.5).astype(np.float32), "head": mat(V, D, 1.2),
         "final_norm": (1.0 + rng.standard_normal(D) * 0.05).astype(np.float32), "layers": []}
    for _ in range(c["layers"]):
        w["layers"].append({
            "input_norm": (rng.standard_normal(D) * 0.05).astype(np.float32),
            "post_attn_norm": (rng.standard_normal(D) * 0.05).astype(np.float32),
            "pre_ffn_norm": (rng.standard_normal(D) * 0.05).astype(np.float32),
            "post_ffn_norm": (rng.standard_normal(D) * 0.05).astype(np.float32),
            "q": mat(H * HD, D), "k": mat(KVH * HD, D), "v": mat(KVH * HD, D), "o": mat(D, H * HD), "gate": mat(H * HD, D),
            "mlp_gate": mat(I, D), "mlp_up": mat(I, D), "mlp_down": mat(D, I),
        })
    return w


def tiny_dense_names(c):
    out = [("embed", "model.language_model.embed_tokens", c["vocab"], c["hidden"]),
           ("head", "lm_head", c["vocab"], c["hidden"])]
    for il in range(c["layers"]):
        for key, name, n, k in [
            ("q", "self_attn.q_proj", c["heads"] * c["head_dim"], c["hidden"]),
            ("k", "self_attn.k_proj", c["kv_heads"] * c["head_dim"], c["hidden"]),
            ("v", "self_attn.v_proj", c["kv_heads"] * c["head_dim"], c["hidden"]),
            ("o", "self_attn.o_proj", c["hidden"], c["heads"] * c["head_dim"]),
            ("gate", "self_attn.gate_proj", c["heads"] * c["head_dim"], c["hidden"]),
            ("mlp_gate", "mlp.gate_proj", c["intermediate"], c["hidden"]),
            ("mlp_up", "mlp.up_proj", c["intermediate"], c["hidden"]),
            ("mlp_down", "mlp.down_proj", c["hidden"], c["intermediate"]),
        ]:
            out.append((key, f"model.language_model.layers.{il}.{name}", n, k))
    return out


NORM_NAMES = {"input_norm": "input_layernorm", "post_attn_norm": "post_attention_layernorm",
              "pre_ffn_norm": "pre_feedforward_layernorm", "post_ffn_norm": "post_feedforward_layernorm"}


def write_tiny(dest):
    """Write tests/data/muse: config-real.json, tiny-int4/, tiny-bf16/, golden.json."""
    c = TINY_CFG
    w = make_tiny_weights()
    os.makedirs(dest, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "data", "muse", "config-real.json")
    dst = os.path.join(dest, "config-real.json")
    if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
        data = open(src, "rb").read()
        open(dst, "wb").write(data)

    # Quantize every dense matrix once; both checkpoint layouts carry the SAME trained BF16 values (INT4 dequant).
    w_dq = {"layers": [{} for _ in range(c["layers"])]}
    tensors = {"tiny-int4": {}, "tiny-bf16": {}}
    for key, name, n, k in tiny_dense_names(c):
        if key in ("embed", "head"):
            src_w = w[key]
        else:
            il = int(name.split(".")[3])
            src_w = w["layers"][il][key]
            w_dq["layers"][il][key] = None
        packed, scale, offset, deq = quantize_int4(src_w)
        if key in ("embed", "head"):
            w_dq[key] = deq
        else:
            w_dq["layers"][il][key] = deq
        tensors["tiny-int4"][name + ".weight_packed"] = ("U8", packed)
        tensors["tiny-int4"][name + ".weight_scale"] = ("F16", scale)
        tensors["tiny-int4"][name + ".weight_offset"] = ("F16", offset)
        tensors["tiny-bf16"][name + ".weight"] = ("BF16", bf16_bits(deq))
    for il in range(c["layers"]):
        for nk, hn in NORM_NAMES.items():
            b = bf16_round(w["layers"][il][nk])
            w_dq["layers"][il][nk] = b
            tensors["tiny-int4"][f"model.language_model.layers.{il}.{hn}.weight"] = ("BF16", bf16_bits(b))
            tensors["tiny-bf16"][f"model.language_model.layers.{il}.{hn}.weight"] = ("BF16", bf16_bits(b))
    fn = bf16_round(w["final_norm"])
    w_dq["final_norm"] = fn
    for kind in ("tiny-int4", "tiny-bf16"):
        tensors[kind]["model.language_model.norm.weight"] = ("BF16", bf16_bits(fn))
        d = os.path.join(dest, kind)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(tiny_config_json(c), f, indent=1)
        write_safetensors(os.path.join(d, "model.safetensors"), tensors[kind])

    # Golden from the NumPy reference over the exact dequantized (trained BF16) values.
    ref = Ref(c, w_dq)
    rows = [ref.step(t) for t in TINY_TOKENS]
    ref.reset()
    gen, greedy_rows = [], []
    for t in TINY_PROMPT:
        greedy_rows.append(ref.step(t))
    for _ in range(TINY_MAX_NEW):
        nxt = int(np.argmax(greedy_rows[-1]))
        gen.append(nxt)
        greedy_rows.append(ref.step(nxt))
    golden = {
        "config": {k: c[k] for k in ("hidden", "layers", "heads", "kv_heads", "head_dim", "intermediate", "vocab",
                                     "sliding_window", "local", "rope_theta", "rms_eps", "post_norm_eps", "qk_scale",
                                     "logit_softcap", "output_multiplier")},
        "tokens": TINY_TOKENS, "rows": [[float(x) for x in r] for r in rows],
        "greedy": {"prompt": TINY_PROMPT, "generated": gen, "rows": [[float(x) for x in r] for r in greedy_rows]},
    }
    with open(os.path.join(dest, "golden.json"), "w", encoding="utf-8") as f:
        json.dump(golden, f)
    print(f"wrote {dest}: tiny-int4, tiny-bf16, golden.json ({len(TINY_TOKENS)} rows x {c['vocab']})")
    return 0


def check_tiny(dest):
    """Recompute golden.json from the tiny INT4 fixture (the Python reference's own consistency)."""
    golden = json.load(open(os.path.join(dest, "golden.json")))
    c = golden["config"]
    w = load_tiny_weights(os.path.join(dest, "tiny-int4"), c)
    ref = Ref(c, w)
    worst = 0.0
    for t, want in zip(golden["tokens"], golden["rows"]):
        worst = max(worst, float(np.max(np.abs(ref.step(t) - np.asarray(want, dtype=np.float32)))))
    ref.reset()
    rows = [ref.step(t) for t in golden["greedy"]["prompt"]]
    for _ in range(len(golden["greedy"]["generated"])):
        rows.append(ref.step(int(np.argmax(rows[-1]))))
    g = golden["greedy"]
    worst_g = max(float(np.max(np.abs(a - np.asarray(b, dtype=np.float32)))) for a, b in zip(rows, g["rows"]))
    gens = [int(np.argmax(r)) for r in rows[len(g["prompt"]): len(g["prompt"]) + len(g["generated"]) - 1]]
    print(f"check: recompute max diff {worst:.3g} (greedy rows {worst_g:.3g})")
    return 0 if worst < 1e-6 and worst_g < 1e-6 and gens == g["generated"] else 1


def load_tiny_weights(d, c):
    """dequantize the tiny INT4 fixture the way the C++ loader does (bf16((q+offset)*scale))."""
    import struct as _s
    path = os.path.join(d, "model.safetensors")
    with open(path, "rb") as f:
        n = _s.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()

    def get(name, dtype):
        h = header[name]
        a, b = h["data_offsets"]
        arr = np.frombuffer(data[a:b], dtype=np.uint8)
        if dtype == "U8":
            return arr.reshape(h["shape"])
        return arr.view(np.uint16).reshape(h["shape"])

    w = {"layers": []}
    for key, name, rows, cols in tiny_dense_names(c):
        p = get(name + ".weight_packed", "U8")
        s = f16_from_bits(get(name + ".weight_scale", "F16"))
        o = f16_from_bits(get(name + ".weight_offset", "F16"))
        q = np.stack([p & 0x0F, p >> 4], axis=-1).reshape(rows, cols).astype(np.float32)
        deq = bf16_round((q.reshape(rows, cols // 256, 256) + o[..., None]) * s[..., None]).reshape(rows, cols)
        if key in ("embed", "head"):
            w[key] = deq.astype(np.float32)
        else:
            il = int(name.split(".")[3])
            while len(w["layers"]) <= il:
                w["layers"].append({})
            w["layers"][il][key] = deq.astype(np.float32)

    def norm(name):
        return bf16_from_bits(get(name, "BF16")).astype(np.float32)  # raw weight (centered norms add 1 in Ref.step)

    lm = "model.language_model"
    for il in range(c["layers"]):
        for k, n in NORM_NAMES.items():
            w["layers"][il][k] = norm(f"{lm}.layers.{il}.{n}.weight")
    w["final_norm"] = norm(f"{lm}.norm.weight")
    return w


def bf16_from_bits(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------------------------------------
# dump comparison


def load_dump(path):
    doc = json.load(open(path, encoding="utf-8"))
    f = doc.get("full_logits_file") or ""
    if not f or not os.path.exists(f):
        cand = path + ".logits.f32" if path.endswith(".json") else path + ".logits.f32"
        if os.path.exists(cand):
            f = cand
    rows = None
    nv = int(doc.get("n_vocab", 0))
    if f and os.path.exists(f) and nv:
        raw = np.fromfile(f, dtype=np.float32)
        if raw.size % nv == 0:
            rows = raw.reshape(-1, nv)
    return doc, rows


def compare_one(ours_path, ref_path, tf_path=None, verbose=True):
    ours, orows = load_dump(ours_path)
    ref, rrows = load_dump(ref_path)
    prompt = [int(x) for x in ref["prompt"]]
    gen = [int(x) for x in ref.get("generated", [])]
    P = len(prompt)
    res = {"name": os.path.basename(ref_path).replace(".json", ""), "P": P, "N": len(gen)}
    if [int(x) for x in ours["prompt"]] != prompt:
        res["error"] = "PROMPT MISMATCH"
        return res
    if rrows is None or orows is None or rrows.shape[1] != orows.shape[1]:
        res["error"] = "missing full logits rows"
        return res
    n = min(len(rrows), len(orows))
    if len(ours.get("generated", [])) != len(gen) and tf_path is None:
        res["gen_len"] = (len(ours.get("generated", [])), len(gen))
    # greedy: rows P-1 .. P+N-2 predict generated[0..N-1]
    first = None
    matched = 0
    for t in range(len(gen)):
        s = P - 1 + t
        if s >= n:
            break
        a = int(np.argmax(orows[s]))
        if a == gen[t]:
            matched += 1
            if first is None:
                first = None
        else:
            if first is None:
                first = t
            break
    # per-row full-logit deltas
    def stats(rows):
        d = np.abs(orows[rows] - rrows[rows])
        return float(d.mean()), float(d.max())
    m_all, x_all = stats(slice(0, n))
    m_prompt, x_prompt = stats(slice(0, P))
    # matched prefix of the greedy run: rows 0 .. P-1+first (first diff at row P-1+first)
    end = n if first is None else min(n, P + first)
    m_pref, x_pref = stats(slice(0, end))
    # top-64 agreement over all rows (order-insensitive overlap) and exact top-1
    topk = 64
    top1 = 0
    top64 = 0
    rows_cmp = n
    for s in range(n):
        a = orows[s]
        r = rrows[s]
        if int(np.argmax(a)) == int(np.argmax(r)):
            top1 += 1
        ia = np.argpartition(-a, topk - 1)[:topk]
        ir = np.argpartition(-r, topk - 1)[:topk]
        top64 += len(set(ia.tolist()) & set(ir.tolist()))
    res.update({
        "greedy": (matched, len(gen)), "first_diff": first,
        "row0_mean": float(np.abs(orows[0] - rrows[0]).mean()), "row0_max": float(np.abs(orows[0] - rrows[0]).max()),
        "all_mean": m_all, "all_max": x_all, "prompt_mean": m_prompt, "prompt_max": x_prompt,
        "prefix_mean": m_pref, "prefix_max": x_pref, "prefix_end": end,
        "top1": (top1, rows_cmp), "top64": (top64, rows_cmp * topk),
    })
    if tf_path is not None and os.path.exists(tf_path):
        tf, trows = load_dump(tf_path)
        # A teacher-forced run feeds the reference's prompt + generated tokens as one sequence, so its
        # "prompt" is the whole token list; its rows align with the reference's rows one to one.
        tf_prompt = [int(x) for x in tf["prompt"]]
        if trows is not None and trows.shape[1] == rrows.shape[1] and tf_prompt in (prompt, prompt + gen):
            m = min(len(trows), len(rrows))
            d = np.abs(trows[:m] - rrows[:m])
            res["tf_mean"], res["tf_max"], res["tf_rows"] = float(d.mean()), float(d.max()), m
            t1 = 0
            for s in range(m):
                if int(np.argmax(trows[s])) == int(np.argmax(rrows[s])):
                    t1 += 1
            res["tf_top1"] = (t1, m)
    if verbose:
        print(f"[{res['name']}] P={P} N={len(gen)} greedy={res['greedy'][0]}/{res['greedy'][1]} first_diff={first} "
              f"row0 mean/max={res['row0_mean']:.4g}/{res['row0_max']:.4g} "
              f"all mean/max={m_all:.4g}/{x_all:.4g} top1={top1}/{rows_cmp} top64={top64}/{rows_cmp * topk}")
        if "tf_mean" in res:
            print(f"    teacher-forced: rows={res['tf_rows']} mean/max={res['tf_mean']:.4g}/{res['tf_max']:.4g} top1={res['tf_top1'][0]}/{res['tf_top1'][1]}")
    return res


def report(ours_dir, ref_dir, tf_dir=None):
    names = sorted(f[:-5] for f in os.listdir(ref_dir) if f.endswith(".json"))
    out = []
    print(f"{'prompt':10s} {'P':>4s} {'greedy':>9s} {'1st':>4s} {'row0 m/M':>17s} {'mp m/M':>17s} {'tf m/M':>17s} {'tf top1':>8s} {'top1':>8s}")
    for n in names:
        rp = os.path.join(ref_dir, n + ".json")
        op = os.path.join(ours_dir, n + ".json")
        if not os.path.exists(op):
            print(f"{n:10s} MISSING")
            continue
        r = compare_one(op, rp, os.path.join(tf_dir, n + ".json") if tf_dir else None, verbose=False)
        out.append(r)
        tf = f"{r['tf_mean']:.3g}/{r['tf_max']:.3g}" if "tf_mean" in r else "-"
        tft = f"{r['tf_top1'][0]}/{r['tf_top1'][1]}" if "tf_top1" in r else "-"
        print(f"{n:10s} {r['P']:4d} {r['greedy'][0]:4d}/{r['greedy'][1]:<4d} {str(r['first_diff']):>4s} "
              f"{r['row0_mean']:7.3g}/{r['row0_max']:<7.3g} {r['prefix_mean']:7.3g}/{r['prefix_max']:<7.3g} "
              f"{tf:>17s} {tft:>8s} {r['top1'][0]:4d}/{r['top1'][1]:<4d}")
    if out:
        tf_rows = [r for r in out if "tf_mean" in r]
        gsum = sum(r["greedy"][0] for r in out)
        gtot = sum(r["greedy"][1] for r in out)
        print(f"TOTAL greedy={gsum}/{gtot}; all-row mean/max={np.mean([r['all_mean'] for r in out]):.4g}/{max(r['all_max'] for r in out):.4g}"
              + (f"; teacher-forced mean/max={np.mean([r['tf_mean'] for r in tf_rows]):.4g}/{max(r['tf_max'] for r in tf_rows):.4g}" if tf_rows else ""))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-tiny", metavar="DIR")
    ap.add_argument("--check", metavar="DIR")
    ap.add_argument("--compare-ref", nargs=2, metavar=("OURS", "REF"))
    ap.add_argument("--report", nargs=2, metavar=("OURS_DIR", "REF_DIR"))
    ap.add_argument("--tf", metavar="TF_DIR", help="teacher-forced dumps directory (with --report)")
    args = ap.parse_args()
    if args.gen_tiny:
        return write_tiny(args.gen_tiny)
    if args.check:
        return check_tiny(args.check)
    if args.compare_ref:
        r = compare_one(args.compare_ref[0], args.compare_ref[1])
        return 0 if "error" not in r and r["greedy"][0] == r["greedy"][1] else 2
    if args.report:
        return report(args.report[0], args.report[1], args.tf)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
