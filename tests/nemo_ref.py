#!/usr/bin/env python3
"""nemo arch: independent NumPy reference of the M1 forward, and the tiny golden fixture.

THE MATH, from the two reference implementations (read, not executed):
  - llama.cpp PR #35028 `src/models/nemochonk.cpp` (build_gdp / the decode graph) and
    `ggml/src/ggml-cpu/ops.cpp` (gated delta net), `src/llama-graph.cpp` (build_moe_ffn,
    build_attn, relu clamp), `conversion/nemochonk.py` (weight names, stream factors);
  - Mistral's vLLM fork `vllm/models/mistral/mistral_large5/nvidia/{model,moe,mlp,
    wide_residual}.py` and `vllm/models/mistral/common/layer_pattern.py`.
This file is written from those formulas, separately from the C++ in src/arch/nemo, and
reads the checkpoint's own Mistral layout (head-major k/v/beta; the C++ reorders to the
reference graph's step-major layout).  The two agreeing on the tiny fixture is a real
cross-check of both the math and the C++ loader's reorder.

  tests/nemo_ref.py --gen-tiny tests/data/nemo/tiny
      writes params.json, a tiny MXFP4/BF16 checkpoint and golden.json (logits per
      prompt position + greedy decode) for tests/test_nemo_host.cpp.
  tests/nemo_ref.py --check tests/data/nemo/tiny
      recomputes golden.json and reports whether the committed one is unchanged.
  tests/nemo_ref.py --compare ours.json ref.json
      compares two dumps ({steps: [{logits: [...]}]} or {prompt_logits, gen_logits}):
      max/mean abs logit difference and greedy agreement.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

# ---------------------------------------------------------------------------------------------
# MXFP4 (OCP E2M1 codes, E8M0 group scale), as the checkpoint stores it:
#   packed  U8 [rows, cols/2]: element 2i in the low nibble, 2i+1 in the high
#   scale   U8 [rows, cols/32]: E8M0 per 32 elements
#   value = e8m0(scale) * kvalues[code], E2M1 doubled, E8M0 half-biased: d = 2^(e-128)
# ATTN: the E8M0 decode matches ggml_e8m0_to_fp32_half in ggml-impl.h.
KVALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def e8m0_to_f32(e: np.ndarray) -> np.ndarray:
    e = e.astype(np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << np.uint32(23))
    return bits.astype(np.uint32).view(np.float32)


def mxfp4_dequant(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """packed [rows, cols/2] u8, scale [rows, cols/32] u8 -> [rows, cols] float32."""
    rows, half = packed.shape
    cols = half * 2
    nb = cols // 32
    p = packed.reshape(rows, nb, 16)
    lo = (p & 0x0F).astype(np.int64)
    hi = ((p >> 4) & 0x0F).astype(np.int64)
    vals = np.stack([lo, hi], axis=-1).reshape(rows, nb, 32)
    d = e8m0_to_f32(scale.reshape(rows, nb))[:, :, None]
    return (d * KVALUES[vals]).reshape(rows, cols).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# BF16 helpers


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits (round to nearest even), as uint16."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f16_round(x: np.ndarray) -> np.ndarray:
    """float32 -> nearest F16 -> float32 (llama.cpp's default F16 KV cache)."""
    return x.astype(np.float16).astype(np.float32)


# Which dense matrices the reference GGUF holds as Q8_0 (the rest: norms/biases/conv/gate F32,
# retention diagonals F16, routed experts MXFP4). Verified element-for-element against the
# reference GGUF earlier: Q8_0(BF16 original) == the GGUF's Q8_0 tensor.
Q8_SUFFIXES = (
    ".attention.wq.weight",
    ".attention.wk.weight",
    ".attention.wv.weight",
    ".attention.wo.weight",
    ".attention.wo_gate.weight",
    ".attention.w_beta.weight",
    ".attention.w_decay.weight",
    ".ffn.ffn.w1.weight",
    ".ffn.ffn.w2.weight",
    ".shared_experts.w1.weight",
    ".shared_experts.w2.weight",
    ".routed_expert_down_proj.weight",
    ".routed_expert_up_proj.weight",
    "tok_embeddings.weight",
    "output.weight",
)


def is_q8_name(name: str) -> bool:
    return name.endswith(Q8_SUFFIXES)


def q8_0_codes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ggml quantize_row_q8_0_ref: d = amax/127, F16 scale, codes roundf(x * (1/d)).
    Returns (codes int8 [rows, cols], scales float32 [rows, cols/32] already F16-rounded)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, cols = x.shape
    xb = x.reshape(rows, cols // 32, 32)
    amax = np.abs(xb).max(axis=-1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    d16 = d.astype(np.float16)
    id_ = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    y = xb * id_[..., None]
    q = np.sign(y) * np.floor(np.abs(y) + np.float32(0.5))  # roundf: half away from zero
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.reshape(rows, cols), d16.astype(np.float32)


def q8_0_emulate(x: np.ndarray) -> np.ndarray:
    """Dequantised Q8_0 (codes * F16 scale), for the embedding rows and plain f32 use."""
    q, d16 = q8_0_codes(x)
    rows, cols = q.shape
    return (q.astype(np.float32).reshape(rows, cols // 32, 32) * d16[:, :, None]).reshape(rows, cols)


def q8_1_quant(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The reference CUDA path's activation quantisation (quantize_q8_1): per 32-block
    d = amax/127, codes roundf(x / d), stored scale F16(d). Returns (codes int8, d float32)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = x.shape[0]
    xb = x.reshape(n // 32, 32)
    amax = np.abs(xb).max(axis=-1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    d16 = d.astype(np.float16).astype(np.float32)
    safe = np.where(d != 0, d, np.float32(1.0))
    y = np.where(amax[:, None] > 0, xb / safe[:, None], np.float32(0.0)).astype(np.float32)
    q = np.sign(y) * np.floor(np.abs(y) + np.float32(0.5))
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.reshape(n), d16


KINT = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int32)


# ---------------------------------------------------------------------------------------------
# safetensors I/O


def write_safetensors(path: str, tensors: dict[str, np.ndarray]) -> None:
    header = {}
    blobs = []
    at = 0
    for name in sorted(tensors):
        a = tensors[name]
        if a.dtype == np.uint16:  # BF16 stored as raw bits
            dtype = "BF16"
            raw = a.tobytes()
        elif a.dtype == np.float32:
            dtype = "F32"
            raw = a.tobytes()
        elif a.dtype == np.uint8:
            dtype = "U8"
            raw = a.tobytes()
        else:
            raise TypeError(f"{name}: unsupported dtype {a.dtype}")
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        at += len(raw)
        blobs.append(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for b in blobs:
            f.write(b)


def load_safetensors_dir(d: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".safetensors"):
            continue
        p = os.path.join(d, fn)
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            data = f.read()
        for name, info in header.items():
            if name == "__metadata__":
                continue
            b, e = info["data_offsets"]
            raw = data[b:e]
            shape = info["shape"]
            if info["dtype"] == "BF16":
                a = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                out[name] = bf16_to_f32(a)
            elif info["dtype"] == "F32":
                out[name] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif info["dtype"] == "U8":
                out[name] = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
            else:
                raise ValueError(f"{name}: unsupported dtype {info['dtype']}")
    return out


# ---------------------------------------------------------------------------------------------
# the model (Mistral layout, float32, token at a time)


def sigmoid(x):
    x = np.asarray(x, dtype=np.float32)
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, np.float32(1.0) / (np.float32(1.0) + e), e / (np.float32(1.0) + e)).astype(np.float32)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    # ggml: sum of squares in double, mean in float32, scale = 1/sqrt(mean+eps),
    # then (x*scale)*w
    mean = np.float32(np.sum(np.square(x.astype(np.float64))) / x.shape[0])
    scale = np.float32(1.0 / np.sqrt(np.float32(mean + np.float32(eps))))
    return (x * scale) * w


def l2_norm(x: np.ndarray, eps: float) -> np.ndarray:
    # build_gdn_l2_norm: rms_norm(eps/n) then * 1/sqrt(n)  ==  x / sqrt(sum x^2 + eps)
    n = x.shape[0]
    mean = np.float32(np.sum(np.square(x.astype(np.float64))) / n)
    scale = np.float32(1.0 / np.sqrt(np.float32(mean + np.float32(eps) / np.float32(n))))
    return x * np.float32(scale * np.float32(1.0 / np.sqrt(np.float32(n))))


def clamped_relu2(x: np.ndarray, clamp: float) -> np.ndarray:
    c = np.float32(clamp) * np.tanh(x / np.float32(clamp))
    return np.square(np.maximum(c, np.float32(0.0)))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, np.float32(20.0))))).astype(np.float32)


class Ref:
    def __init__(self, cfg: dict, t: dict[str, np.ndarray], kv_f16: bool = True, q8_dense: bool = False):
        self.c = cfg
        self.kv_f16 = kv_f16
        self.q8_dense = q8_dense
        self.q8: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if q8_dense:
            for name, v in t.items():
                if is_q8_name(name):
                    self.q8[name] = q8_0_codes(v)
            t = {name: (q8_0_emulate(v) if is_q8_name(name) else v) for name, v in t.items()}
        self.t = t
        self.D = cfg["dim"]
        self.N = cfg["residual"]["wide_residual"]["num_residuals"]
        self.max_forget = float(cfg["residual"]["wide_residual"]["retention"]["max_forget"])
        self.eps = float(cfg["norm_eps"])
        self.clamp = float(cfg["squared_relu_tanh_clamp_scale"])
        self.moe = cfg["moe"]
        self.gdp = cfg["gdp"]
        self.dsa = cfg["dsa"]
        self.blocks = self._parse_pattern(cfg["hybrid_layer_pattern"])
        self.n_sub = len(cfg["hybrid_layer_pattern"])
        self.reset()

    @staticmethod
    def _parse_pattern(pattern):
        blocks = []
        i = 0
        while i < len(pattern):
            b = {"mixer": "gdp" if pattern[i] == "M" else "full", "hf_mixer": i, "ffn": "none", "hf_ffn": -1}
            if i + 1 < len(pattern) and pattern[i + 1] == "-":
                b["ffn"], b["hf_ffn"] = "dense", i + 1
                i += 2
            elif i + 1 < len(pattern) and pattern[i + 1] == "E":
                b["ffn"], b["hf_ffn"] = "moe", i
                i += 2
            else:
                i += 1
            blocks.append(b)
        return blocks

    def reset(self):
        self.pos = 0
        self.S = {}
        self.hist = {}
        self.kv = {}
        for bi, b in enumerate(self.blocks):
            if b["mixer"] == "gdp":
                self.S[bi] = np.zeros((self.gdp["n_qk_heads"], self.gdp["qk_head_dim"], self.gdp["qk_head_dim"]), dtype=np.float32)
                C = self.gdp["n_qk_heads"] * self.gdp["qk_head_dim"] + self.gdp["num_householder"] * self.gdp["n_qk_heads"] * self.gdp["qk_head_dim"] + self.gdp["num_householder"] * self.gdp["n_v_heads"] * self.gdp["v_head_dim"]
                self.hist[bi] = np.zeros((self.gdp["conv_kernel_size"] - 1, C), dtype=np.float32)
            else:
                self.kv[bi] = {"k": [], "v": []}

    # -- stream factors (checkpoint's logits -> the reference's sigmoid forms)
    def _read_factor(self, prefix):
        rl = self.t[prefix + ".reader.read_logit"]
        wl = self.t[prefix + ".writer.write_logit"]
        tl = self.t[prefix + ".writer.discount.retention_logit"]
        ret = 1.0 - np.float32(self.max_forget) * sigmoid(-tl)
        if self.q8_dense:
            ret = f16_round(ret)  # the reference GGUF stores the retention diagonal as F16
        return (sigmoid(rl), 2.0 * sigmoid(wl), ret)

    def _read_only(self, logit_name, streams):
        rd = sigmoid(self.t[logit_name])
        x = np.zeros(self.D, dtype=np.float32)
        for s in range(self.N):
            x += rd[s] * streams[s * self.D:(s + 1) * self.D]
        return x

    def _read_norm(self, prefix, streams, norm_name):
        x = self._read_only(prefix + ".reader.read_logit", streams)
        return rms_norm(x, self.t[norm_name], self.eps)

    def _write(self, prefix, streams, update):
        _, wr, ret = self._read_factor(prefix)
        out = np.empty_like(streams)
        for s in range(self.N):
            out[s * self.D:(s + 1) * self.D] = ret[s] * streams[s * self.D:(s + 1) * self.D] + wr[s] * update
        return out

    def _mm(self, name, x):
        """A dense matrix times a vector: the reference's Q8_0 path (Q8_1 activations, integer
        dot per 32-block, (d_w*d_x)*sum in F32) when q8_dense, plain F32 otherwise."""
        W = self.t[name]
        if not (self.q8_dense and name in self.q8):
            return W @ x
        qc, sc = self.q8[name]
        rows, cols = qc.shape
        nb = cols // 32
        qx, dx = q8_1_quant(x)
        wb = qc.reshape(rows, nb, 32).astype(np.int32)
        xb = qx.reshape(nb, 32).astype(np.int32)
        sumi = (wb * xb[None, :, :]).sum(axis=-1).astype(np.float32)
        return ((sc * dx[None, :]) * sumi).sum(axis=-1).astype(np.float32)

    def _expert_mm(self, packed, scale, x, rows, cols):
        """One MXFP4 expert projection times a vector: the reference's MXFP4 x Q8_1 MMVQ
        integer dot when q8_dense, plain dequantised F32 otherwise."""
        if not self.q8_dense:
            return mxfp4_dequant(packed, scale) @ x
        nb = cols // 32
        qx, dx = q8_1_quant(x)
        p = packed.reshape(rows, nb, 16)
        sc = scale.reshape(rows, nb)
        lo = (p & 0x0F).astype(np.int64)
        hi = ((p >> 4) & 0x0F).astype(np.int64)
        vals = np.stack([lo, hi], axis=-1).reshape(rows, nb, 32)
        kv = KINT[vals]
        xb = qx.reshape(nb, 32).astype(np.int32)
        sumi = (kv * xb[None, :, :]).sum(axis=-1).astype(np.float32)
        d = e8m0_to_f32(sc) * dx[None, :]
        return (d * sumi).sum(axis=-1).astype(np.float32)

    def _gdp(self, b, bi, x):
        g = self.gdp
        h, dq, dv, r, ck = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
        at = f"layers.{b['hf_mixer']}.attention."
        # projections, head-major k/v/beta as stored
        qv = self._mm(at + "wq.weight", x)
        kv_hm = self._mm(at + "wk.weight", x).reshape(h, r, dq)          # [head, step, dim]
        vv_hm = self._mm(at + "wv.weight", x).reshape(h, r, dv)
        beta_hm = sigmoid(self._mm(at + "w_beta.weight", x)).reshape(h, r)
        dec = softplus(self._mm(at + "w_decay.weight", x) + self.t[at + "decay.dt_bias"])
        a = -np.exp(self.t[at + "decay.A_log"])
        gate = silu(self._mm(at + "wo_gate.weight", x))

        # channels as the checkpoint's conv kernels expect them: q (head-major) | k (head,step) | v (head,step)
        cur = np.concatenate([qv, kv_hm.reshape(h * r * dq), vv_hm.reshape(h * r * dv)])
        conv_w = np.concatenate([self.t[at + "q_conv1d.weight"], self.t[at + "k_conv1d.weight"], self.t[at + "v_conv1d.weight"]], axis=0)
        # history [ck-1, C]: [0]=t-1 ... [ck-2]=t-(ck-1); y[t] = sum_j w[j]*x[t-(ck-1)+j]
        hist = self.hist[bi]
        y = np.zeros_like(cur)
        for j in range(ck - 1):
            y += conv_w[:, j] * hist[ck - 2 - j]
        y += conv_w[:, ck - 1] * cur
        mixed = silu(y)
        self.hist[bi] = np.concatenate([cur[None, :], hist[:-1]], axis=0)

        q_off = 0
        k_off = h * dq
        v_off = h * dq + r * h * dq
        q = np.stack([l2_norm(mixed[q_off + i * dq:q_off + (i + 1) * dq], 1e-6) for i in range(h)])
        k = np.zeros((r, h, dq), dtype=np.float32)
        for step in range(r):
            for head in range(h):
                s = k_off + (head * r + step) * dq
                k[step, head] = l2_norm(mixed[s:s + dq], 1e-6)
        v = np.zeros((r, h, dv), dtype=np.float32)
        for step in range(r):
            for head in range(h):
                s = v_off + (head * r + step) * dv
                v[step, head] = mixed[s:s + dv]

        decay = np.exp(dec * a)  # per head: exp(softplus(w_decay x + dt_bias) * -exp(A_log))
        S = self.S[bi]  # [head, i, j] = S[i][j]
        out = np.zeros((h, dv), dtype=np.float32)
        for head in range(h):
            M = S[head]  # M[j, i] = S[i][j]
            for step in range(r):
                if step == 0:
                    M *= decay[head]
                kk = k[step, head]
                vv = v[step, head]
                beta = beta_hm[head, step]
                vp = np.zeros(dq, dtype=np.float32)
                vp[:dv] = vv
                delta = (vp - M @ kk) * beta
                M += np.outer(delta, kk)
            out[head] = (M[:dv] @ q[head]) * np.float32(1.0 / np.sqrt(np.float32(dq)))
        out = out * gate.reshape(h, dv)
        for head in range(h):
            o = out[head]
            mean = np.float32(np.sum(np.square(o.astype(np.float64))) / dv)
            sc = np.float32(1.0 / np.sqrt(np.float32(mean + np.float32(self.eps))))
            out[head] = (o * sc) * self.t[at + "o_norm.weight"][head * dv:(head + 1) * dv]
        return self._mm(at + "wo.weight", out.reshape(-1))

    def _full(self, b, bi, x):
        at = f"layers.{b['hf_mixer']}.attention."
        hd, nh = self.c["head_dim"], self.c["n_heads"]
        q = self._mm(at + "wq.weight", x).reshape(nh, hd)
        k = self._mm(at + "wk.weight", x)
        v = self._mm(at + "wv.weight", x)
        if self.kv_f16:
            k = f16_round(k)
            v = f16_round(v)
        self.kv[bi]["k"].append(k)
        self.kv[bi]["v"].append(v)
        K = np.stack(self.kv[bi]["k"])  # [t, hd]
        V = np.stack(self.kv[bi]["v"])
        scale = np.float32(1.0 / np.sqrt(np.float32(hd)))
        out = np.zeros((nh, hd), dtype=np.float32)
        for head in range(nh):
            scores = (K @ q[head]) * scale
            mx = scores.max()
            e = np.exp(scores - mx)
            p = e / np.float32(e.astype(np.float64).sum())
            out[head] = p @ V
        return self._mm(at + "wo.weight", out.reshape(-1))

    def _moe(self, b, ffn_in, shortcut):
        m = self.moe
        at = f"layers.{b['hf_ffn']}."
        E, H, L = m["num_experts"], m["expert_hidden_dim"], m["expert_latent_dim"]
        K = m["num_experts_per_tok"]
        logits = self.t[at + "gate.weight"] @ shortcut  # F32 in the reference: plain dot
        scores = sigmoid(logits)
        bias = self.t[at + "router_biases"]
        keys = (logits if m["router_bias_space"] == "logit" else scores) + bias
        ids = np.argsort(-keys, kind="stable")[:K]
        w = scores[ids].copy()
        w = w / np.float32(w.astype(np.float64).sum()) * np.float32(m["routed_scale"])
        latent_in = self._mm(at + "routed_expert_down_proj.weight", shortcut)
        routed = np.zeros(L, dtype=np.float32)
        for k in range(K):
            e = int(ids[k])
            packed1 = self.t[f"{at}experts.{e}.w1.weight"].view(np.uint8)
            scale1 = self.t[f"{at}experts.{e}.w1.weight_scale"].view(np.uint8)
            packed2 = self.t[f"{at}experts.{e}.w2.weight"].view(np.uint8)
            scale2 = self.t[f"{at}experts.{e}.w2.weight_scale"].view(np.uint8)
            hid = clamped_relu2(self._expert_mm(packed1, scale1, latent_in, H, L), self.clamp)
            routed += w[k] * self._expert_mm(packed2, scale2, hid, L, H)
        routed = rms_norm(routed, self.t[at + "routed_expert_norm.weight"], self.eps)
        routed_out = self._mm(at + "routed_expert_up_proj.weight", routed)
        hid = clamped_relu2(self._mm(at + "shared_experts.w1.weight", ffn_in), self.clamp)
        shared_out = self._mm(at + "shared_experts.w2.weight", hid)
        return routed_out + shared_out

    def step(self, tok: int) -> np.ndarray:
        D, N = self.D, self.N
        e = self.t["tok_embeddings.weight"][tok]
        streams = np.tile(e, N).astype(np.float32)
        for bi, b in enumerate(self.blocks):
            at = f"layers.{b['hf_mixer']}."
            x = self._read_norm(at + "attention_connection", streams, at + "attention_norm.weight")
            if b["ffn"] == "moe":
                ff = f"layers.{b['hf_ffn']}."
                shortcut = rms_norm(self._read_only(ff + "shortcut_moe_reader.read_logit", streams), self.t[ff + "shortcut_moe_pre_norm.weight"], self.eps)
            update = self._gdp(b, bi, x) if b["mixer"] == "gdp" else self._full(b, bi, x)
            streams = self._write(at + "attention_connection", streams, update)
            if b["ffn"] != "none":
                ff = f"layers.{b['hf_ffn']}."
                ffn_in = self._read_norm(ff + "ffn_connection", streams, ff + "ffn_norm.weight")
                if b["ffn"] == "dense":
                    hid = clamped_relu2(self._mm(ff + "ffn.ffn.w1.weight", ffn_in), self.clamp)
                    update = self._mm(ff + "ffn.ffn.w2.weight", hid)
                else:
                    update = self._moe(b, ffn_in, shortcut)
                streams = self._write(ff + "ffn_connection", streams, update)
        rd = sigmoid(self.t["wide_residual_readout.read_logit"])
        x = np.zeros(D, dtype=np.float32)
        for s in range(N):
            x += rd[s] * streams[s * D:(s + 1) * D]
        x = rms_norm(x, self.t["norm.weight"], self.eps)
        self.pos += 1
        return self._mm("output.weight", x)


# ---------------------------------------------------------------------------------------------
# tiny fixture


def tiny_params() -> dict:
    return {
        "dim": 32,  # multiple of 32 so the Q8_0 emulation (block 32) is exercised on every dense matrix
        "n_layers": 4,
        "head_dim": 16,
        "hidden_dim": 32,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-05,
        "vocab_size": 16,
        "tied_embeddings": False,
        "max_position_embeddings": 2048,
        "nope": "nope",
        "dsa": {
            "topk": 4,
            "n_heads": 1,
            "head_dim": 2,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-06,
            "sharing": "full,full,full,full",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "expert_parallel": 1,
            "first_k_dense_replace": 0,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "hybrid_layer_pattern": "M-*E",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
    }


def build_tiny(out_dir: str, seed: int = 1234) -> None:
    rng = np.random.default_rng(seed)
    cfg = tiny_params()
    D, V = cfg["dim"], cfg["vocab_size"]
    h, dq, dv = cfg["gdp"]["n_qk_heads"], cfg["gdp"]["qk_head_dim"], cfg["gdp"]["v_head_dim"]
    r = cfg["gdp"]["num_householder"]
    nh, hd = cfg["n_heads"], cfg["head_dim"]
    E, H, L, En = cfg["moe"]["num_experts"], cfg["moe"]["expert_hidden_dim"], cfg["moe"]["expert_latent_dim"], cfg["moe"]["num_experts_per_tok"]
    dense = cfg["hidden_dim"]
    N = cfg["residual"]["wide_residual"]["num_residuals"]

    t: dict[str, np.ndarray] = {}

    def bf(name, shape, std=0.15):
        t[name] = bf16_round(rng.normal(0.0, std, size=shape).astype(np.float32))

    def bf1(name, shape, mean=1.0, std=0.1):
        t[name] = bf16_round((mean + rng.normal(0.0, std, size=shape)).astype(np.float32))

    def logits(name, n, std=0.6):
        t[name] = bf16_round(rng.normal(0.0, std, size=(n,)).astype(np.float32))

    bf("tok_embeddings.weight", (V, D), 0.3)
    bf("output.weight", (V, D), 0.15)
    bf1("norm.weight", (D,))
    logits("wide_residual_readout.read_logit", N)

    def connection(prefix):
        logits(prefix + ".reader.read_logit", N)
        logits(prefix + ".writer.write_logit", N)
        logits(prefix + ".writer.discount.retention_logit", N)

    for b in Ref._parse_pattern(cfg["hybrid_layer_pattern"]):
        at = f"layers.{b['hf_mixer']}."
        bf1(at + "attention_norm.weight", (D,))
        connection(at + "attention_connection")
        if b["mixer"] == "gdp":
            bf(at + "attention.wq.weight", (h * dq, D))
            bf(at + "attention.wk.weight", (h * r * dq, D))       # [head][step][dim] rows
            bf(at + "attention.wv.weight", (h * r * dv, D))
            bf(at + "attention.wo.weight", (D, h * dv))
            bf(at + "attention.wo_gate.weight", (h * dv, D))
            bf(at + "attention.q_conv1d.weight", (h * dq, 4))
            bf(at + "attention.k_conv1d.weight", (h * r * dq, 4))
            bf(at + "attention.v_conv1d.weight", (h * r * dv, 4))
            bf(at + "attention.w_beta.weight", (h * r, D))
            bf(at + "attention.w_decay.weight", (h, D))
            t[at + "attention.decay.A_log"] = bf16_round(rng.normal(-1.0, 0.4, size=(h,)).astype(np.float32))  # -exp < 0
            logits(at + "attention.decay.dt_bias", h, 0.5)
            bf1(at + "attention.o_norm.weight", (h * dv,))
        else:
            bf(at + "attention.wq.weight", (nh * hd, D))
            bf(at + "attention.wk.weight", (hd, D))
            bf(at + "attention.wv.weight", (hd, D))
            bf(at + "attention.wo.weight", (D, nh * hd))
        if b["ffn"] == "none":
            continue
        ff = f"layers.{b['hf_ffn']}."
        bf1(ff + "ffn_norm.weight", (D,))
        connection(ff + "ffn_connection")
        if b["ffn"] == "dense":
            bf(ff + "ffn.ffn.w1.weight", (dense, D))
            bf(ff + "ffn.ffn.w2.weight", (D, dense))
        else:
            logits(ff + "shortcut_moe_reader.read_logit", N)
            bf1(ff + "shortcut_moe_pre_norm.weight", (D,))
            bf(ff + "gate.weight", (E, D), 0.4)
            t[ff + "router_biases"] = rng.normal(0.0, 0.3, size=(E,)).astype(np.float32)
            bf(ff + "routed_expert_down_proj.weight", (L, D))
            bf(ff + "routed_expert_up_proj.weight", (D, L))
            bf1(ff + "routed_expert_norm.weight", (L,))
            bf(ff + "shared_experts.w1.weight", (H, D))
            bf(ff + "shared_experts.w2.weight", (D, H))
            for e in range(E):
                t[f"{ff}experts.{e}.w1.weight"] = rng.integers(0, 256, size=(H, L // 2), dtype=np.uint8)
                t[f"{ff}experts.{e}.w1.weight_scale"] = rng.integers(122, 133, size=(H, L // 32), dtype=np.uint8)
                t[f"{ff}experts.{e}.w2.weight"] = rng.integers(0, 256, size=(L, H // 2), dtype=np.uint8)
                t[f"{ff}experts.{e}.w2.weight_scale"] = rng.integers(122, 133, size=(L, H // 32), dtype=np.uint8)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    write_safetensors(os.path.join(out_dir, "consolidated-00001-of-00001.safetensors"), t)
    t = load_safetensors_dir(out_dir)  # what the model actually reads: BF16 already rounded, U8 as bytes

    # golden: logits at every prompt position, then greedy decode
    prompt = [1, 5, 3, 7, 2, 5]
    ref = Ref(cfg, t)
    steps = []
    for tok in prompt:
        lg = ref.step(tok)
        steps.append({"token": tok, "logits": [float(x) for x in lg]})
    gen = []
    for _ in range(4):
        nxt = int(np.argmax(steps[-1]["logits"]))
        gen.append(nxt)
        lg = ref.step(nxt)
        steps.append({"token": nxt, "logits": [float(x) for x in lg]})
    golden = {"model": "tiny", "prompt": prompt, "generated": gen, "steps": steps}
    with open(os.path.join(out_dir, "golden.json"), "w") as f:
        json.dump(golden, f, indent=1)

    # the same model with the reference GGUF's Q8_0 dense weights emulated from the BF16
    ref8 = Ref(cfg, t, q8_dense=True)
    steps8 = []
    for tok in prompt:
        steps8.append({"token": tok, "logits": [float(x) for x in ref8.step(tok)]})
    gen8 = []
    for _ in range(4):
        nxt = int(np.argmax(steps8[-1]["logits"]))
        gen8.append(nxt)
        steps8.append({"token": nxt, "logits": [float(x) for x in ref8.step(nxt)]})
    golden8 = {"model": "tiny-q8", "prompt": prompt, "generated": gen8, "steps": steps8}
    with open(os.path.join(out_dir, "golden_q8.json"), "w") as f:
        json.dump(golden8, f, indent=1)
    print(f"wrote {out_dir}: {len(t)} tensors, prompt {prompt}, greedy {gen}; q8 greedy {gen8}")


# ---------------------------------------------------------------------------------------------
# compare


def _steps_of(doc):
    if isinstance(doc, dict) and "steps" in doc:
        return [s["logits"] if isinstance(s, dict) else s for s in doc["steps"]]
    if isinstance(doc, dict):
        for key in ("logits", "prompt_logits"):
            if key in doc and isinstance(doc[key], list) and doc[key] and isinstance(doc[key][0], list):
                return doc[key]
    raise ValueError("no logits list found (want {steps:[{logits:[...]}]} or {logits:[[...]]})")


def compare(ours_path: str, ref_path: str) -> int:
    a = _steps_of(json.load(open(ours_path)))
    b = _steps_of(json.load(open(ref_path)))
    n = min(len(a), len(b))
    if len(a) != len(b):
        print(f"WARNING: {len(a)} steps vs {len(b)} steps; comparing {n}")
    worst = 0.0
    mean_sum = 0.0
    cnt = 0
    top1_same = 0
    for i in range(n):
        x = np.asarray(a[i], dtype=np.float64)
        y = np.asarray(b[i], dtype=np.float64)
        if x.shape != y.shape:
            print(f"step {i}: shape {x.shape} vs {y.shape}")
            return 1
        d = np.abs(x - y)
        worst = max(worst, float(d.max()))
        mean_sum += float(d.mean())
        cnt += 1
        if int(np.argmax(x)) == int(np.argmax(y)):
            top1_same += 1
        else:
            print(f"step {i}: argmax ours={int(np.argmax(x))} ref={int(np.argmax(y))}")
    print(f"steps={n} max_abs_logit_diff={worst:.6g} mean_abs_logit_diff={mean_sum / max(cnt, 1):.6g} top1_agree={top1_same}/{n}")
    return 0 if top1_same == n else 2


# ---------------------------------------------------------------------------------------------
# compare against a llama.cpp reference dump (examples/nemodump/nemodump.cpp schema):
#   ref JSON: {prompt:[ids incl BOS], generated:[ids],
#              steps:[{step, token, logit, full_row, top:[[id, logit], ...]}],
#              full_logits_file: raw f32 rows, row s = n_vocab logits after prompt + s generated tokens}
#   ours JSON (tools/nemo-forward): {prompt:[ids], generated:[ids], steps:[{token, logits:[...]}]}
#   our row for ref step s is steps[len(prompt)-1+s]: the logits after prompt + s generated tokens.


def compare_ref(ours_path: str, ref_path: str) -> int:
    ours = json.load(open(ours_path))
    ref = json.load(open(ref_path))
    ref_prompt = [int(x) for x in ref["prompt"]]
    ref_gen = [int(x) for x in ref.get("generated", [])]
    ref_steps = ref["steps"]
    our_prompt = [int(x) for x in ours["prompt"]]
    our_steps = ours["steps"]
    our_tokens = [int(s["token"]) for s in our_steps]
    print(f"ref: {len(ref_prompt)} prompt tokens, {len(ref_gen)} generated, {len(ref_steps)} steps, model {ref.get('model_file','?')}")
    print(f"ours: {len(our_prompt)} prompt tokens, {len(ours.get('generated', []))} generated, {len(our_steps)} steps")
    if our_prompt != ref_prompt:
        print(f"PROMPT MISMATCH: ours {our_prompt} vs ref {ref_prompt}")
        return 1
    n = min(len(ref_steps), len(our_steps) - (len(our_prompt) - 1))
    if n <= 0:
        print("not enough steps to compare")
        return 1
    off = len(our_prompt) - 1

    our_full = None
    ofpath = ours.get("full_logits_file") or ""
    if not ofpath:
        cand = ours_path + ".logits.f32"
        if os.path.exists(cand):
            ofpath = cand
    if ofpath and os.path.exists(ofpath):
        raw = np.fromfile(ofpath, dtype=np.float32)
        onv = int(ours.get("n_vocab", 0))
        if onv and raw.size % onv == 0:
            our_full = raw.reshape(-1, onv)
            print(f"ours full logits: {our_full.shape[0]} rows x {onv} from {ofpath}")

    full = None
    rows = 0
    fpath = ref.get("full_logits_file") or ""
    if not fpath:
        cand = ref_path[:-5] + ".logits.f32" if ref_path.endswith(".json") else ref_path + ".logits.f32"
        if os.path.exists(cand):
            fpath = cand
    if fpath and os.path.exists(fpath):
        raw = np.fromfile(fpath, dtype=np.float32)
        nv = int(ref.get("n_vocab", 0))
        if nv and raw.size % nv == 0:
            full = raw.reshape(-1, nv)
            rows = full.shape[0]
            print(f"ref full logits: {rows} rows x {nv} from {fpath}")

    worst = 0.0
    mean_sum = 0.0
    mean_n = 0
    top1 = 0
    top5 = 0
    greedy_seq = 0
    for s in range(n):
        st = ref_steps[s]
        if our_full is not None and off + s < our_full.shape[0]:
            a = our_full[off + s]
        else:
            row = our_steps[off + s]["logits"]
            a = np.asarray(row, dtype=np.float32)
        ref_tok = int(st["token"])
        our_tok = int(np.argmax(a))
        our_top = np.argsort(-a, kind="stable")[:5]
        line = f"step {s:2d}: ref tok={ref_tok:6d} ours tok={our_tok:6d} {'OK' if our_tok == ref_tok else 'DIFF'}"
        if ref_tok == our_tok:
            top1 += 1
            greedy_seq += 1
        if our_tok == int(ref_gen[s]) if s < len(ref_gen) else False:
            pass
        frow = -1
        if full is not None and s < rows and st.get("full_row", s) == s:
            frow = s
            r = full[s]
            if r.size == a.size:
                d = np.abs(r - a)
                mx = float(d.max())
                mn = float(d.mean())
                worst = max(worst, mx)
                mean_sum += mn
                mean_n += 1
                line += f"  full: max|d|={mx:.5g} mean|d|={mn:.5g} ref_max={float(r.max()):.4f} our_max={float(a.max()):.4f}"
                rtop = np.argsort(-r, kind="stable")[:5]
                ov = len(set(our_top.tolist()) & set(rtop.tolist()))
                if ov >= 5:
                    top5 += 1
                line += f" top5_overlap={ov} ref_top1={int(rtop[0])}({float(r[rtop[0]]):.4f}) our@ref={float(a[ref_tok]):.4f} rank={int((a > a[ref_tok]).sum())}"
            else:
                line += f"  full row size {r.size} != our {a.size}"
        else:
            # top-k only: compare our logits at the reference's top ids
            top = st["top"]
            ours_at = [(int(i), float(a[int(i)])) for i, _ in top]
            line += "  top: " + " ".join(f"{i}:{v:.4f}" for i, v in top[:3]) + " | ours: " + " ".join(f"{i}:{v:.4f}" for i, v in ours_at[:3])
            rank_ok = int(ours_at[0][0] == our_top[0])
            # ref top-1 value vs ours
            line += f" ref_top1_val={top[0][1]:.4f} our@ref_top1={ours_at[0][1]:.4f} our_rank_of_ref_top1={int((a > a[int(top[0][0])]).sum())}"
        print(line)
    nfull = mean_n
    print(f"SUMMARY steps={n} greedy_top1={top1}/{n} full_rows={nfull} max_abs_logit_diff={worst:.6g} mean_abs_logit_diff={mean_sum / max(mean_n,1):.6g} top5_exact={top5}/{nfull}")
    if len(ref_gen) and len(ours.get("generated", [])) >= len(ref_gen):
        same = sum(1 for i in range(len(ref_gen)) if int(ours["generated"][i]) == int(ref_gen[i]))
        print(f"greedy sequence: ours generated == ref generated on {same}/{len(ref_gen)} positions")
    return 0 if top1 == n else 2


# ---------------------------------------------------------------------------------------------
# main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-tiny", metavar="DIR", help="write the tiny fixture")
    ap.add_argument("--check", metavar="DIR", help="recompute the tiny golden and compare to golden.json")
    ap.add_argument("--compare", nargs=2, metavar=("OURS", "REF"), help="compare two logit dumps")
    ap.add_argument("--compare-ref", nargs=2, metavar=("OURS", "REF_JSON"), help="compare ours against a llama.cpp nemodump reference")
    args = ap.parse_args()
    if args.gen_tiny:
        build_tiny(args.gen_tiny)
        return 0
    if args.check:
        cfg = json.load(open(os.path.join(args.check, "params.json")))
        t = load_safetensors_dir(args.check)
        worst = 0.0
        for fname, q8 in (("golden.json", False), ("golden_q8.json", True)):
            golden = json.load(open(os.path.join(args.check, fname)))
            ref = Ref(cfg, t, q8_dense=q8)
            w = 0.0
            for st in golden["steps"]:
                lg = ref.step(st["token"])
                w = max(w, float(np.max(np.abs(lg - np.asarray(st["logits"], dtype=np.float32)))))
            print(f"{fname} recompute max diff {w:.3g}")
            worst = max(worst, w)
        return 0 if worst < 1e-5 else 1
    if args.compare:
        return compare(args.compare[0], args.compare[1])
    if args.compare_ref:
        return compare_ref(args.compare_ref[0], args.compare_ref[1])
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
