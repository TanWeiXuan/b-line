#!/usr/bin/env python3
"""Golden for tests/test_qwen38_mrope_host.cpp: the real Qwen4Exp (Qwen3.8) code's M-RoPE.

Run with the vLLM venv (CPU torch is enough, no GPU):  ~/vllm-034-b70/venv/bin/python gen.py OUTDIR [CONFIG_JSON]
Calls Qwen4ExpModel.get_rope_index (positions), Qwen4ExpTextRotaryEmbedding.forward (cos / sin, bf16, interleaved
recomposition) and apply_rotary_pos_emb (the rotation) from transformers.models.qwen4_exp, on a toy multimodal sequence.
Writes index.json, pos.i32 [3][n], cos.u16 / sin.u16 [n][32] (bf16 bits), q_in.f32 / q_out.f32 [n][64] (a head's rotary
dims), blk_in.f32 / blk_out.f32 [n/4][64] (pooled index keys roped with the cos / sin of the block's FIRST token).
"""
import json, os, sys, types, functools
import numpy as np
import torch
from transformers.models.qwen4_exp import modeling_qwen4_exp as M
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

out = sys.argv[1]
cfgp = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/lumnus/serve/serve-config-qsa/config.json")
os.makedirs(out, exist_ok=True)
raw = json.load(open(cfgp))
tc = raw.get("text_config", raw)
cfg = Qwen4ExpTextConfig(**{k: v for k, v in tc.items() if k not in ("model_type", "architectures")})
rot = M.Qwen4ExpTextRotaryEmbedding(cfg)
sec = list(rot.mrope_section)

merge = raw.get("vision_config", {}).get("spatial_merge_size", 2)
layout = [("text", 5), ("image", 12, 16), ("text", 9), ("image", 8, 8), ("text", 7), ("image", 4, 6), ("text", 6)]
ids, types_, grids = [], [], []
for seg in layout:
    if seg[0] == "text":
        ids += [1] * seg[1]; types_ += [0] * seg[1]
    else:
        gh, gw = seg[1] // merge, seg[2] // merge
        ids += [2] * (gh * gw); types_ += [1] * (gh * gw); grids.append([1, seg[1], seg[2]])
n = len(ids)
fake = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=merge)))
fake.get_vision_position_ids = functools.partial(M.Qwen4ExpModel.get_vision_position_ids, fake)
pos, delta = M.Qwen4ExpModel.get_rope_index(fake, torch.tensor([ids]), torch.tensor([types_], dtype=torch.int32),
                                            image_grid_thw=torch.tensor(grids))
x = torch.zeros(1, dtype=torch.bfloat16)
cos, sin = rot(x, pos)  # [1, n, 64] bf16 (cos | cos)
assert cos.shape == (1, n, 64), cos.shape
g = torch.Generator().manual_seed(7)
q = torch.randn(1, 1, n, 64, generator=g).to(torch.bfloat16).float()
qr, _ = M.apply_rotary_pos_emb(q, q.clone(), cos, sin, unsqueeze_dim=1)
nb = n // 4
bk = torch.randn(1, 1, nb, 64, generator=g).to(torch.bfloat16).float()
starts = torch.arange(0, nb * 4, 4)
bcos, bsin = cos.index_select(1, starts), sin.index_select(1, starts)  # the block's first token (the reference's group_starts)
br, _ = M.apply_rotary_pos_emb(bk, bk.clone(), bcos, bsin, unsqueeze_dim=1)
pos.numpy().astype(np.int32).tofile(f"{out}/pos.i32")
cos[0, :, :32].view(torch.int16).numpy().tofile(f"{out}/cos.u16")
sin[0, :, :32].view(torch.int16).numpy().tofile(f"{out}/sin.u16")
q[0, 0].numpy().astype(np.float32).tofile(f"{out}/q_in.f32")
qr[0, 0].numpy().astype(np.float32).tofile(f"{out}/q_out.f32")
bk[0, 0].numpy().astype(np.float32).tofile(f"{out}/blk_in.f32")
br[0, 0].numpy().astype(np.float32).tofile(f"{out}/blk_out.f32")
json.dump({"n": n, "layout": layout, "merge": merge, "mrope_section": sec, "theta": cfg.rope_parameters["rope_theta"],
           "delta": int(delta.item()), "nb": nb, "text_len": n}, open(f"{out}/index.json", "w"))
print("ok", n, "rows, sections", sec, "delta", int(delta.item()), "pos max", int(pos.max()))
