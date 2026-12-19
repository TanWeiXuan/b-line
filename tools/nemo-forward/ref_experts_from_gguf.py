#!/usr/bin/env python3
"""Extract the reference GGUF's MXFP4 routed experts into the override layout the nemo
host forward reads (ModelOptions::expert_override_dir), so a logit comparison against
llama.cpp uses exactly the reference's expert values for every MoE layer.

Why: the reference build (AtomicChat MXFP4_MOE GGUF) re-encodes the routed experts of 7
MoE layers whose original checkpoint tensors use a different packed format (blocks 7, 8, 9,
10, 12, 13, 14 -> HF sublayers 12, 14, 16, 18, 21, 23, 25). The other 21 layers are byte
identical between the original and the GGUF. Extracting all 28 layers from the GGUF gives
one consistent source matching the reference exactly, and is also the natural starting point
for our own quant pack (M2).

GGUF MXFP4 block (17 B): e (E8M0) then 16 code bytes; element j in the low nibble of byte
j, element j+16 in the high nibble (ggml block_mxfp4).
Override layout: one file per MoE sublayer `layers.<hf_layer>.experts.bin`:
  w1.packed  U8 [E, H, L/2]   (original checkpoint's packed order: element 2i low, 2i+1 high)
  w1.scale   U8 [E, H, L/32]
  w2.packed  U8 [E, L, H/2]
  w2.scale   U8 [E, L, H/32]
(the HF side's nibble order; the codes are the same E2M1 values, so this is a lossless
re-layout of the reference's values).

usage: ref_experts_from_gguf.py --gguf SHARD1 [SHARD2 ...] --out DIR [--layers 12,14,...]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

E, H, L = 512, 4096, 768


class GGUF:
    def __init__(self, path: str):
        self.f = open(path, "rb")
        f = self.f
        assert f.read(4) == b"GGUF"
        f.read(4)
        self.nt, = struct.unpack("<Q", f.read(8))
        nkv, = struct.unpack("<Q", f.read(8))
        br = _BR(f)
        for _ in range(nkv):
            br.s()
            t = br.u32()
            _skipval(br, t)
        self.infos = {}
        for _ in range(self.nt):
            name = br.s()
            nd = br.u32()
            dims = struct.unpack("<" + "Q" * nd, br.bytes(8 * nd))
            tt = br.u32()
            off = br.u64()
            self.infos[name] = (dims, tt, off)
        pos = f.tell() - len(br.b) + br.p
        self.data_start = (pos + 31) // 32 * 32

    def read(self, name: str, offset: int, n: int) -> bytes:
        self.f.seek(self.data_start + self.infos[name][2] + offset)
        return self.f.read(n)


class _BR:
    def __init__(self, f):
        self.f = f
        self.b = b""
        self.p = 0

    def bytes(self, n):
        while self.p + n > len(self.b):
            self.b = self.b[self.p:]
            self.p = 0
            d = self.f.read(max(1 << 20, n))
            if not d:
                raise EOFError
            self.b += d
        out = self.b[self.p:self.p + n]
        self.p += n
        return out

    def u32(self):
        return struct.unpack("<I", self.bytes(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.bytes(8))[0]

    def s(self):
        n = self.u64()
        return self.bytes(n).decode("utf-8", "replace")


def _skipval(br, t):
    if t in (0, 7, 1):
        br.bytes(1)
    elif t in (2, 3):
        br.bytes(2)
    elif t in (4, 5, 6):
        br.bytes(4)
    elif t in (10, 11, 12):
        br.bytes(8)
    elif t == 8:
        br.s()
    elif t == 9:
        at = br.u32()
        n = br.u64()
        if at == 8:
            for _ in range(n):
                br.s()
        elif at == 9:
            for _ in range(n):
                _skipval(br, 9)
        else:
            br.bytes(n * {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[at])


def blocks_to_hf(raw_rows: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """raw_rows: [rows, cols/32*17] u8 GGUF block_mxfp4 rows -> (packed [rows, cols/2], scale [rows, cols/32])."""
    nb = cols // 32
    b = raw_rows.reshape(rows, nb, 17)
    e = np.ascontiguousarray(b[:, :, 0])
    qs = b[:, :, 1:]  # [rows, nb, 16]
    lo = qs & 0x0F
    hi = (qs >> 4) & 0x0F
    # element j (0..15) = low nibble of byte j; element j+16 = high nibble of byte j
    # HF packed byte j (0..15) holds elements 2j (low), 2j+1 (high)
    out = np.empty((rows, nb, 16), dtype=np.uint8)
    for j in range(8):
        out[:, :, j] = lo[:, :, 2 * j] | (lo[:, :, 2 * j + 1] << 4)
    for j in range(8):
        out[:, :, 8 + j] = hi[:, :, 2 * j] | (hi[:, :, 2 * j + 1] << 4)
    return out.reshape(rows, cols // 2), e


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="", help="comma-separated HF MoE sublayer indices (default: all 28)")
    ap.add_argument("--experts", type=int, default=E)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    # HF sublayer -> block: read from the layer pattern (same rule as the converter).
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    moe_hf = [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66]
    block_of = {}
    bid = -1
    i = 0
    while i < len(pattern):
        if pattern[i] in "M*":
            bid += 1
        if pattern[i] in "M*" and i + 1 < len(pattern) and pattern[i + 1] == "E":
            block_of[i] = bid
        i += 1
    layers = [int(x) for x in args.layers.split(",") if x.strip()] or moe_hf
    os.makedirs(args.out, exist_ok=True)

    readers = [GGUF(p) for p in args.gguf]
    index = {}
    for r in readers:
        for n in r.infos:
            if n.startswith("blk."):
                index[n] = r

    def reader_for(name: str):
        if name not in index:
            raise KeyError(name)
        return index[name]

    for hf in layers:
        blk = block_of[hf]
        up = reader_for(f"blk.{blk}.ffn_up_exps.weight")
        dn = reader_for(f"blk.{blk}.ffn_down_exps.weight")
        up_dims, _, _ = up.infos[f"blk.{blk}.ffn_up_exps.weight"]
        dn_dims, _, _ = dn.infos[f"blk.{blk}.ffn_down_exps.weight"]
        assert (int(up_dims[0]), int(up_dims[1]), int(up_dims[2])) == (L, H, args.experts), up_dims
        assert (int(dn_dims[0]), int(dn_dims[1]), int(dn_dims[2])) == (H, L, args.experts), dn_dims
        n = args.experts
        w1_packed = np.empty((n, H, L // 2), dtype=np.uint8)
        w1_scale = np.empty((n, H, L // 32), dtype=np.uint8)
        w2_packed = np.empty((n, L, H // 2), dtype=np.uint8)
        w2_scale = np.empty((n, L, H // 32), dtype=np.uint8)
        for e in range(n):
            raw = np.frombuffer(up.read(f"blk.{blk}.ffn_up_exps.weight", e * H * (L // 32 * 17), H * (L // 32 * 17)), dtype=np.uint8).reshape(H, L // 32 * 17)
            w1_packed[e], w1_scale[e] = blocks_to_hf(raw, H, L)
            raw = np.frombuffer(dn.read(f"blk.{blk}.ffn_down_exps.weight", e * L * (H // 32 * 17), L * (H // 32 * 17)), dtype=np.uint8).reshape(L, H // 32 * 17)
            w2_packed[e], w2_scale[e] = blocks_to_hf(raw, L, H)
        path = os.path.join(args.out, f"layers.{hf}.experts.bin")
        with open(path, "wb") as f:
            for a in (w1_packed, w1_scale, w2_packed, w2_scale):
                f.write(a.tobytes())
        print(f"hf {hf:2d} (blk {blk:2d}): wrote {path} {os.path.getsize(path)} B", flush=True)
    print("done", len(layers), "layers", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
