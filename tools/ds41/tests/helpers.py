"""Shared test helpers: tiny synthetic DeepSeek-like source, tiny GGUF, torch-in-subprocess (CPU build, devices hidden)."""
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, TOOLS)
import dequant as dq  # noqa: E402

REAL_SRC = os.path.expanduser('~/models-deepseek/src-1017')
REAL_GGUF = os.path.expanduser('~/models-deepseek/gsq1017-huihui/V41-GSQ-1017.gguf')
PILOT = os.path.expanduser('~/models-ds41-pilot/w4g128')
TORCH_PY = os.environ.get('DS41_TORCH_PY', os.path.expanduser('~/qwen4-ref/venv/bin/python'))
# no GPU: torch must be a CPU build; additionally hide any level-zero device so nothing can open one
SAFE_ENV = dict(os.environ, ZE_AFFINITY_MASK='99', ONEAPI_DEVICE_SELECTOR='opencl:cpu', CUDA_VISIBLE_DEVICES='')


def torch_available():
    if not os.path.exists(TORCH_PY):
        return False
    r = subprocess.run([TORCH_PY, '-I', '-c', 'import torch,sys;sys.exit(0 if hasattr(torch,"float8_e8m0fnu") and "+cpu" in torch.__version__ else 3)'],
                       env=SAFE_ENV, capture_output=True)
    return r.returncode == 0


def torch_run(code, **arrays):
    """run `code` under torch (CPU, subprocess); arrays are passed through a .npz in a temp dir; code writes `out.npy`-style results via np.save(OUT, ...)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        np.savez(f'{d}/in.npz', **arrays)
        pre = f"import numpy as np, torch\nD=np.load('{d}/in.npz')\nOUT='{d}/out.npy'\n"
        r = subprocess.run([TORCH_PY, '-I', '-c', pre + code], env=SAFE_ENV, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-800:])
        return np.load(f'{d}/out.npy')


def write_st(path, tensors):
    """tensors: list of (name, dtype, shape, bytes)"""
    hdr, off = {}, 0
    for n, dt, sh, b in tensors:
        hdr[n] = {'dtype': dt, 'shape': list(sh), 'data_offsets': [off, off + len(b)]}
        off += len(b)
    hj = json.dumps(hdr, separators=(',', ':')).encode()
    hj += b' ' * ((8 - len(hj) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hj)) + hj)
        for t in tensors:
            f.write(t[3])


def make_source(root, n_exp=4, seed=0):
    """Tiny two-layer 'DeepSeek-like' source: layers 0,1 (+ embed, norm); experts w1/w3 [32,K/2=128] (K=256), w2 [64? no: N=64,K=...]"""
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    wm = {}
    H, I = 256, 64    # hidden (k of w1/w3), inter: w1,w3 [I, H/2]; w2 [H, I/2] -> K=I=64 is not %128, so use I=128
    I = 128
    shards = {}

    def add(shard, name, dt, shape, b):
        shards.setdefault(shard, []).append((name, dt, shape, b))
        wm[name] = shard

    def fp8(shape):
        c = rng.integers(0, 256, shape, dtype=np.uint8)
        c[(c & 0x7F) == 0x7F] = 0x38   # no NaN codes
        return c

    for L in (0, 1):
        sh = f'model-{L+3:05d}.safetensors'
        p = f'layers.{L}.'
        add(sh, p + 'attn_norm.weight', 'BF16', [H], rng.integers(0, 65535, H, dtype=np.uint16).astype(np.uint16).view(np.uint8).tobytes())
        wq = fp8((64, 96))
        add(sh, p + 'attn.wq_a.weight', 'F8_E4M3', [64, 96], wq.tobytes())
        add(sh, p + 'attn.wq_a.scale', 'F8_E8M0', [2, 3], rng.integers(120, 134, (2, 3), dtype=np.uint8).tobytes())
        add(sh, p + 'hc_attn_fn', 'F32', [4, 8], rng.standard_normal((4, 8)).astype(np.float32).tobytes())
        for e in range(n_exp):
            for wn, (n, k) in (('w1', (I, H)), ('w3', (I, H)), ('w2', (H, I))):
                add(sh, f'{p}ffn.experts.{e}.{wn}.weight', 'I8', [n, k // 2], rng.integers(0, 256, (n, k // 2), dtype=np.uint8).tobytes())
                add(sh, f'{p}ffn.experts.{e}.{wn}.scale', 'F8_E8M0', [n, k // 32], rng.integers(118, 126, (n, k // 32), dtype=np.uint8).tobytes())
    add('model-00002-of-00048.safetensors', 'embed.weight', 'BF16', [16, 8], rng.integers(0, 65535, 128, dtype=np.uint16).view(np.uint8).tobytes())
    add('model-00043-of-00048.safetensors', 'norm.weight', 'BF16', [8], rng.integers(0, 65535, 8, dtype=np.uint16).view(np.uint8).tobytes())
    for sh, ts in shards.items():
        write_st(f'{root}/{sh}', ts)
    with open(f'{root}/model.safetensors.index.json', 'w') as f:
        json.dump({'metadata': {}, 'weight_map': wm}, f)
    with open(f'{root}/config.json', 'w') as f:
        json.dump({'model_type': 'deepseek_v41'}, f)
    return wm


def make_gguf(path, layer_ids=(1,)):
    """Tiny GGUF v3 with the deepseek41.engram.* keys and F16/F32 tensors for layer 1."""
    kv, tens = [], []

    def s(x):
        b = x.encode()
        return struct.pack('<Q', len(b)) + b

    def kv_u32(k, v): kv.append(s(k) + struct.pack('<II', 4, v))
    def kv_str(k, v): kv.append(s(k) + struct.pack('<I', 8) + s(v))
    def kv_arr(k, et, vals, fmt): kv.append(s(k) + struct.pack('<IIQ', 9, et, len(vals)) + struct.pack('<' + fmt * len(vals), *vals))
    kv_str('general.architecture', 'deepseek41')
    kv_arr('deepseek41.engram.layer_ids', 5, list(layer_ids), 'i')
    kv_arr('deepseek41.engram.rows', 10, [1000 for _ in layer_ids], 'Q')
    kv_str('deepseek41.engram.encoding', 'e4m3_e8m0_32_row264')
    kv_u32('deepseek41.engram.compressed_vocab_size', 7)
    kv_u32('deepseek41.engram.pad_id', 2)
    kv_arr('deepseek41.engram.token_map', 4, [0, 1, 2, 3, 0, 1], 'I')
    kv_arr('deepseek41.engram.primes', 10, [11, 13, 17], 'Q')
    kv_arr('deepseek41.engram.multipliers', 10, [3, 5], 'Q')
    rng = np.random.default_rng(5)
    data = []
    for L in layer_ids:
        # values built from e4m3 x 2^k so the F16 -> BF16 round trip is exact, like the real dequantised tensors
        wkv = (dq.E4M3[rng.integers(0, 0x7E, (8, 16))] * np.float32(2.0 ** -3)).astype(np.float16)
        data += [(f'blk.{L}.engram_kv.weight', 1, wkv),
                 (f'blk.{L}.engram_q_norm.weight', 0, rng.standard_normal((4, 6)).astype(np.float32)),
                 (f'blk.{L}.engram_k_norm.weight', 0, rng.standard_normal((4, 6)).astype(np.float32))]
    blobs, off = [], 0
    info = b''
    for n, ty, a in data:
        info += s(n) + struct.pack('<I', a.ndim) + struct.pack('<' + 'Q' * a.ndim, *reversed(a.shape)) + struct.pack('<IQ', ty, off)
        b = a.tobytes()
        pad = (-len(b)) % 32
        blobs.append(b + b'\0' * pad)
        off += len(b) + pad
    head = b'GGUF' + struct.pack('<IQQ', 3, len(data), len(kv)) + b''.join(kv) + info
    head += b'\0' * ((-len(head)) % 32)
    with open(path, 'wb') as f:
        f.write(head + b''.join(blobs))
    return {n: a for n, _, a in data}
