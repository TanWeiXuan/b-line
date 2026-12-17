#!/usr/bin/env python3
"""Write IQ test vectors for the ds41 compact-expert kernels: random weights quantised with the ggml fork, its own dequantisation, and a bf16-valued x.
usage: iq_gen_vectors.py out.bin [N] [K] [seed]   (file: magic, then per format: id, raw bytes, lib-dequantised fp32 [N][K]; then x[16][K] fp32)"""
import ctypes, struct, sys, os
import numpy as np
LIB = os.path.expanduser("~/llamacpp-unsloth-b12631/libggml-base.so.1.0.0")
T = {0: ("IQ1_XS", 64, 46, "quantize_iq1_xs", "dequantize_row_iq1_xs"), 1: ("IQ2_XXS", 16, 66, "quantize_iq2_xxs", "dequantize_row_iq2_xxs"),
     2: ("IQ1_S", 19, 50, "quantize_iq1_s", "dequantize_row_iq1_s"), 3: ("IQ1_M", 29, 56, "quantize_iq1_m", "dequantize_row_iq1_m")}
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 64; K = int(sys.argv[3]) if len(sys.argv) > 3 else 1024; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
lib = ctypes.CDLL(LIB); rng = np.random.default_rng(seed)
FP = ctypes.POINTER(ctypes.c_float)
with open(out, "wb") as f:
    f.write(b"DS41IQV1" + struct.pack("<III", len(T), N, K))
    for fid, (name, tid, bb, qn, dn) in T.items():
        lib.ggml_quantize_init(tid)
        q = getattr(lib, qn); q.argtypes = [FP, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, FP]; q.restype = ctypes.c_size_t
        d = getattr(lib, dn); d.argtypes = [ctypes.c_void_p, FP, ctypes.c_int64]; d.restype = None
        w = (rng.standard_normal((N, K)) * (0.02 * (1 + 3 * rng.random((N, 1))))).astype(np.float32)
        w *= (1 + 4 * (rng.random((N, K)) < 0.02))  # outliers
        iw = (0.5 + rng.random(K)).astype(np.float32)
        raw = np.empty((N, K // 256 * bb), dtype=np.uint8)
        nb = q(w.ctypes.data_as(FP), raw.ctypes.data, N, K, iw.ctypes.data_as(FP)); assert nb == raw.nbytes, (nb, raw.nbytes)
        rec = np.empty((N, K), dtype=np.float32); d(raw.ctypes.data, rec.ctypes.data_as(FP), N * K)
        f.write(struct.pack("<I", fid)); f.write(raw.tobytes()); f.write(rec.tobytes())
        print(name, "ok", flush=True)
    x = (rng.standard_normal(16 * K) * 1.5).astype(np.float32)
    x = (x.view(np.uint32) & 0xFFFF0000).view(np.float32)  # bf16-valued
    f.write(x.tobytes())
print("wrote", out)
