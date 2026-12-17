"""Exact, torch-free number-format tables for DeepSeek-V4.1 checkpoints (ds41 converter, part A).

FP8 E4M3 (OCP "e4m3fn": bias 7, no inf, 0x7F/0xFF = NaN), E8M0 (value 2^(b-127), 0xFF = NaN),
E2M1 (FP4: magnitudes 0,.5,1,1.5,2,3,4,6; bit 3 = sign; two per byte, LOW nibble = even index along k).
Part of our Xenithium DeepSeek port (Xenithium is Niluthon's engine, Apache-2.0).

Trunk fp8 (ds-15): the dense trunk of DeepSeek-V4.1-Flash-1017 is F8_E4M3 weights with F8_E8M0
block scales. Measured on the source checkpoint (octo, read-only): every one of the 353 fp8 trunk
tensors uses a 32x32 scale grid (scale shape == weight shape / 32 in both dims), and the e8m0 bytes
actually occur are 114..120 (2^-13 .. 2^-7). TRUNK_FP8_BLOCK below is that grid. A 128x128 grid is
NOT what the checkpoint uses; it is supported here as a parameter only, and re-blocking 32x32 scales
into 128x128 is lossy (see docs/ds41/FORMAT.md and sub-2/EVIDENCE.md).

Exactness (the property the fp8 trunk path depends on):
  * dequant: e4m3(code) * 2^(e8m0-127) is exact in f32, and every such product is exact in bf16
    (4 significant bits vs bf16's 8), so trunk-bf16 == the source fp8 numbers, bit for bit.
  * requant: bf16 -> fp8+e8m0 -> dequant returns the original bf16 bits when the bf16 already is an
    exact e4m3 x 2^k product on the block grid (which the trunk is, by construction). The scale is
    picked as the smallest power of two keeping amax/scale <= 448 (the reference's round_scale rule),
    every element is then verified against the table, and any element that is not on the grid is
    counted and reported instead of being silently rounded.
"""
import math
import numpy as np


def _e4m3_lut():
    b = np.arange(256, dtype=np.uint32)
    s = (b >> 7) & 1
    e = (b >> 3) & 15
    m = (b & 7).astype(np.float64)
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1.0 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    v = np.where(s == 1, -v, v)
    v = np.where((e == 15) & ((b & 7) == 7), np.nan, v)
    return v.astype(np.float32)  # every e4m3 value is exact in f32


E4M3 = _e4m3_lut()
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _e8m0_lut():
    v = np.full(256, np.nan, np.float32)
    v[:255] = np.ldexp(np.float64(1.0), np.arange(255) - 127).astype(np.float32)  # 2^-127 is a f32 subnormal, exact
    return v


E8M0 = _e8m0_lut()

# The dense-trunk scale grid of DeepSeek-V4.1-Flash-1017, measured on the source checkpoint.
TRUNK_FP8_BLOCK = 32
TRUNK_FP8_MAX = 448.0  # largest finite e4m3fn


def fp8_block_dequant(w, s, block=32):
    """w uint8 [N,K] e4m3 codes, s uint8 [ceil(N/block), ceil(K/block)] e8m0 -> float32 [N,K] (one scale per block x block)."""
    n, k = w.shape
    sn, sk = s.shape
    assert sn == -(-n // block) and sk == -(-k // block), (w.shape, s.shape)
    sc = E8M0[s]
    sc = np.repeat(np.repeat(sc, block, axis=0), block, axis=1)[:n, :k]
    return E4M3[w] * sc


def fp8_to_bf16_bits(w, s, block=32):
    """Exact trunk step: e4m3 codes x e8m0 block scales -> uint16 bf16 bits (no rounding: the product is exact)."""
    return f32_to_bf16_bits(fp8_block_dequant(w, s, block))


def q_e4m3_code(x):
    """Nearest float8 e4m3fn code of x (ties to even), |x| <= 448 on entry. Same rule as the
    reference's q_e4m3 (src/arch/ds41/attn_core.hpp) and as attn_test.cpp's brute force.
    Exact-grid inputs come back with E4M3[code] == x bit for bit; off-grid inputs get the nearest
    code (the caller is told, see fp8_block_quantize_exact). The sign of -0.0 is kept (code 0x80)."""
    x = np.asarray(x, np.float32)
    u = np.abs(x).view(np.uint32)  # magnitude bits; inf/NaN never reach here (|x| <= 448)
    be = ((u >> 23) & 0xFF).astype(np.int32)  # biased exponent, 0..255
    mant = u & 0x7FFFFF
    # normal region (biased >= 121, i.e. 2^-6 and up): round the 23-bit mantissa to 3 bits
    keep = (mant >> 20).astype(np.int32)
    rest = (mant & 0xFFFFF).astype(np.int32)
    up = ((rest > 0x80000) | ((rest == 0x80000) & ((keep & 1) == 1))).astype(np.int32)  # round-half-to-even
    k3 = keep + up
    carry = k3 == 8
    e = be - 127 + carry.astype(np.int32)
    k3 = np.where(carry, 0, k3)
    code_n = (((e + 7) << 3) | k3).astype(np.int32)
    code_n = np.where(code_n > 0x7E, 0x7E, code_n)  # clamp to 448, never the NaN codes
    # subnormal region: multiples of 2^-9, code = round(a / 2^-9); 8 falls through to the
    # smallest normal (2^-6), which is exactly code 8 == 1<<3
    code_s = np.rint(np.abs(x) * np.float32(512.0)).astype(np.int32)
    code = np.where(be >= 121, code_n, np.minimum(code_s, 8))
    code = np.where(u == 0, 0, code)
    out = code.astype(np.uint8)
    out[np.signbit(x)] |= 0x80  # signbit, not "< 0": keeps -0.0 as code 0x80
    return out


def q_e4m3_code_bruteforce(x):
    """Nearest e4m3fn code by scanning the table (ties to even code). Reference for q_e4m3_code."""
    x = np.asarray(x, np.float32)
    ax = np.abs(x)
    fin = np.where(np.isnan(E4M3), 0.0, E4M3)
    out = np.zeros(x.shape, np.uint8)
    flat = ax.ravel()
    o = out.ravel()
    codes = np.arange(256, dtype=np.int32)
    for i in range(0, flat.size, 1 << 16):
        chunk = flat[i:i + (1 << 16)][:, None]
        d = np.abs(chunk - fin[None, :])
        best = np.argmin(d, axis=1)
        # ties: keep the even code
        tie = d == d.min(axis=1, keepdims=True)
        ev = tie & ((codes[None, :] & 1) == 0)
        best = np.where(ev.any(axis=1), np.where(ev, codes[None, :], 1 << 20).min(axis=1), best)
        o[i:i + chunk.shape[0]] = best.astype(np.uint8)
    out[x < 0] |= 0x80
    return out


def fp8_block_quantize_exact(v, block=32):
    """v float32/float64 [N,K] -> (codes uint8 [N,K], scales uint8 [ceil(N/block), ceil(K/block)], n_off_grid).

    Exact for inputs that already are e4m3 x 2^k products on the block grid (the trunk). The scale is
    the smallest power of two with amax/scale <= 448; every element is verified against E4M3 and any
    element that is not on the grid is counted in n_off_grid (and gets its nearest code, like any
    quantizer would, but the caller must not treat such a block as lossless). Row-chunked so the
    working set stays cache-sized on the real trunk shapes (wq_b is 32768 x 1280)."""
    v = np.ascontiguousarray(v, np.float32)
    n, k = v.shape
    sn, sk = -(-n // block), -(-k // block)
    codes = np.empty((n, k), np.uint8)
    scales = np.empty((sn, sk), np.uint8)
    off = 0
    rows = max(block, (1 << 20) // max(k, 1) // block * block)  # ~1M elements per chunk, block-aligned
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        chunk = v[r0:r1]
        cn = r1 - r0
        cpn = cn + (block - cn % block) if cn % block else cn
        cpk = sk * block
        if cpn != cn or cpk != k:  # partial edge blocks: zero-pad, crop after
            cp = np.zeros((cpn, cpk), np.float32)
            cp[:cn, :k] = chunk
        else:
            cp = chunk
        cv = cp.reshape(-1, block, sk, block)
        amax = np.abs(cv).max(axis=(1, 3))  # [ceil(cn/block), sk]
        with np.errstate(divide='ignore'):
            ex = np.ceil(np.log2(amax / TRUNK_FP8_MAX))
        ex = np.where(np.isfinite(ex), ex, -127.0).astype(np.int32)
        ex = np.clip(ex, -127, 127)
        ex = np.where(amax > 0, ex, 0)  # all-zero blocks keep 2^0
        s = np.ldexp(np.float32(1.0), ex).astype(np.float32)
        s_full = np.repeat(np.repeat(s, block, axis=0), block, axis=1)  # [cpn, cpk]
        t = cp.reshape(-1, cpk) / s_full
        c = q_e4m3_code(t)
        bad = E4M3[c] * s_full != cp.reshape(-1, cpk)
        nb = int(np.count_nonzero(bad[:cn]))
        if nb:
            bi, bj = np.nonzero(bad)
            c[bi, bj] = q_e4m3_code_bruteforce(t[bi, bj])
            bad = E4M3[c] * s_full != cp.reshape(-1, cpk)
            nb = int(np.count_nonzero(bad[:cn]))
        off += nb
        codes[r0:r1] = c[:cn, :k].reshape(cn, k)
        scales[r0 // block:(r0 + cpn) // block] = (ex + 127).astype(np.uint8)
    return codes, scales, off


def bf16_bits_to_fp8_block(bits, block=32):
    """uint16 bf16 bits [N,K] -> (codes, scales, n_off_grid) via the exact path above."""
    v = bf16_bits_to_f32(bits)
    return fp8_block_quantize_exact(v, block)


def roundtrip_bf16(bits, block=32):
    """bf16 bits -> fp8+e8m0 -> dequant -> bf16 bits. Returns (bits2, n_mismatch, n_off_grid)."""
    codes, scales, off = bf16_bits_to_fp8_block(bits, block)
    back = fp8_to_bf16_bits(codes, scales, block)
    bits = np.asarray(bits, np.uint16)
    return back, int(np.count_nonzero(back.view(np.uint16) != bits.view(np.uint16))), off


def mxfp4_dequant(w, s):
    """w uint8 [N,K/2] (2 x e2m1 per byte, low nibble = even index), s uint8 [N,K/32] e8m0 -> float32 [N,K]."""
    n, kh = w.shape
    assert s.shape == (n, kh * 2 // 32), (w.shape, s.shape)
    out = np.empty((n, kh * 2), np.float32)
    out[:, 0::2] = E2M1[w & 15]
    out[:, 1::2] = E2M1[w >> 4]
    return (out.reshape(n, -1, 32) * E8M0[s][:, :, None]).reshape(n, kh * 2)


def f32_to_bf16_bits(x):
    """float32 -> uint16 bf16 bits, round-to-nearest-even (NaN kept quiet)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(nan, ((u >> 16) | 0x40).astype(np.uint16), r)


def bf16_bits_to_f32(b):
    return (np.ascontiguousarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def f16_to_bf16_exact(h):
    """float16 array -> (uint16 bf16 bits, bool: every value converts without rounding)."""
    f = h.astype(np.float32)
    bits = f32_to_bf16_bits(f)
    return bits, bool(np.array_equal(bf16_bits_to_f32(bits).view(np.uint32), f.view(np.uint32)))


def relerr(w, wh):
    w = w.astype(np.float64)
    return float(np.sqrt(((w - wh) ** 2).sum() / (w ** 2).sum()))


def sqnr_db(w, wh):
    w = w.astype(np.float64)
    e = ((w - wh) ** 2).sum()
    return float('inf') if e == 0 else float(10 * np.log10((w ** 2).sum() / e))
