import math
import unittest

import numpy as np

import helpers as h
import dequant as dq


class Tables(unittest.TestCase):
    def test_e4m3_formula(self):
        for b in range(256):
            s, e, m = b >> 7, (b >> 3) & 15, b & 7
            if e == 15 and m == 7:
                self.assertTrue(math.isnan(dq.E4M3[b]))
                continue
            v = (m / 8 * 2 ** -6) if e == 0 else (1 + m / 8) * 2 ** (e - 7)
            self.assertEqual(float(dq.E4M3[b]), -v if s else v, hex(b))
        self.assertEqual(float(dq.E4M3[0x7E]), 448.0)

    def test_e2m1_formula(self):
        for b in range(16):
            s, e, m = b >> 3, (b >> 1) & 3, b & 1
            v = m * 0.5 if e == 0 else (1 + m / 2) * 2 ** (e - 1)
            self.assertEqual(float(dq.E2M1[b]), -v if s else v, b)
        self.assertEqual(sorted(set(abs(float(x)) for x in dq.E2M1)), [0, .5, 1, 1.5, 2, 3, 4, 6])

    def test_e8m0(self):
        self.assertEqual(float(dq.E8M0[127]), 1.0)
        self.assertEqual(float(dq.E8M0[128]), 2.0)
        self.assertEqual(float(dq.E8M0[0]), 2.0 ** -127)
        self.assertEqual(float(dq.E8M0[254]), 2.0 ** 127)
        self.assertTrue(math.isnan(dq.E8M0[255]))

    def test_nibble_order_low_first(self):
        w = np.array([[0x21, 0x9F]], np.uint8)            # bytes: lo=1 (0.5) hi=2 (1.0);  lo=0xF (-6) hi=9 (-0.5)
        s = np.full((1, 1), 127, np.uint8)
        w = np.tile(w, (1, 8))                            # 16 bytes -> 32 values, one scale
        out = dq.mxfp4_dequant(w, s)
        self.assertEqual(out[0, :4].tolist(), [0.5, 1.0, -6.0, -0.5])

    def test_block_scale_grid(self):
        w = np.full((64, 64), 0x38, np.uint8)             # 1.0
        s = np.array([[127, 128], [129, 130]], np.uint8)  # 1, 2, 4, 8 per 32x32 block
        f = dq.fp8_block_dequant(w, s)
        self.assertEqual((f[0, 0], f[0, 32], f[32, 0], f[63, 63]), (1.0, 2.0, 4.0, 8.0))

    def test_bf16_rne_and_f16(self):
        rng = np.random.default_rng(1)
        x = np.concatenate([rng.standard_normal(10000).astype(np.float32) * 10.0 ** rng.integers(-30, 30, 10000),
                            np.array([0, -0.0, 1, 3.4e38, 1e-40, np.inf, -np.inf], np.float32)])
        bits = dq.f32_to_bf16_bits(x)
        back = dq.bf16_bits_to_f32(bits)
        ok = np.isfinite(x) & (np.abs(x) < 3e38) & (np.abs(x) > 1e-37)   # bf16 subnormals have fewer bits; torch test covers all values
        self.assertTrue((np.abs(back - x)[ok] <= np.abs(x)[ok] * 2 ** -8).all())
        e4 = dq.E4M3[np.arange(0x7F)] * np.float32(2.0 ** -5)
        b, exact = dq.f16_to_bf16_exact(e4.astype(np.float16))
        self.assertTrue(exact)
        _, exact = dq.f16_to_bf16_exact(np.array([1.0009765625], np.float16))   # 10-bit mantissa: not representable
        self.assertFalse(exact)

    @unittest.skipUnless(h.torch_available(), 'no CPU torch')
    def test_against_torch_all_codes(self):
        allb = np.arange(256, dtype=np.uint8)
        e4 = h.torch_run('b=torch.from_numpy(D["b"]); np.save(OUT, b.view(torch.float8_e4m3fn).float().numpy())', b=allb)
        e8 = h.torch_run('b=torch.from_numpy(D["b"]); np.save(OUT, b.view(torch.float8_e8m0fnu).float().numpy())', b=allb)
        self.assertTrue(np.array_equal(e4.view(np.uint32)[~np.isnan(e4)], dq.E4M3.view(np.uint32)[~np.isnan(dq.E4M3)]))
        self.assertTrue(np.array_equal(np.isnan(e4), np.isnan(dq.E4M3)))
        self.assertTrue(np.array_equal(e8.view(np.uint32)[:255], dq.E8M0.view(np.uint32)[:255]))
        self.assertTrue(np.isnan(e8[255]))

    @unittest.skipUnless(h.torch_available(), 'no CPU torch')
    def test_bf16_against_torch(self):
        rng = np.random.default_rng(7)
        x = (rng.standard_normal(200000) * 10.0 ** rng.integers(-20, 20, 200000)).astype(np.float32)
        t = h.torch_run('x=torch.from_numpy(D["x"]); np.save(OUT, x.to(torch.bfloat16).view(torch.int16).numpy())', x=x)
        self.assertTrue(np.array_equal(t.view(np.uint16), dq.f32_to_bf16_bits(x)))


if __name__ == '__main__':
    unittest.main()
