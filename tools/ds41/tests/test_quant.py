import unittest

import numpy as np

import helpers as h  # noqa: F401  (sets sys.path)
import convert as cv
import dequant as dq


class Int4(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(3).standard_normal((64, 256)).astype(np.float32)

    def test_pack_roundtrip(self):
        q, s = cv.rtn_sym(self.w, 128, 4)
        self.assertTrue(-8 <= q.min() and q.max() <= 7)
        self.assertTrue(np.array_equal(cv.gptq_unpack(cv.gptq_pack(q), 64, 256), q))

    def test_nibble_layout(self):
        q = np.zeros((8, 8), np.int8)
        q[0, :] = np.arange(-4, 4)                       # codes -4..3 -> stored 4..11
        qw = cv.gptq_pack(q)                              # [K/8=1, N=8]
        self.assertEqual(int(qw[0, 0]), sum((v + 8) << (4 * i) for i, v in enumerate(range(-4, 4))))

    def test_error_and_sqnr(self):
        t, rel, sq = cv.int4_tensors('x.', self.w)
        # gaussian, group 128, RTN int4: about 9-10% weight error / about 20 dB
        self.assertTrue(0.05 < rel < 0.15, rel)
        self.assertAlmostEqual(sq, -20 * np.log10(rel), places=3)
        self.assertTrue(sq > 17.0)
        names = [x[0] for x in t]
        self.assertEqual(names, ['x.qweight', 'x.qzeros', 'x.scales'])
        self.assertEqual([x[1] for x in t], ['I32', 'I32', 'F16'])
        self.assertEqual([x[2] for x in t], [[32, 64], [2, 8], [2, 64]])
        qz = np.frombuffer(t[1][3], np.uint32)
        self.assertTrue((qz == 0x77777777).all())

    def test_per_element_bound(self):
        q, s = cv.rtn_sym(self.w, 128, 4)
        wh = cv.int_deq(q, s, 128)
        sf = np.repeat(s.astype(np.float32), 128, axis=1)
        # inside the code range the error is <= s/2, the extreme end may clip by up to one step
        self.assertTrue((np.abs(self.w - wh) <= np.abs(sf) * 1.0001).all())
        self.assertTrue(np.median(np.abs(self.w - wh) / np.abs(sf)) < 0.5)

    def test_zero_and_exact_grid(self):
        z = np.zeros((8, 128), np.float32)
        q, s = cv.rtn_sym(z, 128, 4)
        self.assertTrue((cv.int_deq(q, s, 128) == 0).all())
        # a tensor that already lives on the int4 grid is reproduced exactly
        g = (np.random.default_rng(2).integers(-8, 8, (8, 128)) * 0.25).astype(np.float32)
        g[:, 0] = -2.0                                    # make the scale -min/8 = 0.25 exact
        q, s = cv.rtn_sym(g, 128, 4)
        self.assertEqual(dq.relerr(g, cv.int_deq(q, s, 128)), 0.0)

    def test_sqnr_helpers(self):
        a = np.ones(10)
        self.assertEqual(dq.sqnr_db(a, a), float('inf'))
        self.assertAlmostEqual(dq.sqnr_db(a, a * 1.1), 20.0, places=3)
        self.assertAlmostEqual(dq.relerr(a, a * 1.1), 0.1, places=6)


if __name__ == '__main__':
    unittest.main()
