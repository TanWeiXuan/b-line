"""Real-bytes tests on octo (skipped where the source model is absent). Read-only, CPU, a few MB to a few GB of reads."""
import json
import os
import unittest

import numpy as np

import helpers as h
import convert as cv
import dequant as dq
import gguf_small
import size

HAVE = os.path.exists(f'{h.REAL_SRC}/model.safetensors.index.json')


@unittest.skipUnless(HAVE, 'source model not on this machine')
class RealBytes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = cv.Src(h.REAL_SRC)

    @unittest.skipUnless(h.torch_available(), 'no CPU torch')
    def test_fp8_layer0_vs_torch(self):
        for name in ('layers.0.attn.wq_a', 'layers.0.attn.wkv', 'layers.0.ffn.shared_experts.w2', 'layers.0.attn.wo_a'):
            w, _, sh = self.src.read(name + '.weight')
            s, _, ss = self.src.read(name + '.scale')
            mine = dq.fp8_block_dequant(w.reshape(sh), s.reshape(ss))
            code = ('w=torch.from_numpy(D["w"]).view(torch.float8_e4m3fn).float(); s=torch.from_numpy(D["s"]).view(torch.float8_e8m0fnu).float();'
                    's=s.repeat_interleave(32,0).repeat_interleave(32,1)[:w.shape[0],:w.shape[1]]; np.save(OUT,(w*s).numpy())')
            ref = h.torch_run(code, w=w.reshape(sh), s=s.reshape(ss))
            self.assertTrue(np.array_equal(mine.view(np.uint32), ref.view(np.uint32)), name)

    def test_fp4_layer0_expert_values_on_grid(self):
        w = cv.load_mxfp4(self.src, 'layers.0.ffn.experts.0.w1')
        self.assertEqual(w.shape, (2304, 5120))
        raw, _, rs = self.src.read('layers.0.ffn.experts.0.w1.weight')
        sc, _, ss = self.src.read('layers.0.ffn.experts.0.w1.scale')
        self.assertFalse((sc == 255).any())
        # every value / its block scale is an e2m1 magnitude
        r = np.abs(w.reshape(2304, -1, 32) / dq.E8M0[sc.reshape(ss)][:, :, None])
        self.assertTrue(np.isin(r, [0, .5, 1, 1.5, 2, 3, 4, 6]).all())
        # at least one block uses the whole grid (a degenerate decode would not)
        self.assertEqual(float(r.max()), 6.0)

    def test_expert_roundtrip_error_vs_source(self):
        errs, sq = [], []
        for e in (0, 191, 383):
            for wn in ('w1', 'w3', 'w2'):
                w = cv.load_mxfp4(self.src, f'layers.0.ffn.experts.{e}.{wn}')
                q, s = cv.rtn_sym(w, 128, 4)
                wh = cv.int_deq(q, s, 128)
                errs.append(dq.relerr(w, wh))
                sq.append(dq.sqnr_db(w, wh))
        # 9-tensor sample (the layer mean over all 1152 is 0.0705); the full-layer gate is in verify.py
        self.assertTrue(0.065 < np.mean(errs) < 0.076, np.mean(errs))
        self.assertTrue(min(sq) > 21.0, min(sq))

    @unittest.skipUnless(os.path.exists(f'{h.PILOT}/manifest.json'), 'no pilot output')
    def test_bit_exact_with_pilot_for_three_experts(self):
        import hashlib
        pm = cv.jload(f'{h.PILOT}/manifest.json')['experts-L00.safetensors']['sha256_by_tensor']
        cv._init(h.REAL_SRC)
        for e in (0, 1, 383):
            _, tens, _ = cv.one_expert(('layers.0.', 'model.language_model.layers.0', e))
            for n, dt, sh, b in tens:
                self.assertEqual(hashlib.sha256(b).hexdigest(), pm[n], n)

    def test_trunk_tensor_set_layer0_1(self):
        for L in (0, 1):
            plan = cv.trunk_plan(self.src, f'layers.{L}.')
            names = {p[0] for p in plan}
            for must in ('layers.%d.attn.wq_a.weight' % L, 'layers.%d.attn.wo_a.weight' % L, 'layers.%d.ffn.gate.weight' % L,
                         'layers.%d.hc_attn_fn' % L, 'layers.%d.attn.attn_sink' % L):
                self.assertIn(must, names)
            self.assertFalse([n for n in names if n.endswith('.scale') or '.experts.' in n])

    @unittest.skipUnless(os.path.exists(h.REAL_GGUF), 'no GGUF')
    def test_gguf_engram_pieces(self):
        g = gguf_small.Gguf(h.REAL_GGUF)
        self.assertEqual([int(x) for x in g.kv['deepseek41.engram.layer_ids']], [1, 14])
        self.assertEqual(len(g.kv['deepseek41.engram.token_map']), 129280)
        self.assertEqual(len(g.kv['deepseek41.engram.primes']), 48)
        self.assertEqual(len(g.kv['deepseek41.engram.multipliers']), 8)
        self.assertEqual(g.info('blk.1.engram_kv.weight')[:2], ('F16', (25600, 6144)))
        self.assertEqual(g.info('blk.1.engram_q_norm.weight')[:2], ('F32', (4, 5120)))
        a = g.read('blk.1.engram_kv.weight')
        _, exact = dq.f16_to_bf16_exact(a)
        print('\nengram wkv F16 -> BF16 exact:', exact)
        self.assertTrue(exact, 'F16->BF16 not exact: owner decision needed (store F16)')


class Sizes(unittest.TestCase):
    def test_fit_numbers(self):
        g = lambda bpw: size.P_EXP * bpw / 8 / size.GiB
        self.assertAlmostEqual(g(4 + 16 / 128), 261.0, delta=0.05)
        self.assertAlmostEqual(g(4.25), 268.9, delta=0.05)
        self.assertAlmostEqual(g(dict(size.FORMATS)['GSQ mixed pack (measured 153.0 GiB)']), 153.0, delta=0.05)
        self.assertAlmostEqual(size.CARD * size.NCARD, 191.1, delta=0.05)
        self.assertEqual(size.P_EXP, 40 * 384 * 3 * 5120 * 2304)


if __name__ == '__main__':
    unittest.main()
