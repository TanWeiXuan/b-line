import hashlib
import json
import os
import tempfile
import unittest

import numpy as np

import helpers as h
import convert as cv
import dequant as dq
import gguf_small
import verify


class GgufReader(unittest.TestCase):
    def test_tiny(self):
        with tempfile.TemporaryDirectory() as d:
            ref = h.make_gguf(f'{d}/t.gguf')
            g = gguf_small.Gguf(f'{d}/t.gguf')
            self.assertEqual(g.kv['general.architecture'], 'deepseek41')
            self.assertEqual(g.kv['deepseek41.engram.token_map'].tolist(), [0, 1, 2, 3, 0, 1])
            self.assertEqual(list(g.kv['deepseek41.engram.primes']), [11, 13, 17])
            for n, a in ref.items():
                got = g.read(n)
                self.assertEqual(got.shape, a.shape)
                self.assertTrue(np.array_equal(got, a))
            self.assertEqual(g.info('blk.1.engram_kv.weight')[:2], ('F16', (8, 16)))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        h.make_source(f'{d}/src')
        cls.ref = h.make_gguf(f'{d}/t.gguf')
        cls.d = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_conv(self, out, extra=()):
        cv.main(['--src', f'{self.d}/src', '--out', out, '--layers', '0,1', '--gguf', f'{self.d}/t.gguf', '--engram-dir', f'{self.d}/none',
                 '--procs', '2', '--top', 'embed,norm', *extra])

    def test_convert_verify_deterministic(self):
        a, b = f'{self.d}/outA', f'{self.d}/outB'
        self.run_conv(a)
        self.run_conv(b, ['--procs', '3'])
        ma, mb = cv.jload(f'{a}/manifest.json'), cv.jload(f'{b}/manifest.json')
        self.assertEqual(sorted(ma['files']), ['engram-small.safetensors', 'experts-L00.safetensors', 'experts-L01.safetensors', 'top.safetensors',
                                               'trunk-L00.safetensors', 'trunk-L01.safetensors'])
        for fn in ma['files']:
            self.assertEqual(ma['files'][fn]['sha256'], mb['files'][fn]['sha256'], fn)       # deterministic across process counts
        # 4 experts x 3 mats x 3 tensors
        self.assertEqual(len(ma['files']['experts-L00.safetensors']['tensors']), 36)
        rc = verify.main([a, '--src', f'{self.d}/src', '--gguf', f'{self.d}/t.gguf', '--per-layer', '4', '--max-rel-err', '0.3'])
        self.assertEqual(rc, 0)
        # SHA256SUMS agrees with the file bytes
        with open(f'{a}/SHA256SUMS') as sums:
            lines = sums.read().splitlines()
        for line in lines:
            sha, fn = line.split()
            with open(f'{a}/{fn}', 'rb') as g:
                self.assertEqual(hashlib.sha256(g.read()).hexdigest(), sha)
        # engram.json carries the GGUF arrays
        ej = cv.jload(f'{a}/engram.json')
        self.assertEqual(ej['primes'], [11, 13, 17])
        self.assertEqual(ej['layer_ids'], [1])

    def test_verify_catches_corruption(self):
        o = f'{self.d}/outC'
        self.run_conv(o)
        p = f'{o}/experts-L00.safetensors'
        with open(p, 'r+b') as f:
            f.seek(-100, os.SEEK_END)
            f.write(b'\xff\xff')
        rc = verify.main([o, '--src', f'{self.d}/src', '--gguf', f'{self.d}/t.gguf', '--max-rel-err', '0.3'])
        self.assertEqual(rc, 1)

    def test_refuses_too_big_and_overwrite(self):
        with self.assertRaises(SystemExit):
            self.run_conv(f'{self.d}/outD', ['--max-gb', '0.0000001'])
        o = f'{self.d}/outE'
        self.run_conv(o)
        with self.assertRaises(SystemExit):
            self.run_conv(o)                       # existing files: needs --resume
        self.run_conv(o, ['--resume'])             # resume skips finished files
        with self.assertRaises(SystemExit):
            cv.main(['--src', f'{self.d}/src', '--out', f'{self.d}/outF', '--procs', '17'])

    def test_trunk_values(self):
        o = f'{self.d}/outG'
        self.run_conv(o, ['--no-experts'])
        src = cv.Src(f'{self.d}/src')
        w, _, sh = src.read('layers.0.attn.wq_a.weight')
        s, _, ss = src.read('layers.0.attn.wq_a.scale')
        f = dq.fp8_block_dequant(w.reshape(sh), s.reshape(ss))
        buf, _ = verify.read_out(o, 'trunk-L00.safetensors', 'layers.0.attn.wq_a.weight')
        got = dq.bf16_bits_to_f32(np.frombuffer(buf, np.uint16)).reshape(sh)
        self.assertTrue(np.array_equal(f, got))
        self.assertFalse(os.path.exists(f'{o}/experts-L00.safetensors'))


if __name__ == '__main__':
    unittest.main()
