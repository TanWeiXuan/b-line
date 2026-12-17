"""m7_full: placement math and manifest on a synthetic converter output (host only)."""
import json
import os
import struct
import tempfile
import unittest

import m7_full as m7


class M7(unittest.TestCase):
    def synth(self, d):
        layers = [{'layer': L, 'trunk_bytes': 300 * 2**20, 'trunk_tensors': 22, 'experts': 384, 'experts_bytes': 384 * m7.EXPERT_BYTES,
                   'expert_tensors': 2304, 'trunk_sha256': 'a', 'experts_sha256': 'b'} for L in list(range(40)) + ['mtp0', 'mtp1', 'mtp2']]
        with open(f'{d}/m7-manifest.json', 'w') as f:
            json.dump({'layers': layers, 'other_files': {'top.safetensors': {'bytes': 2**31, 'sha256': 'c', 'tensors': 3}}}, f)
        # a rank file with layer-major order (permutation of all pairs)
        pairs = [(L, e) for e in range(384) for L in range(40)]
        with open(f'{d}/rank.bin', 'wb') as f:
            f.write(b''.join(struct.pack('<II', *p) for p in pairs))

    def test_expert_bytes(self):
        self.assertEqual(m7.EXPERT_BYTES, 73440 * 256)

    def test_rank_perm(self):
        with tempfile.TemporaryDirectory() as d:
            self.synth(d)
            self.assertEqual(len(m7.read_rank(f'{d}/rank.bin')), 15360)

    def test_place_capacity(self):
        with tempfile.TemporaryDirectory() as d:
            self.synth(d)
            a = m7.argparse.Namespace(dir=d, layout='pp3tp2', scenario='small', policy='rank', rank=f'{d}/rank.bin', card_gib=28.3, work_gib=3.0,
                                      reserve_gib=1.5, host_gib=250.0)
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                m7.cmd_place(a)
            with open(f'{d}/m7-placement-pp3tp2-rank.json') as f:
                r = json.load(f)['scenarios']['small']
            for s in r['stages']:
                self.assertLessEqual(s['card_used_gib'], 28.3 + 1e-6)
                self.assertLessEqual(s['hot_experts'], s['experts_total'])
                self.assertEqual(sum(s['per_layer_hot'].values()), s['hot_experts'])
            hot = r['hot']
            # hottest by rank: in layer-major-by-expert rank, expert 0 of every layer is hottest
            self.assertIn(0, hot['0'])


if __name__ == '__main__':
    unittest.main()
