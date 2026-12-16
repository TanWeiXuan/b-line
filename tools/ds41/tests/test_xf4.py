"""c220 m6: converter --experts-format xf4 (DeepSeek's mxfp4 byte copy). Host only, numpy only."""
import os
import tempfile
import unittest

import helpers as h
import convert as cv


class Xf4Convert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = cls.tmp.name
        h.make_source(f'{cls.d}/src')
        cls.src = cv.Src(f'{cls.d}/src')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_conv(self, out, extra):
        cv.main(['--src', f'{self.d}/src', '--out', out, '--layers', '0,1', '--gguf', f'{self.d}/none.gguf', '--procs', '2', *extra])

    def test_only_experts_xf4_is_a_byte_copy(self):
        out = f'{self.d}/xf4'
        self.run_conv(out, ['--experts-format', 'xf4', '--only-experts'])
        man = cv.jload(f'{out}/manifest.json')
        self.assertEqual(sorted(man['files']), ['experts-xf4-L00.safetensors', 'experts-xf4-L01.safetensors'])
        self.assertFalse(any(f.startswith(('trunk', 'top', 'engram', 'tokenizer')) for f in os.listdir(out)))
        f0 = man['files']['experts-xf4-L00.safetensors']
        self.assertEqual(f0['scheme'], cv.SCHEME_XF4)
        self.assertEqual(len(f0['tensors']), 4 * 3 * 2)
        base, hdr = cv.read_header(f'{out}/experts-xf4-L00.safetensors')
        names = [n for n in hdr]
        # order: per expert gate, up, down; each fp4_weight then fp4_scale
        self.assertEqual(names[0], 'model.language_model.layers.0.mlp.experts.0.gate_proj.fp4_weight')
        self.assertEqual(names[1], 'model.language_model.layers.0.mlp.experts.0.gate_proj.fp4_scale')
        self.assertEqual(names[2], 'model.language_model.layers.0.mlp.experts.0.up_proj.fp4_weight')
        self.assertEqual(names[4], 'model.language_model.layers.0.mlp.experts.0.down_proj.fp4_weight')
        with open(f'{out}/experts-xf4-L00.safetensors', 'rb') as f:
            data = f.read()
        for e in range(4):
            for tag, wn in cv.EXP_TAGS:
                for part, ext, dt in (('weight', 'fp4_weight', 'I8'), ('scale', 'fp4_scale', 'F8_E8M0')):
                    nm = f'model.language_model.layers.0.mlp.experts.{e}.{tag}.{ext}'
                    a, b = hdr[nm]['data_offsets']
                    want, sdt, shape = self.src.read(f'layers.0.ffn.experts.{e}.{wn}.{part}')
                    self.assertEqual(hdr[nm]['dtype'], dt)
                    self.assertEqual(hdr[nm]['shape'], shape)
                    self.assertEqual(data[base + a:base + b], want.tobytes(), nm)   # not re-rounded: the source bytes
        self.assertEqual(cv.jload(f'{out}/config.json')['xenithium']['expert_formats'], 'xf4')

    def test_default_is_unchanged_and_both_adds_the_xf4_files(self):
        out = f'{self.d}/both'
        self.run_conv(out, ['--experts-format', 'both', '--top', 'embed,norm'])
        man = cv.jload(f'{out}/manifest.json')
        for fn in ('experts-L00.safetensors', 'experts-xf4-L00.safetensors', 'experts-L01.safetensors', 'experts-xf4-L01.safetensors', 'trunk-L00.safetensors'):
            self.assertIn(fn, man['files'])
        self.assertEqual(len(man['files']['experts-L00.safetensors']['tensors']), 36)   # the int4 file is the old one
        d2 = f'{self.d}/int4'
        self.run_conv(d2, ['--top', 'embed,norm'])
        m2 = cv.jload(f'{d2}/manifest.json')
        self.assertFalse(any('xf4' in f for f in m2['files']))
        self.assertEqual(m2['files']['experts-L00.safetensors']['sha256'], man['files']['experts-L00.safetensors']['sha256'])


if __name__ == '__main__':
    unittest.main()
