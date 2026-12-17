"""Converter on the COMMITTED fixture (tests/ds41_conv/testdata): output bytes pinned by sha256, verify.py passes, determinism over process counts,
and the loud refusals. Host only, no GPU, no torch.  Run: tests/ds41_conv/run.sh"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "tools", "ds41"), os.path.join(ROOT, "tools", "ds41", "tests"), HERE]
import convert as cv  # noqa: E402
import verify  # noqa: E402
import make_testdata as mk  # noqa: E402

DATA = mk.DATA
SRC, GGUF = os.path.join(DATA, "src"), os.path.join(DATA, "t.gguf")


class CommittedFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "out")
        cls.got = mk.convert(SRC, GGUF, cls.out)
        with open(os.path.join(DATA, "synth_expected.json")) as f:
            cls.want = json.load(f)["outputs"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_files_present(self):
        for p in ("src/model.safetensors.index.json", "src/model-00003.safetensors", "src/model-00004.safetensors", "t.gguf", "synth_expected.json"):
            self.assertTrue(os.path.exists(os.path.join(DATA, p)), p)

    def test_output_bytes_pinned(self):
        self.assertEqual(sorted(self.got), sorted(self.want))
        for fn in self.want:
            self.assertEqual(self.got[fn], self.want[fn], fn + " (converter output changed; if on purpose run make_testdata.py)")

    def test_deterministic_over_process_count(self):
        with tempfile.TemporaryDirectory() as d:
            cv.main(["--src", SRC, "--out", d + "/o3", "--gguf", GGUF, "--layers", "0,1", "--engram-dir", "/nonexistent", "--procs", "3", "--top", "embed,norm"])
            for fn in self.want:
                self.assertEqual(mk.sha(os.path.join(d, "o3", fn)), self.want[fn], fn)

    def test_verify_passes_on_fixture_output(self):
        rc = verify.main([self.out, "--src", SRC, "--gguf", GGUF, "--per-layer", "4", "--max-rel-err", "0.3"])
        self.assertEqual(rc, 0)

    def test_manifest_lists_every_file(self):
        man = cv.jload(os.path.join(self.out, "manifest.json"))
        self.assertEqual(sorted(man["files"]), sorted(k for k in self.want if k.endswith(".safetensors")))
        self.assertEqual(man["layers"], [0, 1])

    def test_missing_layer_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                cv.main(["--src", SRC, "--out", d + "/o", "--gguf", GGUF, "--layers", "0,1,20", "--engram-dir", "/nonexistent", "--procs", "2", "--top", "embed,norm"])


if __name__ == "__main__":
    unittest.main()
