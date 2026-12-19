"""Offline checks for the B70 upgrade. No weights, devices or network required."""

import hashlib
import io
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bake_b70
import download


class BakeTest(unittest.TestCase):
    def test_pins(self):
        mixed = next(f for f in download.manifest()["files"] if f["name"] == "tensors.tsv")
        self.assertEqual(mixed["sha256"], bake_b70.MIXED)
        with self.assertRaises(ValueError):
            bake_b70.transform(b"damaged", {})
        names = {
            row.split()[1] for row in Path(bake_b70.__file__).with_name("b70.sha256").read_text().splitlines()
        }
        self.assertEqual(
            names,
            {
                f"blk.{layer}.ffn_{proj}_exps.weight"
                for layer in (3, 4, 5, 7, 20, 22, 23, 24)
                for proj in ("up", "down")
            },
        )

    @unittest.skipUnless(shutil.which("g++"), "native converter requires g++")
    def test_conversion(self):
        # Each GGML group stores 16 low codes followed logically by 16 high.
        # With only +/-6 present, max/7 beats every clipped candidate.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bake_b70, "SIZE", 132),
            patch.object(bake_b70, "GROUPS", 1),
        ):
            quant = bake_b70.compiler(tmp)
            data = bytes(68) + (bytes([127]) + bytes([0xF7]) * 16) * 4
            expected = bytes(66) + struct.pack("<e", 6 / 7) + (bytes([0x77]) * 8 + bytes([0x99]) * 8) * 4
            dst = Path(tmp) / "test.i4"
            spec = (3, len(data), hashlib.sha256(expected).hexdigest())
            bake_b70.bake(io.BytesIO(b"abc" + data), dst, spec, quant)
            self.assertEqual(dst.read_bytes(), expected)
            dst.unlink()
            for bad in (data[:-1], bytes(136), bytes([255]) + data[1:]):
                with self.assertRaises(ValueError):
                    bake_b70.bake(io.BytesIO(b"abc" + bad), dst, spec, quant)
                self.assertFalse(dst.exists())
                self.assertFalse(dst.with_suffix(".partial").exists())

    def test_index_change(self):
        index = b"blk.3.ffn_up_exps.weight MXFP4 768 4096 512 10 68 -\n"
        with (
            patch.object(bake_b70, "MIXED", hashlib.sha256(index).hexdigest()),
            self.assertRaises(ValueError),
        ):
            bake_b70.transform(index, {"blk.3.ffn_up_exps.weight": "0" * 64})

    def test_24_block_split(self):
        # Synthetic paired stacks with a digest for every previously CPU-owned matrix.
        hashes = {}
        rows = []
        expected = []
        for layer in (3, 4, 5, 7, 8, 20, 22, 23, 24, 25):
            for proj in ("up", "down"):
                name = f"blk.{layer}.ffn_{proj}_exps.weight"
                digest = hashlib.sha256(name.encode()).hexdigest()
                src = digest if layer in (8, 25) else "-"
                if src == "-":
                    hashes[name] = digest
                prefix = f"{name} MXFP4 768 4096 512 10 68 "
                rows.append(prefix + src)
                expected.append(prefix + ("-" if layer in (3, 7, 20, 22) else digest))
        index = ("\n".join(rows) + "\n").encode()
        wanted = ("\n".join(expected) + "\n").encode()
        with (
            patch.object(bake_b70, "MIXED", hashlib.sha256(index).hexdigest()),
            patch.object(bake_b70, "DUAL_12", hashlib.sha256(wanted).hexdigest()),
        ):
            updated, extra, shared = bake_b70.transform(index, hashes, 24)
            self.assertEqual(updated, wanted)
            self.assertEqual(len(extra), 8)
            self.assertEqual(len(shared), 4)
            with self.assertRaises(ValueError):
                bake_b70.transform(index, hashes, 22)
            hashes["blk.23.ffn_up_exps.weight"] = "0" * 64
            with self.assertRaises(ValueError):
                bake_b70.transform(index, hashes, 24)

    def test_reuse_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mixed"
            out = Path(tmp) / "new"
            (root / "int4").mkdir(parents=True)
            for name in ["config.json", "generation_config.json", "tekken.json", "tensors.tsv"]:
                (root / name).touch()
            (root / "base.gguf").touch()
            cached = root / "int4" / "test.i4"
            cached.write_bytes(b"abcd")
            spec = (0, 68, hashlib.sha256(b"abcd").hexdigest())
            with (
                patch.object(bake_b70, "BASE_BYTES", 0),
                patch.object(bake_b70, "SIZE", 4),
                patch.object(bake_b70, "transform", return_value=(b"index", {"test": spec}, [])),
                patch.object(bake_b70, "compiler") as compiler,
            ):
                bake_b70.install(root, out, 24)
                bake_b70.install(root, out, 24)
                compiler.assert_not_called()
                self.assertTrue((out / "int4/test.i4").samefile(cached))
                self.assertEqual((out / "tensors.tsv").read_bytes(), b"index")
                with self.assertRaises(ValueError):
                    bake_b70.install(root, out, 28)
                cached.write_bytes(b"bad!")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    bake_b70.install(root, out, 24)
