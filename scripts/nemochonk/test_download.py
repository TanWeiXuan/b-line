"""Offline tests. Run with python -m unittest discover -s scripts/nemochonk."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import download


class DownloadTest(unittest.TestCase):
    def test_manifest(self):
        info = download.manifest()
        parts = [i["bytes"] for i in info["files"] if i["name"].startswith("base-")]
        self.assertEqual(sum(parts), sum(n for _, n in info["ranges"]))
        self.assertEqual(len(parts), 23)
        self.assertEqual(sum(i["name"].endswith(".i4") for i in info["files"]), 40)

    def test_resume(self):
        assets = {
            "LICENSE.md": b"test",
            "demo.i4": b"1234",
            "base-000.part": b"abcde",
            "base-001.part": b"fghi",
        }
        info = {
            "tag": "test",
            "size": 17,
            "ranges": [[0, 3], [8, 4], [15, 2]],
            "files": [
                {"name": k, "bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()}
                for k, v in assets.items()
            ],
        }
        requests = []

        def get(url, dst, item):
            name = item["name"]
            requests.append(name)
            if len(requests) == 4:
                raise InterruptedError
            dst.write_bytes(assets[name])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.gguf"
            with self.assertRaises(InterruptedError):
                download.install(root, info, get=get)
            self.assertFalse(base.exists())
            download.install(root, info, get=get)
            self.assertEqual(requests, list(assets) + ["base-001.part"])
            self.assertEqual(base.read_bytes(), b"abc" + bytes(5) + b"defg" + bytes(3) + b"hi")
            download.install(root, info, check=True)
            base.write_bytes(bytes(17))
            with self.assertRaises(ValueError):
                download.install(root, info, check=True)
            with self.assertRaises(ValueError):
                download.install(root, info, get=get)
            self.assertEqual(base.read_bytes(), bytes(17))
