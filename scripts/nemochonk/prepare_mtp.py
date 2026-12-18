"""Extract just the native prediction block from the pinned --mtp BF16 GGUF."""

import argparse
import hashlib
import tempfile
from pathlib import Path

from gguf import GGUFReader


def extract(source, dest):
    if any((dest / name).exists() for name in ("mtp.bin", "mtp.tsv")):
        raise FileExistsError("choose a fresh MTP output directory")
    reader = GGUFReader(str(source))
    tensors = sorted((t for t in reader.tensors if t.name.startswith("blk.40.")), key=lambda t: t.name)
    if len(tensors) != 27:
        raise ValueError("expected 27 tensors in prediction block 40")
    dest.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    index = []
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        weights = Path(tmp) / "mtp.bin"
        with weights.open("wb") as f:
            for t in tensors:
                k, n, e = (list(t.shape) + [1, 1])[:3]
                key = t.name.removeprefix("blk.40.")
                index.append(f"{key}\t{t.tensor_type.name}\t{k}\t{n}\t{e}\t{f.tell()}\t{t.n_bytes}\t-\n")
                data = memoryview(t.data).cast("B")
                digest.update(data)
                f.write(data)
        table = Path(tmp) / "mtp.tsv"
        table.write_bytes("".join(index).encode("ascii"))
        index_hash = hashlib.sha256(table.read_bytes()).hexdigest()
        if (
            digest.hexdigest() != "840aa5636fa7473d6f2a945106bdfbe4a054fea6bb145adfd9636dfdc8284f7b"
            or index_hash != "00b5f01de6e69769ec9372bf00ffacc7a45f29a8e2749c56f397d1b91ed94e87"
        ):
            raise ValueError("unexpected MTP tensors, use the pinned release and converter")
        print(weights.stat().st_size, digest.hexdigest(), index_hash)
        weights.replace(dest / weights.name)
        table.replace(dest / table.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    extract(args.source, args.dest)
