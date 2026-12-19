"""Build a second 28-block INT4 model from the pinned mixed download, offline."""

import argparse
import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MIXED = "5f84c829db94fa7f4cdf5acfd676e3fbbaffc64f641e28b152df76d65de4479a"
ALL = "a2bf8012c7b1ea7ec50f5747e5b4d272aff9589ab795b97003eb54ba2687378b"
SIZE = 792 << 20
GROUPS = 8 * 4096 * 768 // 128  # eight experts, four 32-element MXFP4 groups per output group


def transform(index, hashes):
    if hashlib.sha256(index).hexdigest() != MIXED:
        raise ValueError("Expected the v1 mixed tensors.tsv")
    rows, extra, shared = [], {}, []
    for line in index.decode("ascii").splitlines():
        name, _, _, _, experts, offset, length, digest = line.split()
        if experts == "512":
            if digest == "-":
                digest = hashes[name]
                extra[name] = (int(offset), int(length), digest)
                line = line[:-1] + digest
            else:
                shared.append(name)
        rows.append(line)
    updated = ("\n".join(rows) + "\n").encode("ascii")
    if hashlib.sha256(updated).hexdigest() != ALL:
        raise ValueError("Unexpected B70 overlay hashes")
    return updated, extra, shared


def compiler(tmp):
    lib = Path(tmp) / "quant.so"
    source = Path(__file__).with_name("quantize_mxfp4.cpp")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-fno-math-errno",
            "-ffp-contract=off",
            "-fno-trapping-math",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).quantize128
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    fn.restype = ctypes.c_int
    return fn


def bake(src, dst, spec, quant):
    offset, length, expected = spec
    src.seek(offset)
    buf = ctypes.create_string_buffer(GROUPS * 66)
    stats = (ctypes.c_double * 2)()
    digest = hashlib.sha256()
    tmp = dst.with_suffix(".partial")
    tmp.unlink(missing_ok=True)
    try:
        with tmp.open("xb") as out:
            while length:
                data = src.read(min(length, GROUPS * 68))
                if not data or len(data) % 68 or quant(data, buf, len(data) // 68, stats):
                    raise ValueError(f"Invalid MXFP4 input for {dst.name}")
                block = memoryview(buf).cast("B")[: len(data) // 68 * 66]
                out.write(block)
                digest.update(block)
                length -= len(data)
        if tmp.stat().st_size != SIZE or digest.hexdigest() != expected:
            raise ValueError(f"INT4 hash mismatch for {dst.name}. Check the base and compiler.")
        tmp.rename(dst)
    finally:
        tmp.unlink(missing_ok=True)


def link(src, dst):
    target = src.resolve(strict=True)
    if not dst.is_symlink():
        dst.symlink_to(target)
    if dst.resolve() != target:
        raise ValueError(f"Conflicting link {dst}")


def install(root, out):
    hashes = {
        n: h
        for h, n in (line.split() for line in Path(__file__).with_name("b70.sha256").read_text().splitlines())
    }
    index, extra, shared = transform((root / "tensors.tsv").read_bytes(), hashes)
    if (root / "base.gguf").stat().st_size != 58024733888:
        raise ValueError("Wrong base length")
    marker = out / ".nemo-b70"
    if out.is_symlink() or (out / "int4").is_symlink() or marker.is_symlink():
        raise ValueError("Use a dedicated output directory")
    out.mkdir(parents=True, exist_ok=True)
    if not any(out.iterdir()):
        with marker.open("x") as f:
            f.write(ALL)
    if not marker.is_file() or marker.read_text() != ALL:
        raise ValueError("Choose an empty output directory separate from the mixed model")
    with (
        marker.open("rb") as lock,
        (root / "base.gguf").open("rb") as src,
        tempfile.TemporaryDirectory() as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        overlays = out / "int4"
        overlays.mkdir(exist_ok=True)
        for name in ["base.gguf", "config.json", "generation_config.json", "tekken.json"]:
            link(root / name, out / name)
        if (root / "LICENSE.md").is_file():
            link(root / "LICENSE.md", out / "LICENSE.md")
        for name in shared:
            file = root / "int4" / (name + ".i4")
            if file.stat().st_size != SIZE:
                raise ValueError(f"Wrong size for {file}")
            link(file, overlays / file.name)
        missing = {}
        for name, spec in extra.items():
            path = overlays / (name + ".i4")
            if path.is_symlink():
                raise ValueError(f"Unexpected link {path}")
            if not path.exists():
                missing[path] = spec
                continue
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != spec[2]:
                    raise ValueError(f"Move damaged file {path} aside to resume")
        if missing:
            if shutil.disk_usage(out).free < SIZE * len(missing) + (64 << 20):
                raise ValueError("Not enough free disk space for the remaining overlays")
            quant = compiler(tmp)
            for path, spec in missing.items():
                print("Baking", path.name, flush=True)
                bake(src, path, spec, quant)
        target = out / "tensors.tsv"
        if target.exists() and target.read_bytes() != index:
            raise ValueError("Conflicting tensor index")
        if not target.exists():
            stage = out / ".index.partial"
            stage.unlink(missing_ok=True)
            with stage.open("xb") as f:
                f.write(index)
            stage.rename(target)
        print("Verified 16 additional stacks. Use --model", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mixed", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    install(args.mixed, args.output)
