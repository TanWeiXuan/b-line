"""Download the checksummed mixed text checkpoint for the native B-Line port."""

import argparse
import fcntl
import hashlib
import http.client
import json
import shutil
import time
import urllib.request
from pathlib import Path

PIN = "042d4136deb100a48339e4b1811d8773101880b3f272ab2192b3750274dc90c5"
ROOT = "https://github.com/TanWeiXuan/b-line/releases/download/"
CHUNK = 4 << 20


def manifest():
    data = Path(__file__).with_name("manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Unexpected manifest. Use download.py and manifest.json from the same revision.")
    return json.loads(data)


def spans(ranges, cursor, length):
    """Map a slice of the concatenated base stream into its sparse file."""
    for offset, size in ranges:
        if cursor < size:
            n = min(size - cursor, length)
            yield offset + cursor, n
            length -= n
            if not length:
                return
            cursor = 0
        else:
            cursor -= size
    raise ValueError("Base asset extends past the retained ranges")


def transfer(src, ranges, dst=None):
    digest = hashlib.sha256()
    for offset, size in ranges:
        (src if dst is None else dst).seek(offset)
        while size:
            block = src.read(min(CHUNK, size))
            if not block:
                raise EOFError("Short asset")
            if dst is not None:
                dst.write(block)
            digest.update(block)
            size -= len(block)
    return digest.hexdigest()


def fetch(url, target, item):
    tmp = target.with_suffix(target.suffix + ".partial")
    for attempt in range(4):
        try:
            tmp.unlink(missing_ok=True)
            with urllib.request.urlopen(url, timeout=90) as src, tmp.open("xb") as dst:
                actual = transfer(src, [(0, item["bytes"])], dst)
                if src.read(1) or actual != item["sha256"]:
                    raise ValueError("Bad checksum or length for " + item["name"])
            tmp.replace(target)
            return
        except (OSError, EOFError, ValueError, http.client.HTTPException):
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def install(root, info, check=False, get=fetch):
    base = root / "base.gguf"
    staging = root / ".base.incomplete"
    if base.is_symlink() or staging.is_symlink() or (root / "int4").is_symlink():
        raise ValueError("Use a dedicated model directory without symlinks")
    complete = base.exists()
    if not check:
        (root / "int4").mkdir(exist_ok=True)
        if not complete and not staging.exists():
            with staging.open("xb") as f:
                f.truncate(info["size"])
    path = base if complete or check else staging
    if path.stat().st_size != info["size"] or path.stat().st_nlink != 1:
        raise ValueError("Invalid base length or hard link")
    cursor = 0
    with path.open("rb" if complete or check else "r+b") as stream:
        for item in info["files"]:
            name, size, digest = item["name"], item["bytes"], item["sha256"]
            url = ROOT + info["tag"] + "/" + name
            print("Checking", name, flush=True)
            if name.startswith("base-"):
                section = list(spans(info["ranges"], cursor, size))
                cursor += size
                if transfer(stream, section) == digest:
                    continue
                if check or complete:
                    raise ValueError("Damaged base at " + name + ". Move base.gguf aside to rebuild.")
                tmp = root / ".asset"
                get(url, tmp, item)
                with tmp.open("rb") as src:
                    transfer(src, section, stream)
                stream.flush()
                if transfer(stream, section) != digest:
                    raise ValueError("Sparse assembly failed at " + name)
                tmp.unlink()
            else:
                dst = (root / "int4" if name.endswith(".i4") else root) / name
                if dst.is_symlink():
                    raise ValueError("Unexpected symlink " + str(dst))
                if dst.exists() and dst.stat().st_size == size:
                    with dst.open("rb") as f:
                        if transfer(f, [(0, size)]) == digest:
                            continue
                if check or dst.exists():
                    raise ValueError("Missing or damaged " + name + ". Move damaged files aside to repair.")
                get(url, dst, item)
        if cursor != sum(n for _, n in info["ranges"]):
            raise ValueError("Incomplete base manifest")
    if not check and not complete:
        staging.rename(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Read installed files offline")
    args = parser.parse_args()
    root = args.output
    info = manifest()
    print("Attribution notice: 2026 - Mistral. See LICENSE.md. Section 2 conditions apply.")
    if root.is_symlink():
        parser.error("Use a dedicated directory")
    marker = root / ".nemo-release"
    if not args.verify_only:
        root.mkdir(parents=True, exist_ok=True)
        if not any(root.iterdir()):
            if shutil.disk_usage(root).free < (55 << 30):
                parser.error("Need 55 GiB free on a sparse-file filesystem")
            with marker.open("x") as f:
                f.write(PIN)
    if marker.is_symlink() or not marker.is_file() or marker.read_text() != PIN:
        parser.error("Specify a new directory or a previous download of this release")
    with marker.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        install(root, info, args.verify_only)
    print("Verified", root)


if __name__ == "__main__":
    main()
