"""Select resident MXFP4 experts from a separate prefill calibration log."""

import argparse
import re
from pathlib import Path


def select(text, count):
    if not 1 <= count <= 512:
        raise ValueError("count must be between 1 and 512")
    layers = {}
    for line in text.splitlines():
        match = re.fullmatch(r"NemoChonk routes prefill layer=(\d+)(.*)", line)
        if not match:
            continue
        layer = int(match[1])
        if layer in layers:
            raise ValueError("use a single profile per invocation")
        hits = {int(idx): int(n) for idx, n in re.findall(r"(\d+)=(\d+)", match[2])}
        layers[layer] = sorted((i for i in hits if hits[i]), key=lambda i: (-hits[i], i))[:count]
    if not any(layers.values()):
        raise ValueError("missing prefill routes, run with XEN_NEMO_PROFILE=1")
    return layers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    for layer, ids in sorted(select(args.profile.read_text(), args.count).items()):
        for expert in ids:
            print(layer, expert)
