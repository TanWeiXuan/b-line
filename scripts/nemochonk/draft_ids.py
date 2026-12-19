"""Build an experimental draft-only vocabulary from Tekken merge ranks.

Keep special tokens and byte fallbacks. Prefer common ASCII pieces for
English coding workloads. No evaluation tokens or generated answers needed.
"""

import argparse
import json
from pathlib import Path


def choose(data, size):
    cfg = data["config"]
    offset = cfg["default_num_special_tokens"]
    limit = cfg["default_vocab_size"]
    if not offset + 256 <= size < limit or size % 256:
        raise ValueError("size must cover special and byte tokens and be a multiple of 256 below the vocabulary size")
    ids = set(range(offset + 256))
    pieces = sorted(
        ((t["rank"], t.get("token_str") or "") for t in data["vocab"] if 256 <= t["rank"] < limit - offset),
        key=lambda kv: (kv[0] if kv[1] and kv[1].isascii() else 4 * kv[0], kv[0]),
    )
    ids.update(offset + rank for rank, _ in pieces[: size - len(ids)])
    if len(ids) != size:
        raise ValueError("unexpected Tekken ranks")
    return sorted(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--size", type=int, default=32768)
    args = parser.parse_args()
    print(*choose(json.loads((args.model / "tekken.json").read_text()), args.size), sep="\n")
