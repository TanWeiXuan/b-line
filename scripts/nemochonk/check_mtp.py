"""Verify matched token outputs and summarize a bench_jobs.py --mtp run."""

import argparse
from pathlib import Path
from statistics import median


def check(directory):
    runs, proposals, commits, draft_ms = {}, {}, set(), {}
    for line in (directory / "stdout.log").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "result":
            _, name, n, count, _, prefill, decode, eos = fields
            if name in runs:
                raise ValueError(f"duplicate result for {name}")
            runs[name] = int(n), int(count), float(prefill), float(decode), int(eos)
        elif fields[0] == "draft_ms":
            _, name, elapsed, _ = fields
            draft_ms[name] = float(elapsed)
        elif fields[0] == "spec":
            _, name, *values = fields
            proposals[name] = list(map(int, values))
        elif fields[0] == "rollback" and fields[-1] == "ok":
            commits.add(int(fields[2]))
    if commits != {1, 2, 3, 4}:
        raise ValueError("incomplete rollback checks")
    groups = {}
    for line in (directory / "jobs").read_text().splitlines():
        name, n, cap, mode, depth, ids = line.split(maxsplit=5)
        if mode == "4":
            continue
        d = int(depth)
        if not name.endswith(f"d{d}") or name not in runs or name not in proposals:
            raise ValueError(f"missing result or invalid job name for {name}")
        size, count, prefill, decode, eos = runs[name]
        level, steps, proposed, accepted, *prefixes = proposals[name]
        tokens = list(map(int, (directory / f"{name}.tokens").read_text().split()))
        if (
            len(tokens) != count
            or size != int(n)
            or level != d
            or not 0 <= accepted <= proposed
            or count != (eos if mode == "0" and eos else int(cap))
        ):
            raise ValueError(f"inconsistent counts for {name}")
        if d and (
            len(prefixes) != 4
            or sum(prefixes) != steps
            or sum(i * v for i, v in enumerate(prefixes, 1)) != count - 1
        ):
            raise ValueError(f"inconsistent commits for {name}")
        groups.setdefault(name[:-2], {})[d] = (
            ids,
            tokens,
            size,
            prefill,
            decode,
            proposed,
            accepted,
            draft_ms.get(name),
        )
    summary = {}
    for job, depths in groups.items():
        if set(depths) != set(range(4)):
            raise ValueError(f"incomplete comparison for {job}")
        for d, row in depths.items():
            if row[:2] != depths[0][:2]:
                raise ValueError(f"prompt or output mismatch for {job} depth {d}")
            if job != "warm":
                summary.setdefault((row[2], d), []).append(row)
    if not summary:
        raise ValueError("no timing jobs")
    print("prompt depth runs median_prefill median_decode accepted proposed ms_per_proposal")
    for (n, d), rows in sorted(summary.items()):
        proposed = sum(r[5] for r in rows)
        measured = proposed and all(r[7] is not None for r in rows if r[5])
        print(
            n,
            d,
            len(rows),
            *(round(median(r[i] for r in rows), 2) for i in (3, 4)),
            sum(r[6] for r in rows),
            proposed,
            round(sum(r[7] or 0 for r in rows) / proposed, 3) if measured else "-",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
