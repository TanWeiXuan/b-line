#!/usr/bin/env python3
"""esimd-payload-check.py BINARY... [--limit 512] - the ESIMD kernels' argument payload, read from the AOT zeInfo.

Reads the zeInfo YAML text inside each AOT binary (strings-level, no YAML library) and reports every ESIMD kernel
(simd_size 1) whose cross-thread payload - the end of its last payload argument - exceeds the limit. Exit 1 if any does.

Why (c256, 6 Dec 2026): after the host-staged transport grew MoeWire 184 -> 200 B, the TP4 combine (MoeCombineK quad /
owner), which captured the whole MoeWire by value, went from a 448 / 456-byte payload to 528 / 536 bytes, and in
xenithium-test-moe its route pointer came in wrong on all four cards (GPU page faults at the card heap base +
offsetof(MoeRoute, row_n) and + offsetof(MoeRoute, shared_gate), the kernel's first two route reads). The other ESIMD
kernels all stay at or below 496 bytes (PfPair) and run; the SYCL (non-ESIMD) kernels use inline data and are not
checked. So keep every ESIMD payload at or below 512 bytes (8 Xe2 GRFs): capture the few scalars a kernel needs, never
a whole wire struct.
"""
import re
import subprocess
import sys


def kernels(path):
    out = subprocess.run(["strings", "-n", "4", path], capture_output=True, text=True, errors="ignore").stdout
    cur, in_pl, arg = None, False, None
    for ln in out.splitlines():
        m = re.match(r"^  - name:\s+(\S+)", ln)
        if m:
            if cur:
                yield cur
            cur, in_pl, arg = {"name": m.group(1), "simd": None, "end": 0}, False, None
            continue
        if cur is None:
            continue
        m = re.match(r"^      simd_size:\s+(\d+)", ln)
        if m and not in_pl:
            cur["simd"] = int(m.group(1))
            continue
        if re.match(r"^    payload_arguments:", ln):
            in_pl = True
            continue
        if re.match(r"^    [a-z_]+:", ln):
            in_pl, arg = False, None
            continue
        if in_pl:
            if re.match(r"^      - arg_type:", ln):
                arg = {}
                continue
            m = re.match(r"^        (offset|size):\s+(\d+)", ln)
            if m and arg is not None:
                arg[m.group(1)] = int(m.group(2))
                if "offset" in arg and "size" in arg:
                    cur["end"] = max(cur["end"], arg["offset"] + arg["size"])
    if cur:
        yield cur


def main(argv):
    limit, paths = 512, []
    it = iter(argv)
    for a in it:
        if a == "--limit":
            val = next(it, None)
            if val is None:
                print("--limit requires an integer argument", file=sys.stderr)
                return 2
            try:
                limit = int(val)
            except ValueError:
                print(f"--limit requires a positive integer argument, got {val!r}", file=sys.stderr)
                return 2
            if limit <= 0:
                print(f"--limit requires a positive integer argument, got {val!r}", file=sys.stderr)
                return 2
        else:
            paths.append(a)
    if not paths:
        print(__doc__)
        return 2
    bad = 0
    for p in paths:
        ks = {k["name"]: k for k in kernels(p) if k["simd"] == 1}
        if not ks:
            print(f"{p}: no ESIMD zeInfo found")
            bad += 1
            continue
        top = max(ks.values(), key=lambda k: k["end"])
        over = sorted((k for k in ks.values() if k["end"] > limit), key=lambda k: -k["end"])
        print(f"{p}: {len(ks)} ESIMD kernels, largest payload {top['end']} B ({top['name'][:90]}), over {limit} B: {len(over)}")
        for k in over:
            print(f"  OVER {k['end']} B {k['name']}")
        bad += len(over)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
