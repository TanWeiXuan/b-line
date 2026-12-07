#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""check-pcie-topo.py - inspect PCIe root-complex and switch topology for Intel Arc Pro GPUs.

Matches the sysfs rules in src/util/transport.cpp (parse_sysfs_pci_path / classify_pci_link),
with an `lspci -Dtv` fallback when sysfs canonical paths do not expose a `pciDDDD:BB` root complex.

Usage:
  python3 -I scripts/b70/check-pcie-topo.py                       # auto-detect B70/B65 cards on this machine
  python3 -I scripts/b70/check-pcie-topo.py --pci 03:00.0,07:00.0,44:00.0,48:00.0
  python3 -I scripts/b70/check-pcie-topo.py --json --sysfs /sys --pci ...

Exit codes:
  0  all checked cards share one PCIe root complex (or < 2 cards)
  3  checked cards span multiple PCIe root complexes (cross-RC: recommend XEN_P2P_MODE=host or moving cards)
  4  topology unknown for at least one checked card (recommend XEN_P2P_MODE=host unless verified)
  2  bad arguments
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

BDF_RE = re.compile(r"^[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
SHORT_BDF_RE = re.compile(r"^[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
RC_RE = re.compile(r"^pci[0-9a-f]{4,8}:[0-9a-f]{2}$")
TARGET_DEVS = {"e223": "Arc Pro B70", "e222": "Arc Pro B65"}


def norm_bdf(raw):
    s = raw.strip().lower()
    if BDF_RE.match(s):
        return s
    if SHORT_BDF_RE.match(s):
        return "0000:" + s
    return ""


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def detect_cards(sysfs_root):
    dev_dir = os.path.join(sysfs_root, "bus", "pci", "devices")
    out = []
    if not os.path.isdir(dev_dir):
        return out
    for name in sorted(os.listdir(dev_dir)):
        p = os.path.join(dev_dir, name)
        if read_text(os.path.join(p, "vendor")).lower() != "0x8086":
            continue
        cls = read_text(os.path.join(p, "class")).lower()
        if not cls.startswith("0x03"):
            continue
        dev = read_text(os.path.join(p, "device")).lower().removeprefix("0x")
        if dev in TARGET_DEVS:
            bdf = norm_bdf(name)
            if bdf:
                out.append(bdf)
    return out


def parse_sysfs_pci_path(canonical_path):
    parts = [p.lower() for p in canonical_path.split("/") if p]
    rc_idx = -1
    for i, part in enumerate(parts):
        if RC_RE.match(part):
            rc_idx = i
    if rc_idx < 0:
        return None
    bdfs = [p for p in parts[rc_idx + 1:] if BDF_RE.match(p)]
    if not bdfs:
        return None
    return {
        "source": "sysfs",
        "root_complex": parts[rc_idx],
        "bridges": bdfs[:-1],
        "endpoint": bdfs[-1],
    }


def probe_sysfs(bdf, sysfs_root):
    p = os.path.join(sysfs_root, "bus", "pci", "devices", bdf)
    if not os.path.exists(p):
        return None
    return parse_sysfs_pci_path(os.path.realpath(p))


def parse_lspci_tree(text):
    """Parse `lspci -Dtv` output into {bdf: {source, root_complex, bridges, endpoint}}."""
    rc_hdr = re.compile(r"\[([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2})\]")
    node_re = re.compile(r"([0-9a-fA-F]{2}\.[0-7])(?:\-\[([0-9a-fA-F]{2})(?:\-([0-9a-fA-F]{2}))?\])?")

    result = {}
    cur_dom = None
    cur_rc = None
    # Stack entries: (branch_col, bus_hex, bridge_bdfs_tuple)
    # branch_col is the column where child branches attach ('+' or '\' column of that bus).
    stack = []

    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        line = raw_line.rstrip("\r\n")

        # Check for a new root complex header near the left margin: "+-[0000:00]-..." or "\-[0000:80]-..." or "-[0000:00]-..."
        m_rc = rc_hdr.search(line)
        if m_rc and re.fullmatch(r"[\s\-+|\\]*", line[:m_rc.start()]):
            cur_dom = m_rc.group(1).lower()
            rc_bus = m_rc.group(2).lower()
            cur_rc = f"pci{cur_dom}:{rc_bus}"
            pos = m_rc.end()
            # Find where the first branch under this RC sits ('+' or '\' or the first node)
            stack = [(pos, rc_bus, ())]
            rest_start = pos
        else:
            if cur_rc is None:
                continue
            # Find the first branch marker (+- or \-) or first node token after tree art
            m_branch = re.search(r"[+\\]-", line)
            if not m_branch:
                continue
            col = m_branch.start()
            # Keep stack entries strictly to the left of (or equal to) this branch column
            while len(stack) > 1 and stack[-1][0] > col:
                stack.pop()
            rest_start = m_branch.end()

        # Walk horizontal chain on this line starting from rest_start
        bus = stack[-1][1]
        bridges = list(stack[-1][2])
        pos = rest_start
        while pos < len(line):
            # Skip connector characters between nodes on the same line
            m_skip = re.match(r"[\-+\|\\]+", line[pos:])
            if m_skip:
                pos += m_skip.end()
            if pos >= len(line) or line[pos] == " ":
                break
            m_node = node_re.match(line, pos)
            if not m_node:
                break
            dev_fn = m_node.group(1).lower()
            sec_bus = m_node.group(2).lower() if m_node.group(2) else None
            bdf = f"{cur_dom}:{bus}:{dev_fn}"
            pos = m_node.end()
            if sec_bus is not None:
                bridges.append(bdf)
                bus = sec_bus
                # Record column where children of this bridge branch off (look ahead for '+' or '\' on this line)
                m_child = re.match(r"\-+([+\\])-", line[pos:])
                child_col = pos + m_child.start(1) if m_child else pos
                # Replace or push stack level at child_col
                while len(stack) > 1 and stack[-1][0] >= child_col:
                    stack.pop()
                stack.append((child_col, bus, tuple(bridges)))
            else:
                result[bdf] = {
                    "source": "lspci",
                    "root_complex": cur_rc,
                    "bridges": list(bridges),
                    "endpoint": bdf,
                }
                break
    return result


def get_lspci_text(lspci_file, lspci_cmd):
    if lspci_file:
        return read_text(lspci_file)
    if lspci_cmd:
        try:
            cp = subprocess.run(lspci_cmd, shell=True, capture_output=True, text=True, timeout=10)
            return cp.stdout if cp.returncode == 0 else ""
        except Exception:
            return ""
    lspci = shutil.which("lspci")
    if not lspci:
        return ""
    try:
        cp = subprocess.run([lspci, "-Dtv"], capture_output=True, text=True, timeout=10)
        return cp.stdout if cp.returncode == 0 else ""
    except Exception:
        return ""


def classify_link(a, b):
    if not a or not b:
        return "unknown"
    if a["endpoint"] == b["endpoint"]:
        return "same-device"
    if a["root_complex"] != b["root_complex"]:
        return "cross-root-complex"
    ba, bb = a["bridges"], b["bridges"]
    n = min(len(ba), len(bb))
    common = 0
    while common < n and ba[common] == bb[common]:
        common += 1
    if common == len(ba) and common == len(bb) and a["endpoint"].rsplit(".", 1)[0] == b["endpoint"].rsplit(".", 1)[0]:
        return "same-device"
    if common == 0:
        return "same-root-complex"
    if common == 1:
        return "same-root-port"
    return "shared-switch"


def main():
    ap = argparse.ArgumentParser(description="Inspect PCIe root-complex layout for Intel Arc Pro cards.")
    ap.add_argument("--sysfs", default=os.environ.get("BLINE_SYSFS", "/sys"), help="sysfs root (default /sys)")
    ap.add_argument("--pci", default="", help="comma-separated PCI addresses (default: auto-detect B70/B65)")
    ap.add_argument("--lspci-file", default="", help="read `lspci -Dtv` text from FILE instead of running lspci")
    ap.add_argument("--lspci-cmd", default=os.environ.get("BLINE_LSPCI_CMD", ""), help="override command for lspci -Dtv")
    ap.add_argument("--no-lspci", action="store_true", help="do not fall back to lspci -Dtv")
    ap.add_argument("--json", action="store_true", help="print JSON summary")
    args = ap.parse_args()

    if args.pci:
        cards = []
        for raw in args.pci.split(","):
            if not raw.strip():
                continue
            b = norm_bdf(raw)
            if not b:
                print(f"check-pcie-topo: invalid PCI address '{raw}'", file=sys.stderr)
                return 2
            cards.append(b)
    else:
        cards = detect_cards(args.sysfs)

    info = {}
    missing_sysfs = []
    for c in cards:
        rec = probe_sysfs(c, args.sysfs)
        if rec:
            info[c] = rec
        else:
            missing_sysfs.append(c)

    if missing_sysfs and not args.no_lspci:
        ltxt = get_lspci_text(args.lspci_file, args.lspci_cmd)
        if ltxt:
            ltree = parse_lspci_tree(ltxt)
            for c in missing_sysfs:
                if c in ltree:
                    info[c] = ltree[c]

    by_rc = {}
    unknown = []
    card_rows = []
    for c in cards:
        rec = info.get(c)
        if rec:
            rc = rec["root_complex"]
            by_rc.setdefault(rc, []).append(c)
            card_rows.append({
                "bdf": c,
                "root_complex": rc,
                "root_port": rec["bridges"][0] if rec["bridges"] else "",
                "bridges": rec["bridges"],
                "source": rec["source"],
            })
        else:
            unknown.append(c)
            card_rows.append({
                "bdf": c,
                "root_complex": "unknown",
                "root_port": "",
                "bridges": [],
                "source": "none",
            })

    pairs = []
    shared_switch_pairs = 0
    same_rc_pairs = 0
    cross_rc_pairs = 0
    unknown_pairs = 0
    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            lk = classify_link(info.get(cards[i]), info.get(cards[j]))
            pairs.append({"a": cards[i], "b": cards[j], "link": lk})
            if lk == "shared-switch":
                shared_switch_pairs += 1
                same_rc_pairs += 1
            elif lk in ("same-root-port", "same-root-complex", "same-device"):
                same_rc_pairs += 1
            elif lk == "cross-root-complex":
                cross_rc_pairs += 1
            else:
                unknown_pairs += 1

    if len(cards) <= 1:
        status = "single"
        rec_p2p = "peer"
        exit_code = 0
    elif unknown:
        status = "unknown"
        rec_p2p = "host"
        exit_code = 4
    elif len(by_rc) == 1:
        status = "shared-switch" if shared_switch_pairs == len(pairs) else "same-root-complex"
        rec_p2p = "peer"
        exit_code = 0
    else:
        status = "cross-root-complex"
        rec_p2p = "host"
        exit_code = 3

    # Suggest a same-RC 4-card group if one exists among the given cards
    same_rc_quad = []
    for rc, members in sorted(by_rc.items()):
        if len(members) >= 4:
            same_rc_quad = members[:4]
            break

    out = {
        "cards": card_rows,
        "by_root_complex": by_rc,
        "unknown": unknown,
        "pairs": pairs,
        "status": status,
        "recommended_p2p_mode": rec_p2p,
        "same_rc_quad": same_rc_quad,
        "counts": {
            "cards": len(cards),
            "root_complexes": len(by_rc),
            "pairs": len(pairs),
            "shared_switch": shared_switch_pairs,
            "same_rc": same_rc_pairs,
            "cross_rc": cross_rc_pairs,
            "unknown": unknown_pairs,
        },
    }

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        if not cards:
            print("No Intel Arc Pro B70/B65 cards found (pass --pci BDF,... to check specific addresses).")
            return 0
        for r in card_rows:
            rp = f"  root-port {r['root_port']}" if r["root_port"] else ""
            print(f"  {r['bdf']}  root-complex {r['root_complex']}{rp}  (via {r['source']})")
        print(f"summary: status={status}  root_complexes={len(by_rc)}  recommended XEN_P2P_MODE={rec_p2p}")
        if status == "cross-root-complex":
            print("warning: cards span multiple PCIe root complexes; direct P2P can trigger EPYC Data Fabric sync floods / PCIe CTO resets.")
            print("         Use XEN_P2P_MODE=host (safe) or move all 4 cards onto one PCIe root complex for full direct-P2P speed.")
            if same_rc_quad:
                print(f"tip: 4 cards share one root complex: --pci {','.join(same_rc_quad)}")
        elif status == "unknown":
            print("warning: PCIe root-complex topology could not be read from sysfs or lspci; defaulting safely to XEN_P2P_MODE=host.")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
