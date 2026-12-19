"""Time mode-5 prompt jobs independently and sample the child's Xe engine counters."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def counters(pid):
    """Keep each DRM client once, even if duplicate fds share its counters."""
    result = {}
    for path in Path(f"/proc/{pid}/fdinfo").glob("*"):
        try:
            fields = dict(line.split(":", 1) for line in path.read_text().splitlines()
                          if line.startswith("drm-") and ":" in line)
            if fields.get("drm-driver", "").strip() != "xe":
                continue
            client = fields["drm-pdev"].strip() + "/" + fields["drm-client-id"].strip()
            result[client] = {
                engine: (int(fields["drm-cycles-" + engine]), int(fields["drm-total-cycles-" + engine]))
                for engine in ("ccs", "bcs") if "drm-total-cycles-" + engine in fields and "drm-cycles-" + engine in fields
            }
        except (OSError, ValueError, KeyError):
            continue
    return result


def activity(samples, start, stop):
    # Intersect with the prompt interval so loading and logit I/O do not
    # contribute. Short prompts or missing counters have no measurement.
    inside = [(t, v) for t, v in samples if start <= t <= stop]
    if len(inside) < 2:
        return None
    (a, before), (b, after) = inside[0], inside[-1]
    rates = {}
    for client in before.keys() & after.keys():
        for engine in before[client].keys() & after[client].keys():
            x, y = before[client][engine]
            u, v = after[client][engine]
            if v > y and u >= x:
                rates.setdefault(client, {})[engine] = 100 * (u - x) / (v - y)
    return {"sampled_s": b - a, "percent": rates} if rates else None


def report(lines, samples):
    jobs = []
    batch, copies = [], []
    for line in lines:
        fields = line.split()
        if fields[:2] in (["NemoChonk", "prefill_batch"], ["NemoChonk", "prefill_copy"]):
            values = dict(f.split("=", 1) for f in fields[2:])
            if fields[1] == "prefill_batch":
                if int(values["rows"]):
                    batch.append(values)
            else:
                copies.append(values)
        elif fields[:1] == ["prefill_only"]:
            _, name, n, end, elapsed, speed, pick = fields
            cards = {}
            for c in ("0", "1"):
                rows = [v for v in batch if v["card"] == c]
                position = 0
                for v in rows:
                    if int(v["pos"]) != position:
                        raise ValueError(f"discontinuous stage trace on {c} for {name}")
                    position += int(v["rows"])
                if position != int(n):
                    raise ValueError(f"incomplete stage trace on {c} for {name}")
                cards[c] = {"batches": len(rows), "max_rows": max(int(v["rows"]) for v in rows)}
                for k in ("cpu_jobs", "cpu_bytes", "uploads", "staged_bytes", "join_ms", "stage_ms"):
                    cards[c][k] = sum(float(v[k]) if k.endswith("_ms") else int(v[k]) for v in rows)
                for k in ("hits", "hit_routes", "fills"):
                    cards[c][k] = sum(int(v.get(k, 0)) for v in rows)
            traffic = {}
            for c in copies:
                item = traffic.setdefault(c["link"], {"bytes": 0, "calls": 0, "ms": 0.0})
                for k in ("bytes", "calls"):
                    item[k] += int(c[k])
                if float(c["ms"]) < 0:
                    item["ms"] = None
                elif item["ms"] is not None:
                    item["ms"] += float(c["ms"])
            jobs.append(dict(name=name, tokens=int(n), seconds=float(elapsed), tokens_s=float(speed), pick=int(pick),
                             stages=cards, peer_copies=traffic, engine=activity(samples, float(end) - float(elapsed), float(end))))
            batch, copies = [], []
    if not jobs or batch or copies:
        raise ValueError("missing or incomplete mode-5 jobs")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "jobs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mtp", type=Path)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--sync-copies", action="store_true", help="serialize peer transfers for diagnosis")
    args = parser.parse_args()
    lines = [line.split() for line in args.jobs.read_text().splitlines() if line.strip()]
    if not lines or any(len(row) < 4 or row[3] != "5" for row in lines):
        parser.error("supply only mode-5 prompt jobs")
    args.out.mkdir(parents=True, exist_ok=False)
    cmd = [args.binary, args.model, str(args.context), args.jobs, args.out]
    if args.mtp:
        cmd.append(args.mtp)
    env = dict(os.environ, XEN_NEMO_PREFILL_TRACE="1", XEN_NEMO_SYNC_COPIES=str(int(args.sync_copies)),
               XEN_NEMO_EVENTS="0", XEN_NEMO_GRAPHS="0")
    log = args.out / "profile.log"
    samples = []
    with log.open("w") as stream, subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT) as proc:
        try:
            while proc.poll() is None:
                data = counters(proc.pid)
                samples.append((time.monotonic(), data))
                time.sleep(.1)
        finally:
            if proc.poll() is None:
                proc.terminate()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    (args.out / "samples.json").write_text(json.dumps(samples))
    summary = dict(command=list(map(str, cmd)), sync_copies=args.sync_copies,
                   settings={k: v for k, v in env.items() if k.startswith("XEN_NEMO_")},
                   jobs=report(log.read_text().splitlines(), samples))
    (args.out / "profile.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
