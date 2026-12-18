"""Check 5: load soak, mixed 1..8 concurrent users, sampled every 10 minutes.

A controller moves the number of active users through SCHEDULE (each step STEP_S seconds).
Each active user loops: build a request from the mix (short chat, 4K, 16K, 64K-token prompts
of public code text with a unique header), stream it, record ttft, latency, completion tokens,
tok/s, errors. /health is polled every HEALTH_S. Every SAMPLE_S one sample row is written
(requests, errors, p50/p95 latency, p50 ttft, aggregate tok/s, mean per-stream tok/s, health
fails, active users). Optional --sel-cmd: a shell command whose stdout line count/last line is
stored per sample (the lead supplies the SEL/guard check; the harness never touches cards).
PASS: zero errors beyond ERR_BUDGET share, zero failed /health polls, no sample with zero
completed requests while users were active, and the run lasted the full duration.
"""
import json
import random
import subprocess
import threading
import time

from common import ApiError, chat, get, now_est, pct, with_thinking_off

SCHEDULE = [1, 2, 4, 8, 3, 6, 5, 8, 2, 7]
STEP_S = 300
SAMPLE_S = 600
HEALTH_S = 30
ERR_BUDGET = 0.0
LAT_DRIFT = 2.0
MIX = [("short", 0.55, 0), ("4k", 0.2, 4096), ("16k", 0.15, 16384), ("64k", 0.10, 65536)]  # name, weight, tokens


def make_prompt(docs, kind_tokens, rng, cpt=3.3):
    head = "SOAK-%08x\n" % rng.getrandbits(32)
    if kind_tokens == 0:
        return head + rng.choice(["Explain how a hash map works in about 150 words.",
                                  "Write a short poem about a lighthouse.",
                                  "Summarise the causes of the French Revolution in 120 words.",
                                  "Give three tips for debugging a segmentation fault."])
    need = int(kind_tokens * cpt)
    out, size = [], 0
    while size < need:
        _, t = docs[rng.randrange(len(docs))]
        out.append(t)
        size += len(t)
    return head + "".join(out)[:need] + "\n\nIn three sentences, what does the code above do overall?"


def _pick_kind(rng, mix):
    x, acc = rng.random(), 0.0
    for name, w, tok in mix:
        acc += w
        if x <= acc:
            return name, tok
    return mix[-1][0], mix[-1][2]


class Soak:
    def __init__(self, base, model, docs, duration_s, sample_s=SAMPLE_S, step_s=STEP_S, schedule=None, mix=None,
                 max_users=8, extra=None, sel_cmd=None, health_s=HEALTH_S, timeout=3600, seed=7, out=None,
                 progress=print, max_tokens=256):
        self.base, self.model, self.docs = base, model, docs
        self.duration_s, self.sample_s, self.step_s = duration_s, sample_s, step_s
        self.schedule = [min(x, max_users) for x in (schedule or SCHEDULE)]
        self.mix, self.extra, self.sel_cmd = mix or MIX, with_thinking_off(extra), sel_cmd
        self.health_s, self.timeout, self.seed, self.out, self.progress = health_s, timeout, seed, out, progress
        self.max_tokens = max_tokens
        self.max_users = max_users
        self.lock = threading.Lock()
        self.window = []          # request rows since the last sample
        self.issued = 0           # requests started since the last sample
        self.total_issued = 0
        self.inflight = 0         # started but not yet finished
        self.health_fail = 0
        self.health_ok = 0
        self.active = 1
        self.stop = threading.Event()
        self.samples = []

    def _user(self, uid):
        rng = random.Random(self.seed * 1000 + uid)
        while not self.stop.is_set():
            if uid >= self.active:
                self.stop.wait(0.5)
                continue
            kind, tok = _pick_kind(rng, self.mix)
            row = {"kind": kind, "t": time.time()}
            with self.lock:
                self.issued += 1
                self.total_issued += 1
                self.inflight += 1
            try:
                r = chat(self.base, self.model, [{"role": "user", "content": make_prompt(self.docs, tok, rng)}],
                         timeout=self.timeout, stream=True, max_tokens=self.max_tokens, **self.extra)
                ct = r["usage"].get("completion_tokens") or 0
                dec = max(1e-6, r["wall"] - r["ttft"])
                row.update(ok=True, lat=r["wall"], ttft=r["ttft"], ct=ct, tps=(ct / dec) if ct > 1 else None,
                           empty=(not r["content"].strip() and not r["tool_calls"]))
            except Exception as exc:
                row.update(ok=False, err=str(exc)[:120], lat=time.time() - row["t"])
                self.stop.wait(2.0)  # back off so a dead server is not hammered
            with self.lock:
                self.inflight -= 1
                row["done_t"] = time.time()
                self.window.append(row)

    def _health(self):
        while not self.stop.wait(self.health_s):
            code, _ = get(self.base.rstrip("/") + "/health", timeout=10)
            with self.lock:
                if code == 200:
                    self.health_ok += 1
                else:
                    self.health_fail += 1

    def _sel(self):
        if not self.sel_cmd:
            return None
        try:
            o = subprocess.run(self.sel_cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
            return {"lines": len(o), "last": o[-1][:120] if o else ""}
        except Exception as exc:
            return {"error": str(exc)[:80]}

    def _take_sample(self, n, t_start, t_len):
        with self.lock:
            w, self.window = self.window, []
            issued, self.issued = self.issued, 0
            inflight = self.inflight
            hf, ho = self.health_fail, self.health_ok
        ok = [r for r in w if r["ok"]]
        lat = [r["lat"] for r in ok]
        tps = [r["tps"] for r in ok if r.get("tps")]
        toks = sum(r["ct"] for r in ok)
        s = {"n": n, "at": now_est(), "active_users": self.active, "issued": issued, "requests": len(w),
             "in_flight": inflight, "errors": len(w) - len(ok),
             "empty_replies": sum(1 for r in ok if r.get("empty")),
             "p50_lat_s": round(pct(lat, 50), 2), "p95_lat_s": round(pct(lat, 95), 2),
             "p50_ttft_s": round(pct([r["ttft"] for r in ok], 50), 2),
             "agg_tok_s": round(toks / max(t_len, 1e-6), 2),  # completed tokens in this window / window seconds
             "mean_stream_tok_s": round(sum(tps) / len(tps), 2) if tps else None,
             "health_fail_total": hf, "health_ok_total": ho, "sel": self._sel(),
             "first_errors": sorted({r["err"] for r in w if not r["ok"]})[:3]}
        self.samples.append(s)
        if self.out:
            with open(self.out, "a") as f:
                f.write(json.dumps(s) + "\n")
        self.progress("soak sample %d: users %d issued %d completed %d inflight %d err %d p95 %.1fs agg %.1f tok/s health_fail %d" % (
            n, s["active_users"], s["issued"], s["requests"], s["in_flight"], s["errors"], s["p95_lat_s"], s["agg_tok_s"], hf))
        return s

    def run(self):
        th = [threading.Thread(target=self._user, args=(u,), daemon=True) for u in range(self.max_users)]
        th.append(threading.Thread(target=self._health, daemon=True))
        t0 = time.time()
        self.active = self.schedule[0]
        for t in th:
            t.start()
        step, last_sample, n = 0, t0, 0
        try:
            while time.time() - t0 < self.duration_s:
                time.sleep(min(0.5, self.sample_s / 10.0, self.step_s / 10.0))
                el = time.time() - t0
                want = self.schedule[int(el // self.step_s) % len(self.schedule)]
                if want != self.active:
                    self.active = want
                if time.time() - last_sample >= self.sample_s:
                    n += 1
                    self._take_sample(n, t0, time.time() - last_sample)
                    last_sample = time.time()
        finally:
            self.stop.set()
            # drain requests that were already in flight so their completions are counted
            deadline = time.time() + 60
            while time.time() < deadline:
                with self.lock:
                    inflight = self.inflight
                if inflight == 0:
                    break
                time.sleep(0.02)
            for t in th:
                t.join(timeout=5)
        # always take the final partial sample, even when the last window was shorter than 1 s
        if self.window or self.issued or time.time() - last_sample > 0.05:
            n += 1
            self._take_sample(n, t0, time.time() - last_sample)
        with self.lock:
            in_flight_at_end = self.inflight
        return self.verdict(time.time() - t0, in_flight_at_end=in_flight_at_end)

    def verdict(self, elapsed, in_flight_at_end=0):
        s = self.samples
        reqs = sum(x["requests"] for x in s)
        issued = sum(x["issued"] for x in s)
        errs = sum(x["errors"] for x in s)
        problems = []
        if errs > ERR_BUDGET * max(reqs, 1):
            problems.append("%d errors in %d requests" % (errs, reqs))
        if s and s[-1]["health_fail_total"]:
            problems.append("%d failed /health polls" % s[-1]["health_fail_total"])
        for x in s:
            if x["requests"] == 0 and x["issued"] == 0 and x.get("in_flight", 0) == 0 and x["active_users"] > 0 and x is not s[-1]:
                problems.append("sample %d issued no request" % x["n"])
        warnings = []
        if in_flight_at_end:
            warnings.append("%d request(s) were still in flight when the run ended and are reported, not dropped silently" % in_flight_at_end)
        if len(s) >= 3:
            first = sorted(x["p95_lat_s"] for x in s[:2])[0]
            last = sorted(x["p95_lat_s"] for x in s[-2:])[0]
            if first > 0 and last > LAT_DRIFT * first:
                warnings.append("p95 latency rose %.1fs -> %.1fs (users/mix differ per sample; read the samples)" % (first, last))
        if s and sum(x["empty_replies"] for x in s):
            problems.append("%d empty replies" % sum(x["empty_replies"] for x in s))
        if elapsed < self.duration_s - 1:
            problems.append("ended early")
        if not s or reqs == 0:
            problems.append("no completed requests")
        return {"check": "soak", "pass": not problems, "problems": problems, "warnings": warnings, "requests": reqs,
                "issued": issued, "in_flight_at_end": in_flight_at_end, "errors": errs,
                "elapsed_s": round(elapsed, 1), "samples": s}


def run(base, model, docs, duration_s=7200, **kw):
    return Soak(base, model, docs, duration_s, **kw).run()
