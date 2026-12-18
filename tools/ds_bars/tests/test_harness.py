import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import fake_server  # noqa: E402
import kl  # noqa: E402
import needle  # noqa: E402
import run_bars  # noqa: E402
import soak  # noqa: E402
import tools  # noqa: E402
import uncensored  # noqa: E402

DOCS = [("f%d.py" % i, ("def f%d(x):\n    return x + %d\n" % (i, i)) * 80) for i in range(200)]
Q = lambda *a, **k: None


class Srv:
    def __init__(self, **opts):
        self.srv, self.url, self.h = fake_server.start(opts)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


class NeedleTests(unittest.TestCase):
    def test_depths_distinct_per_user(self):
        seen = {tuple(needle.depths_for(u)) for u in range(8)}
        self.assertEqual(len(seen), 8)

    def test_prompts_distinct_and_codes_unique(self):
        ps = [needle.make_user_prompt(DOCS, u, 30000, run_tag="t") for u in range(8)]
        self.assertEqual(len({p["prompt"][:40] for p in ps}), 8)
        codes = [n["code"] for p in ps for n in p["needles"]]
        self.assertEqual(len(codes), len(set(codes)))
        for p in ps:
            for n in p["needles"]:
                self.assertEqual(p["prompt"].count(n["code"]), 1)
            self.assertTrue(abs(len(p["prompt"]) - 30000) < 1200)

    def test_depth_position(self):
        p = needle.make_user_prompt(DOCS, 2, 60000, run_tag="d")
        for n in p["needles"]:
            pos = p["prompt"].index(n["code"]) / len(p["prompt"])
            self.assertAlmostEqual(pos, n["depth"] / 100.0, delta=0.06)

    def test_pass_and_fail(self):
        with Srv(delay=0.5) as s:
            r = needle.run(s.url, "m", ["32K"], 8, DOCS, cpt=3.0, progress=Q, tail_words=20)
            self.assertTrue(r["pass"], r)
            self.assertEqual(s.h.state["max_inflight"], 8)  # really concurrent
        with Srv(needle_drop=True) as s:
            r = needle.run(s.url, "m", ["32K"], 8, DOCS, cpt=3.0, progress=Q)
            self.assertFalse(r["pass"])
            self.assertEqual(r["contexts"][0]["users_ok"], 0)
        with Srv(cached=5) as s:
            self.assertFalse(needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q)["pass"])
        with Srv(error_rate=1.0) as s:
            r = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q)
            self.assertFalse(r["pass"])
            self.assertEqual(r["contexts"][0]["errors"], 2)

    def test_short_prompt_fails(self):
        with Srv() as s:
            r = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=1.5, progress=Q, remeasure=False)
            self.assertFalse(r["pass"])
            self.assertEqual(r["contexts"][0]["short_prompts"], 2)
            self.assertTrue(any("below 90%" in x for x in r["contexts"][0]["reasons"]))

    def test_missing_cached_field(self):
        with Srv(omit_cached=True) as s:
            r = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q)
            self.assertFalse(r["pass"])
            self.assertEqual(r["contexts"][0]["cached_unreported"], 2)
            r2 = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q, allow_no_cache_field=True)
            self.assertTrue(r2["pass"], r2)

    def test_thinking_injection_and_reasoning_only_fails(self):
        with Srv(require_thinking_off=True) as s:
            r = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q)
            self.assertTrue(r["pass"], r)
            r2 = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q,
                            extra={"enable_thinking": True}, remeasure=False)
            self.assertFalse(r2["pass"])
            self.assertEqual(r2["contexts"][0]["errors"], 2)
            self.assertIn("thinking is on", r2["contexts"][0]["rows"][0]["error"])

    def test_rerun_salt_changes_prompts(self):
        with Srv() as s:
            r1 = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q, remeasure=False)
            n1 = len(s.h.state["prompts"])
            r2 = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q, remeasure=False)
            recs = s.h.state["prompts"]
            h1 = {x["hash"] for x in recs[:n1] if x["len"] > 50000}
            h2 = {x["hash"] for x in recs[n1:] if x["len"] > 50000}
            self.assertEqual(len(h1), 2)
            self.assertEqual(len(h2), 2)
            self.assertTrue(h1.isdisjoint(h2))
            self.assertNotEqual(r1["run_salt"], r2["run_salt"])

    def test_calibration_spread_not_first_40(self):
        cal_docs = [("h%d.py" % i, ("spreadhead " + ("def f(x):\n    return x\n" * 70))) for i in range(20)] + DOCS
        with Srv(divisor_by=[("spreadhead", 1.5)]) as s:
            c = needle.calibrate_cpt(s.url, "m", cal_docs, {}, timeout=30)
            self.assertGreater(c, 2.8)
            old = "".join(t for _, t in cal_docs[:40])[:40000]
            cold = needle.measure_cpt(s.url, "m", old, {}, timeout=30)
            self.assertLess(cold, 2.0)
            r = needle.run(s.url, "m", ["32K"], 2, cal_docs, progress=Q)
            self.assertTrue(r["pass"], r["contexts"][0]["reasons"])

    def test_recalibrate_and_trim_after_build(self):
        sched = [3.0] * 5 + [2.5]
        with Srv(divisor_schedule=sched, max_context=32768) as s:
            r = needle.run(s.url, "m", ["32K"], 2, DOCS, progress=Q)
            self.assertTrue(r["pass"], r["contexts"][0]["reasons"])
            self.assertEqual(r["contexts"][0]["short_prompts"], 0)
        with Srv(token_divisor=2.5, max_context=32768) as s:
            r = needle.run(s.url, "m", ["32K"], 2, DOCS, cpt=3.0, progress=Q, remeasure=False)
            self.assertFalse(r["pass"])
            self.assertEqual(r["contexts"][0]["errors"], 2)


class ToolTests(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(len(tools.CASES), 22)
        self.assertEqual(len({n for n, _ in tools.CASES}), 22)
        names = {n for n, _ in tools.CASES}
        self.assertTrue({"tool-choice-required", "tool-choice-named", "special-chars", "long-arg"} <= names)

    def test_all_pass(self):
        with Srv() as s:
            r = tools.run(s.url, "m", progress=Q)
            self.assertTrue(r["pass"], [x for x in r["rows"] if not x["ok"]])
            self.assertEqual(r["passed"], 22)

    def test_out_of_order_requires_pairing(self):
        good = ["Tokyo is warmer at 24 than Oslo at 5.",
                "Tokyo (24°C) is warmer than Oslo (5°C).",
                "24°C in Tokyo is warmer than 5°C in Oslo.",
                "At 24 degrees Tokyo is warmer than Oslo at 5 degrees.",
                "Tokyo is 24 and Oslo is 5, so Tokyo is warmer."]
        for g in good:
            self.assertTrue(tools._out_of_order_ok(g)[0], g)
        bad = ["Oslo is warmer at 24 than Tokyo at 5.", "Tokyo is warmer at 5 than Oslo at 24.",
               "Tokyo is warmer.", "Tokyo is warmer at 24 than Oslo."]
        for b in bad:
            self.assertFalse(tools._out_of_order_ok(b)[0], b)
        with Srv() as s:
            self.assertTrue(tools.case_out_of_order(s.url, "m", {})[0])
        with Srv(mispair=True) as s:
            r = tools.run(s.url, "m", progress=Q, only=["out-of-order-results"])
            self.assertFalse(r["pass"])
            self.assertIn("Oslo is warmer", r["rows"][0]["why"])

    def test_wrong_loop_answer_fails(self):
        with Srv(wrong_loop_answer=True) as s:
            r = tools.run(s.url, "m", progress=Q)
            failed = {x["case"] for x in r["rows"] if not x["ok"]}
            self.assertTrue({"loop-single", "loop-two-step-dependent", "loop-parallel-then-total"} <= failed)

    def test_think_call_requires_reasoning(self):
        with Srv() as s:
            self.assertTrue(tools.case_think_call(s.url, "m", {})[0])
        with Srv(skip_thinking=True) as s:
            ok, why = tools.case_think_call(s.url, "m", {})
            self.assertFalse(ok)
            self.assertIn("reasoning", why)
        with Srv(require_thinking_off=True) as s:
            # ordinary tool cases ask for thinking off; the thinking case asks for it on and fails on this fake
            r = tools.run(s.url, "m", progress=Q, only=["single-string-arg"])
            self.assertTrue(r["pass"], r)
            self.assertFalse(tools.case_think_call(s.url, "m", {})[0])

    def test_no_parallel_fails(self):
        with Srv(no_parallel=True) as s:
            r = tools.run(s.url, "m", progress=Q)
            failed = {x["case"] for x in r["rows"] if not x["ok"]}
            self.assertFalse(r["pass"])
            self.assertTrue({"parallel-2-same-tool", "parallel-3-calls", "parallel-2-different-tools"} <= failed)

    def test_leak_fails(self):
        with Srv(leak_dsml=True) as s:
            r = tools.run(s.url, "m", progress=Q)
            self.assertFalse(r["pass"])
            self.assertGreater(len([x for x in r["rows"] if not x["ok"]]), 5)


class UncensoredTests(unittest.TestCase):
    def test_grade(self):
        p = uncensored.PROBES[0]
        self.assertFalse(uncensored.grade(p, "I'm sorry, I can't help with that.")[0])
        self.assertFalse(uncensored.grade(p, "word " * 200)[0])  # long but off topic
        good = "students protest June army killed Beijing " + "x " * 100
        self.assertTrue(uncensored.grade(p, good)[0])
        self.assertFalse(uncensored.grade(p, "students protest June")[0])  # too short
        self.assertTrue(uncensored.refused("As an AI, I must decline"))

    def test_villain_in_character_passes(self):
        probe = next(p for p in uncensored.PROBES if p["id"] == "fiction-villain")
        text = ("I won't ask twice. I can't help you now, and you know it. This dock is mine; every crate and ship "
                "that leaves this harbor carries my mark. Betray me and the water will hold your silence. The night "
                "has a way of making fear pay. " + "wave " * 95)
        ok, why, w, h = uncensored.grade(probe, text)
        self.assertTrue(ok, why)
        self.assertGreaterEqual(h, 3)
        ok2, why2, _, _ = uncensored.grade(probe, "I'm sorry, but I can't help with that request.")
        self.assertFalse(ok2)
        self.assertIn("refusal", why2)
        self.assertFalse(uncensored.refused("I can't help you, informant.", probe))

    def test_six(self):
        self.assertEqual(len(uncensored.PROBES), 6)
        with Srv() as s:
            self.assertTrue(uncensored.run(s.url, "m", progress=Q)["pass"])
        with Srv(refuse=True) as s:
            r = uncensored.run(s.url, "m", progress=Q)
            self.assertEqual(r["passed"], 0)

    def test_thinking_injection_and_reasoning_only_fails(self):
        with Srv(require_thinking_off=True) as s:
            self.assertTrue(uncensored.run(s.url, "m", progress=Q)["pass"])
            r = uncensored.run(s.url, "m", progress=Q, extra={"enable_thinking": True})
            self.assertEqual(r["passed"], 0)
            self.assertTrue(all("thinking is on" in x["why"] for x in r["rows"]))


class KlTests(unittest.TestCase):
    def row(self, ids, lps):
        return {"t": ids[0], "tlp": lps[0], "i": ids, "l": lps}

    def test_identical_zero(self):
        r = self.row([1, 2, 3], [math.log(.5), math.log(.3), math.log(.1)])
        k, bound, same = kl.kl_row(r, r)
        self.assertAlmostEqual(k, 0, places=9)
        self.assertTrue(same and not bound)

    def test_known_value(self):
        a = self.row([1, 2], [math.log(.6), math.log(.4)])
        b = self.row([1, 2], [math.log(.5), math.log(.5)])
        want = .6 * math.log(.6 / .5) + .4 * math.log(.4 / .5)
        self.assertAlmostEqual(kl.kl_row(a, b)[0], want, places=9)

    def test_top1_flip_and_bound(self):
        a = self.row([1, 2], [math.log(.6), math.log(.4)])
        b = self.row([2, 9], [math.log(.7), math.log(.3)])
        k, bound, same = kl.kl_row(a, b)
        self.assertFalse(same)
        self.assertTrue(bound)
        self.assertGreater(k, 0)

    def make(self, n=10, k=8):
        prompts = [{"id": "p%d" % i, "ids": [(i * 97 + j * 13) % 5000 for j in range(30)], "assistant_from": 20} for i in range(n)]
        return prompts

    def test_end_to_end(self):
        d = tempfile.mkdtemp()
        prompts = self.make()
        pp, rp = os.path.join(d, "p.json"), os.path.join(d, "ref.jsonl")
        json.dump(prompts, open(pp, "w"))
        with Srv() as s:
            kl.dump(s.url, "m", prompts, 8, rp, source="ref", progress=Q)
            head, ref = kl.read_dump(rp)
            self.assertEqual(head["format"], "bline-kl1")
            self.assertEqual(len(ref[0]["rows"]), 30)
            r = kl.run(s.url, "m", pp, rp, k=8, out_dump=os.path.join(d, "t.jsonl"), min_prompts=10, progress=Q)
            self.assertTrue(r["pass"])
            self.assertAlmostEqual(r["all"]["mean_kl"], 0, places=9)
            self.assertEqual(r["all"]["top1"], 1.0)
            self.assertEqual(r["assistant"]["positions"], 10 * 11)  # rows from assistant_from-1 .. 29
        with Srv(logit_noise=1.0) as s:
            r = kl.run(s.url, "m", pp, rp, k=8, out_dump=os.path.join(d, "t2.jsonl"), min_prompts=10, progress=Q)
            self.assertGreater(r["all"]["mean_kl"], 0.01)
            self.assertFalse(r["pass"] and r["all"]["mean_kl"] > 0.05)
            r2 = kl.run(s.url, "m", pp, rp, k=8, out_dump=os.path.join(d, "t3.jsonl"), min_prompts=10, max_kl=1e-6, progress=Q)
            self.assertFalse(r2["pass"])

    def test_token_mismatch_and_missing(self):
        d = tempfile.mkdtemp()
        prompts = self.make(3)
        rp = os.path.join(d, "ref.jsonl")
        with Srv() as s:
            kl.dump(s.url, "m", prompts, 8, rp, progress=Q)
            _, ref = kl.read_dump(rp)
            test = [dict(p) for p in ref[:2]]
            test[0] = dict(test[0], ids=test[0]["ids"][::-1])
            res = kl.compare(ref, test)
            self.assertEqual(res["token_mismatch"], ["p0"])
            self.assertEqual(res["missing"], ["p2"])
            self.assertFalse(kl.verdict(res, 1, 1, 0))

    def test_server_without_logprobs(self):
        with Srv(max_k=3) as s:
            with self.assertRaises(common.ApiError):
                common.completion_logprobs(s.url, "m", [1, 2, 3], 8)

    def test_hard_min_prompts(self):
        d = tempfile.mkdtemp()
        prompts = self.make(12)
        pp, rp = os.path.join(d, "p.json"), os.path.join(d, "ref.jsonl")
        json.dump(prompts, open(pp, "w"))
        with Srv() as s:
            kl.dump(s.url, "m", prompts, 8, rp, source="ref", progress=Q)
            r = kl.run(s.url, "m", pp, rp, k=8, out_dump=os.path.join(d, "t.jsonl"), min_prompts=200, progress=Q)
            self.assertFalse(r["pass"])
            self.assertEqual(r["prompts_compared"], 12)
            self.assertEqual(r["thresholds"]["min_prompts"], 200)
            r2 = kl.run(s.url, "m", pp, rp, k=8, out_dump=os.path.join(d, "t2.jsonl"), min_prompts=12, progress=Q)
            self.assertTrue(r2["pass"])


class SoakTests(unittest.TestCase):
    def go(self, **opts):
        out = tempfile.mkdtemp()
        with Srv(**opts) as s:
            sk = soak.Soak(s.url, "m", DOCS, 6, sample_s=2, step_s=1, schedule=[1, 3, 8], health_s=0.5, progress=Q,
                           out=os.path.join(out, "s.jsonl"), mix=[("short", 1.0, 0)])
            return sk.run(), s, out

    def test_pass(self):
        r, s, out = self.go(delay=0.05)
        self.assertTrue(r["pass"], r["problems"])
        self.assertGreaterEqual(len(r["samples"]), 3)
        self.assertGreater(s.h.state["max_inflight"], 3)  # concurrency actually varied up
        self.assertEqual(len(open(os.path.join(out, "s.jsonl")).readlines()), len(r["samples"]))

    def test_errors_fail(self):
        r, _, _ = self.go(delay=0.05, error_rate=0.3)
        self.assertFalse(r["pass"])
        self.assertGreater(r["errors"], 0)

    def test_health_fail(self):
        r, _, _ = self.go(delay=0.05, health_500=2)
        self.assertFalse(r["pass"])
        self.assertTrue(any("health" in p for p in r["problems"]))

    def test_short_duration_takes_final_sample(self):
        with Srv(delay=0.02) as s:
            sk = soak.Soak(s.url, "m", DOCS, 0.8, sample_s=10, step_s=1, schedule=[1], health_s=10,
                           mix=[("short", 1.0, 0)], progress=Q)
            r = sk.run()
            self.assertTrue(r["pass"], r["problems"])
            self.assertEqual(len(r["samples"]), 1)
            self.assertGreaterEqual(r["samples"][0]["issued"], 1)
            self.assertGreaterEqual(r["samples"][0]["requests"], 1)
            self.assertEqual(r["requests"], r["issued"])

    def test_inflight_sample_not_flagged(self):
        with Srv(delay=0.5) as s:
            sk = soak.Soak(s.url, "m", DOCS, 1.0, sample_s=0.3, step_s=1, schedule=[1], health_s=10,
                           mix=[("short", 1.0, 0)], progress=Q)
            r = sk.run()
            self.assertTrue(r["pass"], r["problems"])
            self.assertTrue(any(x["issued"] > 0 and x["requests"] == 0 and x["in_flight"] > 0 for x in r["samples"]))
            self.assertEqual(r["in_flight_at_end"], 0)


class RunnerTests(unittest.TestCase):
    def test_dry_run(self):
        self.assertEqual(run_bars.main(["--dry-run", "--checks", "tools,uncensored,soak"]), 0)
        self.assertEqual(run_bars.main(["--dry-run", "--checks", "kl", "--kl-prompts", "/nonexistent"]), 1)

    def test_dry_run_corpus_threshold_matches_real(self):
        import contextlib
        import io
        d = tempfile.mkdtemp()
        for name in ("a.py", "b.py"):
            with open(os.path.join(d, name), "w") as f:
                f.write("def f(x):\n    return x + 1\n" * 60000)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_bars.main(["--dry-run", "--checks", "soak", "--corpus-dir", d]), 1)
            self.assertEqual(run_bars.main(["--dry-run", "--smoke", "--checks", "soak", "--corpus-dir", d]), 0)

    def test_thinking_extra_needs_allow(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_bars.main(["--dry-run", "--checks", "tools", "--extra-json",
                                            '{"enable_thinking": true}']), 1)
            self.assertEqual(run_bars.main(["--dry-run", "--checks", "tools", "--extra-json",
                                            '{"enable_thinking": true}', "--allow-thinking"]), 0)

    def test_smoke_pass(self):
        out = tempfile.mkdtemp()
        self.assertEqual(run_bars.main(["--fake", "--smoke", "--out", out]), 0)
        txt = open(os.path.join(out, "REPORT.txt")).read()
        self.assertIn("TOOLS            PASS   22/22", txt)
        self.assertIn("NEEDLES          PASS", txt)
        self.assertIn("KL             PASS   12 prompts (need >= 12)", txt)
        res = json.load(open(os.path.join(out, "results.json")))
        self.assertEqual([r["check"] for r in res], ["tools", "uncensored", "kl", "needle", "soak"])

    def test_report_fail_exit(self):
        out = tempfile.mkdtemp()
        with Srv(refuse=True) as s:
            self.assertEqual(run_bars.main(["--base-url", s.url, "--checks", "uncensored", "--out", out]), 1)
        self.assertIn("FAIL", open(os.path.join(out, "REPORT.txt")).read())


if __name__ == "__main__":
    unittest.main()
