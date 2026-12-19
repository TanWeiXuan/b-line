"""Check NemoChonk server cache defaults through the host-only planner."""

import json
import os
import subprocess
import unittest


@unittest.skipUnless(os.getenv("XEN_NEMO_TEST_SERVER") and os.getenv("XEN_NEMO_TEST_MODEL"),
                     "set XEN_NEMO_TEST_SERVER and XEN_NEMO_TEST_MODEL")
class PrefixPlanTest(unittest.TestCase):
    def plan(self, *flags, chunk=128, **settings):
        cmd = [
            os.environ["XEN_NEMO_TEST_SERVER"], "--plan",
            "--model", os.environ["XEN_NEMO_TEST_MODEL"],
            "--slots", "1", "--context", "32768", "--kv", "int8-v4",
            "--drafter", "0", "--graphs", "0", "--lookup", "0",
            "--prefill-chunk", str(chunk), *flags,
        ]
        env = dict(os.environ, **settings)
        result = json.loads(subprocess.check_output(cmd, text=True, timeout=60, env=env))
        self.assertEqual(result["arch"], "nemochonk")
        return result

    def check_cache(self, *extra, chunk=128):
        def plan(*flags):
            return self.plan(*extra, *flags, chunk=chunk)["prefix_gib"]

        default = plan()
        self.assertGreater(default, 0)
        self.assertEqual(default, plan("--prefix-cache", "1", "--prefix-cache-gib", "1"))
        self.assertEqual(plan("--prefix-cache", "0"), 0)

    def test_pipelined(self):
        self.check_cache(chunk=1024)
        self.check_cache(chunk=4096)

    def test_staging_buffers(self):
        def wide(stage):
            return self.plan(chunk=4096, XEN_NEMO_BATCH="1024", XEN_NEMO_STAGE=stage,
                             XEN_NEMO_HOT_MAP="")

        control, staged = wide("0"), wide("1")
        factor = int(control["hot_experts"] < control["experts_total"])
        # Two slabs per device, two devices. The device scratch column
        # reports one card and includes hidden and projected rows as well.
        self.assertAlmostEqual(staged["pinned_gib"] - control["pinned_gib"], factor * 0.199, delta=0.002)
        self.assertAlmostEqual(staged["scratch_gib"] - control["scratch_gib"], factor * 0.145, delta=0.002)

    def test_direct(self):
        self.check_cache()

    @unittest.skipUnless(os.getenv("XEN_NEMO_TEST_MTP"), "set XEN_NEMO_TEST_MTP")
    def test_mtp(self):
        self.check_cache("--mtp", os.environ["XEN_NEMO_TEST_MTP"], "--mtp-depth", "3")
