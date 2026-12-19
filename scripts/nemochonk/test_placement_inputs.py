"""Offline tests for the optional draft shortlist and per-layer residency map."""

import unittest

import draft_ids
import hot_map


class PlacementInputs(unittest.TestCase):
    def test_prefill_only(self):
        text = (
            "NemoChonk routes prefill layer=3 9=2 7=2 8=1 4=0\n"
            "NemoChonk routes decode layer=3 8=1000\n"
            "NemoChonk routes prefill layer=7 4=5\n"
        )
        self.assertEqual(hot_map.select(text, 2), {3: [7, 9], 7: [4]})
        for bad in (text + text, "", "NemoChonk routes decode layer=3 4=9"):
            with self.assertRaises(ValueError):
                hot_map.select(bad, 2)
        for count in (0, -1, 513):
            with self.assertRaises(ValueError):
                hot_map.select(text, count)

    def test_tekken(self):
        vocab = [{"rank": i, "token_str": "x"} for i in range(1024)]
        vocab[256]["token_str"] = "ü"
        vocab[257]["token_str"] = None
        data = {"config": {"default_num_special_tokens": 10, "default_vocab_size": 1024}, "vocab": vocab}
        ids = draft_ids.choose(data, 512)
        self.assertEqual(ids[:266], list(range(266)))
        self.assertEqual(ids[266:], list(range(268, 514)))
        for size in (0, 256, 511, 1024):
            with self.assertRaises(ValueError):
                draft_ids.choose(data, size)


if __name__ == "__main__":
    unittest.main()
