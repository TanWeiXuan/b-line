"""tools/ds41/tensor_manifest.json (what a FULL conversion writes, made from the real src-1017 safetensors headers) against SPEC 1.1 / 2: the layer-type
differences of layers 2-39 and the three MTP layers, tensor by tensor (names, converted dtypes, shapes), expert counts and the expert template. Pure json,
no data read. When the real headers are on this machine the manifest is also regenerated and compared byte for byte."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "tools", "ds41"), os.path.join(ROOT, "tools", "ds41", "tests"), HERE]
import convert as cv  # noqa: E402

MANIFEST = os.path.join(ROOT, "tools", "ds41", "tensor_manifest.json")
REAL_SRC = os.path.expanduser("~/models-deepseek/src-1017")

# SPEC 1.1 (independent of the C++ role table)
KV_OWNERS = {2, 8, 14, 20}
GATED = {2, 8, 14}                       # ratio 2 compressors have wgate; ratio 1 (layer 20) has none
INDEX_SOURCES = {2, 8, 14, 20, 24, 28, 32, 36}
KEY_OWNERS = {2, 8, 14, 20}
D, HD, QL, IH, ID = 5120, 512, 1280, 32, 128

BASE22 = {
    "attn_norm.weight": ("BF16", [D]), "ffn_norm.weight": ("BF16", [D]),
    "attn.wq_a.weight": ("BF16", [QL, D]), "attn.q_norm.weight": ("BF16", [QL]), "attn.wq_b.weight": ("BF16", [64 * HD, QL]),
    "attn.wkv.weight": ("BF16", [HD, D]), "attn.kv_norm.weight": ("BF16", [HD]),
    "attn.wo_a.weight": ("BF16", [8192, 4096]), "attn.wo_b.weight": ("BF16", [D, 8192]), "attn.attn_sink": ("F32", [64]),
    "ffn.gate.weight": ("BF16", None), "ffn.gate.bias": ("F32", None), "ffn.gate.bias_vl": ("F32", None),
    "ffn.shared_experts.w1.weight": ("BF16", [2304, D]), "ffn.shared_experts.w2.weight": ("BF16", [D, 2304]), "ffn.shared_experts.w3.weight": ("BF16", [2304, D]),
    "hc_attn_fn": ("F32", [24, 4 * D]), "hc_attn_base": ("F32", [24]), "hc_attn_scale": ("F32", [3]),
    "hc_ffn_fn": ("F32", [24, 4 * D]), "hc_ffn_base": ("F32", [24]), "hc_ffn_scale": ("F32", [3]),
}


def expected_trunk(prefix, layer, n_exp):
    e = {}
    for k, (dt, sh) in BASE22.items():
        if k == "ffn.gate.weight":
            sh = [n_exp, D]
        elif k.startswith("ffn.gate.bias"):
            sh = [n_exp]
        e[prefix + k] = (dt, sh)
    if layer in KV_OWNERS:
        e[prefix + "attn.compressor.wkv.weight"] = ("BF16", [HD, D])
        e[prefix + "attn.compressor.norm.weight"] = ("BF16", [HD])
        if layer in GATED:
            e[prefix + "attn.compressor.wgate.weight"] = ("BF16", [HD, D])
    if layer in INDEX_SOURCES:
        e[prefix + "attn.indexer.wq_b.weight"] = ("BF16", [IH * ID, QL])
        e[prefix + "attn.indexer.weights_proj.weight"] = ("BF16", [IH, D])
        if layer in KEY_OWNERS:
            e[prefix + "attn.indexer.wk.weight"] = ("BF16", [ID, HD])
            e[prefix + "attn.indexer.k_norm.weight"] = ("BF16", [ID])
    return e


def table(man, fn):
    return {t["name"]: (t["dtype"], t["shape"]) for t in man["files"][fn]["tensors"]}


class Manifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(MANIFEST) as f:
            cls.man = json.load(f)

    def test_file_set(self):
        files = set(self.man["files"])
        want = {f"{k}-L{L:02d}.safetensors" for k in ("trunk", "experts") for L in range(40)} | {f"{k}-mtp{i}.safetensors" for k in ("trunk", "experts") for i in range(3)}
        want |= {"top.safetensors", "engram-small.safetensors"}
        self.assertEqual(files, want)

    def test_every_trunk_layer_matches_spec_roles(self):
        for L in range(40):
            self.assertEqual(table(self.man, f"trunk-L{L:02d}.safetensors"), expected_trunk(f"layers.{L}.", L, 384), f"layer {L}")

    def test_layers_20_plus_differences(self):
        # layer 20: ratio-1 compressor (wkv + norm, NO wgate), indexer with its own keys; 21-23 plain; 24/28/32/36 index-only (no wk / k_norm); the rest plain
        t20 = table(self.man, "trunk-L20.safetensors")
        self.assertIn("layers.20.attn.compressor.wkv.weight", t20)
        self.assertNotIn("layers.20.attn.compressor.wgate.weight", t20)
        self.assertEqual(t20["layers.20.attn.indexer.wk.weight"], ("BF16", [128, 512]))
        self.assertEqual(t20["layers.20.attn.indexer.wq_b.weight"], ("BF16", [4096, 1280]))
        for L in range(20, 40):
            t = table(self.man, f"trunk-L{L:02d}.safetensors")
            want_n = {20: 28, 24: 24, 28: 24, 32: 24, 36: 24}.get(L, 22)
            self.assertEqual(len(t), want_n, f"layer {L} tensor count")
            self.assertEqual(any(".indexer.wk." in n for n in t), L == 20, L)
            self.assertEqual(any(".compressor." in n for n in t), L == 20, L)
            self.assertEqual(any(".indexer.weights_proj" in n for n in t), L in INDEX_SOURCES, L)
            self.assertFalse(any(".engram." in n for n in t), L)

    def test_mtp_tensors(self):
        for i in range(3):
            fn = f"trunk-mtp{i}.safetensors"
            t = table(self.man, fn)
            exp = expected_trunk(f"mtp.{i}.", 40 + i, 128)
            if i == 0:
                exp["mtp.0.main_proj.weight"] = ("BF16", [D, 3 * D])
                exp["mtp.0.main_norm.weight"] = ("BF16", [D])
            if i == 2:
                exp["mtp.2.norm.weight"] = ("BF16", [D])
                exp["mtp.2.markov_head.embed.weight"] = ("BF16", [129280, 256])
                exp["mtp.2.markov_head.head.weight"] = ("BF16", [129280, 256])
                exp["mtp.2.confidence_head.proj.weight"] = ("BF16", [1, D + 256])
            self.assertEqual(t, exp, fn)
            # window-only layers: no compressor, no indexer
            self.assertFalse(any(".compressor." in n or ".indexer." in n for n in t))
            ex = self.man["files"][f"experts-mtp{i}.safetensors"]
            self.assertEqual(ex["experts"], 128)
            self.assertEqual(ex["name_prefix"], f"model.language_model.mtp.{i}")

    def test_expert_counts_and_template(self):
        for L in range(40):
            ex = self.man["files"][f"experts-L{L:02d}.safetensors"]
            self.assertEqual(ex["experts"], 384, L)
            self.assertEqual(ex["name_prefix"], f"model.language_model.layers.{L}")
        tpl = {p["suffix"]: (p["dtype"], p["shape"]) for p in self.man["expert_template"]["per_expert"]}
        self.assertEqual(len(tpl), 9)
        self.assertEqual(tpl["gate_proj.qweight"], ("I32", [640, 2304]))
        self.assertEqual(tpl["down_proj.qweight"], ("I32", [288, 5120]))
        self.assertEqual(tpl["down_proj.scales"], ("F16", [18, 5120]))

    def test_top_and_engram_small(self):
        top = table(self.man, "top.safetensors")
        self.assertEqual(top, {"embed.weight": ("BF16", [129280, D]), "norm.weight": ("BF16", [D]), "head.weight": ("BF16", [129280, D])})
        eg = table(self.man, "engram-small.safetensors")
        want = {}
        for L in (1, 14):
            want[f"layers.{L}.engram.wkv.weight"] = ("BF16", [25600, 6144])   # (hc+1) * D rows; (ngram-1) * heads * head_dim columns
            want[f"layers.{L}.engram.q_weight"] = ("F32", [4, D])
            want[f"layers.{L}.engram.k_weight"] = ("F32", [4, D])
        self.assertEqual(eg, want)

    @unittest.skipUnless(os.path.exists(f"{REAL_SRC}/model.safetensors.index.json"), "real src-1017 headers not on this machine")
    def test_regenerated_from_real_headers_is_identical(self):
        with tempfile.TemporaryDirectory() as d:
            fresh = cv.emit_tensor_manifest(cv.Src(REAL_SRC), d + "/m.json")
        self.assertEqual(fresh, self.man)


if __name__ == "__main__":
    unittest.main()
