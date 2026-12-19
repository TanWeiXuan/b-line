#!/usr/bin/env python3
# Copyright 2026 nxtlvltech. Added for an unofficial Muse-Glimmer-1.5-30B / B-Line port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""tests/data/tokenizer_golden_muse.json: Muse-Glimmer-1.5-30B's tokenizer golden for tests/test_tokenizer.cpp.

Muse-Glimmer's tokenizer.json is a byte-level BPE with the GPT-4o / o200k word pattern (`\p{N}{1,3}`,
contractions, the ` ?[^\s\p{L}\p{N}]+[\r\n/]*` punctuation run), `ignore_merges: true`, 200,000 vocab
entries + 2,048 added special tokens (200000..202047), and a BOS post-processor (not part of encode()).
The texts are the Qwen3.8 golden corpus plus Muse/GPT-4o edge cases (digits in runs of 1-3, contractions,
punctuation before a newline or '/', spaces before a newline, marks, CJK, emoji, the Muse special tokens,
chat markup). Encoded by HF `tokenizers` over the checkpoint's tokenizer.json; dec = decode with every
token; dec_skip = decode(skip_special_tokens=True) (every added token here is special; B-Line has no
markup-kept specials for this model).

Usage: python3 -I gen_tokenizer_golden.py TOKENIZER_JSON [BASE_GOLDEN.json] > ../tokenizer_golden_muse.json
"""
import json
import random
import sys

import tokenizers

tok = tokenizers.Tokenizer.from_file(sys.argv[1])
raw = json.load(open(sys.argv[1], encoding="utf-8"))
special = {a["id"] for a in raw["added_tokens"] if a.get("special")}
base = json.load(open(sys.argv[2], encoding="utf-8")) if len(sys.argv) > 2 else {"cases": []}


def dec(ids):
    return tok.decode(ids, skip_special_tokens=False)


def dec_skip(ids):
    return tok.decode(ids, skip_special_tokens=True)


texts = [(c["name"], c["text"]) for c in base["cases"]]
texts += [
    ("muse-gpt4o-digits", "1 12 123 1234 12345 0123456789 3.14159 1,000,000"),
    ("muse-gpt4o-contractions", "don't I'll we're they've he'd she's it's DON'T I'LL WE'RE can't"),
    ("muse-gpt4o-punct", "Hello!!! ...// next\nline\n\n/ path/to/file.py — dash — ‘quotes’ “x”"),
    ("muse-gpt4o-spaces", "a  b   c\td\n e\n\n  f   \n g  "),
    ("muse-gpt4o-cased", "iPhone macOS eBay McDonald's NASA API HTTP/2 camelCase snake_case SCREAMING_CASE"),
    ("muse-gpt4o-unicode", "Ñandú café naïve résumé – é à Z̈ क्षत्रिय تُرْجَمَة 한국어 日本語 中文 🚀👩‍💻"),
    ("muse-gpt4o-marks", "e\u0301 a\u0300 n\u0303 o\u0308 x\u0301\u0302"),
    ("muse-specials", "<|begin_of_text|>Hello<|end_of_text|><|eot|><|eom|><|finetune_right_pad|>"),
    ("muse-reserved", "<|reserved_special_token_2|>x<|reserved_special_token_2047|>"),
    ("muse-chat", "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\\n\\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
    ("muse-long-word", "Pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism"),
    ("muse-code", "def f(x):\\n    return x*2 if x>0 else -x\n# comment: 42\n"),
    ("muse-json", "{\"a\": [1, 2, 3], \"b\": {\"c\": true, \"d\": null}}"),
    ("muse-empty-ws", " "),
    ("muse-tab-nl", "\t\n \t\n"),
]
cases = []
for name, text in texts:
    ids = tok.encode(text, add_special_tokens=False).ids
    cases.append({"name": name, "text": text, "ids": ids, "dec": dec(ids), "dec_skip": dec_skip(ids)})

rng = random.Random(15)
vocab = tok.get_vocab_size(with_added_tokens=True)
specials = sorted(special)
decode_cases = []
for i in range(300):
    n = rng.randint(1, 12)
    ids = [rng.choice(specials) if rng.random() < 0.25 else rng.randrange(0, 200000) for _ in range(n)]
    decode_cases.append({"ids": ids, "dec": dec(ids), "dec_skip": dec_skip(ids)})

meta = {"tokenizers": tokenizers.__version__, "model": "meta-models/Muse-Glimmer-1.5-30B-INT4 tokenizer.json",
        "vocab_size": vocab, "special_ids": sorted(special)[:24]}
json.dump({"meta": meta, "cases": cases, "decode_cases": decode_cases}, sys.stdout, ensure_ascii=False, indent=0)
print()
