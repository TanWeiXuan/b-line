#!/usr/bin/env python3
"""Write tests/data/nemo/tiny/tekken.json: a tiny Tekken-shaped tokenizer for the CI gate.

The real checkpoint's tekken.json is 33 MB (262144 ids); the unit test needs a tiny one with
the same structure: 1000 special tokens (so ids are 1000 + rank, like the model), the 256
single-byte tokens at ranks 0..255, and a handful of BPE merges. Run from the repo root:

    python3 tools/nemo-forward/gen_tiny_tekken.py
"""
import base64
import json

SPECIALS = ['<unk>', '<s>', '</s>', '[INST]', '[/INST]', '<pad>', '[IMG]']
MERGES = ['he', 'hel', 'hell', 'hello', 'th', 'the', ' t', ' th', ' the', '  ']


def main() -> None:
    special_tokens = []
    for i in range(1000):
        s = SPECIALS[i] if i < len(SPECIALS) else '<SPECIAL_%d>' % i
        special_tokens.append({'rank': i, 'token_str': s, 'is_control': True})
    vocab = []
    for b in range(256):
        vocab.append({'rank': b, 'token_bytes': base64.b64encode(bytes([b])).decode()})
    for i, m in enumerate(MERGES):
        vocab.append({'rank': 256 + i, 'token_bytes': base64.b64encode(m.encode()).decode()})
    doc = {
        'config': {'num_vocab_tokens': 1000 + len(vocab), 'version': 'v15-tiny'},
        'special_tokens': special_tokens,
        'vocab': vocab,
    }
    path = 'tests/data/nemo/tiny/tekken.json'
    with open(path, 'w') as f:
        json.dump(doc, f, separators=(',', ':'))
    print('wrote %s (%d specials + %d vocab = %d ids)' % (path, len(special_tokens), len(vocab), 1000 + len(vocab)))


if __name__ == '__main__':
    main()
