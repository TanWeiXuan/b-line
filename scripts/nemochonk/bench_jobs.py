"""Generate synthetic coding and retrieval jobs with mistral-common 1.13.1."""

import argparse
import random
import re
from pathlib import Path

from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("--long", action="store_true", help="Also include 8K and 32K lookup jobs")
parser.add_argument(
    "--mtp", action="store_true", help="Compare direct and MTP depths 1 to 3 with rollback checks"
)
args = parser.parse_args()
model = MistralTokenizer.from_file(str(args.model / "tekken.json"))
tok = model.instruct_tokenizer.tokenizer


def encode(s):
    return model.encode_chat_completion(
        ChatCompletionRequest(messages=[UserMessage(content=s)], reasoning_effort="low")
    ).tokens


def doc(n, seed):
    rng = random.Random(seed)
    files = [
        f"# modules/p{i}.py\ndef flag_{i}(x):\n    return (x + {rng.randrange(1, 999)}) % {rng.randrange(8, 191)}\n\n"
        for i in range(n // 15 + 20)
    ]
    files.insert(n // 135, "# modules/key.py\nSERVICE_KEY = 'LARK-8325'\n\n")
    body = encode("Read these Python files.\n" + "".join(files))
    end = encode(
        "\nWhat is SERVICE_KEY in modules/key.py? Start your answer with its exact value. Then give a Python test suite for the first ten functions in order, with two test cases for each, including edge cases. Write the complete tests."
    )
    end = end[end.index(3) + 1 :]
    assert 3 in body and body[-1] == 4 and end[-1] == 4
    return body[: n - len(end)] + end


def job(n, seed, keys):
    rng = random.Random(seed)
    prefix = "Only extract the values requested at the end. This is a read-only lookup.\n"
    lines = [
        f'# services/group_{i}.py\nROUTE_ID = "{rng.choice(["MINT", "BLUE", "GOLD", "RED", "SAND", "DUNE", "SAGE"])}-{rng.randrange(1000, 9999)}"\nPORT = {rng.randrange(1000, 9999)}\n\n'
        for i in range(n // 20 + 100)
    ]
    suffix = (
        "\nReturn only the ROUTE_ID values from "
        + ", ".join("services/" + fn + ".py" for fn, key in keys)
        + ", in this order, separated by spaces. No explanation."
    )
    count = n // 32
    for _ in range(12):
        files = lines[:count]
        for (fn, key), depth in zip(keys, [0.12, 0.49, 0.85]):
            files[int(depth * count)] = (
                f'# services/{fn}.py\nROUTE_ID = "{key}"\nPORT = {rng.randrange(1000, 9999)}\n\n'
            )
        body = prefix + "".join(files) + "# End files"
        pad = n - len(encode(body + suffix))
        if 0 <= pad <= 55:
            break
        count += int(pad / 30) if abs(pad) >= 30 else -1
    assert 0 <= pad <= 55, pad
    text = body + " x" * pad + suffix
    seq = encode(text)
    assert len(seq) == n, (len(seq), n)
    decoded = tok.decode(seq, special_token_policy=SpecialTokenPolicy.KEEP)
    assert decoded.split("[INST]")[1].split("[/INST]")[0] == text
    pattern = r'# services/(\w+)\.py\nROUTE_ID = "([A-Z]+-\d{4})"\nPORT = \d+\n\n'
    parsed = re.findall(pattern, decoded)
    assert len(parsed) == len(dict(parsed)) == count == decoded.count("ROUTE_ID =")
    positions = []
    for fn, key in keys:
        assert dict(parsed)[fn] == key and decoded.count(key) == 1
        positions.append(len(encode(text[: text.index(key)])) - 1)
    return seq, positions, count


def emit(name, n, cap, mode, ids, offset=0):
    if not args.mtp:
        print(name, n, cap, mode, *ids)
        return
    for j in range(4):
        depth = (offset + j) % 4
        print(f"{name}d{depth}", n, cap, mode, depth, *ids)


# Fixed warm-up token IDs for the synthetic read_file tool schema.
# fmt: off
warm = [
    1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557,
    1418, 3010, 10400, 1588, 1418, 8490, 1557, 1418, 9758, 1263, 4035, 1588, 1418, 27766, 1557,
    6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557, 6333, 8261, 1557, 6333, 4999, 1557,
    1418, 3711, 23665, 2424, 1418, 21036, 1557, 10003, 8261, 6230, 3500, 11686, 6, 36, 3745,
    69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 10611, 5325, 10400, 1517,
    2125, 8316, 5693, 1046, 3643, 43889, 1046, 4,
]
# fmt: on
emit("warm", 83, 5, 0, warm)
if args.mtp:
    print("rollback", 2046, 5, 4, 3, *doc(4096, 45)[:2046])
for i, n in enumerate([512, 512, 512, 4096]):
    emit(f"run{i}", n, 128 if i == 3 else 64, 1, doc(n, 42 + i), i)

if args.long:
    for i, (n, keys) in enumerate(
        [
            (7680, [["billing", "COBALT-6174"], ["catalog", "IRIS-8042"], ["dispatch", "MOSS-3179"]]),
            (32256, [["receipts", "WEST-7251"], ["webhook", "FERN-2390"], ["clients", "BEAM-6835"]]),
        ]
    ):
        seq, _, _ = job(n, 58 + i, keys)
        emit(f"lookup{n}", n, 512, int(n == 32256), seq, i)
