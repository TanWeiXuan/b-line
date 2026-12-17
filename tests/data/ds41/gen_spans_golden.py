#!/usr/bin/env python3
"""c681: golden control-token spans of the DeepSeek-V4.1-Flash-1214 chat prompt (tests/test_chat_dsv41.cpp checks template_dsv41.cpp's spans against them).
The reference is the 1214 encoder (encoding/encoding.py, MIT): encode_messages returns a _Prompt whose special_spans are the only bytes tokenize_prompt turns into
control-token ids; everything between them is one literal run. Offsets here are UTF-8 BYTE offsets (the encoder counts characters).
    python3 -I gen_spans_golden.py /path/to/1214/encoding/encoding.py [/path/to/tokenizer.json] > chat_spans_golden_dsv41.json
With the tokenizer (needs the `tokenizers` package) every case also gets "ids": the ids tokenize_prompt gives (control tokens by their added-token ids, the literal runs between them
through the same tokenizer with its added tokens removed), so tests/test_ds41_bridge_e2e.cpp can compare the server's whole prompt ids with the reference's.
The cases are the ones of gen_chat_golden.py (same file, executed up to prompt_of), plus a three-way parallel-call round trip."""
import importlib.util, json, os, sys

spec = importlib.util.spec_from_file_location("dsv41_1214", sys.argv[1])
ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_chat_golden.py"), encoding="utf-8").read()
head = src[src.index("W = {"):src.index("def prompt_of")]
ns = {"json": json}
exec(head, ns)
CASES = list(ns["CASES"]); W = ns["W"]; T = ns["T"]; tc = ns["tc"]
CASES.append(("three parallel calls incl. a zero-argument one, three results", [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Weather in Paris and Rome and the time?"},
    {"role": "assistant", "content": "", "reasoning_content": "need three calls", "tool_calls": [
        tc("a", "get_weather", {"city": "Paris"}), tc("b", "get_weather", {"city": "Rome", "days": 3}), tc("c", "get_time", {})]},
    {"role": "tool", "tool_call_id": "a", "content": "sunny"}, {"role": "tool", "tool_call_id": "b", "content": "rainy"}, {"role": "tool", "tool_call_id": "c", "content": "12:00"}],
    [W], {}, None))

def prompt_of(messages, tools, kwargs, effort):
    thinking = "chat" if (kwargs.get("enable_thinking") is False or effort == "none") else "thinking"
    msgs = json.loads(json.dumps(messages))
    msgs = [dict(m, role="system") if m["role"] == "developer" else m for m in msgs]
    if tools:
        if msgs and msgs[0]["role"] == "system": msgs[0]["tools"] = tools
        else: msgs.insert(0, {"role": "system", "content": "", "tools": tools})
    return ds.encode_messages(msgs, thinking_mode=thinking, reasoning_effort=None if effort == "none" else effort)

plain = None; added = {}
if len(sys.argv) > 2:
    from tokenizers import Tokenizer
    doc = json.load(open(sys.argv[2], encoding="utf-8"))
    added = {a["content"]: a["id"] for a in doc["added_tokens"]}
    doc["added_tokens"] = []
    plain = Tokenizer.from_str(json.dumps(doc))
def ids_of(text, spans):  # encoding.tokenize_prompt, reimplemented over the `tokenizers` package
    ids, cur = [], 0
    for st, en in spans:
        if st > cur: ids += plain.encode(text[cur:st], add_special_tokens=False).ids
        ids.append(added[text[st:en]]); cur = en
    if cur < len(text): ids += plain.encode(text[cur:], add_special_tokens=False).ids
    return ids

out = {"source": "1214 encoding.py encode_messages special_spans (DeepSeek, MIT); offsets are UTF-8 bytes", "cases": []}
for name, messages, tools, kwargs, effort in CASES:
    p = prompt_of(messages, tools, kwargs, effort)
    text = str(p)
    def b(i): return len(text[:i].encode("utf-8"))
    case = {"name": name, "messages": messages, "kwargs": kwargs, "prompt": text, "special_spans": [[b(s), b(e)] for s, e in p.special_spans]}
    if plain is not None: case["ids"] = ids_of(text, p.special_spans)
    if tools: case["tools"] = tools
    if effort is not None: case["reasoning_effort"] = effort
    out["cases"].append(case)
json.dump(out, sys.stdout, ensure_ascii=False, indent=0)
print()
