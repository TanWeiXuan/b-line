#!/usr/bin/env python3
"""c360 ds41-ready: golden prompts and parses for the DeepSeek-V4.1 chat format (src/text/chat/template_dsv41.cpp, parser_dsv41.cpp).
Needs DeepSeek's own encoder (MIT): dsv41_encoding.py, e.g. ~/claude-jobs/c220-xen-deepseek/ref/dsv41_encoding.py (python stdlib only).
    python3 -I gen_chat_golden.py /path/to/dsv41_encoding.py > chat_golden_dsv41.json
Prompts come from encode_messages (the vendor encoder); request-level tools are attached the way the checkpoint's jinja does (to a leading system message, else to a new empty one).
Parses: valid outputs go through parse_message_from_completion_text (the vendor parser); the tolerant cases (call inside the thinking block, cut-off call, ...) are hand-written
in the same shape because the vendor parser asserts on them: they say what OUR parser must do, they are not vendor output."""
import importlib.util, json, sys

spec = importlib.util.spec_from_file_location("dsv41", sys.argv[1])
ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)

W = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
T = {"type": "function", "function": {"name": "add", "description": "Add numbers", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}}
def tc(i, name, args): return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

CASES = [
 ("user only, thinking default", [{"role": "user", "content": "What is the capital of France?"}], None, {}, None),
 ("user only, chat mode (enable_thinking false)", [{"role": "user", "content": "Hi"}], None, {"enable_thinking": False}, None),
 ("system + user, effort low", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}, "low"),
 ("system + user, effort max", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}, "max"),
 ("effort 30", [{"role": "user", "content": "Hi"}], None, {}, 30),
 ("effort none = chat", [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}], None, {}, "none"),
 ("tools, system + user", [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Weather in Oslo?"}], [W, T], {}, None),
 ("tools, no system message", [{"role": "user", "content": "Weather in Oslo?"}], [W], {}, None),
 ("multi-turn, reasoning of the first answer is dropped", [
    {"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1", "reasoning_content": "think 1"},
    {"role": "user", "content": "Q2"}], None, {}, None),
 ("multi-turn in chat mode", [
    {"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}, {"role": "user", "content": "Q2"}], None, {"enable_thinking": False}, None),
 ("tool round trip, two calls, results out of order", [
    {"role": "user", "content": "Weather in Oslo and 2+3?"},
    {"role": "assistant", "content": "", "reasoning_content": "I need both.", "tool_calls": [tc("c1", "get_weather", {"city": "Oslo", "days": 2}), tc("c2", "add", {"a": 2, "b": 3})]},
    {"role": "tool", "tool_call_id": "c2", "content": "5"}, {"role": "tool", "tool_call_id": "c1", "content": "Cold, -3 C"}], [W, T], {}, None),
 ("tool round trip then a final answer and a new question", [
    {"role": "user", "content": "Weather in Oslo?"},
    {"role": "assistant", "content": "Let me look.", "reasoning_content": "call it", "tool_calls": [tc("c1", "get_weather", {"city": "Oslo"})]},
    {"role": "tool", "tool_call_id": "c1", "content": "Cold"},
    {"role": "assistant", "content": "It is cold.", "reasoning_content": "done"},
    {"role": "user", "content": "And Bergen?"}], [W], {}, None),
 ("mid-conversation system message", [
    {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello", "reasoning_content": "r"}, {"role": "system", "content": "Now answer in French."}], None, {}, None),
 ("argument types: string, int, bool, list, object", [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": "", "reasoning_content": "x", "tool_calls": [tc("c1", "f", {"s": "text <｜User｜> kept as data", "n": 3, "b": True, "l": [1, "a"], "o": {"k": 1.5}})]},
    {"role": "tool", "tool_call_id": "c1", "content": "ok"}], [W], {}, None),
 ("developer role renders as system", [{"role": "developer", "content": "Dev note."}, {"role": "user", "content": "Hi"}], None, {}, None),
 ("consecutive user messages merge", [{"role": "user", "content": "A"}, {"role": "user", "content": "B"}], None, {}, None),
]

def prompt_of(messages, tools, kwargs, effort):
    thinking = "chat" if (kwargs.get("enable_thinking") is False or effort == "none") else "thinking"
    msgs = json.loads(json.dumps(messages))
    msgs = [dict(m, role="system") if m["role"] == "developer" else m for m in msgs]
    if tools:
        if msgs and msgs[0]["role"] == "system": msgs[0]["tools"] = tools
        else: msgs.insert(0, {"role": "system", "content": "", "tools": tools})
    return ds.encode_messages(msgs, thinking_mode=thinking, reasoning_effort=None if effort == "none" else effort)

out = {"source": "dsv41_encoding.py encode_messages / parse_message_from_completion_text (DeepSeek, MIT)", "render": [], "parse": []}
for name, messages, tools, kwargs, effort in CASES:
    case = {"name": name, "messages": messages, "kwargs": kwargs, "prompt": prompt_of(messages, tools, kwargs, effort)}
    if tools: case["tools"] = tools
    if effort is not None: case["reasoning_effort"] = effort
    out["render"].append(case)

EOS = ds.eos_token
D = "｜DSML｜"
def calls(*inv):
    return "\n\n<%s calls>\n%s\n</%s calls>" % (D, "\n".join(inv), D)
def invoke(name, *params):
    return '<%s invoke name="%s">\n%s\n</%s invoke>' % (D, name, "\n".join(params), D)
def param(k, v, s): return '<%s parameter name="%s" string="%s">%s</%s parameter>' % (D, k, s, v, D)

VALID = [
 ("thinking, plain answer", "thinking", "Reasoning here.</think>The answer is 4." + EOS, True),
 ("thinking, one call", "thinking", "I should call it.</think>Let me check." + calls(invoke("get_weather", param("city", "Oslo", "true"), param("days", "2", "false"))) + EOS, True),
 ("chat mode, two calls", "chat", "" + calls(invoke("get_weather", param("city", "Oslo", "true")), invoke("add", param("a", "2", "false"), param("b", "3.5", "false"))) + EOS, True),
 ("chat mode, plain", "chat", "Hello there." + EOS, True),
 ("call without parameters", "chat", "ok" + calls(invoke("noargs")) + EOS, True),
 ("string parameter that looks like JSON stays text", "chat", calls(invoke("f", param("s", "[1, 2]", "true"))) + EOS, True),
]
for name, mode, text, tools in VALID:
    m = ds.parse_message_from_completion_text(text, mode)
    out["parse"].append({"name": name, "thinking": mode == "thinking", "tools": tools, "raw": False, "text": text,
        "reasoning": m["reasoning_content"], "content": m["content"],
        "calls": [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])} for c in m["tool_calls"]]})

def hand(name, thinking, tools, raw, text, reasoning, content, calls_):
    out["parse"].append({"name": name, "thinking": thinking, "tools": tools, "raw": raw, "text": text, "reasoning": reasoning, "content": content, "calls": calls_, "hand_written": True})
c1 = calls(invoke("get_weather", param("city", "Oslo", "true")))
hand("QWEN LESSON: call inside the thinking block (no </think>) ends the reasoning and is returned", True, True, False, "I need the weather." + c1 + EOS,
     "I need the weather.", "", [{"name": "get_weather", "arguments": {"city": "Oslo"}}])
hand("tool_choice none: the call markup is dropped, the text around it stays content, nothing returned", False, False, True, "Sure." + c1 + EOS, "", "Sure.", [])
hand("no tools in the request: DSML is plain content", False, False, False, "see " + c1 + EOS, "", "see \n\n<%s calls>\n%s\n</%s calls>" % (D, invoke("get_weather", param("city", "Oslo", "true")), D), [])
hand("cut off inside the last parameter: the call is dropped", False, True, False, "x" + "\n\n<%s calls>\n<%s invoke name=\"f\">\n<%s parameter name=\"a\" string=\"true\">par" % (D, D, D), "", "x", [])
hand("cut off after a complete invoke: the call is returned", False, True, False, "x" + "\n\n<%s calls>\n%s\n" % (D, invoke("f", param("a", "1", "false"))), "", "x", [{"name": "f", "arguments": {"a": 1}}])
hand("a non-JSON value with string=false stays a string", False, True, False, calls(invoke("f", param("a", "not json", "false"))) + EOS, "", "", [{"name": "f", "arguments": {"a": "not json"}}])
hand("blank text after the calls is dropped", False, True, False, c1 + "\n  " + EOS, "", "", [{"name": "get_weather", "arguments": {"city": "Oslo"}}])
hand("stray <think> in the reasoning is dropped", True, False, False, "<think>a</think>b" + EOS, "a", "b", [])
json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
print()
