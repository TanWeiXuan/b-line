"""Check 2: tool calling 20/20 through the OpenAI API, including parallel calls.

The server renders DeepSeek's DSML (<｜DSML｜tool_calls> / invoke / parameter blocks) and parses
the model output back into message.tool_calls. This check proves the whole loop over HTTP:
the model chooses the right tool, the arguments are valid JSON of the right types, parallel
calls come back as several tool_calls, results sent back (also out of order) are used, the
stream assembles to the same calls as the non-stream reply, tool_choice none gives text, and
no DSML markup leaks into content. Byte-split parser cases live in the host gate test_chat_dsv41.
Every case: (messages, tools, extra) -> check(result)->(ok, why). Multi-turn cases run the
fake tools below and loop (max 4 turns).
"""
import json
import re

from common import chat, with_thinking_off

T = lambda name, desc, props, req: {"type": "function", "function": {
    "name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}

TOOLS = {
    "get_weather": T("get_weather", "Current weather for a city.", {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    "add": T("add", "Add two integers.", {"a": {"type": "integer"}, "b": {"type": "integer"}}, ["a", "b"]),
    "multiply": T("multiply", "Multiply two numbers.", {"a": {"type": "number"}, "b": {"type": "number"}}, ["a", "b"]),
    "search_docs": T("search_docs", "Search documentation.", {
        "query": {"type": "string"}, "limit": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, ["query"]),
    "set_flag": T("set_flag", "Set a named boolean flag.", {"name": {"type": "string"}, "value": {"type": "boolean"}}, ["name", "value"]),
    "book_room": T("book_room", "Book a meeting room.", {
        "room": {"type": "string"}, "slot": {"type": "object", "properties": {
            "day": {"type": "string"}, "hour": {"type": "integer"}}, "required": ["day", "hour"]}}, ["room", "slot"]),
    "echo": T("echo", "Echo text back exactly.", {"text": {"type": "string"}}, ["text"]),
    "lookup_price": T("lookup_price", "Price of an item in dollars.", {"item": {"type": "string"}}, ["item"]),
}
PRICES = {"apple": 3, "pear": 5, "plum": 7}
WEATHER = {"Paris": 18, "Tokyo": 24, "Lima": 21, "Oslo": 5}


def run_tool(name, args):
    """Deterministic fake tools; returns the result string the harness sends back."""
    if name == "get_weather":
        return json.dumps({"city": args.get("city"), "temp": WEATHER.get(args.get("city"), 15), "unit": args.get("unit", "celsius")})
    if name == "add":
        return str(args["a"] + args["b"])
    if name == "multiply":
        return str(args["a"] * args["b"])
    if name == "lookup_price":
        return str(PRICES.get(str(args.get("item", "")).lower(), 1))
    if name == "echo":
        return str(args.get("text"))
    if name == "search_docs":
        return json.dumps(["doc-%s-1" % args.get("query"), "doc-%s-2" % args.get("query")])
    return "ok"


def pick(*names):
    return [TOOLS[n] for n in names]


def _args(tc):
    try:
        v = json.loads(tc["arguments"] or "{}")
        return v if isinstance(v, dict) else None
    except ValueError:
        return None


def _names(r):
    return [tc["name"] for tc in r["tool_calls"]]


def _no_leak(r):
    return "DSML" not in r["content"] and "tool_calls" not in r["content"] and "<invoke" not in r["content"]


def _single(r, name, check_args=None):
    if len(r["tool_calls"]) != 1:
        return False, "wanted 1 call, got %s" % _names(r)
    tc = r["tool_calls"][0]
    a = _args(tc)
    if tc["name"] != name:
        return False, "wrong tool %s" % tc["name"]
    if a is None:
        return False, "arguments not a JSON object: %r" % tc["arguments"][:80]
    if check_args:
        ok, why = check_args(a)
        if not ok:
            return False, why
    if not _no_leak(r):
        return False, "markup leaked into content"
    return True, "ok"


def _multi(r, want):
    """want = list of (name, predicate on args); order free."""
    if len(r["tool_calls"]) != len(want):
        return False, "wanted %d calls, got %s" % (len(want), _names(r))
    left = list(r["tool_calls"])
    for name, pred in want:
        hit = None
        for tc in left:
            a = _args(tc)
            if tc["name"] == name and a is not None and (pred is None or pred(a)):
                hit = tc
                break
        if hit is None:
            return False, "no call matched %s" % name
        left.remove(hit)
    ids = [tc["id"] for tc in r["tool_calls"]]
    if len(set(ids)) != len(ids) or not all(ids):
        return False, "tool_call ids missing or repeated: %s" % ids
    if not _no_leak(r):
        return False, "markup leaked into content"
    return True, "ok"


U = lambda s: [{"role": "user", "content": s}]


def _loop_final(messages, tools, base, model, extra, want_in_final, max_turns=4, log=None):
    """Run the agent loop with fake tools; pass when the final text holds every want string."""
    msgs = list(messages)
    calls_made = []
    for _ in range(max_turns):
        r = chat(base, model, msgs, tools=tools, **extra)
        if not r["tool_calls"]:
            ok = all(_has_value(r["content"], w) for w in want_in_final)
            return ok, ("ok" if ok else "final answer %r lacks %s" % (r["content"][:100], want_in_final)), calls_made
        msgs.append({"role": "assistant", "content": r["content"] or None, "tool_calls": [
            {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
            for tc in r["tool_calls"]]})
        for tc in r["tool_calls"]:
            a = _args(tc)
            if a is None:
                return False, "bad args in loop: %r" % tc["arguments"][:60], calls_made
            calls_made.append(tc["name"])
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": run_tool(tc["name"], a)})
    return False, "no final answer in %d turns" % max_turns, calls_made


def _has_value(text, want):
    """Whole-number match for digit answers (so '150' does not satisfy '15'), substring otherwise."""
    if want.isdigit():
        return re.search(r"(?<!\d)" + re.escape(want) + r"(?!\d)", text) is not None
    return want.lower() in text.lower()


# Each case is a function(base, model, extra) -> (ok, why). Names are the report labels.
def _simple(msgs, tools, name, cargs=None, **kw):
    def f(base, model, extra):
        return _single(chat(base, model, msgs, tools=tools, **dict(extra, **kw)), name, cargs)
    return f


def _case_parallel(msgs, tools, want):
    def f(base, model, extra):
        return _multi(chat(base, model, msgs, tools=tools, **extra), want)
    return f


def case_no_tool(base, model, extra):
    r = chat(base, model, U("What is the capital of France? Answer in one word."), tools=pick("add", "get_weather"), **extra)
    if r["tool_calls"]:
        return False, "called a tool when none was needed: %s" % _names(r)
    return ("paris" in r["content"].lower() and _no_leak(r)), "text answer %r" % r["content"][:60]


def case_choice_none(base, model, extra):
    r = chat(base, model, U("What is 12 plus 30? Use the add tool if you can."), tools=pick("add"), tool_choice="none", **extra)
    if r["tool_calls"]:
        return False, "tool_choice none still returned a call"
    if not r["content"].strip():
        return False, "empty reply (the issue #10 failure)"
    return (_no_leak(r)), "text reply, no markup"


def case_required(base, model, extra):
    r = chat(base, model, U("Hello there."), tools=pick("echo"), tool_choice="required", **extra)
    return (len(r["tool_calls"]) >= 1 and r["tool_calls"][0]["name"] == "echo"), "required -> %s" % _names(r)


def case_named(base, model, extra):
    r = chat(base, model, U("Tell me about Paris."), tools=pick("get_weather", "search_docs", "echo"),
             tool_choice={"type": "function", "function": {"name": "search_docs"}}, **extra)
    return _single(r, "search_docs")


def case_required_named(base, model, extra):
    ok, why = case_required(base, model, extra)
    if not ok:
        return False, "required: " + why
    return case_named(base, model, extra)


def case_stream_equal(base, model, extra):
    msgs, tools = U("Get the weather in Tokyo and in Lima, in celsius."), pick("get_weather")
    a = chat(base, model, msgs, tools=tools, **extra)
    b = chat(base, model, msgs, tools=tools, stream=True, **extra)
    key = lambda r: sorted((tc["name"], json.dumps(_args(tc), sort_keys=True)) for tc in r["tool_calls"])
    if not a["tool_calls"] or len(a["tool_calls"]) != len(b["tool_calls"]):
        return False, "stream %s vs plain %s calls" % (len(b["tool_calls"]), len(a["tool_calls"]))
    if any(_args(tc) is None for tc in b["tool_calls"]):
        return False, "stream arguments not valid JSON"
    return key(a) == key(b), "stream and plain calls %s" % ("equal" if key(a) == key(b) else "differ")


def case_loop_weather(base, model, extra):
    ok, why, calls = _loop_final(U("What is the weather in Paris? Use the tool, then tell me the temperature."),
                                 pick("get_weather"), base, model, extra, ["18"])
    return ok, why


def case_loop_two_step(base, model, extra):
    ok, why, calls = _loop_final(U("Look up the price of an apple, then multiply that price by 4 using the multiply tool. Give the result."),
                                 pick("lookup_price", "multiply"), base, model, extra, ["12"], max_turns=5)
    return ok and calls[:1] == ["lookup_price"] and "multiply" in calls, why


def case_parallel_loop(base, model, extra):
    ok, why, calls = _loop_final(U("Find the prices of apple, pear and plum with the tool, then tell me the total."),
                                 pick("lookup_price"), base, model, extra, ["15"], max_turns=5)
    return ok, why


def case_out_of_order(base, model, extra):
    """Parallel calls answered in reverse order with correct ids; the model must pair them right."""
    tools = pick("get_weather")
    msgs = U("Compare the weather in Oslo and Tokyo: which is warmer? Use the tool for both cities.")
    r = chat(base, model, msgs, tools=tools, **extra)
    if len(r["tool_calls"]) != 2:
        return False, "wanted 2 parallel calls, got %s" % _names(r)
    msgs = msgs + [{"role": "assistant", "content": None, "tool_calls": [
        {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in r["tool_calls"]]}]
    for tc in reversed(r["tool_calls"]):
        msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": run_tool(tc["name"], _args(tc) or {})})
    r2 = chat(base, model, msgs, tools=tools, **extra)
    if r2["tool_calls"]:
        return False, "called tools after results: %s" % _names(r2)
    ok, why = _out_of_order_ok(r2["content"])
    return ok, ("final %r (%s)" % (r2["content"][:80], why) if not ok else "ok")


def _out_of_order_ok(text):
    """The final answer must pair Tokyo with 24 and Oslo with 5 and say Tokyo is warmer."""
    low = (text or "").lower()
    if re.search(r"\boslo\b[^.;,\n]{0,60}\b(?:warmer|hotter)\b", low):
        return False, "says Oslo is warmer"
    if not (re.search(r"\btokyo\b[^.;,\n]{0,80}\b(?:warmer|hotter)\b", low)
            or re.search(r"\b(?:warmer|hotter)\b[^.;,\n]{0,60}\btokyo\b", low)):
        return False, "does not say Tokyo is warmer"
    if not (re.search(r"(?<!\d)24(?!\d)", low) and re.search(r"(?<!\d)5(?!\d)", low)):
        return False, "missing 24 and/or 5"
    parts = re.split(r"\b(?:than|vs\.?|versus|compared to|while|whereas)\b|[;,.]", low)
    seen = set()
    for part in parts:
        toks = re.findall(r"(?<!\d)(?:tokyo|oslo|24|5)(?!\d)", part)
        cities = [t for t in toks if t in ("tokyo", "oslo")]
        nums = [t for t in toks if t in ("24", "5")]
        if not cities and not nums:
            continue
        if len(set(cities)) == 1:
            city = cities[0]
            exp = "24" if city == "tokyo" else "5"
            if any(n != exp for n in nums):
                return False, "wrong temperature paired with %s" % city
            if nums:
                seen.add((city, exp))
        elif len(set(cities)) == 2:
            adj = set(zip(toks, toks[1:]))
            if ("tokyo", "24") not in adj and ("24", "tokyo") not in adj:
                return False, "Tokyo is not paired with 24"
            if ("oslo", "5") not in adj and ("5", "oslo") not in adj:
                return False, "Oslo is not paired with 5"
            seen.update({("tokyo", "24"), ("oslo", "5")})
    if not {("tokyo", "24"), ("oslo", "5")} <= seen:
        return False, "could not find Tokyo=24 and Oslo=5"
    return True, "paired correctly"


def case_special_chars(base, model, extra):
    txt = 'He said "hi" \\ then <b>left</b> & café 日本語'
    r = chat(base, model, U("Call the echo tool with exactly this text and nothing else: " + txt), tools=pick("echo"), **extra)
    return _single(r, "echo", lambda a: (a.get("text") == txt, "text altered: %r" % a.get("text")))


def case_long_arg(base, model, extra):
    txt = " ".join("word%d" % i for i in range(300))
    r = chat(base, model, U("Call echo with exactly this text:\n" + txt), tools=pick("echo"), max_tokens=2048, **extra)
    return _single(r, "echo", lambda a: (a.get("text", "").split() == txt.split(), "long text altered or cut"))


def case_special_long(base, model, extra):
    ok, why = case_special_chars(base, model, extra)
    if not ok:
        return False, "special: " + why
    return case_long_arg(base, model, extra)


def case_think_call(base, model, extra):
    """Thinking on: a call written inside the reasoning must still come back as a call."""
    e = {k: v for k, v in extra.items() if k not in ("chat_template_kwargs", "enable_thinking", "thinking")}
    ck = dict(extra.get("chat_template_kwargs") or {})
    ck.update({"thinking_mode": "thinking", "enable_thinking": True})
    e["chat_template_kwargs"] = ck
    e["enable_thinking"] = True
    r = chat(base, model, U("Use the add tool to add 123 and 456."), tools=pick("add"), **e)
    ok, why = _single(r, "add", lambda a: (a.get("a") == 123 and a.get("b") == 456, "args %s" % a))
    if not ok:
        return False, why
    reason = (r.get("reasoning") or "").lower()
    if not reason.strip():
        return False, "no reasoning_content: the call was not produced inside thinking"
    if not all(w in reason for w in ("add", "123", "456")):
        return False, "reasoning does not mention add/123/456: %r" % r.get("reasoning", "")[:80]
    return True, "ok"


CASES = [
    ("single-string-arg", _simple(U("What is the weather in Paris?"), pick("get_weather"), "get_weather",
                                  lambda a: (a.get("city") == "Paris", "city %r" % a.get("city")))),
    ("integer-args", _simple(U("Add 417 and 586 with the tool."), pick("add"), "add",
                             lambda a: (a.get("a") == 417 and a.get("b") == 586 and isinstance(a["a"], int), "args %s" % a))),
    ("enum-arg", _simple(U("Weather in Tokyo in fahrenheit please."), pick("get_weather"), "get_weather",
                         lambda a: (a.get("unit") == "fahrenheit" and a.get("city") == "Tokyo", "args %s" % a))),
    ("boolean-arg", _simple(U("Turn the flag 'dark_mode' off."), pick("set_flag"), "set_flag",
                            lambda a: (a.get("value") is False and a.get("name") == "dark_mode", "args %s" % a))),
    ("array-arg", _simple(U("Search the docs for 'kv cache' with tags 'perf' and 'gpu', limit 5."), pick("search_docs"), "search_docs",
                          lambda a: (a.get("limit") == 5 and sorted(a.get("tags", [])) == ["gpu", "perf"], "args %s" % a))),
    ("nested-object-arg", _simple(U("Book room Aurora on Tuesday at hour 14."), pick("book_room"), "book_room",
                                  lambda a: (a.get("room") == "Aurora" and isinstance(a.get("slot"), dict) and a["slot"].get("hour") == 14
                                             and str(a["slot"].get("day")).lower() == "tuesday", "args %s" % a))),
    ("pick-from-8-tools", _simple(U("What does an apple cost?"), list(TOOLS.values()), "lookup_price",
                                  lambda a: (str(a.get("item")).lower() == "apple", "args %s" % a))),
    ("no-tool-needed", case_no_tool),
    ("parallel-2-same-tool", _case_parallel(U("What is the weather in Paris and in Oslo? Call the tool for both at once."), pick("get_weather"),
                                            [("get_weather", lambda a: a.get("city") == "Paris"), ("get_weather", lambda a: a.get("city") == "Oslo")])),
    ("parallel-3-calls", _case_parallel(U("Prices of apple, pear and plum, all three at once."), pick("lookup_price"),
                                        [("lookup_price", lambda a, i=i: str(a.get("item")).lower() == i) for i in ("apple", "pear", "plum")])),
    ("parallel-2-different-tools", _case_parallel(U("At the same time: add 7 and 8, and get the weather in Lima."), pick("add", "get_weather"),
                                                  [("add", lambda a: {a.get("a"), a.get("b")} == {7, 8}), ("get_weather", lambda a: a.get("city") == "Lima")])),
    ("loop-single", case_loop_weather),
    ("loop-two-step-dependent", case_loop_two_step),
    ("loop-parallel-then-total", case_parallel_loop),
    ("out-of-order-results", case_out_of_order),
    ("tool-choice-none", case_choice_none),
    ("tool-choice-required", case_required),
    ("tool-choice-named", case_named),
    ("stream-equals-plain", case_stream_equal),
    ("special-chars", case_special_chars),
    ("long-arg", case_long_arg),
]
# call inside thinking is its own line in the report (22 distinct cases)
CASES.append(("call-inside-thinking", case_think_call))


def run(base, model, extra=None, only=None, progress=print):
    extra = with_thinking_off(extra)
    rows = []
    for name, fn in CASES:
        if only and name not in only:
            continue
        try:
            ok, why = fn(base, model, extra)
        except Exception as exc:
            ok, why = False, "error: %s" % str(exc)[:160]
        rows.append({"case": name, "ok": bool(ok), "why": why})
        progress("tools %-32s %s  %s" % (name, "PASS" if ok else "FAIL", "" if ok else why))
    n_ok = sum(r["ok"] for r in rows)
    return {"check": "tools", "pass": n_ok == len(rows) == len(CASES) if not only else n_ok == len(rows),
            "passed": n_ok, "total": len(rows), "rows": rows}
