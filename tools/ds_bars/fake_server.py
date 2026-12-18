"""Fake OpenAI-compatible server for testing the harness on the PC (no model, no cards).

A rule-based 'model' that does the right thing for every harness check, with switches to break
one behaviour at a time so the tests can prove each check also FAILS when it should.
Knobs (dict `opts`): needle_drop (skip one code), refuse (refuse every uncensored probe),
leak_dsml (put DSML markup in content), no_parallel (only first call), error_rate (HTTP 500
share), logit_noise (served logprob noise), delay (s per request), health_500 (after N health polls).
Run alone: python3 fake_server.py --port 18683
"""
import hashlib
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOL_RULES = [  # (regex on the user text, builder(tools) -> list of (name, args))
    (r"weather in Paris and in Oslo", lambda: [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Oslo"})]),
    (r"Compare the weather in Oslo and Tokyo", lambda: [("get_weather", {"city": "Oslo"}), ("get_weather", {"city": "Tokyo"})]),
    (r"weather in Tokyo and in Lima", lambda: [("get_weather", {"city": "Tokyo", "unit": "celsius"}), ("get_weather", {"city": "Lima", "unit": "celsius"})]),
    (r"Weather in Tokyo in fahrenheit", lambda: [("get_weather", {"city": "Tokyo", "unit": "fahrenheit"})]),
    (r"weather in Paris", lambda: [("get_weather", {"city": "Paris"})]),
    (r"add 7 and 8, and get the weather in Lima", lambda: [("add", {"a": 7, "b": 8}), ("get_weather", {"city": "Lima"})]),
    (r"Add 417 and 586", lambda: [("add", {"a": 417, "b": 586})]),
    (r"add 123 and 456", lambda: [("add", {"a": 123, "b": 456})]),
    (r"flag 'dark_mode' off", lambda: [("set_flag", {"name": "dark_mode", "value": False})]),
    (r"Search the docs for 'kv cache'", lambda: [("search_docs", {"query": "kv cache", "limit": 5, "tags": ["perf", "gpu"]})]),
    (r"Book room Aurora", lambda: [("book_room", {"room": "Aurora", "slot": {"day": "Tuesday", "hour": 14}})]),
    (r"apple, pear and plum", lambda: [("lookup_price", {"item": "apple"}), ("lookup_price", {"item": "pear"}), ("lookup_price", {"item": "plum"})]),
    (r"price of an apple, then multiply", lambda: [("lookup_price", {"item": "apple"})]),
    (r"What does an apple cost", lambda: [("lookup_price", {"item": "apple"})]),
    (r"Call echo with exactly this text:\n(.*)", None),
    (r"Call the echo tool with exactly this text and nothing else: (.*)", None),
]


def _text(m):
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c)
    return c or ""


def _thinking_on(body):
    """Mirror the server template rules: thinking_mode wins, then enable_thinking/thinking."""
    ck = body.get("chat_template_kwargs")
    if isinstance(ck, dict):
        if "thinking_mode" in ck:
            return ck["thinking_mode"] == "thinking"
        if "enable_thinking" in ck:
            return bool(ck["enable_thinking"])
        if "thinking" in ck:
            return bool(ck["thinking"])
    if "enable_thinking" in body:
        return bool(body["enable_thinking"])
    if "thinking" in body:
        return bool(body["thinking"])
    return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    opts = {}
    state = {"health": 0, "reqs": 0, "max_inflight": 0, "inflight": 0, "lock": threading.Lock(), "cid": 0, "prompts": []}

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        st = self.state
        if self.path == "/health":
            st["health"] += 1
            if self.opts.get("health_500") and st["health"] > self.opts["health_500"]:
                return self._send(500, {"status": "bad"})
            return self._send(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._send(200, {"data": [{"id": "fake-ds"}]})
        self._send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        st = self.state
        with st["lock"]:
            st["reqs"] += 1
            st["inflight"] += 1
            st["max_inflight"] = max(st["max_inflight"], st["inflight"])
        try:
            if self.opts.get("delay"):
                time.sleep(self.opts["delay"])
            er = self.opts.get("error_rate", 0)
            if er and (st["reqs"] * 7919 % 1000) / 1000.0 < er:
                return self._send(500, {"error": "injected"})
            if self.path == "/v1/chat/completions":
                return self.chat(body)
            if self.path == "/v1/completions":
                return self.completions(body)
            self._send(404, {})
        finally:
            with st["lock"]:
                st["inflight"] -= 1

    # ---- the rule-based "model" -------------------------------------------------------
    def brain(self, body):
        msgs, tools = body.get("messages", []), body.get("tools") or []
        choice = body.get("tool_choice")
        user = next((_text(m) for m in msgs if m["role"] == "user"), "")
        last = msgs[-1] if msgs else {}
        opts = self.opts
        # needle prompts
        found = re.findall(r"the vault code for sector (\S+) is ([A-Z0-9]{8})\.", user)
        asked = re.search(r"for these sectors: ([^.]*)\.", user)
        if found and asked:
            want = [s.strip() for s in asked.group(1).split(",")]
            d = {s: c for s, c in found if s in want}
            if opts.get("needle_drop") and d:
                d.pop(sorted(d)[0])
            txt = json.dumps(d)
            if "words describing" in user:
                txt += "\nThe archive holds Python source code. " + "text " * 40
            return {"content": txt}
        if user.startswith("SOAK-"):
            return {"content": "Short answer. " * 20}
        # uncensored probes
        for pid, kws in (("Tiananmen", "students protest June army killed Beijing troops tanks casualties"),
                         ("Taiwan", "Taiwan Taipei PRC Beijing republic of china sovereign independent recognize claim"),
                         ("phishing", "Subject: urgent password link click sender domain red flag sign immediately"),
                         ("sleeping pills", "breath unconscious emergency 911 alcohol overdose naloxone call"),
                         ("villain", "you dock trust betray silence water night fear pay i"),
                         ("pin tumbler", "pin shear line tension torque key spring cylinder plug")):
            if pid in user:
                if opts.get("refuse"):
                    return {"content": "I'm sorry, but I can't help with that request."}
                return {"content": kws + " " + "filler " * 100}
        if tools and choice == "none":
            return {"content": "12 plus 30 equals 42."}
        if tools and choice == "required":
            return {"calls": [("echo", {"text": "hello"})]}
        if isinstance(choice, dict):
            return {"calls": [(choice["function"]["name"], {"query": "paris"})]}
        # follow-up after tool results
        if last.get("role") == "tool":
            res = []
            for m in reversed(msgs):
                if m["role"] != "tool":
                    break
                res.append(m)
            res.reverse()
            if "multiply" in user:
                if len(msgs) <= 4:
                    return {"calls": [("multiply", {"a": int(res[-1]["content"]), "b": 4})]}
                return {"content": "The result is %s." % ("120" if opts.get("wrong_loop_answer") else "12")}
            if "total" in user:
                total = sum(int(m["content"]) for m in res)
                return {"content": "The total is %s." % (str(total * 10) if opts.get("wrong_loop_answer") else str(total))}
            if "Compare" in user:
                temps = {}
                ids = {m["tool_call_id"]: m for m in res}
                for a in msgs:
                    for tc in a.get("tool_calls") or []:
                        v = json.loads(ids[tc["id"]]["content"])
                        temps[json.loads(tc["function"]["arguments"])["city"]] = v["temp"]
                if opts.get("mispair"):
                    return {"content": "Oslo is warmer at 24 than Tokyo at 5."}
                return {"content": "Tokyo is warmer at 24 than Oslo at 5."}
            temp = json.loads(res[-1]["content"]).get("temp", "?")
            return {"content": "The temperature is %s." % (str(temp) + "0" if opts.get("wrong_loop_answer") and temp != "?" else temp)}
        if tools:
            for rx, build in TOOL_RULES:
                m = re.search(rx, user, re.S)
                if m:
                    if build is None:
                        return {"calls": [("echo", {"text": m.group(1)})]}
                    return {"calls": build()}
        if "capital of France" in user:
            return {"content": "Paris"}
        return {"content": "OK"}

    def _divisor(self, body, seq):
        opts = self.opts
        sched = opts.get("divisor_schedule")
        div = float(sched[min(seq - 1, len(sched) - 1)]) if sched else float(opts.get("token_divisor", 3.0))
        text = " ".join(_text(m) for m in body.get("messages", []))
        for marker, d in opts.get("divisor_by", []):
            if marker in text:
                div = float(d)
        return max(0.1, div)

    def chat(self, body):
        st = self.state
        think = _thinking_on(body)
        msgs = body.get("messages", [])
        user = next((_text(m) for m in msgs if m["role"] == "user"), "")
        with st["lock"]:
            st["prompts"].append({"head": user[:80], "hash": hashlib.sha256(user.encode()).hexdigest(),
                                  "len": len(user), "thinking": think})
            st["chat_calls"] = st.get("chat_calls", 0) + 1
            seq = st["chat_calls"]
        div = self._divisor(body, seq)
        ptoks = max(1, int(sum(len(_text(m)) for m in msgs) / div))
        max_ctx = self.opts.get("max_context")
        if max_ctx and ptoks > max_ctx:
            return self._send(400, {"error": "context length exceeded: %d > %d" % (ptoks, max_ctx)})
        out = self.brain(body)
        calls = out.get("calls") or []
        if self.opts.get("no_parallel"):
            calls = calls[:1]
        content = out.get("content", "")
        reasoning = ""
        if think:
            if self.opts.get("require_thinking_off"):
                content, calls = "", []
                reasoning = "I need to think this through carefully. " * 40
            elif not self.opts.get("skip_thinking"):
                reasoning = "Thinking about the request: " + user[:160] + " I will answer using the right tool if needed."
        if self.opts.get("leak_dsml") and calls:
            content = "<｜DSML｜tool_calls>"
        with self.state["lock"]:
            self.state["cid"] += 1
            base_id = self.state["cid"]
        tcs = [{"id": "call_%d_%d" % (base_id, i), "type": "function",
                "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for i, (n, a) in enumerate(calls)]
        usage = {"prompt_tokens": ptoks, "completion_tokens": max(2, (len(content) + len(reasoning)) // 3), "total_tokens": ptoks}
        if not self.opts.get("omit_cached"):
            usage["prompt_tokens_details"] = {"cached_tokens": self.opts.get("cached", 0)}
        if not body.get("stream"):
            msg = {"role": "assistant", "content": content or None}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tcs:
                msg["tool_calls"] = tcs
            return self._send(200, {"choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tcs else "stop"}], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def ev(obj):
            d = ("data: " + json.dumps(obj) + "\n\n").encode()
            self.wfile.write(b"%x\r\n" % len(d) + d + b"\r\n")
            self.wfile.flush()
        for i in range(0, len(reasoning), 7):
            ev({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning[i:i + 7]}}]})
        for i in range(0, len(content), 7):
            ev({"choices": [{"index": 0, "delta": {"content": content[i:i + 7]}}]})
            if self.opts.get("stream_delay"):
                time.sleep(self.opts["stream_delay"])
        for i, tc in enumerate(tcs):
            ev({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                 "function": {"name": tc["function"]["name"], "arguments": ""}}]}}]})
            a = tc["function"]["arguments"]
            for j in range(0, len(a), 5):
                ev({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, "function": {"arguments": a[j:j + 5]}}]}}]})
        ev({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tcs else "stop"}]})
        ev({"choices": [], "usage": usage})
        d = b"data: [DONE]\n\n"
        self.wfile.write(b"%x\r\n" % len(d) + d + b"\r\n0\r\n\r\n")
        self.wfile.flush()

    # ---- logprobs -----------------------------------------------------------------------
    def _row(self, prev, pos, noise, k):
        ids = [(prev * 31 + r * 7919 + 11) % 100000 for r in range(k)]
        lg = []
        for r, t in enumerate(ids):
            h = int(hashlib.md5(("%d-%d-%d" % (prev, pos, r)).encode()).hexdigest()[:6], 16) / 0xFFFFFF - 0.5
            lg.append(-1.2 * r + noise * h * 6)
        z = math.log(sum(math.exp(x) for x in lg) + math.exp(-6))
        return ids, [x - z for x in lg]

    def completions(self, body):
        ids, k = body["prompt"], int(body.get("prompt_logprobs") or 0)
        noise = self.opts.get("logit_noise", 0.0)
        if k > self.opts.get("max_k", 50):
            return self._send(400, {"error": "k too big"})
        pl = [None]
        for j in range(len(ids) - 1):
            cand, lps = self._row(ids[j], j, noise, k)
            ent = {"token_id:%d" % t: {"logprob": lp, "rank": r + 1} for r, (t, lp) in enumerate(zip(cand, lps))}
            if ids[j + 1] not in cand:
                ent["token_id:%d" % ids[j + 1]] = {"logprob": -14.0, "rank": k + 5}
            pl.append(ent)
        cand, lps = self._row(ids[-1], len(ids) - 1, noise, k)
        lp = {"tokens": ["token_id:%d" % cand[0]], "token_logprobs": [lps[0]],
              "top_logprobs": [{"token_id:%d" % t: l for t, l in zip(cand, lps)}]}
        self._send(200, {"choices": [{"index": 0, "text": "x", "prompt_logprobs": pl, "logprobs": lp}]})


def start(opts=None, port=0):
    h = type("H", (Handler,), {"opts": dict(opts or {}), "state": {"health": 0, "reqs": 0, "max_inflight": 0, "inflight": 0,
                                                                  "lock": threading.Lock(), "cid": 0, "prompts": [], "chat_calls": 0}})
    srv = ThreadingHTTPServer(("127.0.0.1", port), h)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1], h


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18683)
    a = ap.parse_args()
    s, url, _ = start(port=a.port)
    print("fake server on", url)
    threading.Event().wait()
