"""Shared helpers for the DeepSeek owner-bar harness (stdlib only, Python 3.9+)."""
import json
import os
import re
import time
import urllib.error
import urllib.request

API_KEY_ENV = "DS_BARS_API_KEY"  # read from the environment, never printed


def _headers():
    h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    key = os.environ.get(API_KEY_ENV)
    if key:
        h["Authorization"] = "Bearer " + key
    return h


class ApiError(RuntimeError):
    pass


def has_thinking_control(extra):
    """True when the caller already set a thinking switch explicitly."""
    if "enable_thinking" in extra or "thinking" in extra:
        return True
    ck = extra.get("chat_template_kwargs")
    return isinstance(ck, dict) and any(k in ck for k in ("thinking_mode", "enable_thinking", "thinking"))


def thinking_requested(extra):
    """True when the extra fields explicitly ask for thinking."""
    if extra.get("enable_thinking") is True or extra.get("thinking") is True:
        return True
    ck = extra.get("chat_template_kwargs")
    if isinstance(ck, dict):
        if ck.get("thinking_mode") == "thinking":
            return True
        if ck.get("enable_thinking") is True or ck.get("thinking") is True:
            return True
    return False


def with_thinking_off(extra):
    """Content-graded checks need thinking off: inject the disable switch unless the caller chose one."""
    e = dict(extra or {})
    if not has_thinking_control(e):
        e["enable_thinking"] = False
        ck = dict(e.get("chat_template_kwargs") or {})
        ck.setdefault("thinking_mode", "chat")
        ck.setdefault("enable_thinking", False)
        e["chat_template_kwargs"] = ck
    return e


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=_headers())
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")[:200]
        except Exception:
            detail = ""
        raise ApiError("HTTP %s %s" % (exc.code, detail))
    except (urllib.error.URLError, OSError) as exc:
        raise ApiError("connect: %s" % exc)


def get(url, timeout=10):
    req = urllib.request.Request(url, headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except (urllib.error.URLError, OSError):
        return 0, ""


def chat(base, model, messages, timeout=3600, stream=False, **extra):
    """One chat completion. Returns a dict:
    content, reasoning, tool_calls [{id,name,arguments(str)}], finish, usage, ttft, wall, chunks(int).
    Works for stream and non-stream; the streamed result is assembled the way a client would."""
    body = {"model": model, "messages": messages, "stream": bool(stream)}
    body.update(extra)
    if stream:
        body["stream_options"] = {"include_usage": True}
    t0 = time.time()
    ttft = None
    out = {"content": "", "reasoning": "", "tool_calls": [], "finish": None, "usage": {},
           "chunks": 0}
    with post(base.rstrip("/") + "/v1/chat/completions", body, timeout) as resp:
        if not stream:
            obj = json.loads(resp.read().decode("utf-8", "replace"))
            ch = (obj.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            out["content"] = msg.get("content") or ""
            out["reasoning"] = msg.get("reasoning_content") or msg.get("reasoning") or ""
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                out["tool_calls"].append({"id": tc.get("id"), "name": fn.get("name"),
                                          "arguments": fn.get("arguments", "")})
            out["finish"] = ch.get("finish_reason")
            out["usage"] = obj.get("usage") or {}
            out["chunks"] = 1
            out["ttft"] = out["wall"] = time.time() - t0
            return out
        calls = {}
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                raise ApiError("bad SSE json: %r" % data[:80])
            if obj.get("usage"):
                out["usage"] = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    out["content"] += d["content"]
                    if ttft is None:
                        ttft = time.time() - t0
                r = d.get("reasoning_content") or d.get("reasoning")
                if r:
                    out["reasoning"] += r
                    if ttft is None:
                        ttft = time.time() - t0
                for tc in d.get("tool_calls") or []:
                    i = tc.get("index", 0)
                    c = calls.setdefault(i, {"id": None, "name": "", "arguments": ""})
                    if tc.get("id"):
                        c["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        c["name"] += fn["name"]
                    if fn.get("arguments"):
                        c["arguments"] += fn["arguments"]
                    if ttft is None:
                        ttft = time.time() - t0
                if ch.get("finish_reason"):
                    out["finish"] = ch["finish_reason"]
                out["chunks"] += 1
        out["tool_calls"] = [calls[i] for i in sorted(calls)]
    out["wall"] = time.time() - t0
    out["ttft"] = out["wall"] if ttft is None else ttft
    return out


def _tid(key):
    d = key[9:] if key.startswith("token_id:") else key
    if not d.isdigit():
        raise ApiError("bad token key %r" % key)
    return int(d)


def completion_logprobs(base, model, ids, k, timeout=3600):
    """Token-id prompt -> one row per token (n rows for n ids, same shape as xenithium-kl dump):
    row j (j < n-1) = distribution predicting ids[j+1]; the last row predicts the greedy next
    token. Row = {"t": target id, "tlp": its logprob, "i": [top-k ids], "l": [their logprobs]}.
    (No tokenizer between the engines; same request as src/eval/reference.cpp.)"""
    body = {"model": model, "prompt": list(ids), "max_tokens": 1, "temperature": 0,
            "prompt_logprobs": k, "logprobs": k, "return_tokens_as_token_ids": True}
    with post(base.rstrip("/") + "/v1/completions", body, timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
    ch = obj["choices"][0]
    pl = ch.get("prompt_logprobs")
    if not pl or len(pl) != len(ids):
        raise ApiError("prompt_logprobs has %d entries for %d tokens (server needs --max-logprobs >= %d)"
                       % (len(pl or []), len(ids), k))

    def top(ent_items):
        ent_items.sort(key=lambda x: (-x[1], x[0]))
        ent_items = ent_items[:k]
        return [a for a, _ in ent_items], [b for _, b in ent_items]

    rows = []
    for j in range(len(ids) - 1):
        ent = pl[j + 1]
        if not isinstance(ent, dict):
            raise ApiError("prompt_logprobs[%d] not an object" % (j + 1))
        tgt = ids[j + 1]
        items, tlp = [], None
        for key, v in ent.items():
            t = _tid(key)
            lp = float(v["logprob"] if isinstance(v, dict) else v)
            if t == tgt:
                tlp = lp
            if isinstance(v, dict) and v.get("rank") is not None and v["rank"] > k:
                continue
            items.append((t, lp))
        if tlp is None:
            raise ApiError("row %d: prompt token %d missing" % (j, tgt))
        i, l = top(items)
        rows.append({"t": tgt, "tlp": tlp, "i": i, "l": l})
    lp = ch.get("logprobs") or {}
    toks, tlps, tops = lp.get("tokens"), lp.get("token_logprobs"), lp.get("top_logprobs")
    if not toks or not tlps or not tops:
        raise ApiError("no logprobs block for the last row")
    i, l = top([(_tid(a), float(b)) for a, b in tops[-1].items()])
    rows.append({"t": _tid(toks[-1]), "tlp": float(tlps[-1]), "i": i, "l": l})
    return rows


_SENT = re.compile(r"\s+")


def words(s):
    return len(_SENT.split(s.strip())) if s.strip() else 0


def pct(vals, p):
    if not vals:
        return 0.0
    v = sorted(vals)
    i = min(len(v) - 1, max(0, int(round(p / 100.0 * (len(v) - 1)))))
    return v[i]


def now_est():
    """EST (UTC-5) wall clock string, the owner's zone."""
    t = time.gmtime(time.time() - 5 * 3600)
    return time.strftime("%Y-%m-%d %H:%M:%S EST", t)


def write_json(path, obj):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
