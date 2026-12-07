#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# Tests for scripts/bline-router.py against fake backends (tests/install/fake-backend.py). Host only, no GPU.
#   python3 -I tests/install/test-router.py [WORKDIR]
import http.client, json, os, signal, socket, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTER = os.path.join(HERE, "..", "..", "scripts", "bline-router.py")
FAKE = os.path.join(HERE, "fake-backend.py")
work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(work, exist_ok=True)
KEY = "bline-testkey-0123456789"
keyfile = os.path.join(work, "key"); open(keyfile, "w").write(KEY + "\n")
procs, results = [], []


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def spawn(cmd, **kw):
    p = subprocess.Popen(cmd, **kw); procs.append(p); return p


def wait_port(port, path="/health", t=10):
    end = time.time() + t
    while time.time() < end:
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=1); c.request("GET", path); r = c.getresponse(); r.read(); c.close()
            if r.status == 200: return
        except OSError: pass
        time.sleep(0.1)
    raise SystemExit("port %d did not come up" % port)


def backend(name, port=None, key=True):
    port = port or free_port()
    p = spawn([sys.executable, "-I", FAKE, "--port", str(port), "--name", name] + (["--key-file", keyfile] if key else []))
    wait_port(port); return port, p


def router(ports, extra=(), errfile=None):
    rp = free_port()
    cmd = [sys.executable, "-I", ROUTER, "--listen", "127.0.0.1:%d" % rp, "--key-file", keyfile, "--health-interval", "0.5",
           "--health-fails", "1"] + sum([["--backend", "http://127.0.0.1:%d" % p] for p in ports], []) + list(extra)
    p = spawn(cmd, stderr=open(errfile, "w") if errfile else None)
    wait_port(rp); return rp, p


def post(port, user, system=None, stream=False, key=KEY, path="/v1/chat/completions", extra_msgs=()):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}] + list(extra_msgs)
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": msgs, "stream": stream}).encode()
    h = {"Content-Type": "application/json"}
    if key: h["Authorization"] = "Bearer " + key
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", path, body=body, headers=h)
    r = c.getresponse(); data = r.read(); c.close()
    return r.status, r.getheader("X-Backend"), data, r


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name + ((" -- " + str(detail)) if detail and not cond else ""))


def cleanup():
    for p in procs:
        try: p.kill()
        except Exception: pass


try:
    # 0 the handler turns Nagle off towards the client (small stream writes were held back: 1 user 296 -> 333 tok/s)
    import importlib.util, types
    sys.dont_write_bytecode = True   # no scripts/__pycache__ left in the tree
    spec = importlib.util.spec_from_file_location("bline_router", ROUTER); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    H = mod.make_handler(None, KEY, types.SimpleNamespace(client_timeout=1))
    check("router handler sets TCP_NODELAY (disable_nagle_algorithm)", getattr(H, "disable_nagle_algorithm", False) is True)
    # 1 non-stream passthrough + 2 key check + 8 /v1/models
    bp = [backend("b%d" % i) for i in range(3)]
    ports = [p for p, _ in bp]
    rp, _ = router(ports)
    st, who, data, _ = post(rp, "hi")
    check("non-stream passthrough", st == 200 and json.loads(data)["choices"][0]["message"]["content"].startswith("hello from b") and who in ("b0", "b1", "b2"))
    check("key: none -> 401", post(rp, "hi", key=None)[0] == 401)
    check("key: wrong -> 401", post(rp, "hi", key="nope")[0] == 401)
    c = http.client.HTTPConnection("127.0.0.1", rp); c.request("GET", "/health"); r = c.getresponse(); r.read()
    check("router /health needs no key", r.status == 200)
    c = http.client.HTTPConnection("127.0.0.1", rp); c.request("GET", "/v1/models"); r = c.getresponse(); r.read()
    check("/v1/models without key -> 401", r.status == 401)
    c = http.client.HTTPConnection("127.0.0.1", rp); c.request("GET", "/v1/models", headers={"Authorization": "Bearer " + KEY}); r = c.getresponse(); d = json.loads(r.read())
    check("/v1/models with key passes through", r.status == 200 and d["data"][0]["id"] == "qwen4-35b-a3b")

    # 2 streaming SSE passthrough, incremental
    body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "stream please"}]}).encode()
    c = http.client.HTTPConnection("127.0.0.1", rp, timeout=30)
    t0 = time.time(); c.request("POST", "/v1/chat/completions", body=body, headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    r = c.getresponse(); first = None; lines = []
    while True:
        ln = r.fp.readline()
        if not ln: break
        if ln.startswith(b"data: ") and first is None: first = time.time() - t0
        if ln.strip(): lines.append(ln.strip().decode())
    total = time.time() - t0; c.close()
    check("SSE stream: content type + 4 deltas + [DONE]", r.getheader("Content-Type") == "text/event-stream" and len(lines) == 5 and lines[-1] == "data: [DONE]", lines)
    check("SSE stream: first event arrives before the end (not buffered)", first is not None and first < total - 0.3, (first, total))

    # 4 stickiness
    seen = set()
    for i in range(8):
        seen.add(post(rp, "same first message", system="sys", extra_msgs=[{"role": "assistant", "content": "a%d" % i}, {"role": "user", "content": "later %d" % i}])[1])
    check("stickiness: one conversation -> one copy", len(seen) == 1, seen)
    spread = set(post(rp, "conversation number %d" % i, system="sys")[1] for i in range(24))
    check("stickiness: different conversations spread over copies", len(spread) >= 2, spread)

    # 5 least-busy: 3 slow distinct conversations at once land on 3 different copies
    out = {}
    def slow(i): out[i] = post(rp, "SLOW distinct %d" % i)[1]
    th = [threading.Thread(target=slow, args=(i,)) for i in range(3)]
    [t.start() for t in th]; [t.join() for t in th]
    check("least-busy: 3 concurrent -> 3 different copies", len(set(out.values())) == 3, out)

    # 6 dead backend skipped, comes back
    pinned = post(rp, "pin me", system="pin")[1]
    idx = int(pinned[1:]); port_dead, proc_dead = bp[idx]
    proc_dead.kill(); proc_dead.wait(); time.sleep(1.2)
    res = [post(rp, "after death %d" % i) for i in range(12)]
    check("dead copy: every request still succeeds", all(s == 200 for s, _, _, _ in res), [s for s, _, _, _ in res])
    check("dead copy: none is served by the dead one", all(w != pinned for _, w, _, _ in res))
    st, who, _, _ = post(rp, "pin me", system="pin")
    check("dead copy: its sticky conversation moves to a live copy", st == 200 and who != pinned, who)
    bp[idx] = backend(pinned, port=port_dead)
    time.sleep(1.5)
    back = set(post(rp, "after return %d" % i)[1] for i in range(30))
    check("dead copy: back in rotation after it answers /health again", pinned in back, back)
    # router still up when every copy is dead -> 503
    rp2, _ = router([ports[0]])
    bp[0][1].kill(); bp[0][1].wait(); time.sleep(1.2)
    st = post(rp2, "x")[0]
    check("all copies dead -> 503 (not a hang)", st == 503, st)
    c = http.client.HTTPConnection("127.0.0.1", rp2); c.request("GET", "/health"); r = c.getresponse(); r.read()
    check("router /health 503 when no copy is healthy", r.status == 503)

    # 7 backpressure
    b2 = [backend("c%d" % i) for i in range(2)]
    rp3, _ = router([p for p, _ in b2], ["--max-inflight", "1", "--queue-timeout", "1", "--max-queue", "1"])
    out = {}
    def slow2(i): out[i] = post(rp3, "SLOW busy %d" % i)
    th = [threading.Thread(target=slow2, args=(i,)) for i in range(2)]
    [t.start() for t in th]; time.sleep(0.4)
    t0 = time.time(); st, _, data, r = post(rp3, "third request"); dt = time.time() - t0
    check("all full: waits, then 429 with Retry-After", st == 429 and r.getheader("Retry-After") and 0.8 < dt < 1.4, (st, dt))
    [t.join() for t in th]
    check("all full: the two running requests finished fine", all(v[0] == 200 for v in out.values()), out)
    check("all full: a request after they finish is served", post(rp3, "after")[0] == 200)
    # queue wait that succeeds: one slot frees within the timeout
    rp4, _ = router([b2[0][0]], ["--max-inflight", "1", "--queue-timeout", "5", "--max-queue", "4"])
    t = threading.Thread(target=lambda: post(rp4, "SLOW hold")); t.start(); time.sleep(0.3)
    t0 = time.time(); st = post(rp4, "queued")[0]; dt = time.time() - t0
    t.join(timeout=20)
    check("queue: a waiting request is served when a slot frees", st == 200 and dt > 0.8, (st, dt))

    # 9 no body / key in the router log
    errf = os.path.join(work, "router.err")
    rp5, p5 = router([b2[1][0]], errfile=errf)
    post(rp5, "SECRET-MARKER-9f3a prompt text", system="SYSTEM-MARKER-77")
    check("wrong key -> 401", post(rp5, "x", key="WRONGKEY-MARKER")[0] == 401)
    time.sleep(0.3); p5.terminate(); p5.wait()
    log = open(errf).read()
    check("log: no request body, no key", all(m not in log for m in ("SECRET-MARKER", "SYSTEM-MARKER", KEY, "WRONGKEY-MARKER")) and "POST /v1/chat/completions 200" in log, log[:300])

    # the key is checked before the body is read: a client without the key that announces a big body gets 401 at once
    b3 = [backend("d%d" % i) for i in range(3)]
    rp6, p6 = router([p for p, _ in b3], ["--client-timeout", "1"])
    s_ = socket.create_connection(("127.0.0.1", rp6), timeout=5)
    s_.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 100000000\r\n\r\n")
    t0 = time.time(); got = s_.recv(200); dt = time.time() - t0; s_.close()
    check("no key + a 100 MB body announced: 401 before any body is read", got.startswith(b"HTTP/1.1 401") and dt < 0.8, (got[:40], dt))
    # a client that announces a body and then sends nothing is dropped after --client-timeout
    s_ = socket.create_connection(("127.0.0.1", rp6), timeout=10)
    s_.sendall(("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nContent-Length: 50\r\n\r\n" % KEY).encode())
    t0 = time.time(); got = s_.recv(200); dt = time.time() - t0; s_.close()
    check("a client that stalls mid-body is dropped after --client-timeout (1 s)", got == b"" and 0.8 < dt < 3, (got[:40], dt))
    # Expect: 100-continue works end to end (the header is not passed on)
    c = http.client.HTTPConnection("127.0.0.1", rp6, timeout=10)
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "expect"}]}).encode()
    c.request("POST", "/v1/chat/completions", body=body, headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json", "Expect": "100-continue"})
    r = c.getresponse(); d = r.read(); c.close()
    check("Expect: 100-continue request is answered", r.status == 200 and b"hello from" in d, r.status)
    # keep-alive: two requests on one connection
    c = http.client.HTTPConnection("127.0.0.1", rp6, timeout=10)
    sts = []
    for i in range(2):
        c.request("POST", "/v1/chat/completions", body=json.dumps({"messages": [{"role": "user", "content": "ka %d" % i}]}).encode(),
                  headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
        r = c.getresponse(); r.read(); sts.append(r.status)
    c.close()
    check("keep-alive: two requests on one connection", sts == [200, 200], sts)
    # CORS preflight: no key needed, answered by a copy
    c = http.client.HTTPConnection("127.0.0.1", rp6, timeout=10); c.request("OPTIONS", "/v1/chat/completions"); r = c.getresponse(); r.read(); c.close()
    check("OPTIONS /v1/... without a key is passed to a copy (CORS preflight)", r.status == 204, r.status)
    # a client that goes away mid-stream: the copy's slot is given back, the copy stays up
    s_ = socket.create_connection(("127.0.0.1", rp6), timeout=10)
    sb = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "SLOW stream then leave"}]}).encode()
    s_.sendall(("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (KEY, len(sb))).encode() + sb)
    time.sleep(1.8); s_.recv(100); s_.close(); time.sleep(1.0)
    c = http.client.HTTPConnection("127.0.0.1", rp6); c.request("GET", "/router/status", headers={"Authorization": "Bearer " + KEY}); st6 = json.loads(c.getresponse().read())
    check("client gone mid-stream: no slot left in use, every copy still up", all(x["inflight"] == 0 and x["up"] for x in st6["copies"]), st6)
    # many at once: all answered, every slot given back
    res = {}
    def many(i): res[i] = post(rp6, "many %d" % i)[0]
    th = [threading.Thread(target=many, args=(i,)) for i in range(40)]
    [t.start() for t in th]; [t.join() for t in th]
    c = http.client.HTTPConnection("127.0.0.1", rp6); c.request("GET", "/router/status", headers={"Authorization": "Bearer " + KEY}); st6 = json.loads(c.getresponse().read())
    check("40 requests at once: all 200, all slots given back", all(v == 200 for v in res.values()) and all(x["inflight"] == 0 for x in st6["copies"]), (sorted(set(res.values())), st6))
    # HEAD keeps the copy's Content-Length
    c = http.client.HTTPConnection("127.0.0.1", rp6, timeout=10); c.request("HEAD", "/v1/models", headers={"Authorization": "Bearer " + KEY}); r = c.getresponse(); r.read(); c.close()
    check("HEAD /v1/models: Content-Length passed on", r.status == 200 and (r.getheader("Content-Length") or "0") != "0", r.getheaders())
    # GET /v1/models is not held behind full slots
    rp7, _ = router([b3[0][0]], ["--max-inflight", "1", "--queue-timeout", "3"])
    t = threading.Thread(target=lambda: post(rp7, "SLOW hold the only slot")); t.start(); time.sleep(0.3)
    t0 = time.time(); c = http.client.HTTPConnection("127.0.0.1", rp7, timeout=10)
    c.request("GET", "/v1/models", headers={"Authorization": "Bearer " + KEY}); r = c.getresponse(); r.read(); dt = time.time() - t0; c.close(); t.join()
    check("GET /v1/models while every slot is busy: answered at once", r.status == 200 and dt < 0.8, (r.status, dt))
    # a request that kills the copy that has it is answered 502 and not sent to the next copy (a poison request would
    # otherwise take every copy down in turn)
    st, _, _, _ = post(rp6, "DIE now")
    time.sleep(0.3)
    alive = sum(1 for _, pr in b3 if pr.poll() is None)
    check("a copy dies with the whole request: 502, not resent (the other copies live)", st == 502 and alive == 2, (st, alive))

    # key file empty -> refuses to start
    open(os.path.join(work, "empty"), "w").write("\n")
    try:
        r = subprocess.run([sys.executable, "-I", ROUTER, "--key-file", os.path.join(work, "empty"), "--backend", "http://127.0.0.1:1"], capture_output=True, text=True, timeout=10)
        check("empty key file -> refuses to start", r.returncode != 0 and "empty" in r.stderr)
    except subprocess.TimeoutExpired:
        check("empty key file -> refuses to start", False, "it started")
    try:
        r = subprocess.run([sys.executable, "-I", ROUTER, "--no-auth", "--listen", "0.0.0.0:1", "--backend", "http://127.0.0.1:1"], capture_output=True, text=True, timeout=10)
        check("--no-auth on a network address -> refuses to start", r.returncode != 0 and "only on 127.0.0.1" in r.stderr)
    except subprocess.TimeoutExpired:
        check("--no-auth on a network address -> refuses to start", False, "it started")
finally:
    cleanup()

bad = [n for n, ok in results if not ok]
print("\n%d checks, %d failed" % (len(results), len(bad)))
sys.exit(1 if bad else 0)
