#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# bline-router.py - one port in front of several B-Line servers (copies). Python 3 standard library only.
#
#   python3 -I scripts/bline-router.py --listen 127.0.0.1:8000 --key-file KEY \
#       --backend http://127.0.0.1:8001 --backend http://127.0.0.1:8002
#
# What it does:
#   - OpenAI API passthrough (/v1/*), including streaming (SSE) and /v1/models. Bodies are streamed back as they come.
#   - The API key is checked once, here (Authorization: Bearer KEY, from --key-file, never from argv). The request is
#     forwarded with its own Authorization header, so the copies can run with the same key file.
#   - Least-busy copy (fewest requests in flight), with stickiness: the same system prompt + first user message goes
#     to the same copy again, so that copy's prefix cache is reused. A full or dead sticky copy falls back to the
#     least-busy one.
#   - Health checks (GET /health on every copy). A copy that is down is skipped; the supervisor (bline-ctl.sh)
#     restarts it, and the router takes it back when it answers.
#   - Backpressure: a copy takes at most --max-inflight requests (the server's slots). When all are full, requests wait
#     up to --queue-timeout seconds (at most --max-queue waiting), then get 429 with Retry-After. GET requests
#     (/v1/models) are cheap and do not count against that limit.
#   - The key is checked before the request body is read; request bodies need a Content-Length (no chunked uploads).
#   - Logs one line per request (method, path, status, copy, seconds). Never bodies, headers or keys.
#
# GET /health on the router: 200 when at least one copy is healthy, else 503 (no key needed).
# GET /router/status (key needed): the copies' state as JSON.
import argparse
import hashlib
import hmac
import http.client
import json
import sys
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade"}
DROP_REQ = HOP | {"host", "content-length", "expect"}   # Expect: 100-continue was already answered here
DROP_RESP = HOP | {"content-length", "date", "server"}  # send_response() writes its own Date and Server
MAX_BODY = 256 * 1024 * 1024


class Backend:
    def __init__(self, url):
        u = urllib.parse.urlparse(url)
        if u.scheme != "http" or not u.hostname:
            raise SystemExit("bline-router: backend must be http://host:port, got %r" % url)
        self.url = "%s://%s:%d" % (u.scheme, u.hostname, u.port or 80)
        self.host, self.port = u.hostname, u.port or 80
        self.inflight = 0
        self.served = 0
        self.up = True          # optimistic until the first check
        self.fails = 0
        self.last_error = ""

    def public(self):
        return {"url": self.url, "up": self.up, "inflight": self.inflight, "served": self.served,
                "last_error": self.last_error}


class Pool:
    def __init__(self, backends, max_inflight, max_queue, sticky_max, health_fails):
        self.backends = backends
        self.max_inflight = max_inflight
        self.max_queue = max_queue
        self.health_fails = health_fails
        self.cv = threading.Condition()
        self.waiting = 0
        self.sticky = OrderedDict()
        self.sticky_max = sticky_max
        self.rr = 0

    def _pick(self, skey, exclude, capped=True):
        # caller holds the lock. Returns a backend with room, or None.
        ok = [b for b in self.backends if b.up and b not in exclude and (not capped or b.inflight < self.max_inflight)]
        if not ok:
            return None
        if skey is not None:
            pinned = self.sticky.get(skey)
            if pinned is not None:
                self.sticky.move_to_end(skey)
                if pinned in ok:
                    return pinned
        low = min(b.inflight for b in ok)
        ties = [b for b in ok if b.inflight == low]
        self.rr += 1
        return ties[self.rr % len(ties)]

    def acquire(self, skey, timeout, exclude=(), capped=True):
        """Returns (backend, None) with inflight already counted, or (None, reason): 'down' or 'busy'."""
        end = time.monotonic() + timeout
        with self.cv:
            queued = False
            try:
                while True:
                    if not any(b.up and b not in exclude for b in self.backends):
                        return None, "down"
                    b = self._pick(skey, exclude, capped)
                    if b is not None:
                        b.inflight += 1
                        pinned = self.sticky.get(skey) if skey is not None else None
                        if skey is not None and (pinned is None or not pinned.up):
                            self.sticky[skey] = b
                            self.sticky.move_to_end(skey)
                            while len(self.sticky) > self.sticky_max:
                                self.sticky.popitem(last=False)
                        return b, None
                    if not queued:
                        if self.waiting >= self.max_queue:
                            return None, "busy"
                        self.waiting += 1
                        queued = True
                    left = end - time.monotonic()
                    if left <= 0:
                        return None, "busy"
                    self.cv.wait(min(left, 1.0))
            finally:
                if queued:
                    self.waiting -= 1

    def release(self, b, served=True):
        with self.cv:
            b.inflight -= 1
            if served:
                b.served += 1
            self.cv.notify_all()

    def mark_down(self, b, why):
        with self.cv:
            b.up = False
            b.fails = self.health_fails
            b.last_error = why
            self.cv.notify_all()

    def health_result(self, b, ok, why=""):
        with self.cv:
            if ok:
                b.up, b.fails, b.last_error = True, 0, ""
            else:
                b.fails += 1
                b.last_error = why
                if b.fails >= self.health_fails:
                    b.up = False
            self.cv.notify_all()


def sticky_key(path, body):
    """Hash of the system prompt + the first user message (chat), or the prompt/input start; None if not found."""
    try:
        d = json.loads(body)
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    parts = []
    msgs = d.get("messages")
    if isinstance(msgs, list):
        system = [m for m in msgs if isinstance(m, dict) and m.get("role") in ("system", "developer")]
        user = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        for m in system[:1] + user[:1]:
            parts.append(str(m.get("role")) + json.dumps(m.get("content"), sort_keys=True))
    elif "input" in d or "instructions" in d:   # /v1/responses
        parts.append("i" + json.dumps(d.get("instructions"), sort_keys=True))
        inp = d.get("input")
        if isinstance(inp, list):
            first = [m for m in inp if isinstance(m, dict) and m.get("role") == "user"][:1]
            inp = first[0].get("content") if first else inp[:1]
        parts.append("u" + json.dumps(inp, sort_keys=True))
    elif "prompt" in d:
        p = d.get("prompt")
        parts.append("p" + json.dumps(p if not isinstance(p, str) else p[:2048], sort_keys=True))
    if not parts:
        return None
    return hashlib.sha256("\x00".join(parts).encode("utf-8", "replace")).hexdigest()


def make_handler(pool, key, args):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # TCP_NODELAY towards the client: a stream is many small writes, and Nagle's algorithm held some of them back
        # (measured on two B70 copies: 1 user 296 tok/s through the router without it, 333 with it = the copy itself)
        disable_nagle_algorithm = True
        server_version = "bline-router"
        sys_version = ""
        timeout = args.client_timeout   # a client that stops sending or reading for this long is dropped

        def log_message(self, *a):   # the default line carries the client address; we log our own
            pass

        def _log(self, status, backend, t0):
            sys.stderr.write("%s %s %s %s %.2fs\n" % (self.command, self.path.split("?")[0], status,
                                                       backend or "-", time.monotonic() - t0))
            sys.stderr.flush()

        def _send(self, status, obj=None, extra=None, raw=None, ctype="application/json"):
            body = raw if raw is not None else json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _err(self, status, msg, typ, extra=None):
            self._send(status, {"error": {"message": msg, "type": typ, "code": status}}, extra)

        def _authorized(self):
            if key is None:
                return True
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got.encode(), ("Bearer " + key).encode())

        def do_GET(self): self._handle()
        def do_POST(self): self._handle()
        def do_HEAD(self): self._handle()
        def do_OPTIONS(self): self._handle()

        def _handle(self):
            t0 = time.monotonic()
            path = self.path.split("?")[0]
            if self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                return self._err(411, "send a Content-Length (chunked request bodies are not supported)",
                                 "invalid_request_error")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                self.close_connection = True
                return self._err(413, "request body too large or length invalid", "invalid_request_error")
            # Answers that do not need the body: the body is not read (never before the key is checked), so the
            # connection is closed after them when one was announced.
            keep_close = self.close_connection
            if n:
                self.close_connection = True
            if path in ("/health", "/ping"):
                up = any(b.up for b in pool.backends)
                self._send(200 if up else 503, {"status": "ok" if up else "no healthy copy"})
                return self._log(200 if up else 503, None, t0)
            if self.command == "OPTIONS" and not path.startswith("/v1/"):
                return self._send(204, raw=b"", extra={"Allow": "GET, POST, HEAD, OPTIONS"})
            if not path.startswith("/v1/") and path != "/router/status":
                self._err(404, "not found", "NotFoundError")
                return self._log(404, None, t0)
            # OPTIONS (a CORS preflight) carries no key; the copy answers it before its own key check
            if self.command != "OPTIONS" and not self._authorized():
                self._err(401, "invalid or missing API key", "authentication_error",
                          {"WWW-Authenticate": "Bearer"})
                return self._log(401, None, t0)
            if path == "/router/status":
                self._send(200, {"copies": [b.public() for b in pool.backends], "waiting": pool.waiting})
                return self._log(200, None, t0)
            body = self.rfile.read(n) if n else b""
            if len(body) != n:   # the client went away while sending
                self.close_connection = True
                return self._log("client-gone", None, t0)
            self.close_connection = keep_close
            skey = sticky_key(path, body) if self.command == "POST" and body else None
            capped = self.command == "POST"
            tried = set()
            while True:
                b, why = pool.acquire(skey, args.queue_timeout, tried, capped)
                if b is None:
                    if why == "down" and not tried:
                        self._err(503, "no healthy copy; the supervisor is restarting them", "server_error",
                                  {"Retry-After": "5"})
                        return self._log(503, None, t0)
                    if why == "busy":
                        self._err(429, "all copies are full; try again shortly", "rate_limit_error",
                                  {"Retry-After": "5"})
                        return self._log(429, None, t0)
                    self._err(502, "the copies did not answer", "server_error")
                    return self._log(502, None, t0)
                done = self._forward(b, body, t0)
                if done:
                    return
                tried.add(b)   # nothing was sent to the client: try another copy

        def _forward(self, b, body, t0):
            """Proxies to b. Returns True when the request is finished (answered or client gone), False to retry."""
            conn = None
            sent = False      # the whole request went to the copy: from here on it may have run, so it is not retried
            started = False   # the status line went to the client
            writing = False   # True while we write to the client (an error then is the client's, not the copy's)
            ok = True
            port = b.url.rsplit(":", 1)[1]
            try:
                conn = http.client.HTTPConnection(b.host, b.port, timeout=args.connect_timeout)
                conn.connect()
                conn.sock.settimeout(args.read_timeout)
                hdrs = {k: v for k, v in self.headers.items() if k.lower() not in DROP_REQ}
                if body or self.command == "POST":
                    hdrs["Content-Length"] = str(len(body))
                conn.request(self.command, self.path, body=body or None, headers=hdrs)
                sent = True
                resp = conn.getresponse()
                self.send_response(resp.status, resp.reason)
                clen = resp.getheader("Content-Length")
                for k, v in resp.getheaders():
                    if k.lower() in DROP_RESP:
                        continue
                    self.send_header(k, v)
                if clen is not None:
                    self.send_header("Content-Length", clen)
                    stream_close = False
                else:
                    # EOF-delimited: a stream (SSE) of unknown length
                    self.send_header("Connection", "close")
                    stream_close = True
                writing = True
                self.end_headers()
                writing = False
                started = True
                if self.command != "HEAD":
                    while True:
                        chunk = resp.read1(65536)
                        if not chunk:
                            break
                        writing = True
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        writing = False
                    if not stream_close and resp.length:   # the copy closed before the length it announced
                        raise http.client.IncompleteRead(b"", resp.length)
                if stream_close:
                    self.close_connection = True
                self._log(resp.status, port, t0)
                return True
            except (OSError, http.client.HTTPException) as e:
                if writing:   # any write error towards the client (a reset, a timeout) is the client's, not the copy's
                    self.close_connection = True
                    self._log("client-gone", port, t0)
                    return True
                ok = False
                pool.mark_down(b, ("cut: " if started else "") + type(e).__name__)
                if started:   # cut mid-answer: nothing more to send; the client sees the answer end
                    self.close_connection = True
                    self._log("cut", port, t0)
                    return True
                if sent:      # the copy had the whole request and failed: not sent again (it may have run, or caused it)
                    try:
                        self._err(502, "the copy failed while answering; not retried", "server_error")
                    except OSError:
                        self.close_connection = True
                    self._log(502, port, t0)
                    return True
                return False  # it never got the request (refused, reset while sending): another copy may take it
            finally:
                if conn is not None:
                    conn.close()
                pool.release(b, served=ok)

    return H


def health_loop(pool, interval, stop):
    while not stop.is_set():
        for b in pool.backends:
            try:
                c = http.client.HTTPConnection(b.host, b.port, timeout=3)
                c.request("GET", "/health")
                r = c.getresponse()
                r.read()
                c.close()
                pool.health_result(b, r.status == 200, "health %d" % r.status)
            except (OSError, http.client.HTTPException) as e:
                pool.health_result(b, False, type(e).__name__)
        stop.wait(interval)


def main():
    ap = argparse.ArgumentParser(description="One port in front of several B-Line servers.")
    ap.add_argument("--listen", default="127.0.0.1:8000", help="HOST:PORT to listen on")
    ap.add_argument("--backend", action="append", default=[], help="a copy's base URL (repeat)")
    ap.add_argument("--key-file", help="file with the API key (one line); needed unless --no-auth")
    ap.add_argument("--no-auth", action="store_true", help="do not check a key (only on a trusted local port)")
    ap.add_argument("--max-inflight", type=int, default=16, help="requests at once per copy (its slots)")
    ap.add_argument("--max-queue", type=int, default=64, help="requests allowed to wait when all copies are full")
    ap.add_argument("--queue-timeout", type=float, default=30.0, help="seconds a request waits before 429")
    ap.add_argument("--health-interval", type=float, default=5.0)
    ap.add_argument("--health-fails", type=int, default=2, help="failed checks in a row before a copy is skipped")
    ap.add_argument("--sticky-max", type=int, default=20000, help="conversations remembered")
    ap.add_argument("--connect-timeout", type=float, default=5.0)
    ap.add_argument("--read-timeout", type=float, default=3600.0, help="seconds a copy may stay silent mid-answer")
    ap.add_argument("--client-timeout", type=float, default=120.0,
                    help="seconds a client may stay silent while sending, or not read while we write")
    args = ap.parse_args()
    if not args.backend:
        ap.error("at least one --backend")
    key = None
    if not args.no_auth:
        if not args.key_file:
            ap.error("--key-file (or --no-auth)")
        try:
            key = open(args.key_file).read().strip()
        except OSError as e:
            raise SystemExit("bline-router: cannot read the key file: %s" % e.strerror)
        if not key:
            raise SystemExit("bline-router: the key file is empty; refusing to start without the key")
    host, _, port = args.listen.rpartition(":")
    if not port.isdigit() or not host or ":" in host:
        ap.error("--listen HOST:PORT with an IPv4 address or name, e.g. 127.0.0.1:8000")
    if key is None and host not in ("127.0.0.1", "localhost"):
        ap.error("--no-auth only on 127.0.0.1 (anything else would be open to the network without a key)")
    pool = Pool([Backend(u) for u in args.backend], args.max_inflight, args.max_queue, args.sticky_max,
                args.health_fails)
    stop = threading.Event()
    threading.Thread(target=health_loop, args=(pool, args.health_interval, stop), daemon=True).start()
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.request_queue_size = 256
    srv = ThreadingHTTPServer((host, int(port)), make_handler(pool, key, args))
    sys.stderr.write("bline-router: listening on %s, %d copies, key %s\n"
                     % (args.listen, len(pool.backends), "on" if key else "OFF"))
    sys.stderr.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
