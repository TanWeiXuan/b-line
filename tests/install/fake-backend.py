#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# A stand-in for one B-Line server, for the install and router tests: /health, /v1/models, /v1/chat/completions
# (JSON and SSE). A user message containing SLOW takes 1.5 s; DIE ends the process. Answers carry X-Backend: NAME.
# --served ID: as the real server, a request that names another model gets 404 (without it any name is taken).
import argparse, json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--name", default="b")
ap.add_argument("--key-file")
ap.add_argument("--slow", type=float, default=1.5)
ap.add_argument("--served")
a = ap.parse_args()
key = open(a.key_file).read().strip() if a.key_file else None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *x): pass

    def _ok(self):
        if key and self.headers.get("Authorization") != "Bearer " + key:
            b = b'{"error":"unauthorized"}'
            self.send_response(401); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            return False
        return True

    def _json(self, obj, status=200):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json"); self.send_header("X-Backend", a.name)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_OPTIONS(self):   # as the real server: a CORS preflight is answered before the key check
        self.send_response(204); self.send_header("Content-Length", "0"); self.end_headers()

    def do_HEAD(self):
        b = json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b"}]}).encode()
        if not self._ok(): return
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            return self._json({"ok": True})
        if not self._ok(): return
        if self.path == "/v1/models":
            return self._json({"object": "list", "data": [{"id": a.served or "qwen4-35b-a3b", "object": "model", "owned_by": a.name}]})
        self._json({"error": "nf"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        if not self._ok(): return
        d = json.loads(body or b"{}")
        if a.served and d.get("model") and d["model"] != a.served:
            return self._json({"error": {"message": "The model `%s` does not exist." % d["model"], "type": "NotFoundError"}}, 404)
        text = json.dumps(d.get("messages", ""))
        if "DIE" in text: os._exit(1)
        if "SLOW" in text: time.sleep(a.slow)
        if d.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream"); self.send_header("X-Backend", a.name)
            self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            def chunk(s):
                b = s.encode(); self.wfile.write(b"%x\r\n" % len(b) + b + b"\r\n"); self.wfile.flush()
            for i in range(4):
                chunk("data: " + json.dumps({"choices": [{"delta": {"content": "w%d " % i}}], "backend": a.name}) + "\n\n")
                time.sleep(0.15)
            chunk("data: [DONE]\n\n"); self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
            return
        self._json({"choices": [{"message": {"role": "assistant", "content": "hello from " + a.name}}], "backend": a.name})


ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer((a.host or "127.0.0.1", a.port), H).serve_forever()
