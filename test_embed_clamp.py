#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aaron K. Clark
"""Self-test for embed-clamp — runs a mock upstream that 400s on oversized input
(like a real fixed-ctx embedder) and asserts embed-clamp (a) passes small inputs
through byte-identically and (b) makes oversized inputs succeed via sub-chunk pooling.

    python3 test_embed_clamp.py        # exits 0 on success, 1 on failure

No network, no GPU, no dependencies.
"""
import argparse
import contextlib
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import embed_clamp

MOCK_MAX = 50          # mock "context window" in (word-)tokens
MOCK_PORT = 8190
CLAMP_PORT = 8191


def vec(text):
    """Deterministic 4-d embedding so pooling is observable and passthrough is checkable."""
    return [float(len(text)), float(text.count("a")), float(text.count("e")), 1.0]


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _j(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._j(200, {"data": [{"id": "mock"}]})
        if self.path == "/props":
            return self._j(200, {"default_generation_settings": {"n_ctx": MOCK_MAX}})
        self._j(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n)) if n else {}
        if self.path == "/tokenize":
            return self._j(200, {"tokens": list(range(len(body.get("content", "").split())))})
        if self.path == "/v1/embeddings":
            text = body["input"]
            ntok = len(text.split())
            if ntok > MOCK_MAX:
                return self._j(400, {"error": {"code": 400,
                    "message": f"request ({ntok} tokens) exceeds the available context size ({MOCK_MAX} tokens)"}})
            return self._j(200, {"data": [{"embedding": vec(text)}]})
        self._j(404, {})


def serve(server):
    server.serve_forever()


def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, json.load(r)


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, json.load(r)


def main():
    mock = ThreadingHTTPServer(("127.0.0.1", MOCK_PORT), Mock)
    threading.Thread(target=serve, args=(mock,), daemon=True).start()

    embed_clamp.CFG.clear()
    embed_clamp.CFG.update(embed_clamp.build_config(argparse.Namespace(
        upstream=f"http://127.0.0.1:{MOCK_PORT}", max_tokens=MOCK_MAX, pool="mean",
        no_normalize=True, timeout=30, verbose=False)))
    clamp = ThreadingHTTPServer(("127.0.0.1", CLAMP_PORT), embed_clamp.Handler)
    threading.Thread(target=serve, args=(clamp,), daemon=True).start()
    time.sleep(0.3)

    base = f"http://127.0.0.1:{CLAMP_PORT}"
    up = f"http://127.0.0.1:{MOCK_PORT}"
    failures = []

    def check(name, ok):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failures.append(name)

    # 1. small input passes through byte-identical to the upstream
    small = "the quick brown fox jumps"
    _, direct = post(f"{up}/v1/embeddings", {"input": small, "model": "m"})
    sc, prox = post(f"{base}/v1/embeddings", {"input": small, "model": "m"})
    check("small input -> 200", sc == 200)
    check("small input passthrough byte-identical",
          prox["data"][0]["embedding"] == direct["data"][0]["embedding"])

    # 2. oversized input: upstream 400s, clamp 200s with a correct-dim pooled vector
    big = "word " * 200          # 200 word-tokens >> MOCK_MAX
    try:
        post(f"{up}/v1/embeddings", {"input": big, "model": "m"})
        up_400 = False
    except urllib.error.HTTPError as e:
        up_400 = e.code == 400
    check("upstream rejects oversized (400)", up_400)
    sc, prox = post(f"{base}/v1/embeddings", {"input": big, "model": "m"})
    check("clamp accepts oversized (200)", sc == 200)
    check("clamp returns one vector of correct dim",
          len(prox["data"]) == 1 and len(prox["data"][0]["embedding"]) == 4)

    # 3. batch input (small + oversized together)
    sc, prox = post(f"{base}/v1/embeddings", {"input": [small, big], "model": "m"})
    check("batch [small, oversized] -> 200 with 2 vectors",
          sc == 200 and len(prox["data"]) == 2)

    # 4. reverse-proxy passthrough for non-embedding paths
    sc, models = get(f"{base}/v1/models")
    check("GET /v1/models reverse-proxied", sc == 200 and models["data"][0]["id"] == "mock")

    # 5. health endpoint
    sc, h = get(f"{base}/healthz")
    check("GET /healthz", sc == 200 and h["status"] == "ok")

    # 6. metrics reflect the traffic above (>=1 passthrough small, >=1 pooled oversized)
    sc, m = get(f"{base}/metrics")
    check("GET /metrics counts passthrough + pooled",
          sc == 200 and m["passthrough"] >= 1 and m["pooled"] >= 1 and m["pieces"] >= 2)

    # 7. approx-chars-per-token mode splits oversized input WITHOUT calling /tokenize
    embed_clamp.CFG["approx_cpt"] = 5.0          # ~5 chars/token estimate
    try:
        # "word " is 5 chars -> ~1 token/word; 200 words ~ 200 tokens >> MOCK_MAX(50)
        pieces = embed_clamp.split_to_budget("word " * 200)
        check("approx mode splits oversized without /tokenize", len(pieces) > 1)
    finally:
        embed_clamp.CFG["approx_cpt"] = None

    # 8. doctor (--check) probes the upstream and recommends a max-tokens
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = embed_clamp.doctor()
    text = out.getvalue()
    check("doctor() succeeds and recommends --max-tokens",
          rc == 0 and "Recommended:  --max-tokens" in text and "n_ctx" in text)

    print(f"\n{'ALL TESTS PASSED' if not failures else f'{len(failures)} FAILED: {failures}'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
