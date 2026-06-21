#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aaron K. Clark
"""embed-clamp — a transparent, token-aware proxy for OpenAI-compatible embedding servers.

Local embedding servers (llama.cpp, vLLM, TEI, …) have a fixed context window. RAG
pipelines (PrivateGPT, LlamaIndex, LangChain, …) routinely send chunks that exceed it —
giant code blocks, opcode tables, hex dumps — and the embed call just **400s** with
"input exceeds the available context size". There is usually no clean knob: raising the
server ctx OOMs the card, and the chunkers treat those blocks as atomic.

embed-clamp sits in front of the embedding server and makes the problem disappear:

  * Inputs that already fit pass through **byte-identical** (zero retrieval impact).
  * Inputs over the budget are split at clean boundaries (line → word → char), each
    piece is embedded, and the piece vectors are **pooled** (mean / max / first) and
    optionally re-normalized into a single vector — the standard long-text technique.
  * Every other request (model discovery, /tokenize, …) is reverse-proxied untouched.

Drop-in, model-agnostic, pure standard library (no dependencies).

    embed-clamp --upstream http://127.0.0.1:8082 --port 8085 --max-tokens 8000
    # then point your pipeline's embedding base at:  http://127.0.0.1:8085/v1

Requires the upstream server to expose llama.cpp-style POST /tokenize
({"content": "..."} -> {"tokens": [...]}) so piece sizes can be measured exactly.
"""
import argparse
import json
import math
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG: dict = {}

# Lightweight operational counters (see GET /metrics). Pooling a lot is the signal
# to go fix your chunker upstream — embed-clamp is the safety net, not the plan.
STATS: dict = {"embed_requests": 0, "inputs": 0, "passthrough": 0, "pooled": 0, "pieces": 0}
_STATS_LOCK = threading.Lock()


def _post(path: str, obj: dict, timeout: int):
    req = urllib.request.Request(
        CFG["upstream"] + path, data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(path: str):
    with urllib.request.urlopen(CFG["upstream"] + path, timeout=CFG["timeout"]) as r:
        return json.load(r)


def ntok(text: str) -> int:
    """Token count for `text`. Exact via the upstream's own tokenizer (POST /tokenize);
    or an estimate (len / chars-per-token) when --approx-chars-per-token is set, for
    servers like TEI/vLLM that don't expose a llama.cpp-style /tokenize."""
    if not text or not text.strip():
        return 0
    cpt = CFG.get("approx_cpt")
    if cpt:
        return math.ceil(len(text) / cpt)
    return len(_post("/tokenize", {"content": text}, CFG["timeout"]).get("tokens", []))


def embed_one(text: str, model: str):
    return _post("/v1/embeddings", {"input": text, "model": model}, CFG["timeout"])["data"][0]["embedding"]


def _char_chunks(s: str, n: int):
    n = max(200, n)
    return [s[i:i + n] for i in range(0, len(s), n)] or [s]


def split_to_budget(text: str):
    """Split text into <=max_tokens pieces, grouping by a calibrated char budget and
    only calling /tokenize to (a) decide if oversized and (b) verify final pieces —
    O(pieces) token calls, not O(lines)."""
    mt = CFG["max_tokens"]
    if len(text) <= mt:                 # tokens <= chars for BPE -> definitely fits
        return [text]
    n = ntok(text)
    if n <= mt:
        return [text]
    cpt = max(1.5, len(text) / n)       # chars per token, calibrated from one call
    bud = int(mt * 0.9 * cpt)
    out, cur, clen = [], [], 0
    for line in text.splitlines(keepends=True):
        if len(line) > bud:             # a single monster line
            if cur:
                out.append("".join(cur)); cur, clen = [], 0
            out.extend(_char_chunks(line, bud))
            continue
        if clen + len(line) > bud and cur:
            out.append("".join(cur)); cur, clen = [line], len(line)
        else:
            cur.append(line); clen += len(line)
    if cur:
        out.append("".join(cur))
    safe = []                           # verify; hard-split the rare straggler
    for p in out:
        if ntok(p) <= mt:
            safe.append(p)
        else:
            safe.extend(_char_chunks(p, int(bud * 0.6)))
    return safe or [text]


def pool(vecs):
    strat = CFG["pool"]
    if strat == "first":
        out = list(vecs[0])
    elif strat == "max":
        out = [max(v[i] for v in vecs) for i in range(len(vecs[0]))]
    else:  # mean
        out = [sum(v[i] for v in vecs) / len(vecs) for i in range(len(vecs[0]))]
    if CFG["normalize"] and strat != "first":
        norm = math.sqrt(sum(x * x for x in out)) or 1.0
        out = [x / norm for x in out]
    return out


def embedding_for(text: str, model: str):
    pieces = split_to_budget(text)
    with _STATS_LOCK:
        STATS["inputs"] += 1
        if len(pieces) == 1:
            STATS["passthrough"] += 1
        else:
            STATS["pooled"] += 1
            STATS["pieces"] += len(pieces)
    if len(pieces) == 1:
        return embed_one(pieces[0], model)
    return pool([embed_one(p, model) for p in pieces])


def _count(text: str) -> int:
    """Token count for the probe, tolerant of a missing /tokenize (falls back to words)."""
    try:
        return len(_post("/tokenize", {"content": text}, CFG["timeout"]).get("tokens", []))
    except Exception:  # noqa: BLE001
        return len(text.split())


def _probe_embed_limit(model: str) -> int:
    """Grow a single input until the server rejects it; return ~the largest token count
    that still embedded. This is the real wall — it can differ from the advertised n_ctx."""
    word, n, last = "lorem ipsum dolor sit amet ", 16, 0
    for _ in range(16):                 # exponential; breaks on the first rejection
        text = word * n
        try:
            embed_one(text, model)
        except Exception:  # noqa: BLE001 — the upstream 400 we're hunting for
            break
        last, n = _count(text), n * 2
    return last


def doctor() -> int:
    """Probe the upstream and print a recommended embed-clamp configuration (--check)."""
    up = CFG["upstream"]
    print(f"embed-clamp --check   upstream = {up}\n")

    try:
        models = _get("/v1/models")
        ids = [m.get("id") for m in models.get("data", []) if m.get("id")]
        print(f"[ OK ] reachable; models: {', '.join(ids) or '(none advertised)'}")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] upstream not reachable at {up}: {e}")
        return 1

    exact = False
    try:
        t = _post("/tokenize", {"content": "embed-clamp tokenize probe"}, CFG["timeout"])
        exact = isinstance(t.get("tokens"), list) and len(t["tokens"]) > 0
    except Exception:  # noqa: BLE001
        exact = False
    if exact:
        print("[ OK ] POST /tokenize present — exact token counting available")
    else:
        print("[WARN] POST /tokenize MISSING — pass --approx-chars-per-token 4 "
              "(TEI/vLLM have no llama.cpp-style /tokenize)")

    nctx = None
    try:
        props = _get("/props")
        nctx = props.get("default_generation_settings", {}).get("n_ctx") or props.get("n_ctx")
    except Exception:  # noqa: BLE001
        nctx = None
    if nctx:
        print(f"[ OK ] server n_ctx = {nctx} (from /props)")

    model = ids[0] if ids else "embedding"
    limit = _probe_embed_limit(model)
    if limit:
        print(f"[ OK ] largest single input that embeds ~ {limit} tokens (empirical)")

    cap = limit or nctx or CFG["max_tokens"]
    rec = int(cap * 0.95)
    tail = "" if exact else "  --approx-chars-per-token 4"
    print(f"\nRecommended:  --max-tokens {rec}{tail}")
    print("Note: llama.cpp counts a whole BATCH against n_ctx, not each input. If your")
    print(f"      client batches, keep batch_size * input_tokens <= {cap} "
          "(batch_size=1 is safest near the limit).")
    return 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        if CFG.get("verbose"):
            super().log_message(*a)

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client gave up (e.g. its own timeout) — nothing to do

    def _reverse_proxy(self):
        length = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(length) if length else None
        req = urllib.request.Request(CFG["upstream"] + self.path, data=data,
                                     method=self.command,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=CFG["timeout"]) as r:
                self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())

    def do_GET(self):
        if self.path.rstrip("/") in ("/healthz", "/embed-clamp/health"):
            return self._send(200, {"status": "ok", "upstream": CFG["upstream"],
                                    "max_tokens": CFG["max_tokens"], "pool": CFG["pool"]})
        if self.path.rstrip("/") in ("/metrics", "/embed-clamp/metrics"):
            with _STATS_LOCK:
                snap = dict(STATS)
            return self._send(200, {**snap, "upstream": CFG["upstream"],
                                    "max_tokens": CFG["max_tokens"], "pool": CFG["pool"]})
        self._reverse_proxy()

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/embeddings":
            return self._reverse_proxy()
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}
        model = body.get("model", "embedding")
        inp = body.get("input", "")
        texts = inp if isinstance(inp, list) else [inp]
        with _STATS_LOCK:
            STATS["embed_requests"] += 1
        try:
            data = [{"object": "embedding", "index": i, "embedding": embedding_for(t, model)}
                    for i, t in enumerate(texts)]
            self._send(200, {"object": "list", "data": data, "model": model,
                             "usage": {"prompt_tokens": 0, "total_tokens": 0}})
        except Exception as e:  # noqa: BLE001 — surface upstream/proxy failures to the client
            self._send(500, {"error": {"message": f"embed-clamp: {e}", "type": "proxy_error"}})


def build_config(args):
    return {
        "upstream": args.upstream.rstrip("/"),
        "max_tokens": args.max_tokens,
        "pool": args.pool,
        "normalize": not args.no_normalize,
        "timeout": args.timeout,
        "verbose": args.verbose,
        "approx_cpt": getattr(args, "approx_chars_per_token", 0) or None,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Token-aware proxy for OpenAI-compatible embedding servers.")
    p.add_argument("--upstream", default=os.environ.get("EMBED_CLAMP_UPSTREAM", "http://127.0.0.1:8082"),
                   help="upstream embedding server base URL (default %(default)s)")
    p.add_argument("--host", default=os.environ.get("EMBED_CLAMP_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("EMBED_CLAMP_PORT", "8085")))
    p.add_argument("--max-tokens", type=int, default=int(os.environ.get("EMBED_CLAMP_MAX_TOKENS", "8000")),
                   help="largest input (tokens) to send upstream in one call (default %(default)s)")
    p.add_argument("--pool", choices=("mean", "max", "first"),
                   default=os.environ.get("EMBED_CLAMP_POOL", "mean"),
                   help="how to combine sub-chunk vectors for oversized inputs (default %(default)s)")
    p.add_argument("--no-normalize", action="store_true",
                   help="do NOT L2-normalize pooled vectors (use if your embedder is not normalized)")
    p.add_argument("--approx-chars-per-token", type=float,
                   default=float(os.environ.get("EMBED_CLAMP_APPROX_CPT", "0") or 0),
                   help="estimate tokens as len/CPT instead of calling /tokenize "
                        "(for TEI/vLLM that lack llama.cpp /tokenize; try 4)")
    p.add_argument("--timeout", type=int, default=int(os.environ.get("EMBED_CLAMP_TIMEOUT", "600")))
    p.add_argument("--check", action="store_true",
                   help="probe the upstream, print a recommended config, and exit")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    CFG.clear()
    CFG.update(build_config(args))
    if args.check:
        return doctor()
    mode = f"approx_cpt={CFG['approx_cpt']}" if CFG["approx_cpt"] else "tokenize=upstream"
    print(f"embed-clamp :{args.port} -> {CFG['upstream']}  "
          f"(max_tokens={CFG['max_tokens']}, pool={CFG['pool']}, normalize={CFG['normalize']}, {mode})")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        with _STATS_LOCK:
            print(f"\nembed-clamp stats: {dict(STATS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
