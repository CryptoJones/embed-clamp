#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aaron K. Clark
"""eval_pooling — does embed-clamp's pooling actually beat the alternatives?

When a chunk is too big for the embedder you have three choices: drop it (it's absent
from the index — worst), truncate it to ctx (only the HEAD gets represented), or pool
sub-chunk vectors (embed-clamp — the whole block contributes). This script makes that
trade-off measurable instead of taking it on faith.

It builds a long document with a distinctive "needle" sentence near the END, then embeds
the document two ways and scores a needle query against each:

  * POOLED    — the full document through embed-clamp (the proxy splits + pools it)
  * TRUNCATED — the document cut to the head that fits, embedded directly upstream

A pooled vector should score the tail-needle query clearly higher than a truncated one,
which never saw the tail. Run your real embedding server + embed-clamp, then:

    python3 eval_pooling.py --clamp http://127.0.0.1:8085 --upstream http://127.0.0.1:8082

Pure standard library; talks plain HTTP to both endpoints.
"""
import argparse
import json
import math
import sys
import urllib.request

NEEDLE = "The sentinel named Zephyr alone guards the obsidian vault key beneath the north cistern."
NEEDLE_QUERY = "Who guards the obsidian vault key?"
HEAD_QUERY = "What does the introduction say about indexing throughput?"
HEAD_TOPIC = ("Introduction. This document discusses indexing throughput, batch sizing, "
              "and embedding latency across a retrieval pipeline. ")
FILLER = ("Routine operational prose about caches, shards, and compaction windows that "
          "carries little distinctive signal but consumes context budget. ")


def post(base, path, obj):
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def get(base, path):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=30) as r:
        return json.load(r)


def embed(base, text, model):
    return post(base, "/v1/embeddings", {"input": text, "model": model})["data"][0]["embedding"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


def main(argv=None):
    p = argparse.ArgumentParser(description="Measure embed-clamp pooling vs head-truncation.")
    p.add_argument("--clamp", default="http://127.0.0.1:8085", help="embed-clamp proxy base")
    p.add_argument("--upstream", default="http://127.0.0.1:8082", help="raw embedding server base")
    p.add_argument("--model", default="embedding")
    p.add_argument("--repeat", type=int, default=400, help="filler blocks (grow until doc >> ctx)")
    args = p.parse_args(argv)

    # max_tokens the proxy enforces -> the head that truncation can keep (~4 chars/token).
    max_tokens = get(args.clamp, "/healthz").get("max_tokens", 8000)
    head_chars = max_tokens * 4

    doc = HEAD_TOPIC + FILLER * args.repeat + " " + NEEDLE
    truncated = doc[:head_chars]
    if NEEDLE in truncated:
        print(f"note: doc fits in {max_tokens} tokens — raise --repeat to force pooling.")

    print(f"doc ~{len(doc)} chars, truncation keeps first ~{head_chars} chars "
          f"(needle in truncated head: {NEEDLE in truncated})\n")

    v_pooled = embed(args.clamp, doc, args.model)         # full doc, split+pooled by the proxy
    v_trunc = embed(args.upstream, truncated, args.model)  # head only, fits upstream directly

    rows = []
    for label, query in (("needle (tail)", NEEDLE_QUERY), ("intro (head)", HEAD_QUERY)):
        q = embed(args.upstream, query, args.model)
        rows.append((label, cosine(q, v_pooled), cosine(q, v_trunc)))

    print(f"{'query':<16}{'POOLED':>10}{'TRUNCATED':>12}{'  winner'}")
    for label, cp, ct in rows:
        win = "pooled" if cp > ct else "truncated" if ct > cp else "tie"
        print(f"{label:<16}{cp:>10.4f}{ct:>12.4f}  {win}")

    needle_cp, needle_ct = rows[0][1], rows[0][2]
    ok = needle_cp > needle_ct
    print(f"\n{'PASS' if ok else 'FAIL'}: pooling {'beats' if ok else 'does NOT beat'} "
          f"truncation on the tail-needle query "
          f"(+{needle_cp - needle_ct:.4f}).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
