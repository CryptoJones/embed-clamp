<p align="center"><em>Proudly Made in Nebraska. Go Big Red! 🌽</em></p>

# pipeline — the RAG ingestion toolchain embed-clamp was born from

These are the scripts that drive a local [PrivateGPT](https://github.com/zylon-ai/private-gpt)
RAG corpus end-to-end: **PDF → Markdown → token-bounded chunks → embedded into Qdrant**.
[embed-clamp](../) (the proxy in the repo root) is the safety net that sits in front of the
embedding server in this exact pipeline — this folder is the real-world rig that produced it.

Everything here is environment-specific (paths, GPU UUIDs, ports for one homelab box). Treat
it as a **worked reference**, not a turnkey tool — read a script before you run it.

## The stages

| Script | Stage | What it does |
|---|---|---|
| `preprocess.py` | 1. Convert | Runs [marker](https://github.com/datalab-to/marker) on the GPU to turn each source PDF into Markdown. Idempotent via a sha manifest. |
| `convert_nonpdf.sh` | 1b. Normalize | Converts non-PDF source docs to PDF first so marker can handle them. |
| `split_oversize.py` | 2. Bound (coarse) | Slices any single NLTK "sentence" larger than the embedder window (a mangled table / hex dump marker emitted as one unbroken run) into safe pieces. |
| `hard_split.py` | 2b. Bound (structure-aware) | The better splitter: blank-line + fenced-code segmentation, token-budgeted, re-fences code longer than any inner backtick run, then **re-segments and verifies** — reverts the file if any block still exceeds the hard ceiling, so a doc is never left worse than it started. |
| `serve-pgpt.sh` | 3. Serve | Brings up the PrivateGPT API (with embed-clamp in front of the embedder). |
| `sync_manifest.py` | 4a. Reconcile | Marks every doc already present in Qdrant as *done at its current hash*, so re-running doesn't needlessly re-embed. Run **before** ingest. |
| `bulk-ingest.py` | 4b. Ingest | Walks `documents/`, one collection per top-level subfolder, sha-manifest idempotent. **Purges a doc's existing vectors before (re)ingesting it** (see below). |
| `resilient_ingest.sh` | 4c. Drive | Wave loop that rides over PrivateGPT OOM-restarts: wait-for-health → `sync_manifest` → `bulk-ingest`, until coverage is complete or stalls. |
| `autorun.sh` / `process-newdocs.sh` / `shard-run.sh` | Orchestration | Detached end-to-end runners (survive reboots) for a full run, an incremental new-docs run, and a multi-GPU sharded marker sweep. |
| `eval.py` + `evalset.example.jsonl` | 5. Eval | Tiny grounded-QA harness to sanity-check retrieval/answer quality. |

The intended order: `preprocess.py` → `split_oversize.py`/`hard_split.py` → start the server →
`sync_manifest.py` → `bulk-ingest.py` (usually via `resilient_ingest.sh`).

## Why `bulk-ingest.py` purges before every ingest

> The bug that motivated extracting these scripts.

`bulk-ingest.py` originally only deleted a document's old vectors **if that document was
already in its local manifest**. But a doc can have points in Qdrant while *absent* from the
manifest — e.g. an ingest that succeeded server-side but whose client call timed out or hit a
PrivateGPT OOM-restart, so the client recorded it as *failed* and never wrote a manifest entry.

A resilient wave loop then re-attempts every such doc **without deleting the partial copy
first**, appending a second full set of chunks. Across ~40 retry waves this ballooned one
collection to **1.7M points for ~250 docs — a median of ~7,000 points/doc, one book at 34,000** —
the same documents re-chunked and re-embedded over and over.

The fix is to make ingestion idempotent at the vector level: **always purge an artifact's
existing vectors first, unconditionally.** Delete is a cheap no-op when the artifact has no
points, so doing it on every ingest is safe — and re-running can never duplicate again, no
matter how many waves crash and retry.

```python
# Purge any existing vectors for this artifact FIRST, ALWAYS — not just when it's
# in our manifest. Re-ingesting a doc that already has points (from a prior ingest
# whose client call timed out / hit a pgpt OOM-restart) without deleting appends a
# second full copy; across retry waves this ballooned the collection ~8x.
try: api(a.base, "/v1/artifacts/delete", {"collection": coll, "artifact": art}, 60)
except Exception: pass
```

**Lesson:** any retry-driven ingest must be idempotent against *Qdrant's* state, not just the
driver's own bookkeeping — the manifest can lie about what actually landed.

## License

Apache-2.0, same as the rest of the repo — see [`../LICENSE`](../LICENSE).
Copyright 2026 Aaron K. Clark.
