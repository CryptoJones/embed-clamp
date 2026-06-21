<p align="center"><em>Proudly Made in Nebraska. Go Big Red! 🌽 <a href="https://xkcd.com/2347/">https://xkcd.com/2347/</a></em></p>

# embed-clamp

**Stop your local embedding server from 400-ing on oversized RAG chunks — without touching your pipeline or your model.**

A local OpenAI-compatible embedding server (llama.cpp, vLLM, TEI, …) has a **fixed context window**. RAG pipelines (PrivateGPT, LlamaIndex, LangChain, …) routinely send chunks that blow past it — a 600-line code listing, an opcode table, a hex dump — and the embed call just dies:

```
400 - request (18305 tokens) exceeds the available context size (8192 tokens)
```

And there's usually **no clean fix**: raising the server's context OOMs the GPU, and the document chunkers treat those big blocks as *atomic*, so they never get split. One oversized chunk fails the **whole document's** ingest.

`embed-clamp` is a tiny transparent proxy you put **in front of** the embedding server:

```
your RAG pipeline ──▶  embed-clamp  ──▶  embedding server (fixed ctx)
                         │
   small input  ─────────┘  passes through BYTE-IDENTICAL  (zero retrieval impact)
   oversized    ─────────►  split at clean boundaries → embed each piece → POOL into one vector
```

- **Normal inputs pass through unchanged** — cosine 1.0 vs. the raw server, so query embeddings and in-budget chunks are unaffected.
- **Oversized inputs are split** at clean boundaries (line → word → char), each piece is embedded, and the piece vectors are **mean / max / first-pooled** (and optionally re-normalized) into a single vector — the standard long-text embedding technique.
- **Everything else** (model discovery, `/tokenize`, …) is reverse-proxied untouched.
- **Pure standard library.** No dependencies. ~200 lines.

## Quickstart

```sh
# 0. (recommended) probe your server for the right settings — no guessing:
python3 embed_clamp.py --upstream http://127.0.0.1:8082 --check
#   reports whether /tokenize exists, the server's n_ctx, the real single-input
#   limit, and a recommended --max-tokens. Then:

# 1. run it in front of your embedding server (here: a llama.cpp server on :8082)
python3 embed_clamp.py --upstream http://127.0.0.1:8082 --port 8085 --max-tokens 8000

# 2. point your pipeline's embedding base at the proxy instead of the server:
#      OPENAI_EMBEDDING_API_BASE=http://127.0.0.1:8085/v1
```

That's it. Oversized chunks now succeed instead of 400-ing.

See [`RECIPES.md`](RECIPES.md) for copy-paste wiring into PrivateGPT, LlamaIndex,
LangChain, and TEI/vLLM.

### Configuration

Every flag also has an env var (handy for systemd units / containers):

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--upstream` | `EMBED_CLAMP_UPSTREAM` | `http://127.0.0.1:8082` | the real embedding server |
| `--port` | `EMBED_CLAMP_PORT` | `8085` | port embed-clamp listens on |
| `--host` | `EMBED_CLAMP_HOST` | `127.0.0.1` | bind address |
| `--max-tokens` | `EMBED_CLAMP_MAX_TOKENS` | `8000` | largest input sent upstream in one call (keep below the server's ctx) |
| `--pool` | `EMBED_CLAMP_POOL` | `mean` | how to combine sub-chunk vectors: `mean`, `max`, or `first` |
| `--no-normalize` | — | (off) | skip L2-normalizing pooled vectors (use if your embedder isn't normalized) |
| `--approx-chars-per-token` | `EMBED_CLAMP_APPROX_CPT` | `0` (off) | estimate tokens as `len/CPT` instead of calling `/tokenize` — for TEI/vLLM upstreams that lack it (try `4`) |
| `--timeout` | `EMBED_CLAMP_TIMEOUT` | `600` | upstream request timeout (seconds) |
| `--check` | — | — | probe the upstream, print a recommended config, and exit |

### Requirements

The upstream server must expose a **llama.cpp-style `POST /tokenize`**
(`{"content": "..."}` → `{"tokens": [...]}`) so embed-clamp can measure piece sizes
exactly. llama.cpp's `llama-server` provides this out of the box.

> **Give your client enough timeout.** Pooling an oversized chunk means *several* sequential
> upstream embeds, so the proxy can take a while on big inputs. Make sure your RAG pipeline's
> embedding-client timeout is generous (e.g. 600s) or it may disconnect mid-pool.

## How it decides what to split

For each input, embed-clamp measures tokens with the upstream's own tokenizer, but it's
cheap about it: a fast char-length pre-check skips `/tokenize` entirely for clearly-small
inputs, and oversized inputs are grouped by a **calibrated char budget** with only an
`O(pieces)` verification pass — not an `O(lines)` tokenize storm. The result: in-budget
traffic is essentially free, and the embedding server stays the bottleneck (as it should).

## Observability

```sh
curl -s http://127.0.0.1:8085/metrics
# {"embed_requests":42,"inputs":310,"passthrough":297,"pooled":13,"pieces":58, ...}
```

`passthrough` are in-budget inputs sent through untouched; `pooled` are oversized inputs
that got split into `pieces` and combined. **A high `pooled / inputs` ratio is your signal
to fix chunking upstream** — embed-clamp is the safety net, not a substitute for sane chunk
sizes. (`/healthz` reports liveness + the active config.)

## Deploy

- **systemd** (`--user` service): copy [`deploy/embed-clamp.service`](deploy/embed-clamp.service)
  to `~/.config/systemd/user/`, edit the `Environment=` lines, then
  `systemctl --user enable --now embed-clamp`.
- **Docker** (pure stdlib → tiny image):
  ```sh
  docker build -t embed-clamp .
  docker run --rm -p 8085:8085 -e EMBED_CLAMP_UPSTREAM=http://host.docker.internal:8082 embed-clamp
  ```
- **pip / pipx**: `pipx install .` gives you an `embed-clamp` command (see `pyproject.toml`).

## Does pooling actually work?

Pooling is lossy, so verify it earns its place. [`eval_pooling.py`](eval_pooling.py) embeds a
long document with a "needle" near the end both ways and scores a needle query — pooled
should beat head-truncation because truncation never sees the tail:

```sh
python3 eval_pooling.py --clamp http://127.0.0.1:8085 --upstream http://127.0.0.1:8082
```

## Tests

```sh
python3 test_embed_clamp.py      # spins up a mock fixed-ctx server; no GPU/network needed
```

## Secret scanning

Three layers keep credentials from ever reaching a remote — because Codeberg has **no
native push-time secret scanning** (only GitHub flags secrets on push):

- **Local pre-commit hook** — host-agnostic, protects Codeberg *and* GitHub by stopping a
  secret before it enters a commit. Enable once:
  ```sh
  git config core.hooksPath scripts/hooks
  ```
  It runs [gitleaks](https://github.com/gitleaks/gitleaks) on staged changes (local binary
  if installed, else the gitleaks Docker image; no-ops with a hint if neither exists).
- **GitHub Actions** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs gitleaks
  over full history on every push/PR — a backstop to GitHub's own native scanning.
- **Codeberg** ([`.woodpecker.yml`](.woodpecker.yml)) runs the same gitleaks scan on
  Codeberg's Woodpecker CI (enable Woodpecker for the repo first).

To report a vulnerability, see [`SECURITY.md`](SECURITY.md).

## Caveats

- **Pooling is lossy by nature.** A single vector for a 30k-token block is a *summary*; for
  retrieval that's far better than the block being absent, but it is not the same as
  indexing it as many small chunks. If you can fix chunking upstream so blocks never exceed
  ctx, do that too — embed-clamp is the safety net for when you can't.
- embed-clamp does not change *what* your pipeline chunks; it only rescues chunks that
  would otherwise fail to embed.

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Copyright 2026 Aaron K. Clark.

See [`LESSONS-LEARNED.md`](LESSONS-LEARNED.md) for the debugging story that produced this —
several non-obvious gotchas about llama.cpp embeddings, batch-vs-context, and RAG chunkers.
