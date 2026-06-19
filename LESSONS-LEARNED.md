# Lessons learned — getting a code-heavy corpus through a fixed-ctx embedder

These are the non-obvious things that cost real debugging time while backfilling a
RAG corpus of programming/security books (lots of giant code blocks and tables)
through a Qwen3-Embedding-0.6B server running on an 8 GB GPU with an 8192 context.
embed-clamp is the tool that fell out of it; this is the *why*.

## 1. A batch of embeddings shares ONE context budget

The first surprise: with the embedding client batching ~10 chunks per request, the
server rejected the call with `request (17821 tokens) exceeds the available context
size (8192 tokens)`. The chunks were individually fine — but llama.cpp's embedding
endpoint counts **the whole batch against `n_ctx`**, not each input separately.

- Dropping the embedding batch size shrinks each request, but it only helps until a
  *single* chunk exceeds ctx.
- **Empirically: single inputs embed fine right up to the ctx limit; batches of two
  trip it well below.** If you must batch, your effective per-input budget is
  `n_ctx / batch_size`, not `n_ctx`. Batch size 1 is the safe default when inputs are
  near the limit.

## 2. The real wall is *atomic* chunks, not batching

Once batching was ruled out, individual chunks of **22k–30k tokens** still 400'd.
These were single unbroken markdown blocks — code listings, opcode tables, hex dumps.
No batch or ctx setting helps: the 8 GB card can't hold a 30k-token sequence, and the
chunker won't break the block.

## 3. RAG chunkers treat code/tables as atomic and bypass the token splitter

PrivateGPT/LlamaIndex-style "markdown-aware" parsers split on headings/sentences and
then token-limit the pieces — **except** they emit tables (parsed to dataframes) and
fenced code as single atomic nodes that **skip the token splitter entirely**. So the
token-limit you think you set never applies to exactly the blocks that overflow. The
"warn but keep" branch (`logging.warning("split larger than chunk size")` with no
actual split) is a tell that oversized splits survive.

## 4. Re-splitting markdown at the source is fragile

The obvious fix — pre-split the giant blocks in the `.md` — fights markdown:
re-wrapping a code block into smaller fenced blocks **desyncs** any parser that
toggles on ` ``` ` lines, because code content often *contains* backtick runs. A
"longer fence" (CommonMark) helps but the parser's own fence regex still matches the
inner backticks. We made a doc *worse* (max block 10k → 64k tokens) on the first try.

- **Always verify-or-revert** a destructive source transform: re-segment the output,
  and if any block is still over the ceiling, **restore the original**. Never leave a
  document worse than you found it.

## 5. The robust fix lives at the embedding boundary, not in the chunker

Instead of chasing every atomic-node bypass path in the chunker, put a proxy in front
of the embedding server: pass normal inputs through untouched, and for oversized ones,
**split → embed pieces → pool into one vector**. It's model- and pipeline-agnostic,
needs no source mangling, and handles tables, code, and prose uniformly. That's
embed-clamp.

- **Pass-through must be exact.** Verify cosine ≈ 1.0 between proxy and direct output
  for normal inputs, so query embeddings and in-budget chunks are unaffected.
- **Give the client a long timeout.** Pooling = several sequential upstream embeds;
  the pipeline's embed client will disconnect (BrokenPipe) if its timeout is short.
- **Don't tokenize per line.** Measuring every candidate group against `/tokenize`
  made the proxy ~50× slower than the GPU; switch to a calibrated char budget and only
  verify final pieces. Done right, the GPU stays the bottleneck.

## 6. Operational gotchas while backfilling

- **Don't poll your vector DB under heavy ingest load.** Qdrant `points/count`
  queries timed out and read inconsistently while the ingest hammered it — and each
  poll *added* load. Trust total-point growth or the ingest's own summary line.
- **`exact:false` counts over-report.** An approximate count said "90/90 recovered"
  when the truth was ~10; the points-added math (`Δpoints / points-per-doc`) was the
  honest signal.
- **Block-buffered stdout hides progress.** A long-running ingest writing to a file
  shows nothing until ~4 KB accumulates; "0 attempts logged" did not mean "stuck."
- **A client-side timeout is not data loss.** Servers that stream vectors as they
  embed may finish a request the client already gave up on — the data lands anyway.

*Proudly Made in Nebraska. Go Big Red! 🌽 <https://xkcd.com/2347/>*
