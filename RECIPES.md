# Recipes — wiring embed-clamp into common RAG pipelines

embed-clamp is an OpenAI-compatible embedding endpoint. Anything that lets you point its
embedding base URL at a custom host can use it: run embed-clamp in front of your server,
then set the pipeline's embedding base to `http://<host>:8085/v1` instead of the server's.

**First, find your numbers** (don't guess `--max-tokens`):

```sh
python3 embed_clamp.py --upstream http://127.0.0.1:8082 --check
```

It tells you whether `/tokenize` exists, the server's `n_ctx`, the empirical single-input
limit, and a recommended `--max-tokens`. Then start the proxy with that value.

---

## PrivateGPT (zylon-ai/private-gpt)

PrivateGPT reads `OPENAI_EMBEDDING_API_BASE`. Point it at the proxy:

```sh
export OPENAI_EMBEDDING_API_BASE=http://127.0.0.1:8085/v1
# PGPT_EMBED_DIM / PGPT_EMBEDDING_DEFAULT stay exactly as they were — the vector
# dimension is unchanged; embed-clamp only rescues oversized inputs.
```

Keep the embedding **batch size at 1** when chunks run near ctx (a llama.cpp batch shares
one ctx budget — see `LESSONS-LEARNED.md` §1). Give the embed client a long timeout (600s);
pooling an oversized block is several sequential upstream embeds.

## LlamaIndex

```python
from llama_index.embeddings.openai import OpenAIEmbedding

embed_model = OpenAIEmbedding(
    api_base="http://127.0.0.1:8085/v1",
    api_key="sk-no-key-needed",      # local servers ignore it
    model_name="qwen3-embed",        # your upstream model id
    timeout=600,                     # pooling is multi-call; don't disconnect mid-pool
    embed_batch_size=1,              # near ctx, batch>1 trips the shared budget
)
```

## LangChain

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    base_url="http://127.0.0.1:8085/v1",
    api_key="sk-no-key-needed",
    model="qwen3-embed",
    timeout=600,
    chunk_size=1,                    # OpenAIEmbeddings batch size; keep 1 near ctx
    check_embedding_ctx_length=False,  # let embed-clamp own the length handling
)
```

## Upstreams without `/tokenize` (TEI, vLLM)

embed-clamp measures piece sizes with the upstream's llama.cpp-style `POST /tokenize`.
Hugging Face TEI and vLLM don't expose that, so run in estimate mode:

```sh
python3 embed_clamp.py --upstream http://127.0.0.1:8080 --approx-chars-per-token 4
```

`--check` will tell you when this is needed (it reports `/tokenize MISSING`). Pick the
chars-per-token for your tokenizer (~4 for English BPE; lower for code-heavy corpora).
The split is then approximate, with a safety margin already baked into the budget.

## Observability

```sh
curl -s http://127.0.0.1:8085/metrics
# {"embed_requests":..,"inputs":..,"passthrough":..,"pooled":..,"pieces":.., ...}
```

A high `pooled` / `inputs` ratio means many chunks exceed ctx — the signal to fix chunking
upstream. embed-clamp is the safety net, not a substitute for sane chunk sizes.

---

*Proudly Made in Nebraska. Go Big Red! 🌽 <https://xkcd.com/2347/>*
