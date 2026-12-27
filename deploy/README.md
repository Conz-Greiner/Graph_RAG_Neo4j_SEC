# Local Model Deployment (vLLM + IBM Granite)

This directory contains the scripts that serve the two models used by the
demo **entirely on your own GPU** — no OpenAI API key, no data leaving the
machine, $0 per run:

| Role | Model | Server | Default port |
|---|---|---|---|
| Extraction + answer synthesis | Granite 4.2 8B (chat) | `vllm-llm.sh` | 8000 |
| Embeddings (768-dim, 512-token window) | granite-embedding-125m-english | `vllm-embedder.sh` | 8002 |

Both expose an **OpenAI-compatible API** (`/v1/chat/completions`,
`/v1/embeddings`, `/v1/models`), which is why the same codebase runs against
hosted OpenAI or local vLLM with only env changes (`docs/adr/0004-local-vllm-models.md`).

## Quickstart (single GPU)

```bash
pip install vllm            # >= 0.10 for --runner pooling
./deploy/vllm-single-gpu.sh # starts BOTH servers, waits until healthy
```

Then point the two consumers at them:

```bash
# .env  (Python pipeline: fetch -> load_graph -> tests/eval)
OPENAI_API_KEY=vllm-dummy
OPENAI_BASE_URL=http://localhost:8000/v1
EMBEDDING_BASE_URL=http://localhost:8002/v1
EXTRACTION_MODEL=granite-4.2-8b
EMBEDDING_MODEL=granite-embedding-125m-english
EMBEDDING_DIM=768
EMBEDDING_MAX_CHARS=1500
EVIDENCE_OVERLAP_WORDS=3

# ui/.env  (Next.js runtime)
LLM_API_BASE_URL=http://localhost:8000/v1
EMBEDDER_API_BASE_URL=http://localhost:8002/v1
```

The exact served model name doesn't matter much: both the TS runtime
(`src/lib/backend.ts`) and `scripts/load_graph.py` discover the running
model via `GET /v1/models` — set `--served-model-name` overrides only if
you serve multiple models on one endpoint.

## Memory budget (single A40, 46 GB)

| Process | `--gpu-memory-fraction` | ~VRAM | Why |
|---|---|---|---|
| LLM (8B bf16) | 0.65 | ~30 GB | ~16 GB weights + KV cache (16k ctx) + activations |
| Embedder (125M) | 0.15 | ~7 GB | model is tiny; vLLM preallocates pools |
| left free | 0.20 | ~9 GB | CUDA context, NCCL, display, fragmentation |

Override per script: `LLM_GPU_FRACTION=0.5 ./deploy/vllm-llm.sh`.
The embedder can share the GPU because `vllm-embedder.sh` sets its own
fraction — vLLM processes coexist on one card as long as the fractions sum
to <= ~0.8 plus a safety margin.

## Gotchas encoded in these scripts

Each of these cost a debugging session; the scripts fix them by default.

1. **`--tool-call-parser granite` + `--enable-auto-tool-choice`** — vLLM's
   OpenAI server needs Granite's *native* tool-call syntax registered, or it
   rejects the model at startup when it detects a Granite chat template.
2. **`--runner pooling`** (embedder) — the modern spelling of the old
   `--task embed`. On vLLM < 0.10 swap it back.
3. **`--max-model-len 512`** (embedder) — granite-embedding's native window.
   Inputs longer than that are *rejected*, not truncated — so both runtimes
   truncate to 1500 chars before calling `/v1/embeddings`.
4. **Thinking mode** — Granite 4.x may emit `<think>...</think>` blocks.
   The TS runtime suppresses it per request with a **top-level**
   `chat_template_kwargs: { enable_thinking: false }` in the JSON body (it
   is a vLLM server field, NOT an OpenAI SDK `extra_body` convention).
5. **Instructor MD_JSON (Python extraction)** — Granite does not reliably
   support OpenAI-style function calling, so `scripts/load_graph.py`
   switches `instructor` to `Mode.MD_JSON` (JSON in a fenced code block)
   whenever `OPENAI_BASE_URL` is set.
6. **Evidence paraphrase** — Granite paraphrases `evidence_span`s instead of
   quoting verbatim, so local mode relaxes the grounding check to
   >= 3 overlapping words (`EVIDENCE_OVERLAP_WORDS=3`).

## Ports

- `8000` — LLM (vLLM default)
- `8001` — **avoid**: commonly taken by nginx on GPU boxes
- `8002` — embedder

## Choosing models

The scripts read `LLM_MODEL_REPO` / `EMBEDDER_MODEL_REPO`, so any
OpenAI-compatible chat or pooling model works. Constraints for this demo:
extraction needs reliable JSON output (Granite 4.x is instruction-tuned for
it), the embedder must be 768-dim *if the vector index was created for it*
(see `scripts/clean_neo4j.py --index` when switching), and the corpus is
English (the `-english` embedder is fine for 10-Ks).
