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

A **first** run downloads ~16 GB of Granite weights from Hugging Face
before the LLM passes its health check. The orchestrator waits up to
`STARTUP_TIMEOUT` seconds (default 1800, i.e. 30 min), polling every 5 s
and printing a heartbeat with the server's last log line every 60 s, so a
slow link never looks like a hang. To make every later start fast — or to
do the big download once on a better connection:

```bash
hf download ibm-granite/granite-4.2-8b                  # ~16 GB, resumable
hf download ibm-granite/granite-embedding-125m-english   # ~250 MB
```

`hf` is the current `huggingface_hub` CLI; on older installs the spelling
is `huggingface-cli download <repo>`. Partial downloads resume, so an
interrupted run loses nothing.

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

| Process | `--gpu-memory-utilization` | ~VRAM | Why |
|---|---|---|---|
| LLM (8B bf16) | 0.65 | ~30 GB | ~16 GB weights + KV cache (16k ctx) + activations |
| Embedder (125M) | 0.15 | ~7 GB | model is tiny; vLLM preallocates pools |
| left free | 0.20 | ~9 GB | CUDA context, NCCL, display, fragmentation |

**On a smaller card (24 GB class: RTX 4090/3090, A10, L4)** the numbers
above do not fit: the 8B model has **16.42 GiB of bf16 weights**, and
0.65 x 24 GB can't even cover them (vLLM then dies with `Available KV
cache memory: -1.5 GiB`). Use instead:

```bash
LLM_GPU_FRACTION=0.85 LLM_MAX_MODEL_LEN=8192 ./deploy/vllm-llm.sh   # 1st
EMBEDDER_GPU_FRACTION=0.05 ./deploy/vllm-embedder.sh                 # 2nd, after LLM is up
```

i.e. ~20 GB for the LLM (weights + ~2 GB KV at 8k ctx), ~1.2 GB for the
embedder, ~10% slack — and start the two servers **sequentially** (LLM
first) so the embedder's early allocation never disturbs the LLM's
memory profiling. If the LLM still reports a negative or tiny KV cache,
drop `LLM_MAX_MODEL_LEN` to 4096 (chunks are ~2k tokens; still ample) or
raise the fraction to 0.88. On a 16 GB card the 8B model no longer fits
at all — switch the LLM to a ~3B Granite (`LLM_MODEL_REPO=...`) or serve
it on a second GPU.

Override per script: `LLM_GPU_FRACTION=0.5 ./deploy/vllm-llm.sh`.
The embedder can share the GPU because `vllm-embedder.sh` sets its own
utilization — vLLM processes coexist on one card as long as the values sum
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
7. **`--gpu-memory-utilization`, not `--gpu-memory-fraction`** — vLLM's
   VRAM cap flag is spelled "utilization" (a 0.0-1.0 share of total VRAM).
   The "fraction" spelling exits with `unrecognized arguments` before any
   weights load — both scripts originally shipped with it and died at
   launch.
8. **Flashinfer sampler JIT at first start** — vLLM's default sampler
   JIT-compiles CUDA kernels on first use (`flashinfer.jit: Building JIT
   module sampling`). In containers without `nvcc`, or where the compile is
   RAM-killed, the build dies and the EngineCore goes with it
   (`RuntimeError: Engine core initialization failed`). `vllm-llm.sh`
   therefore defaults `VLLM_USE_FLASHINFER_SAMPLER=0` (torch sampler, no
   JIT). If your install still trips on a flashinfer attention line, also
   export `VLLM_ATTENTION_BACKEND=FLASH_ATTN` — or make the JIT possible:
   `which nvcc` must answer; if not, `pip install nvidia-cuda-nvcc-cu12`
   and point `CUDA_HOME` at the CUDA prefix.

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
