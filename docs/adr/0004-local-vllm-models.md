# ADR 0004: Local vLLM models (IBM Granite) alongside hosted OpenAI

- Status: Accepted
- Date: 2026-12-27
- Context: Phase 2 of the demo roadmap

## Context

Phase 1 used hosted OpenAI models end-to-end: `gpt-4o-mini` for
closed-ontology extraction, `gpt-4o` for synthesis, and
`text-embedding-3-small` for the vector index. That works and costs ~$1-2
per full load — but the target audience for this demo (financial /
compliance-adjacent teams) has two recurring objections:

1. **Data residency** — SEC filings are public, but the *queries* reveal
   what the analyst is researching. Some shops simply cannot send queries
   to a third-party API.
2. **Reproducibility** — a portfolio demo should run for a client on a
   GPU box with zero external dependencies, and re-run identically months
   later without API drift or key expiry.

The question: swap everything to local models, or keep two stacks?

## Decision

**One codebase, OpenAI-compatible endpoints, switchable by env vars.**

- Every LLM/embedding call goes through the OpenAI SDK's
  `base_url` mechanism. Hosted mode: leave `OPENAI_BASE_URL` empty.
  Local mode: point it at a vLLM server (Granite 4.2 8B on :8000) and
  point `EMBEDDING_BASE_URL` at the embedder server
  (granite-embedding-125m-english on :8002).
- Local models (IBM Granite family):
  - Chat + extraction: **Granite 4.2 8B** — instruction-tuned, strong
    JSON discipline, Apache-2-weighted licensing, and small enough to
    coexist with the embedder on one A40.
  - Embeddings: **granite-embedding-125m-english** — 768-dim, 512-token
    window, purpose-built for English retrieval, tiny memory footprint.
- The Next.js runtime (`ui/src/lib/backend.ts`) never used the Python
  stack anyway — it talks to vLLM and Neo4j directly, with model names
  auto-discovered from `GET /v1/models` at startup.

Consequences for the pipeline — each is a real difference in model
behavior, each is handled explicitly (not hidden):

| Difference | Handling |
|---|---|
| Granite doesn't reliably support OpenAI function calling | `instructor` switches to `Mode.MD_JSON` (JSON in a fenced block) when `OPENAI_BASE_URL` is set — in `scripts/load_graph.py` |
| Granite paraphrases `evidence_span` instead of quoting verbatim | Evidence grounding check relaxes from verbatim-substring to >=3 overlapping words (`EVIDENCE_OVERLAP_WORDS`) — in `graph.py::_evidence_supported` |
| Embedder has a 512-token window; long inputs are rejected, not truncated | Both runtimes truncate embedding input to 1500 chars (`EMBEDDING_MAX_CHARS` in Python; `text.slice(0, 1500)` in TS) |
| Granite 4.x can emit thinking-reasoning blocks ahead of the answer | TS runtime sends a **top-level** `chat_template_kwargs: { enable_thinking: false }` field (a vLLM server field, not an OpenAI SDK `extra_body` convention) |
| 768-dim embeddings vs 1536-dim | Vector index dimension comes from `EMBEDDING_DIM`; `scripts/clean_neo4j.py --index` wipes it before switching embedders |
| vLLM needs Granite's tool-call syntax registered at startup | `--tool-call-parser granite --enable-auto-tool-choice` in `deploy/vllm-llm.sh` |

VRAM budget on one A40 (46 GB): LLM 65% (~30 GB: 16 GB weights + KV cache),
embedder 15% (~7 GB), 20% headroom for CUDA/NCCL. All encoded in
`deploy/vllm-single-gpu.sh` with env-var overrides.

## Alternatives considered

- **Ollama instead of vLLM.** Simpler ops, but no OpenAI-compatible
  `/v1/models` discovery, weaker concurrent-batch throughput, and
  embedding-model serving was flaky at demo time. vLLM is the standard
  production serving layer — the better portfolio signal.
- **Qwen 2.5 / Llama 3.1 8B instead of Granite.** All are viable; Granite
  won on JSON discipline for extraction and the matched-family embedding
  model. Any of them work with the same scripts (`LLM_MODEL_REPO` env).
- **A single vLLM server serving both LLM and embeddings.** Possible in
  newer vLLM (one process, two models) but splits the memory budget
  management into vLLM internals; two processes with explicit fractions
  is easier to reason about and demo.
- **Keep hosted-OpenAI-only.** Rejected: the data-residency story is a
  first-class demo feature, and the dual-mode design cost ~1 day.

## Consequences

- The demo now runs in two modes with the SAME code: hosted OpenAI
  (fastest setup, ~$3-4 per full run) or fully local (A40 GPU, $0,
  no egress). `.env.example` documents both blocks.
- Two behavioral accommodations (MD_JSON, evidence-overlap) mean the
  local mode's extraction quality is slightly lower than gpt-4o-mini's;
  acceptable for a demo, and the eval notebook measures it either way.
- `uv.lock` and the Python tests remain endpoint-agnostic: all 76 tests
  mock the network, so CI never needs a GPU or an API key.
