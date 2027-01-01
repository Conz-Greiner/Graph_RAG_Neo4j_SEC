# Changelog

All notable changes to this project. Format follows
[Keep a Changelog](https://keepachangelog.com/); versioning is SemVer-ish
(this is a demo, so releases mark phases rather than API contracts).

## [1.0.2] — 2026-12-31

### Removed
- **Langfuse is gone entirely**: the `langfuse` dependency, the
  `telemetry.py` module, `LANGFUSE_*` settings fields, the UI's "Langfuse
  trace link" toggle, and the `.env.example` block. Rationale (ADR 0005):
  with no keys configured the SDK's `@observe` decorator printed
  `Authentication error: Langfuse client initialized without public_key`
  once per SEC chunk during ingestion (~300 warnings for a 295-chunk
  load); a cloud account + outbound trace payloads contradict the
  local-first deployment (ADR 0004); and self-hosted Langfuse / OTel+
  Grafana stacks need Docker + far more than the demo box's ~2.5 GB RAM.

### Added
- **Self-contained tracing** (`sec_graphrag.tracing` + `ui/src/lib/tracing.ts`):
  one append-only JSONL event log (`data/traces/traces.jsonl`) shared by
  the Python pipeline and the Node ask runtime. Stages: `agent.start/route/
  retrieve/generate/validate/refuse/end` (both runtimes) and
  `ingest.start/chunk/end` (load_graph.py, with per-chunk timings,
  entities/triples counts, violations, errors). Writes are fail-safe —
  an unwritable target disables tracing with one stderr warning and
  never breaks the pipeline. `TRACE_DIR` env var overrides the location.
- **Traces dashboard** (`/traces` page + `GET /api/traces`): KPI row
  (runs, answered/refused/errors, refusal rate, avg + p95 latency),
  last-40-runs latency chart colored by outcome, per-stage average
  timings, a clickable runs table, and a per-run trace-back panel
  (query → route reason → stage timeline → answer preview → validation),
  plus an ingestion summary card (chunks/entities/triples/violations,
  avg ms/chunk). Sidebar now links to the dashboard.
- ADR 0005 documents the decision and the rejected alternatives.

### Fixed
- Extraction truncation on local Granite: `graph.extract_from_chunk`
  now passes an explicit `max_tokens` (`EXTRACTION_MAX_TOKENS`, default
  4096). Unspecified, vLLM applies the model repo's default generation
  limit, which truncated a long entity/triple JSON mid-stream
  (`The output is incomplete due to a max_tokens length limit`) and
  lost that chunk's triples (observed on chunk 0e4a2a92 during load).
- Tests: `conftest.py` diverts `TRACE_DIR` to a temp dir so test runs
  never pollute the repo's `data/traces/`.

## [1.0.1] — 2026-12-30

### Fixed
- `deploy/` startup failure: the scripts passed `--gpu-memory-fraction`
  to `vllm serve`, which the vLLM CLI rejects (`unrecognized arguments`)
  before any weights load, so both the LLM (:8000) and the embedder
  (:8002) died at launch. The correct flag is `--gpu-memory-utilization`
  (same 0.0-1.0 fraction-of-VRAM semantics). Fixed in `vllm-llm.sh`,
  `vllm-embedder.sh`, and `deploy/README.md`; env-var names
  (`LLM_GPU_FRACTION` / `EMBEDDER_GPU_FRACTION`) are unchanged.

### Changed
- `vllm-llm.sh`: now defaults `VLLM_USE_FLASHINFER_SAMPLER=0`
  (overridable via env). vLLM's flashinfer sampler JIT-compiles CUDA
  kernels at first start ("Building JIT module sampling"); in containers
  without nvcc — or where the compile is RAM-killed — that build dies
  and the engine reports "Engine core initialization failed" right after
  the JIT line. The torch sampler needs no JIT at negligible cost at
  demo scale. Documented as deploy gotcha #8 with the
  `VLLM_ATTENTION_BACKEND=FLASH_ATTN` / nvcc fallbacks.

### Changed
- `settings.py`: `OPENAI_API_KEY` no longer hard-fails validation when
  missing. In local mode (`OPENAI_BASE_URL` set) it auto-fills the
  conventional `vllm-dummy` placeholder — local vLLM ignores auth but the
  OpenAI SDK still requires a non-empty key string, and the old behavior
  (`Field required`) masked a trivially fixable .env omission behind a
  cryptic traceback. Hosted mode still fails fast, with an actionable
  message pointing at both fixes. `.env.example` updated to match.

### Documented
- 24 GB-class GPUs (RTX 4090/3090, A10, L4): the 8B model's 16.42 GiB
  bf16 weights exceed 0.65 x 24 GB, so vLLM dies with `Available KV
  cache memory: -1.5 GiB`. `deploy/README.md` now carries a small-card
  budget: `LLM_GPU_FRACTION=0.85`, `LLM_MAX_MODEL_LEN=8192`,
  `EMBEDDER_GPU_FRACTION=0.05`, servers started sequentially (LLM
  first), and the 4096-context / 0.88 / smaller-model fallbacks.
- First-run weight download and startup wait: `STARTUP_TIMEOUT`
  (default 1800 s, polls every 5 s, heartbeat every 60 s) now documented
  in `deploy/README.md`, along with `hf download` pre-fetching of the
  two model repos.

## [1.0.0] — 2026-12-27

The complete, demo-ready system. Three phases, each independently
presentable, all in one repo.

### Phase 1 — Python pipeline (v0.1)
- SEC EDGAR ingestion via `edgartools`; Item 1A + Item 7 chunking with
  boundary detection; ~295 chunks over AAPL / NVDA / MSFT / TSLA 10-Ks.
- Closed ontology: 11 node types, 10 relation types, **11 sanctioned
  triple combinations**; `OntologyViolationError` blocks anything else at
  load time (ADR 0001).
- Neo4j Aura as single database for graph + native vector index — no
  Qdrant sidecar (ADR 0002).
- LLM extraction via `instructor` + Pydantic v2 with verbatim evidence
  grounding.
- 3-way retrieval router (VECTOR / GRAPH / HYBRID) + Reciprocal Rank
  Fusion for hybrid paths.
- LangGraph agent state machine: route → retrieve → generate → validate,
  2 retries, then deterministic refusal (ADR 0003).
- RAGAS evaluation notebook + 10 golden queries.
- 76 unit tests, fully mocked.
- Streamlit UI (later replaced — see Phase 3).

### Phase 2 — Local model deployment (v0.2)
- Added vLLM deployment scripts (`deploy/`): Granite 4.2 8B chat/extraction
  server (:8000) + granite-embedding-125m-english (:8002), single-GPU
  orchestration with explicit VRAM budgeting (65% / 15% on an A40).
- Model-agnostic pipeline: all LLM/embedding calls route through
  OpenAI-compatible `base_url`s — hosted OpenAI and local vLLM are
  distinguished purely by env vars (`docs/adr/0004-local-vllm-models.md`).
- Local-mode accommodations, each explicit:
  - Instructor `MD_JSON` mode (Granite lacks reliable function calling),
  - evidence grounding relaxed to >= 3 overlapping words (paraphrase),
  - embedding inputs truncated to 1500 chars (512-token window),
  - thinking-mode disabled per request in the TS runtime,
  - `--tool-call-parser granite` + `--runner pooling` vLLM flags.
- `scripts/clean_neo4j.py`: wipe graph + vector index when switching
  embedders (dimension-locked indexes).

### Phase 3 — Next.js runtime UI (v1.0)
- Replaced the Streamlit UI with a standalone Next.js 16 + Tailwind CSS 4
  app under `ui/`: dark professional theme, chat panel, per-answer routing
  details, inline `[n]` citations linking to SEC EDGAR, force-graph
  subgraph visualization, live Neo4j stats sidebar, 5 example queries.
- Runtime implements the full agent pipeline in TypeScript
  (`ui/src/lib/backend.ts`) against vLLM + Neo4j HTTP API — no Python
  process at demo time.
- Model names auto-discovered via `GET /v1/models`; health endpoint
  reports backend reachability.

### Removed / changed in 1.0.0
- `ui/app.py` (Streamlit) and its dependencies (`streamlit`,
  `streamlit-agraph`) — superseded by the Next.js app.
- `settings.py` grew dual-mode fields; `pyproject` renamed to
  `graph-rag-neo4j-sec` and re-locked.
