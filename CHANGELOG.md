# Changelog

All notable changes to this project. Format follows
[Keep a Changelog](https://keepachangelog.com/); versioning is SemVer-ish
(this is a demo, so releases mark phases rather than API contracts).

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
