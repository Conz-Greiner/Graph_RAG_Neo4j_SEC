# GraphRAG for SEC Filings — Neo4j + Agentic Retrieval + Local-Model Option

A production-pattern **agentic GraphRAG** system over SEC 10-K filings
(AAPL, NVDA, MSFT, TSLA — Items 1A + 7), demonstrating:

- **Closed-ontology knowledge graph** — 11 node types, 10 relation types,
  and only 11 sanctioned triple combinations; hallucinated structures are
  rejected at load time, not stored.
- **Adaptive 3-way retrieval routing** — VECTOR / GRAPH / HYBRID chosen
  per query, with Reciprocal Rank Fusion for the hybrid path.
- **Citation-validated generation** — a deterministic `[n]` citation gate
  with 2 retries, then a refusal instead of a hallucinated answer.
- **Neo4j Aura as the single database** — graph + native vector index,
  one query language, one driver, no sidecar vector DB.
- **Dual model backend** — hosted OpenAI by default, or **fully local
  IBM Granite models on vLLM** (one A40) with zero external API calls.

See [QUICKSTART.md](QUICKSTART.md) for the full end-to-end walkthrough,
[CHANGELOG.md](CHANGELOG.md) for how the system evolved, and
[docs/adr/](docs/adr/) for the four architecture decisions.

## The two run modes

| | Mode A — Hosted OpenAI | Mode B — Local vLLM (Granite) |
|---|---|---|
| Setup time | ~10 min (API keys) | ~30 min (GPU box, model download) |
| Extraction LLM | gpt-4o-mini | Granite 4.2 8B (`deploy/vllm-llm.sh`, port 8000) |
| Synthesis LLM | gpt-4o | same Granite server |
| Embeddings | text-embedding-3-small, 1536-dim | granite-embedding-125m-english, 768-dim (`deploy/vllm-embedder.sh`, port 8002) |
| Cost per full load | ~$1-2 | $0 |
| Data leaves the machine | yes | **no** |
| Switching | `.env`: leave `OPENAI_BASE_URL` empty | `.env`: set `OPENAI_BASE_URL` + `EMBEDDING_BASE_URL` |

The SAME code runs both modes — every call goes through OpenAI-compatible
endpoints, so the only difference is env vars (see `.env.example` and
[docs/adr/0004-local-vllm-models.md](docs/adr/0004-local-vllm-models.md)).

## Quickstart (short version)

```bash
# 1. Backend setup
uv sync
cp .env.example .env           # fill in NEO4J_URI / NEO4J_PASSWORD (+ OPENAI_API_KEY, or the local-mode block)

# 2. Fetch the corpus (free, no LLM)
uv run python scripts/fetch_filings.py      # -> data/chunks/*.jsonl (~295 chunks)

# 3. Load the graph (extraction + embeddings)
uv run python scripts/load_graph.py

# 4. Runtime UI (Next.js — talks to vLLM/OpenAI + Neo4j directly)
cd ui && npm install && cp .env.example .env   # edit ui/.env
npm run dev                                      # http://localhost:3000
```

`ui/.env` decides which mode the RUNTIME uses; `.env` decides which mode the
LOAD pipeline uses. For the fully-local demo: start
`deploy/vllm-single-gpu.sh` first, then use the local-mode blocks in both
files. Full details in [QUICKSTART.md](QUICKSTART.md) and
[deploy/README.md](deploy/README.md).

## Architecture

```mermaid
flowchart TD
    subgraph Load-time
        A[SEC EDGAR] -->|edgartools| B[Item-boundary chunker]
        B -->|data/chunks/*.jsonl| C{Extraction endpoint}
        C -->|hosted: gpt-4o-mini| D[Closed-ontology extraction]
        C -->|local: Granite 4.2 8B on vLLM| D
        D -->|11 valid triples only| E[(Neo4j Aura<br/>graph + native vector index)]
    end
    subgraph Runtime
        F[Next.js UI /api/ask] --> G[3-way router]
        G -->|Hop-0 factual| H[Vector search]
        G -->|Hop-1 relational| I[Graph traversal]
        G -->|Hop-2 multi-hop| J[Hybrid + RRF fusion]
        H --> K[generate → validate citations]
        I --> K
        J --> K
        K -->|retry x2 on validation fail| K
        K --> L[Citation-validated answer<br/>+ subgraph visualization]
        E -.-> H
        E -.-> I
        E -.-> J
    end
```

### Closed ontology

| Node types (11) | Relation types (10) |
|---|---|
| COMPANY, EXECUTIVE, RISK_FACTOR, COMPETITOR, SUBSIDIARY, SUPPLIER, CUSTOMER, PRODUCT, FACILITY, GEOGRAPHY, METRIC | EXPOSED_TO_RISK, COMPETES_WITH, SUBSIDIARY_OF, SUPPLIED_BY, CUSTOMER_OF, MANUFACTURES, OPERATES_IN, OPERATES_FACILITY, REPORTS_METRIC, EXECUTIVE_OF |

Only **11 `(head_type, relation, tail_type)` combinations** are valid.
Triples that don't fit raise `OntologyViolationError` and are NOT loaded
into Neo4j. Extraction evidence must additionally be *grounded* in the
source chunk — verbatim for OpenAI models, >= 3 overlapping words for
Granite (it paraphrases).

### 3-way retrieval router

| Path | Triggered by | Example |
|---|---|---|
| **VECTOR** | financial metric + year regex | "What was Apple's R&D expense in FY2024?" |
| **GRAPH** | list-style query for competitors/suppliers/executives | "Who are NVIDIA's named competitors?" |
| **HYBRID** | comparison / multi-entity / "both" / "share" | "Compare the risk factors of Tesla and Apple" |

HYBRID runs vector + graph retrieval in parallel and fuses results with
**Reciprocal Rank Fusion** (`score = sum 1/(60+rank)`). GRAPH falls back to
VECTOR when no company is detected or the traversal returns nothing.

### Agent state machine

```
START → route → retrieve → generate → validate
                              ↑              │
                              └── retry <2 ──┤
                                             │
                              validate.passed?
                                yes ─────> END (answer)
                                no  ─────> refuse → END (refusal message)
```

The agent refuses rather than hallucinate: after `MAX_ITERATIONS=2`
retries with citation-validation failures, it returns a deterministic
refusal instead of an answer with fabricated citations.

## The runtime UI (Next.js)

`ui/` is a standalone Next.js 16 app (dark professional theme) that
implements the same agent pipeline in TypeScript against the live
backends — **no Python process runs at demo time**:

- Chat panel with **inline `[n]` citation links** that open the source
  filing on SEC EDGAR, plus per-answer routing info (path, reason,
  latency, validation status).
- **Force-graph visualization** of the retrieved subgraph per answer.
- **Sidebar with live Neo4j stats** (chunks / entities / triples +
  per-relation-type counts) and company filtering.
- **5 one-click example queries** that exercise all three routing paths.
- Health endpoint (`/api/health`) reporting vLLM/Neo4j reachability.
- Model names auto-discovered from `GET /v1/models` — immune to
  served-name mismatches between env files and vLLM flags.

Details in [ui/README.md](ui/README.md).

## Why Neo4j

- **Native hybrid** — graph + vector index in one database, one query
  language, one driver. No separate Qdrant to deploy, sync, or back up.
- **Cypher expressiveness for multi-hop** — `MATCH (c:Company)-[:SUPPLIED_BY]->(s)-[:EXPOSED_TO_RISK]->(r)`
  is a single 3-line query. The same traversal in a vector-only system
  requires multiple LLM calls to chain reasoning.
- **Aura Free for zero-infra demos** — the 200k node limit covers this
  corpus 100x. No Docker, no Kubernetes, no VPN.
- **Auditability** — every edge carries `chunk_id` + `accession_no`
  provenance, queryable in plain Cypher.

See `docs/adr/0002-neo4j-native-vectors.md` for the full trade-off analysis.

## Demo queries

| # | Query | Routing | What it demonstrates |
|---|---|---|---|
| 1 | What was NVIDIA's R&D expense in FY2024? | VECTOR | Hop-0 factual: single-chunk lookup via cosine similarity |
| 2 | Who are the named competitors of Apple? | GRAPH | Hop-1 relational: single-edge traversal COMPANY-COMPETES_WITH->COMPETITOR |
| 3 | What risks do NVIDIA and its suppliers share? | HYBRID | Hop-2 multi-hop: company → supplier → risk_factor, fused with vector search |
| 4 | Compare the risk factors of Tesla and Apple. | HYBRID | Cross-company comparison via parallel traversal + RRF |
| 5 | List the executives of Microsoft. | GRAPH | Hop-1: EXECUTIVE-EXECUTIVE_OF->COMPANY traversal |

## Tech stack

| Layer | Hosted mode | Local mode |
|---|---|---|
| Language | Python 3.11+ (pipeline), TypeScript (runtime UI) | same |
| Package manager | `uv` / npm | same |
| Graph + vector DB | Neo4j Aura Free (5.20+) | same |
| Extraction LLM | OpenAI gpt-4o-mini | vLLM + Granite 4.2 8B |
| Synthesis LLM | OpenAI gpt-4o | same Granite server |
| Embeddings | text-embedding-3-small (1536-dim) | granite-embedding-125m-english (768-dim) |
| Structured output | `instructor` + Pydantic v2 | `instructor` MD_JSON mode |
| Agent framework | LangGraph 1.x (Python pipeline) + TS port in the UI | same |
| SEC ingestion | `edgartools` 2.x | same |
| Runtime UI | Next.js 16, Tailwind CSS 4, react-force-graph-2d | same |
| Observability | Self-contained JSONL tracing + `/traces` dashboard (ADR 0005) | same |
| Eval | RAGAS 0.4+ | same |

## Architecture Decision Records

| ADR | Title | Decision |
|---|---|---|
| [0001](docs/adr/0001-closed-ontology.md) | Closed Ontology for KG Extraction | 11 node types, 10 relation types, 11 valid triples — no LLM-invented schema |
| [0002](docs/adr/0002-neo4j-native-vectors.md) | Neo4j Native Vector Index | One database for graph + vectors instead of Neo4j + Qdrant |
| [0003](docs/adr/0003-citation-validation.md) | Deterministic Citation Validation | Regex + set-membership gate; LLM-as-judge offline only |
| [0004](docs/adr/0004-local-vllm-models.md) | Local vLLM Models (Granite) | One codebase, OpenAI-compatible endpoints, env-var switching |
| [0005](docs/adr/0005-self-contained-tracing.md) | Self-contained Tracing | JSONL event log + built-in `/traces` dashboard; no external observability service |

## Evaluation

The eval suite lives in [`notebooks/evaluation.ipynb`](notebooks/evaluation.ipynb)
and scores the agent with **RAGAS** against 10 hand-authored golden queries
in [`data/golden_queries.json`](data/golden_queries.json):

- **Faithfulness** — does the answer only use information present in the
  retrieved context?
- **Answer Relevancy** — does the answer actually address the question?
- **Context Precision** — are the retrieved chunks relevant?
- **Context Recall** — does the retrieved context cover the needed information?

Golden query distribution: 4 Hop-0 factual (one per company), 4 Hop-1
relational, 2 Hop-2 multi-hop. **Gate**: Faithfulness >= 0.8 across the 10
queries. Reports save to `reports/eval_<timestamp>.json`.

```bash
uv run jupyter lab notebooks/evaluation.ipynb
# or headless:
uv run jupyter nbconvert --to notebook --execute notebooks/evaluation.ipynb --output eval_run.ipynb
```

## Project structure

```
Graph_RAG_Neo4j_SEC/
├── README.md                  # this file
├── QUICKSTART.md              # step-by-step end-to-end walkthrough
├── CHANGELOG.md               # phase history
├── .env.example               # both hosted + local config blocks
├── .gitignore
├── pyproject.toml             # single project, all deps pinned
├── uv.lock                   # reproducible installs
├── data/
│   ├── chunks/                # pre-fetched JSONL chunks (295 chunks, ~640 KB)
│   └── golden_queries.json    # 10 hand-authored Q&A pairs for eval
├── deploy/                    # vLLM model serving (local mode)
│   ├── README.md              # memory budgets + every gotcha
│   ├── vllm-llm.sh            # Granite 4.2 8B on :8000
│   ├── vllm-embedder.sh       # granite-embedding-125m on :8002
│   └── vllm-single-gpu.sh     # both on one A40 (65% + 15% VRAM)
├── docs/adr/                  # 4 Architecture Decision Records
├── notebooks/
│   └── evaluation.ipynb       # RAGAS eval notebook
├── scripts/
│   ├── fetch_filings.py       # edgartools → JSONL chunks
│   ├── load_graph.py          # chunks → Neo4j + extraction (dual-mode)
│   └── clean_neo4j.py         # wipe graph / vector index (embedder switch)
├── src/sec_graphrag/          # the Python pipeline
│   ├── settings.py            #   pydantic-settings, dual-mode env
│   ├── models.py              #   SECChunk + retrieval models
│   ├── ontology.py            #   closed ontology + validators
│   ├── tracing.py              #   JSONL pipeline tracer (no external service)
│   ├── citation.py            #   citation extraction + validation
│   ├── ingest.py              #   edgartools fetcher + chunker
│   ├── graph.py               #   Neo4j layer + Cypher templates
│   ├── retrieve.py            #   3-way router + RRF
│   └── agent.py               #   LangGraph state machine
├── tests/                     # 76 unit tests, fully mocked (no network)
└── ui/                        # Next.js runtime (see ui/README.md)
    └── src/…                  #   chat + citations + subgraph viz + stats
```

**76 unit tests pass in a few seconds** without any external service (all
LLM/Neo4j calls mocked):

```bash
uv sync --dev && uv run pytest -q
```

## What's intentionally out of scope

This is a portfolio demo, not a production system. These are deliberate
omissions, documented to show scope discipline:

| Item | Why out of scope | Production addition |
|---|---|---|
| Multi-tenancy | Single demo user | `tenant_id` on Chunk/Entity; row-level Neo4j auth |
| CI/CD eval gates | Eval runs in a notebook | GitHub Actions running RAGAS per PR, merge blocked under Faithfulness 0.8 |
| Self-hosted Langfuse / OTel+Grafana | Local JSONL log + /traces dashboard suffice (ADR 0005) | OTel collector + Tempo export if the system goes multi-host |
| Streaming SSE responses | Synchronous POST is fine for a demo | `/ask` as `text/event-stream` with plan/retrieve/generate events |
| AuthN/AuthZ on the API | Localhost demo | JWT + API keys, per-client rate limiting |
| Prompt-injection filter | Corpus is trusted SEC text | Input sanitizer for adversarial queries |
| 10-K/A amendment handling | Static corpus snapshot | Detect amendments, delete stale chunks, re-ingest atomically |
| Backup/restore | Aura Free manages this | `neo4j-admin dump` cron + tested restore |
