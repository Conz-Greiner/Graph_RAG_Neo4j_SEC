#Development note
### 1. Clone the project
git clone <repo> Graph_RAG_Neo4j_SEC && cd Graph_RAG_Neo4j_SEC

### 2. Install Python deps
uv sync

### 3. Install vLLM (NOT in pyproject.toml — system-level service)
pip install vllm

### 4. Configure .env
cp .env.example .env
nano .env  # fill in NEO4J_*, LANGFUSE_*, EDGAR_IDENTITY
          # verify LLM_MODEL=granite-4.2-8b, EMBEDDER_MODEL=granite-embedding
          # verify EMBEDDER_API_BASE_URL=http://localhost:8002/v1

### 5. Fetch SEC filings (if data/chunks/ is empty)
uv run python scripts/fetch_filings.py

### 6. Launch both vLLM servers
CUDA_VISIBLE_DEVICES=0 ./deploy/vllm-single-gpu.sh
### Wait for "Application startup complete" in both logs (separate terminal):
###   tail -f /tmp/vllm-llm.log
###   tail -f /tmp/vllm-embedder.log

### 7. Verify both servers (in another terminal)
curl http://localhost:8000/v1/models   # → granite-4.2-8b
curl http://localhost:8002/v1/models   # → granite-embedding

### 8. Run the loader
uv run python scripts/load_graph.py

# 9. Run tests
uv run pytest -v   # 76 tests, ~3.5s

# 10. Launch the UI
uv run streamlit run ui/app.py --server.address 0.0.0.0 --server.port 8501





# -----------------------------------------------
# ===============================================


# Neo4j GraphRAG for SEC Filings

A production-pattern agentic GraphRAG system over SEC 10-K filings, demonstrating adaptive retrieval routing, closed-ontology knowledge graph construction, citation-validated generation, and Langfuse observability — built on Neo4j Aura's native vector + graph capabilities.

## Quickstart

```bash
# 1. Install dependencies (single sync, no workspace complexity)
uv sync

# 2. Configure secrets
cp .env.example .env
# Edit .env: fill in EDGAR_IDENTITY, OPENAI_API_KEY, NEO4J_URI, NEO4J_PASSWORD

# 3. Fetch SEC 10-K filings (AAPL, NVDA, MSFT, TSLA — Items 1A + 7 only)
uv run python scripts/fetch_filings.py
#    -> writes data/chunks/*.jsonl (~295 chunks, ~640 KB total)

# 4. Load chunks into Neo4j + extract entities/triples
#    Requires: OPENAI_API_KEY, NEO4J_URI, NEO4J_PASSWORD in .env
#    Runtime: ~3 min for ~295 chunks  |  Cost: ~$1-2 in OpenAI usage
uv run python scripts/load_graph.py

# 5. Launch the Streamlit demo UI
uv run streamlit run ui/app.py --server.address 0.0.0.0 --server.port 8501
```

## Live-run requirements

Before running `load_graph.py` or `ui/app.py`, your `.env` must contain:

| Variable | Required for | Where to get it |
|---|---|---|
| `EDGAR_IDENTITY` | Step 3 (fetch) | Free-form: `"Your Name your.email@example.com"` — SEC fair-access policy |
| `OPENAI_API_KEY` | Steps 4, 5, eval | https://platform.openai.com/api-keys |
| `NEO4J_URI` | Steps 4, 5 | Neo4j Aura Free: https://console.neo4j.io (format: `neo4j+s://<uuid>.databases.neo4j.io`) |
| `NEO4J_PASSWORD` | Steps 4, 5 | Set when you create the Aura instance |
| `LANGFUSE_PUBLIC_KEY` | Optional (tracing) | https://cloud.langfuse.com — leave empty to disable |
| `LANGFUSE_SECRET_KEY` | Optional (tracing) | Paired with public key |

**Expected cost for a full demo run**: ~$3-4 total (fetch is free, load is ~$1-2, 5 demo queries ~$0.50, eval notebook ~$0.50-1).

## Architecture

```mermaid
flowchart TD
    A[SEC EDGAR] -->|edgartools| B[Item-boundary chunker]
    B -->|data/chunks/*.jsonl| C[Closed-ontology extraction<br/>gpt-4o-mini]
    C -->|11 valid triples only| D[(Neo4j Aura<br/>graph + native vector index)]
    D --> E[3-way router]
    E -->|Hop-0 factual| F[Vector search]
    E -->|Hop-1 relational| G[Graph traversal]
    E -->|Hop-2 multi-hop| H[Hybrid + RRF fusion]
    F --> I[LangGraph agent<br/>generate → validate_citations]
    G --> I
    H --> I
    I -->|retry x2 on validation fail| I
    I --> J[Citation-validated answer<br/>+ streamlit-agraph subgraph viz]
```

### Closed ontology

| Node types (11) | Relation types (10) |
|---|---|
| COMPANY, EXECUTIVE, RISK_FACTOR, COMPETITOR, SUBSIDIARY, SUPPLIER, CUSTOMER, PRODUCT, FACILITY, GEOGRAPHY, METRIC | EXPOSED_TO_RISK, COMPETES_WITH, SUBSIDIARY_OF, SUPPLIED_BY, CUSTOMER_OF, MANUFACTURES, OPERATES_IN, OPERATES_FACILITY, REPORTS_METRIC, EXECUTIVE_OF |

Only **11 `(head_type, relation, tail_type)` combinations** are valid. Triples that don't fit raise `OntologyViolationError` and are NOT loaded into Neo4j. This prevents hallucinated graph structures — every edge in the database is one of the 11 sanctioned combinations.

### 3-way retrieval router

| Path | Triggered by | Example |
|---|---|---|
| **VECTOR** | financial metric + year regex | "What was Apple's R&D expense in FY2024?" |
| **GRAPH** | list-style query for competitors/suppliers/executives | "Who are NVIDIA's named competitors?" |
| **HYBRID** | comparison / multi-entity / "both" / "share" | "Compare the risk factors of Tesla and Apple" |

HYBRID runs vector + graph retrieval in parallel via `asyncio.gather` and fuses results with **Reciprocal Rank Fusion** (`score = sum 1/(60+rank)`).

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

The agent refuses rather than hallucinate: after `MAX_ITERATIONS=2` retries with citation validation failures, it returns a deterministic refusal instead of an answer with fabricated citations.

## Why Neo4j

- **Native hybrid** — graph + vector index in one database, one query language, one driver. No separate Qdrant to deploy, sync, or back up.
- **Cypher expressiveness for multi-hop** — `MATCH (c:Company)-[:SUPPLIED_BY]->(s)-[:EXPOSED_TO_RISK]->(r)` is a single 3-line query. The same traversal in a vector-only system requires multiple LLM calls to chain reasoning.
- **Aura Free for zero-infra demos** — 200k node limit covers this corpus 100×. No Docker, no Kubernetes, no VPN.
- **Auditability** — every edge carries `chunk_id` + `accession_no` provenance, queryable in plain Cypher.

See `docs/adr/0002-neo4j-native-vectors.md` for the full trade-off analysis.

## Demo Queries

The Streamlit UI ships with 5 one-click example queries that exercise all three retrieval paths:

| # | Query | Expected routing | What it demonstrates |
|---|---|---|---|
| 1 | What was NVIDIA's R&D expense in FY2024? | VECTOR | Hop-0 factual: single-chunk lookup via cosine similarity |
| 2 | Who are the named competitors of Apple? | GRAPH | Hop-1 relational: single-edge traversal `COMPANY-COMPETES_WITH->COMPETITOR` |
| 3 | What risks do NVIDIA and its suppliers share? | HYBRID | Hop-2 multi-hop: company → supplier → risk_factor, fused with vector search |
| 4 | Compare the risk factors of Tesla and Apple. | HYBRID | Cross-company comparison via parallel graph traversal + RRF |
| 5 | List the executives of Microsoft. | GRAPH | Hop-1: `EXECUTIVE-EXECUTIVE_OF->COMPANY` traversal |

Each answer includes:
- Clickable `[n]` citation markers linking to the source SEC filing on EDGAR
- An interactive `streamlit-agraph` visualization of the retrieved subgraph
- A "Retrieved chunks" expander with score, accession number, and source URL per chunk
- (Optional) a Langfuse trace link showing the full agent trajectory

## Tech Stack

| Layer | Choice | Version |
|---|---|---|
| Language | Python | 3.11+ |
| Package manager | `uv` | latest |
| Graph + Vector DB | Neo4j Aura Free | 5.20+ (native vector index) |
| LLM (synthesis) | OpenAI gpt-4o | API |
| LLM (extraction) | OpenAI gpt-4o-mini | API |
| Embeddings | OpenAI text-embedding-3-small | 1536-dim |
| Agent framework | LangGraph | 1.x |
| Structured output | `instructor` + Pydantic v2 | latest |
| SEC ingestion | `edgartools` | 2.x |
| Observability | Langfuse Cloud | v5 SDK |
| UI | Streamlit + `streamlit-agraph` | latest |
| Eval | RAGAS | 0.4+ |

## Architecture Decision Records

| ADR | Title | Decision |
|---|---|---|
| [0001](docs/adr/0001-closed-ontology.md) | Closed Ontology for KG Extraction | 11 node types, 10 relation types, 11 valid triples — no LLM-invented schema |
| [0002](docs/adr/0002-neo4j-native-vectors.md) | Neo4j Native Vector Index | One database for graph + vectors instead of Neo4j + Qdrant |
| [0003](docs/adr/0003-citation-validation.md) | Deterministic Citation Validation | Regex + set-membership gate; LLM-as-judge offline only |

## Evaluation

The eval suite lives in [`notebooks/evaluation.ipynb`](notebooks/evaluation.ipynb) and uses **RAGAS** to score the agent against 10 hand-authored golden queries in [`data/golden_queries.json`](data/golden_queries.json).

**Metrics**:
- **Faithfulness** — does the answer only use information present in the retrieved context?
- **Answer Relevancy** — does the answer actually address the question?
- **Context Precision** — are the retrieved chunks relevant?
- **Context Recall** — does the retrieved context cover the needed information?

**Golden query distribution**:
- 4 Hop-0 factual (one per company: AAPL, NVDA, MSFT, TSLA)
- 4 Hop-1 relational (competitors, executives, risk factors, suppliers)
- 2 Hop-2 multi-hop (cross-company risk comparison, supplier-shared risks)

**Gate**: Faithfulness ≥ 0.8 across the 10 queries is the target for a demo-able system. The notebook saves a JSON report to `reports/eval_<timestamp>.json` per run.

**Run it**:
```bash
uv run jupyter lab notebooks/evaluation.ipynb
# or run headless:
uv run jupyter nbconvert --to notebook --execute notebooks/evaluation.ipynb --output eval_run.ipynb
```

## What's Intentionally Out of Scope

This is a portfolio demo, not a production system. The following are explicitly out of scope and would be added for production:

| Item | Why out of scope | Production addition |
|---|---|---|
| **Multi-tenancy** | Single demo user | Add `tenant_id` on `Chunk` + `Entity`; row-level Neo4j auth |
| **CI/CD eval gates** | Eval runs in a notebook, not CI | GitHub Actions workflow that runs RAGAS on every PR, blocks merge if Faithfulness < 0.8 |
| **Self-hosted Langfuse** | Using Langfuse Cloud free tier | Docker Compose with Postgres + ClickHouse + Redis for data residency |
| **Streaming SSE responses** | Synchronous POST is fine for a demo | `/ask` returns `text/event-stream` with plan/retrieve/generate events |
| **AuthN/AuthZ on API** | Localhost demo | JWT + API keys, per-client rate limiting |
| **Prompt-injection filter** | Demo corpus is trusted SEC filings | Input sanitizer for adversarial queries |
| **10-K/A amendment handling** | Demo data is static snapshot | Detect amendments, delete stale chunks, re-ingest atomically |
| **Backup/restore** | Aura Free manages this | Neo4j `neo4j-admin dump` cron + tested restore |

These omissions are deliberate: each would add 1-3 days of work without making the demo more impressive to a client. They are documented here to show scope discipline, not negligence.

## Project Structure

```
neo4j-graphrag-demo/
├── README.md                        # This file
├── pyproject.toml                   # Single project, all deps pinned
├── .env.example                     # EDGAR_IDENTITY, OPENAI_API_KEY, NEO4J_*, LANGFUSE_*
├── uv.lock                          # Reproducible installs
├── data/
│   ├── chunks/                      # Pre-fetched JSONL chunks (295 chunks, 640 KB)
│   │   ├── AAPL_10-K_2023.jsonl
│   │   ├── NVDA_10-K_2024.jsonl
│   │   ├── MSFT_10-K_2023.jsonl
│   │   └── TSLA_10-K_2023.jsonl
│   └── golden_queries.json          # 10 hand-authored Q&A pairs for eval
├── docs/adr/                        # 3 Architecture Decision Records
│   ├── 0001-closed-ontology.md
│   ├── 0002-neo4j-native-vectors.md
│   └── 0003-citation-validation.md
├── notebooks/
│   └── evaluation.ipynb             # RAGAS eval notebook (5 cells)
├── scripts/
│   ├── fetch_filings.py             # Step 3: edgartools → JSONL chunks
│   └── load_graph.py                # Step 4: chunks → Neo4j + extract triples
├── src/sec_graphrag/
│   ├── __init__.py
│   ├── settings.py                  # Pydantic-settings, .env-driven
│   ├── models.py                    # SECChunk + RetrievalResult Pydantic models
│   ├── ontology.py                  # Closed ontology: 11 node + 10 relation + 11 triples
│   ├── telemetry.py                 # Langfuse v5 client + @observe decorator
│   ├── citation.py                  # extract_citations + validate_citations
│   ├── ingest.py                    # edgartools fetcher + Item-boundary chunker
│   ├── graph.py                     # Neo4jGraph + 10 parameterized Cypher templates
│   ├── retrieve.py                  # 3-way router + Reciprocal Rank Fusion
│   └── agent.py                     # LangGraph state machine: route→retrieve→generate→validate
├── tests/
│   ├── conftest.py                  # Suppresses Langfuse no-key warnings in tests
│   ├── test_core.py                 # 23 tests: chunker, models, parser
│   ├── test_ontology.py             # 11 tests: closed ontology validation
│   ├── test_citation.py             # 11 tests: citation extraction + validation
│   ├── test_router.py               # 25 tests: 3-way router + RRF + helpers
│   └── test_agent.py                # 6 tests: end-to-end agent with mocked LLM/graph
└── ui/
    └── app.py                       # Streamlit chat + agraph subgraph + citations panel
```
