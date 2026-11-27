# Neo4j GraphRAG for SEC Filings

A production-pattern agentic GraphRAG system over SEC 10-K filings, demonstrating adaptive retrieval routing, closed-ontology knowledge graph construction, citation-validated generation, and Langfuse observability — built on Neo4j Aura's native vector + graph capabilities.

## Quickstart

```bash
# 1. Install dependencies (single sync, no workspace complexity)
uv sync

# 2. Configure secrets
cp .env.example .env
# Edit .env: fill in OPENAI_API_KEY, NEO4J_URI, NEO4J_PASSWORD, LANGFUSE_*

# 3. Fetch SEC 10-K filings (AAPL, NVDA, MSFT, TSLA — Items 1A + 7 only)
uv run python scripts/fetch_filings.py

# 4. Load chunks into Neo4j + extract entities/triples (runs ~3 min for ~295 chunks)
#    Requires: OPENAI_API_KEY, NEO4J_URI, NEO4J_PASSWORD in .env
#    Cost: ~$1-2 in OpenAI API usage (gpt-4o-mini for extraction + text-embedding-3-small)
uv run python scripts/load_graph.py

# 5. Launch the Streamlit demo UI (Prompt 3)
uv run streamlit run ui/app.py
```

## Live-run requirements for `load_graph.py`

Before running `load_graph.py`, your `.env` must contain:

| Variable | Where to get it |
|---|---|
| `OPENAI_API_KEY` | https://platform.openai.com/api-keys |
| `NEO4J_URI` | Neo4j Aura Free instance: https://console.neo4j.io (format: `neo4j+s://<uuid>.databases.neo4j.io`) |
| `NEO4J_PASSWORD` | Set when you create the Aura instance |
| `LANGFUSE_PUBLIC_KEY` | Optional, https://cloud.langfuse.com — leave empty to disable tracing |
| `LANGFUSE_SECRET_KEY` | Optional, paired with public key |

Expected runtime on a CPU instance: ~3 minutes for 295 chunks. Expected OpenAI cost: ~$1-2.


## Architecture

```
SEC EDGAR ──edgartools──> Item-boundary chunker ──> JSONL chunks (data/chunks/)
                                                            │
                                                            ▼
                              closed-ontology extraction (gpt-4o-mini)
                              11 node types x 10 relation types x 11 valid triples
                                                            │
                                                            ▼
                              Neo4j Aura (graph + native vector index, ONE database)
                              - constraints on Chunk(chunk_id), Entity(name,type)
                              - vector index on Chunk.embedding (1536-dim cosine)
                                                            │
                                                            ▼
   user query ──> 3-way router ──> VECTOR | GRAPH | HYBRID ──> LangGraph agent
                                                            │
                                                            ▼
                              generate ──> validate_citations ──> END or retry x2
                                                            │
                                                            ▼
                              citation-validated answer + subgraph viz (Prompt 3)
```

### Closed ontology

| Node types (11) | Relation types (10) |
|---|---|
| COMPANY, EXECUTIVE, RISK_FACTOR, COMPETITOR, SUBSIDIARY, SUPPLIER, CUSTOMER, PRODUCT, FACILITY, GEOGRAPHY, METRIC | EXPOSED_TO_RISK, COMPETES_WITH, SUBSIDIARY_OF, SUPPLIED_BY, CUSTOMER_OF, MANUFACTURES, OPERATES_IN, OPERATES_FACILITY, REPORTS_METRIC, EXECUTIVE_OF |

Only 11 `(head_type, relation, tail_type)` combinations are valid. Triples that don't fit raise `OntologyViolationError` and are NOT loaded into Neo4j. This prevents hallucinated graph structures — every edge in the database is one of the 11 sanctioned combinations.

### 3-way retrieval router

| Path | Triggered by | Example |
|---|---|---|
| VECTOR | financial metric + year regex | "What was Apple's R&D expense in FY2024?" |
| GRAPH | list-style query for competitors/suppliers/executives | "Who are NVIDIA's named competitors?" |
| HYBRID | comparison / multi-entity / "both" / "share" | "Compare the risk factors of Tesla and Apple" |

HYBRID runs vector + graph retrieval in parallel via `asyncio.gather` and fuses results with Reciprocal Rank Fusion (`score = sum 1/(60+rank)`).


## Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11, `uv` |
| Graph + Vector DB | Neo4j Aura Free (single DB for both) |
| LLM + Embeddings | OpenAI `gpt-4o` / `gpt-4o-mini` + `text-embedding-3-small` |
| Agent | LangGraph 0.2 |
| Structured output | `instructor` + Pydantic v2 |
| Observability | Langfuse Cloud |
| UI | Streamlit + `streamlit-agraph` |
| Eval | RAGAS |

## Demo Queries

TODO: populate after Prompt 3.

## Architecture Decision Records

See `docs/adr/` (populated in Prompt 3).

## Evaluation

See `notebooks/evaluation.ipynb` (populated in Prompt 3).

## What's Intentionally Out of Scope

TODO: list in Prompt 3 (multi-tenancy, CI gates, self-hosted Langfuse, streaming SSE).
