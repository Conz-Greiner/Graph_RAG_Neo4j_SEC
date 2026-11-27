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

# 4. Load chunks into Neo4j + extract entities/triples (runs ~3 min for ~400 chunks)
uv run python scripts/load_graph.py

# 5. Launch the Streamlit demo UI
uv run streamlit run ui/app.py
```

## Architecture

TODO: embed `docs/architecture.png` here.

```
SEC EDGAR ──edgartools──> Item-boundary chunker ──> JSONL chunks
                                                            │
                                                            ▼
                              closed-ontology extraction (gpt-4o-mini)
                                                            │
                                                            ▼
                              Neo4j Aura (graph + native vector index)
                                                            │
                                                            ▼
   user query ──> 3-way router ──> vector | graph | hybrid ──> LangGraph agent
                                                            │
                                                            ▼
                              citation-validated answer + subgraph viz
```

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
