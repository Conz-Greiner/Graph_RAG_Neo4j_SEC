# GraphRAG SEC — Runtime UI (Next.js)

The demo front end AND the demo-time agent. It talks straight to the
model servers and Neo4j — **no Python process runs while demoing**:

```
Browser ──> Next.js API routes ──> vLLM LLM (:8000)        (chat completions)
                             ──> vLLM embedder (:8002)     (query embeddings)
                             ──> Neo4j Aura HTTP API        (vector + graph search)
```

The pipeline in `src/lib/backend.ts` mirrors the Python agent:
route → retrieve (vector | graph | hybrid) → generate → validate citations
(2 retries, then a deterministic refusal).

## Run

```bash
npm install
cp .env.example .env         # point at your LLM/embedder/Neo4j
npm run dev                 # http://localhost:3000
```

| Env var | Meaning | Local-mode example |
|---|---|---|
| `LLM_API_BASE_URL` | chat-completions endpoint | `http://localhost:8000/v1` |
| `LLM_API_KEY` | any non-empty string for vLLM | `vllm-dummy` |
| `EMBEDDER_API_BASE_URL` | embeddings endpoint | `http://localhost:8002/v1` |
| `EMBEDDER_API_KEY` | any non-empty string for vLLM | `vllm-dummy` |
| `NEO4J_URI` | Aura URI; converted to the HTTP API endpoint automatically | `neo4j+s://…` |
| `NEO4J_USER` / `NEO4J_PASSWORD` | DB credentials | `neo4j` / … |
| `TRACE_DIR` | where trace events are appended (default `../data/traces`, i.e. the repo's `data/traces`) | — |

**The embedder here must be the same model family that loaded the graph**
(dimension match: 768 with granite, 1536 with text-embedding-3-small).

Hosted-OpenAI mode works too — set both base URLs to
`https://api.openai.com/v1` and use a real key.

## What you get

- **Chat** with the five one-click example queries (each labeled with its
  expected routing: Hop-0 VECTOR, Hop-1 GRAPH, Hop-2 HYBRID).
- **Inline `[n]` citation links** in answers — each opens the source
  filing on SEC EDGAR.
- **Retrieved-chunks panel** per answer: text, accession number, score,
  retrieval path.
- **Force-graph subgraph view** of the entities/triples behind the answer.
- **Sidebar with live Neo4j stats** (chunks / entities / triples, and
  counts per relation type) + company filter.
- **Routing transparency**: every answer reports path, route reason,
  validation passed/failed, latency.
- **Traces dashboard** (`/traces`): latency KPIs (avg/p95), refusal rate,
  per-stage timings, a last-40-runs latency chart, a clickable runs table,
  and a per-run trace-back (query → route → stages → answer preview →
  validation). Fed by the same JSONL event log the Python pipeline
  writes (`data/traces/traces.jsonl`) — both runtimes trace to ONE file.
- `/api/health` reports LLM / embedder / Neo4j reachability; `/api/traces`
  serves the aggregated dashboard data.

## Notable implementation details

- **Model auto-discovery**: `GET /v1/models` on each server at first use;
  the served-model-name you passed vLLM never has to match any env var.
- **Neo4j via HTTP**: the transactional endpoint
  (`/db/neo4j/tx/commit`) with basic auth — no heavy driver dependency.
- **Embedding truncation**: query inputs are cut to 1500 chars because
  granite-embedding-125m-english has a 512-token window and vLLM rejects
  (not truncates) over-length inputs.
- **Thinking-mode suppression** (Granite 4.x): the chat request sends
  `chat_template_kwargs: { enable_thinking: false }` as a TOP-LEVEL JSON
  field — the vLLM server reads it there; wrapping it in OpenAI-SDK
  `extra_body` conventions silently fails.
- **GRAPH fallback**: if no company is detected in the query (or the
  traversal returns nothing), the router falls back to vector search and
  says so in the route reason.

## Stack

Next.js 16 (App Router, API routes, Node runtime) · React 19 · Tailwind
CSS 4 · react-force-graph-2d · lucide-react. TypeScript strict.

```bash
npm run typecheck   # tsc --noEmit
npm run build       # production build
```
