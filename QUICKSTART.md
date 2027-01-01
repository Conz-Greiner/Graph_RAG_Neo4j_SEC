# Quickstart — end-to-end walkthrough

Goal: from an empty machine to asking citation-backed questions about
AAPL / NVDA / MSFT / TSLA 10-K filings. Two paths are given at every
branch point — **Hosted** (OpenAI API keys, ~10 min setup, ~$3-4 total)
and **Local** (one CUDA GPU, ~30 min setup, $0, no egress). You can mix
them (e.g. load the graph with OpenAI, run the UI against local vLLM) —
but embeddings must match between load-time and query-time (same model,
same dimension), because Neo4j stores one vector index per dimension.

## 0. Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) — for the pipeline
- Node.js 20+ — for the runtime UI
- A [Neo4j Aura Free](https://console.neo4j.io) instance — grab
  `NEO4J_URI` + `NEO4J_PASSWORD` when creating it
- Hosted mode additionally: an [OpenAI API key](https://platform.openai.com/api-keys)
- Local mode additionally: a CUDA GPU with >= 24 GB VRAM (an A40 is the
  reference box; see `deploy/README.md` for the memory budget)

## 1. Install the backend

```bash
git clone <this-repo> Graph_RAG_Neo4j_SEC && cd Graph_RAG_Neo4j_SEC
uv sync                       # creates .venv from uv.lock
uv sync --dev                 # + pytest/ruff/mypy for development
uv run pytest -q              # sanity: 76 tests pass offline
```

## 2. Configure

```bash
cp .env.example .env
```

Edit `.env` — choose ONE of the two blocks it contains:

**Hosted:**
```ini
OPENAI_API_KEY=sk-...
NEO4J_URI=neo4j+s://YOUR-INSTANCE.databases.neo4j.io
NEO4J_PASSWORD=YOUR-PASSWORD
```

**Local** (start the model servers first — step 4 below):
```ini
OPENAI_API_KEY=vllm-dummy
OPENAI_BASE_URL=http://localhost:8000/v1
EMBEDDING_BASE_URL=http://localhost:8002/v1
EXTRACTION_MODEL=granite-4.2-8b
EMBEDDING_MODEL=granite-embedding-125m-english
EMBEDDING_DIM=768
EMBEDDING_MAX_CHARS=1500
EVIDENCE_OVERLAP_WORDS=3
NEO4J_URI=neo4j+s://YOUR-INSTANCE.databases.neo4j.io
NEO4J_PASSWORD=YOUR-PASSWORD
```

All variables are optional beyond the Neo4j trio + `OPENAI_API_KEY`
(the key itself is auto-filled with `vllm-dummy` when `OPENAI_BASE_URL`
is set, so local mode only strictly needs the Neo4j trio and the
base-URL/model block above); hosted defaults apply when unset. Full
reference in `.env.example`.

## 3. Fetch the corpus (free, no LLM)

```bash
uv run python scripts/fetch_filings.py
```

Downloads the 4 10-Ks from SEC EDGAR and slices Item 1A (risk factors)
+ Item 7 (MD&A) into ~295 chunks → `data/chunks/*.jsonl` (~640 KB).
`EDGAR_IDENTITY` in `.env` (name + email) satisfies SEC's fair-access
User-Agent policy.

(The repo ships with the chunks already fetched, so you can skip this
step — re-run it only to refresh the corpus.)

## 4. Local mode only — start the model servers

```bash
pip install vllm                      # >= 0.10 recommended
./deploy/vllm-single-gpu.sh           # LLM :8000 + embedder :8002, waits for health
```

One-shot alternative (two terminals):
```bash
./deploy/vllm-llm.sh        # terminal 1 — Granite 4.2 8B on :8000
./deploy/vllm-embedder.sh  # terminal 2 — granite-embedding-125m on :8002
```

Sanity check: `curl localhost:8000/v1/models` and `curl localhost:8002/v1/models`.

## 5. Load the graph

```bash
uv run python scripts/load_graph.py
```

For each chunk: embed → MERGE into Neo4j → extract entities/triples
constrained to the closed ontology → MERGE with provenance. Idempotent
(MERGE semantics — re-running never duplicates).

- Hosted: ~3 min, ~$1-2.
- Local: ~10-15 min on an A40 (8B extraction model at 65% VRAM share).
- If you previously loaded with a DIFFERENT embedding model, first:
  `uv run python scripts/clean_neo4j.py --index --yes` (vector indexes
  are dimension-locked — mixing 1536/768 vectors silently corrupts scores).

Watch the console report ontology violations (chunks whose extracted
triples didn't fit the 11 sanctioned combinations — by design, they're
skipped, and the count is printed in the load summary).

## 6. Start the runtime UI

```bash
cd ui
npm install
cp .env.example .env      # point at your LLM + embedder + Neo4j
npm run dev               # http://localhost:3000
```

While demoing, open **http://localhost:3000/traces** — the self-contained
tracing dashboard. Both the Python pipeline and the chat runtime append
JSON events to `data/traces/traces.jsonl`; the dashboard shows latency
KPIs (avg/p95), refusal rate, per-stage timings, and a click-through
trace-back for every query and ingestion run (ADR 0005). No Langfuse, no
external service.

`ui/.env` contents — hosted:

```ini
LLM_API_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
EMBEDDER_API_BASE_URL=https://api.openai.com/v1
EMBEDDER_API_KEY=sk-...
NEO4J_URI=neo4j+s://YOUR-INSTANCE.databases.neo4j.io
NEO4J_PASSWORD=YOUR-PASSWORD
```

local:

```ini
LLM_API_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=vllm-dummy
EMBEDDER_API_BASE_URL=http://localhost:8002/v1
EMBEDDER_API_KEY=vllm-dummy
NEO4J_URI=neo4j+s://YOUR-INSTANCE.databases.neo4j.io
NEO4J_PASSWORD=YOUR-PASSWORD
```

**Important**: the UI's embedder must be the SAME model family that
loaded the graph (matching dimensions), since query embeddings are
compared against stored chunk embeddings.

## 7. Demo

Click through the five example queries — each answer shows:

- the routing decision (VECTOR / GRAPH / HYBRID) and why,
- inline `[n]` citations that link to the exact SEC EDGAR filing,
- the retrieved subgraph as an interactive force-graph,
- validation status and latency,
- the sidebar shows live graph stats (chunks / entities / triples).

The "refuse rather than hallucinate" behavior is best shown live by
asking something the filings can't answer ("What is Apple's dividend
forecast for 2030?") — the agent returns its deterministic refusal
message after citation validation fails.

## 8. Evaluate (optional)

```bash
uv run jupyter lab notebooks/evaluation.ipynb
```

RAGAS over the 10 golden queries; Faithfulness >= 0.8 is the demo gate.
Reports are written to `reports/`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `401` from OpenAI in hosted mode | `OPENAI_API_KEY` wrong, or you left local-mode base URLs set |
| Embedding calls error out in local mode | Embedder server not running on `EMBEDDING_BASE_URL` (8002 — not 8001, that's usually nginx) |
| `400 input length exceeds 512` | You bypassed the 1500-char truncation — set `EMBEDDING_MAX_CHARS=1500` |
| Vector search returns garbage/nothing after a reload | You changed embedding models without `scripts/clean_neo4j.py --index` — dimensions mismatch |
| Answers include reasoning blocks (local mode) | Expected only if the per-request thinking-disable was dropped; see `ui/src/lib/backend.ts` (`chat_template_kwargs` must be a TOP-LEVEL field) |
| Extraction JSON parse errors (local) | Granite + Instructor needs MD_JSON mode — automatic when `OPENAI_BASE_URL` is set |
| Neo4jAura `CREATE VECTOR INDEX` hangs | Aura Free instance was paused (auto-pause after ~3 idle days); resume it in the console |
