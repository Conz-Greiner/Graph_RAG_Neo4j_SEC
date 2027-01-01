# ADR 0005 — Self-contained tracing instead of Langfuse

- **Status**: Accepted (v1.0.2, 2026-12-31)
- **Context**: pipeline observability for every agent + ingestion step
- **Supersedes**: the Langfuse integration described informally in v1.0.0

## Context

The system shipped with Langfuse Cloud as an optional observability
backend (`telemetry.py`, `@observe` decorators on the agent/retrieval/
graph layers). In local vLLM mode — the mode this demo is actually run
in — three problems surfaced:

1. **Warning spam**: with no Langfuse keys configured, the SDK's
   `@observe` decorator logs `Authentication error: Langfuse client
   initialized without public_key. Client will be disabled.` on
   **every traced call** — i.e. once per SEC chunk during ingestion.
   The demo box processed 295 chunks and printed the warning ~300 times.
2. **External dependency contradicts the local-first story**: ADR 0004
   moved LLM + embeddings fully on-prem precisely so no data leaves the
   machine and no cloud account is needed. Langfuse Cloud reintroduces
   both (trace payloads leave the box; an account is needed).
3. **Self-hosted alternatives don't fit the runtime**: Langfuse
   self-hosted wants Docker Compose with Postgres + ClickHouse + Redis;
   an OTel + Prometheus + Tempo + Grafana stack is similarly heavy. The
   demo GPU container has ~2.5 GB of system RAM — none of these fit, and
   the demo must stay zero-dependency to launch.

## Decision

Replace Langfuse with **self-contained JSONL tracing**:

- One append-only event log, `<TRACE_DIR>/traces.jsonl` (default
  `data/traces/`), one JSON object per pipeline event:
  `{ts, run_id, stage, status, ms, ...stage-specific fields}`.
- Producers: `src/sec_graphrag/tracing.py` (Python — ingestion, eval
  notebook) and `ui/src/lib/tracing.ts` (Node — the ask pipeline). Same
  format, same file.
- Consumer: `GET /api/traces` aggregates metrics; the `/traces` page in
  the Next.js UI renders them — latency KPIs (avg/p95, refusal rate),
  per-stage averages, a last-40-runs latency chart, and a per-run
  trace-back (route reason → retrieved chunk count → generation
  attempts → validation outcome → answer preview). Ingestion runs get
  their own summary (chunks/entities/triples/violations/errors, avg
  ms/chunk).
- Tracing is **fail-safe by construction**: a write failure (disk full,
  bad path) disables tracing with at most one stderr warning; it can
  never break the pipeline.

## Alternatives considered

| Option | Why rejected |
|---|---|
| Langfuse Cloud with real keys | Data leaves the machine; account needed; warning spam without keys |
| Langfuse self-hosted | Docker + Postgres + ClickHouse + Redis; >2.5 GB RAM just for observability |
| OTel + Prometheus + Grafana | Same container/RAM footprint; metrics yes, per-run trace-back (the actual demo need) needs Tempo/Jaeger too |
| SQLite span store | Queryable, but a second format + dependency for the Node side; JSONL is greppable, tail-able, and trivially consumed by both runtimes |

## Consequences

**Positive**: zero external services, zero new dependencies, works
identically in hosted and local mode; the dashboard is part of the demo
story (tracing you can show without leaving localhost); events are
plain JSON lines — `grep`/`jq` work on them.

**Negative / accepted**: no distributed tracing semantics (no span
parenting, no cross-host correlation) — irrelevant for a single-node
demo; the file grows monotonically (rotation/truncation is a manual
operation documented in the dashboard footer); events are best-effort
(not transactional) — acceptable for observability.

**Reversibility**: if real Langfuse is ever wanted again, the event
names (`agent.*`, `ingest.*`) map 1:1 onto Langfuse span names, and the
instrumented call sites (agent.py closures, load_graph.py per-chunk
loop, backend.ts callAgent) are the right places to re-attach an
`@observe` decorator.
