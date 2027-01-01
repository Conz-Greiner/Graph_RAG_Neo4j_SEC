"""Self-contained pipeline tracing — one JSON line per event, no external service.

Replaces the earlier Langfuse integration (removed in v1.0.2; see
docs/adr/0005-self-contained-tracing.md). Every pipeline step appends a
single JSON object to `<TRACE_DIR>/traces.jsonl`:

    {"ts": "2026-12-31T09:00:00.123Z", "run_id": "ab12cd34ef56",
     "stage": "agent.retrieve", "status": "ok", "ms": 412,
     "path": "HYBRID", "chunks": 12, ...extra fields}

The Next.js dashboard reads the same file (`ui/src/lib/tracing.ts` +
`GET /api/traces` + the `/traces` page), so the Python pipeline
(load_graph, eval notebook) and the Node runtime (the ask pipeline)
share ONE trace format and ONE dashboard.

Stages emitted today:

  ingest.start / ingest.chunk / ingest.end   — scripts/load_graph.py
  agent.start / agent.route / agent.retrieve / agent.generate /
  agent.validate / agent.refuse / agent.end — sec_graphrag.agent
  (the TS runtime in ui/src/lib/backend.ts emits the same names)

Design points:
  - FAIL-SAFE above all: tracing must never break the pipeline. Every
    write is wrapped; an unwritable target disables tracing with at most
    ONE stderr warning per process.
  - TRACE_DIR env var (default "data/traces", relative to the process
    CWD — the repo root when running scripts/). The TS side defaults to
    "../data/traces" because `npm run dev` runs from ui/.
  - Append-only JSONL: entries are small (string fields truncated to
    200 chars). Rotate or truncate the file if it grows past a few MB.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

_MAX_PREVIEW = 200
_warned = False


def new_run_id() -> str:
    """Return a short unique id for one pipeline run (ingest or ask)."""
    return uuid.uuid4().hex[:12]


def trace_file() -> Path:
    """Location of the JSONL event log (TRACE_DIR env overrides).

    An EMPTY TRACE_DIR is treated as unset (falls back to data/traces) —
    `os.environ.get("TRACE_DIR", ...)` would otherwise return "" and
    resolve the log to the process CWD.
    """
    return Path(os.environ.get("TRACE_DIR") or "data/traces") / "traces.jsonl"


def record(
    stage: str,
    run_id: str | None = None,
    status: str = "ok",
    ms: int | None = None,
    **fields: object,
) -> None:
    """Append one trace event. Fail-safe: never raises into the caller.

    Args:
        stage: dotted stage name, e.g. "agent.retrieve" or "ingest.chunk".
        run_id: groups events of one run; auto-generated when omitted.
        status: coarse outcome ("ok", "error", "violation", "answered",
            "refused").
        ms: duration of the step in milliseconds, when meaningful.
        **fields: any extra JSON-serializable payload fields. Strings are
            truncated to 200 chars to keep the file compact.
    """
    event: dict[str, object] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "run_id": run_id or new_run_id(),
        "stage": stage,
        "status": status,
    }
    if ms is not None:
        event["ms"] = int(ms)
    for key, value in fields.items():
        if isinstance(value, str) and len(value) > _MAX_PREVIEW:
            value = value[:_MAX_PREVIEW] + "..."
        event[key] = value

    global _warned
    try:
        target = trace_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    except OSError as e:
        if not _warned:
            print(f"[trace] disabled (cannot write {trace_file()}): {e}", file=sys.stderr)
            _warned = True
