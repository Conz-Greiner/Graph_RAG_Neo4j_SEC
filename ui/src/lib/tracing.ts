/**
 * Self-contained pipeline tracing (Node side) — the mirror of
 * src/sec_graphrag/tracing.py in the Python pipeline.
 *
 * ONE append-only JSONL file: <TRACE_DIR>/traces.jsonl. Every pipeline
 * step appends one JSON object:
 *
 *   {"ts": "...", "run_id": "ab12...", "stage": "agent.retrieve",
 *    "status": "ok", "ms": 412, ...extra fields}
 *
 * The Python pipeline (load_graph.py, eval notebook) and the Node ask
 * pipeline (backend.ts) write the SAME file; the /traces dashboard
 * (GET /api/traces) reads it. No external service, no Docker, no
 * database — see docs/adr/0005-self-contained-tracing.md.
 *
 * TRACE_DIR env var overrides; default "../data/traces" because
 * `npm run dev` runs from ui/ while Python scripts run from the repo
 * root and default to "data/traces" — both land on <repo>/data/traces.
 */

import {
  appendFileSync,
  closeSync,
  mkdirSync,
  openSync,
  readSync,
  statSync,
} from "fs";
import { randomUUID } from "crypto";
import path from "path";

export interface TraceEvent {
  ts: string;
  run_id: string;
  stage: string;
  status?: string;
  ms?: number;
  [key: string]: unknown;
}

const TRACE_DIR =
  process.env.TRACE_DIR ||
  path.resolve(process.cwd(), "..", "data", "traces");

export function traceFile(): string {
  return path.join(TRACE_DIR, "traces.jsonl");
}

export function newRunId(): string {
  return randomUUID().replace(/-/g, "").slice(0, 12);
}

/** Append one event. FAIL-SAFE: never throws into the ask pipeline. */
export function emitTrace(ev: Omit<TraceEvent, "ts">): void {
  try {
    mkdirSync(TRACE_DIR, { recursive: true });
    appendFileSync(
      traceFile(),
      JSON.stringify({ ts: new Date().toISOString(), ...ev }) + "\n"
    );
  } catch {
    // Tracing must never break the pipeline (disk full, bad path, ...).
  }
}

/**
 * Read the trailing events from the JSONL log (default: last 1 MB —
 * tens of thousands of events; enough for any demo session). Malformed
 * lines are skipped, a partially-written first line is discarded.
 */
export function readTraceEvents(maxBytes = 1 << 20): TraceEvent[] {
  let fd: number | null = null;
  try {
    const file = traceFile();
    const size = statSync(file).size;
    const start = Math.max(0, size - maxBytes);
    fd = openSync(file, "r");
    const buf = Buffer.alloc(size - start);
    readSync(fd, buf, 0, buf.length, start);
    let text = buf.toString("utf-8");
    if (start > 0) {
      text = text.replace(/^[^\n]*\n/, ""); // drop torn first line
    }
    const events: TraceEvent[] = [];
    for (const line of text.split("\n")) {
      if (!line.trim()) continue;
      try {
        events.push(JSON.parse(line) as TraceEvent);
      } catch {
        // skip malformed line (e.g. concurrent writer race)
      }
    }
    return events;
  } catch {
    return []; // no file yet, or unreadable — dashboard shows empty state
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd);
      } catch {
        // ignore
      }
    }
  }
}
