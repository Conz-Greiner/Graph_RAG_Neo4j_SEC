import { NextResponse } from "next/server";
import { readTraceEvents, traceFile, type TraceEvent } from "@/lib/tracing";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * GET /api/traces — aggregated metrics + recent run events for the
 * /traces dashboard. Reads the tail of data/traces/traces.jsonl (shared
 * with the Python pipeline) and groups events by run_id.
 */

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1);
  return sorted[Math.max(0, idx)];
}

function average(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

export async function GET() {
  const events = readTraceEvents(1 << 20); // last 1 MB of the event log

  // ---- Group events by run_id (insertion order = chronological) ----
  const byRun = new Map<string, TraceEvent[]>();
  for (const ev of events) {
    if (!ev.run_id || !ev.stage) continue;
    const list = byRun.get(ev.run_id) ?? [];
    list.push(ev);
    byRun.set(ev.run_id, list);
  }

  const agentRuns: TraceEvent[][] = [];
  const ingestRuns: TraceEvent[][] = [];
  for (const evs of byRun.values()) {
    if (evs.some((e) => String(e.stage).startsWith("agent."))) {
      agentRuns.push(evs);
    } else if (evs.some((e) => String(e.stage).startsWith("ingest."))) {
      ingestRuns.push(evs);
    }
  }

  // ---- Agent metrics (over ALL agent runs in the window) ----
  const ends = agentRuns
    .map((r) => r.filter((e) => e.stage === "agent.end").at(-1))
    .filter((e): e is TraceEvent => Boolean(e));
  const latencies = ends.map((e) => Number(e.ms ?? 0));
  const statuses = ends.map((e) => String(e.status ?? "ok"));
  const answered = statuses.filter((s) => s === "answered").length;
  const refused = statuses.filter((s) => s === "refused").length;
  const errors = statuses.filter((s) => s === "error").length;

  const stageAvg: Record<string, number> = {};
  const stageMs: Record<string, number[]> = {};
  for (const run of agentRuns) {
    for (const e of run) {
      if (typeof e.ms === "number" && e.ms > 0) {
        (stageMs[e.stage] ??= []).push(e.ms);
      }
    }
  }
  for (const [stage, ms] of Object.entries(stageMs)) {
    stageAvg[stage] = Math.round(average(ms));
  }

  // ---- Ingest metrics (latest ingest.end wins) ----
  const lastIngestEnd = ingestRuns
    .flatMap((r) => r.filter((e) => e.stage === "ingest.end"))
    .at(-1);
  const ingestChunks = ingestRuns
    .flatMap((r) => r.filter((e) => e.stage === "ingest.chunk"))
    .length;

  return NextResponse.json({
    traceFile: traceFile(),
    generatedAt: new Date().toISOString(),
    agent: {
      metrics: {
        total: agentRuns.length,
        answered,
        refused,
        errors,
        refusalRate: agentRuns.length ? refused / agentRuns.length : 0,
        avgLatency: Math.round(average(latencies)),
        p95Latency: percentile(latencies, 95),
        avgCitations: Math.round(
          average(ends.map((e) => Number(e.citations ?? 0)))
        ),
        stageAvg,
      },
      // newest first, capped for payload size
      runs: agentRuns.slice(-120).reverse(),
    },
    ingest: {
      metrics: {
        runs: ingestRuns.length,
        chunks: Number(lastIngestEnd?.chunks ?? 0),
        entities: Number(lastIngestEnd?.entities ?? 0),
        triples: Number(lastIngestEnd?.triples ?? 0),
        violations: Number(lastIngestEnd?.violations ?? 0),
        errors: Number(lastIngestEnd?.errors ?? 0),
        ms: Number(lastIngestEnd?.ms ?? 0),
        chunkEvents: ingestChunks,
      },
      runs: ingestRuns.slice(-3).reverse(),
    },
  });
}
