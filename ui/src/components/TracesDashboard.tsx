"use client";

/**
 * Self-contained tracing dashboard (/traces).
 *
 * Visualizes data/traces/traces.jsonl — the ONE event log written by both
 * the Python pipeline (load_graph.py, eval notebook) and the Node ask
 * pipeline. No Langfuse, no external service; see
 * docs/adr/0005-self-contained-tracing.md.
 */

import { Fragment, useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  Database,
  Layers,
  RefreshCw,
  Timer,
  XCircle,
} from "lucide-react";
import type { TraceEvent } from "@/lib/tracing";

// ---------------------------------------------------------------------------
// Payload types (shape of GET /api/traces)
// ---------------------------------------------------------------------------

interface AgentMetrics {
  total: number;
  answered: number;
  refused: number;
  errors: number;
  refusalRate: number;
  avgLatency: number;
  p95Latency: number;
  avgCitations: number;
  stageAvg: Record<string, number>;
}

interface IngestMetrics {
  runs: number;
  chunks: number;
  entities: number;
  triples: number;
  violations: number;
  errors: number;
  ms: number;
  chunkEvents: number;
}

interface TracesPayload {
  traceFile: string;
  generatedAt: string;
  agent: { metrics: AgentMetrics; runs: TraceEvent[][] };
  ingest: { metrics: IngestMetrics; runs: TraceEvent[][] };
}

// ---------------------------------------------------------------------------
// Run helpers
// ---------------------------------------------------------------------------

interface RunInfo {
  ts: string;
  query: string;
  path: string;
  reason: string;
  latency: number;
  attempts: number;
  citations: number;
  status: string;
  answer: string;
  chunks: number;
}

function runInfo(evs: TraceEvent[]): RunInfo {
  const start = evs.find((e) => e.stage === "agent.start");
  const end = [...evs].filter((e) => e.stage === "agent.end").at(-1);
  const retrieve = evs.find((e) => e.stage === "agent.retrieve");
  return {
    ts: String(start?.ts ?? evs[0]?.ts ?? ""),
    query: String(start?.query ?? ""),
    path: String(retrieve?.path ?? ""),
    reason: String(retrieve?.reason ?? ""),
    latency: Number(end?.ms ?? 0),
    attempts: Number(end?.attempts ?? 0),
    citations: Number(end?.citations ?? 0),
    status: String(end?.status ?? "ok"),
    answer: String(end?.answer ?? ""),
    chunks: Number(retrieve?.chunks ?? 0),
  };
}

const fmtMs = (ms: number): string =>
  ms >= 10_000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;

const fmtTime = (iso: string): string => {
  try {
    return new Date(iso).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "";
  }
};

const statusColor = (s: string): string =>
  s === "answered"
    ? "var(--success)"
    : s === "refused"
      ? "var(--warning)"
      : "var(--error)";

// ---------------------------------------------------------------------------
// Small building blocks
// ---------------------------------------------------------------------------

function Kpi({
  label,
  value,
  sub,
  color,
}: {
  label: string;
  value: string;
  sub?: string;
  color?: string;
}) {
  return (
    <div className="p-4 rounded-xl bg-[var(--bg-card)] border border-[var(--border)]">
      <div className="text-xs text-[var(--text-secondary)] mb-1.5">
        {label}
      </div>
      <div
        className="text-2xl font-bold font-mono"
        style={{ color: color ?? "var(--text-primary)" }}
      >
        {value}
      </div>
      {sub && (
        <div className="text-xs text-[var(--text-secondary)] mt-1">{sub}</div>
      )}
    </div>
  );
}

function StatusPill({ status }: { status: string }) {
  const color = statusColor(status);
  const Icon =
    status === "answered" ? CheckCircle2 : status === "refused" ? XCircle : XCircle;
  return (
    <span
      className="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-md border font-mono"
      style={{ color, borderColor: color }}
    >
      <Icon className="w-3 h-3" />
      {status}
    </span>
  );
}

/** Vertical bar chart of the last N run latencies (pure SVG, no deps). */
function LatencyChart({ runs }: { runs: TraceEvent[][] }) {
  const infos = runs.slice(-40).map(runInfo);
  if (infos.length === 0) {
    return (
      <p className="text-xs text-[var(--text-secondary)]">
        No runs yet — ask a query in the chat.
      </p>
    );
  }
  const W = 640;
  const H = 176;
  const padT = 8;
  const padB = 20;
  const max = Math.max(...infos.map((r) => r.latency), 1);
  const bw = (W - 8) / infos.length;
  const scale = (v: number) => (H - padB - padT) * (v / max);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="w-full h-auto"
      role="img"
      aria-label="Run latency chart"
    >
      {/* gridlines at 25 / 50 / 75 / 100 % */}
      {[0.25, 0.5, 0.75, 1].map((f) => (
        <line
          key={f}
          x1="0"
          x2={W}
          y1={padT + (H - padB - padT) * (1 - f)}
          y2={padT + (H - padB - padT) * (1 - f)}
          stroke="var(--border)"
          strokeDasharray="3 4"
          strokeWidth="1"
        />
      ))}
      <text
        x="4"
        y={padT + 10}
        className="fill-[var(--text-secondary)]"
        style={{ fontSize: 9, fontFamily: "monospace" }}
      >
        {fmtMs(max)}
      </text>
      {infos.map((r, i) => {
        const h = scale(r.latency);
        const x = 4 + i * bw;
        const y = H - padB - h;
        return (
          <g key={i}>
            <title>{`${r.query.slice(0, 80)} — ${fmtMs(r.latency)} — ${r.status}`}</title>
            <rect
              x={x + bw * 0.15}
              y={y}
              width={Math.max(2, bw * 0.7)}
              height={Math.max(2, h)}
              rx="2"
              fill={statusColor(r.status)}
              opacity={0.85}
            />
          </g>
        );
      })}
    </svg>
  );
}

/** Horizontal bars: average milliseconds per pipeline stage. */
function StageBreakdown({ stageAvg }: { stageAvg: Record<string, number> }) {
  const order = ["agent.route", "agent.retrieve", "agent.generate", "agent.validate"];
  const rows = order
    .filter((s) => stageAvg[s] !== undefined)
    .map((s) => ({ stage: s, ms: stageAvg[s] }));
  if (rows.length === 0) {
    return (
      <p className="text-xs text-[var(--text-secondary)]">
        No stage timings yet.
      </p>
    );
  }
  const max = Math.max(...rows.map((r) => r.ms), 1);
  return (
    <div className="space-y-3">
      {rows.map((r) => (
        <div key={r.stage}>
          <div className="flex justify-between text-xs mb-1">
            <span className="font-mono text-[var(--text-secondary)]">
              {r.stage.replace("agent.", "")}
            </span>
            <span className="font-mono text-[var(--text-primary)]">
              {fmtMs(r.ms)}
            </span>
          </div>
          <div className="h-2 rounded-full bg-[var(--bg-secondary)] overflow-hidden">
            <div
              className="h-full rounded-full bg-[var(--accent)]"
              style={{ width: `${Math.max(2, (r.ms / max) * 100)}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

/** Full trace-back for one selected run: stage timeline + answer + outcome. */
function RunDetail({ run }: { run: TraceEvent[] }) {
  const info = runInfo(run);
  return (
    <div className="mt-3 p-4 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border)] space-y-4">
      <div>
        <div className="text-xs text-[var(--text-secondary)] mb-1">Query</div>
        <div className="text-sm text-[var(--text-primary)]">
          {info.query || <span className="italic">—</span>}
        </div>
        <div className="text-xs text-[var(--text-secondary)] mt-2 italic">
          Route: {info.reason || "—"} · path {info.path || "—"} ·{" "}
          {info.chunks} chunks retrieved
        </div>
      </div>

      {/* Stage timeline */}
      <div>
        <div className="text-xs text-[var(--text-secondary)] mb-2">
          Pipeline stages
        </div>
        <div className="space-y-1.5">
          {run
            .filter((e) => e.stage !== "agent.start")
            .map((e, i) => (
              <div
                key={i}
                className="flex items-center gap-3 text-xs font-mono"
              >
                <span className="text-[var(--text-secondary)] w-16 shrink-0">
                  {fmtTime(e.ts)}
                </span>
                <span className="text-[var(--text-primary)] w-28 shrink-0">
                  {String(e.stage).replace("agent.", "")}
                </span>
                <span className="text-[var(--text-secondary)] w-14 shrink-0">
                  {typeof e.ms === "number" && e.ms > 0
                    ? fmtMs(e.ms)
                    : "—"}
                </span>
                <span className="text-[var(--text-secondary)] truncate">
                  {summarizeEvent(e)}
                </span>
              </div>
            ))}
        </div>
      </div>

      {/* Answer preview (truncated at trace time) */}
      {info.answer && (
        <div>
          <div className="text-xs text-[var(--text-secondary)] mb-1">
            Final answer
          </div>
          <p className="text-xs text-[var(--text-primary)] leading-relaxed whitespace-pre-wrap bg-[var(--bg-card)] border border-[var(--border)] rounded-lg p-3 font-mono">
            {info.answer}
          </p>
        </div>
      )}
    </div>
  );
}

function summarizeEvent(e: TraceEvent): string {
  const parts: string[] = [];
  const push = (k: string, v: unknown) =>
    v !== undefined && v !== null && v !== "" && parts.push(`${k}=${v}`);
  push("path", e.path);
  push("chunks", e.chunks);
  push("attempt", e.attempt);
  push("chars", e.chars);
  if (e.passed !== undefined) push("passed", e.passed);
  push("citations", e.citations);
  if (e.status && e.stage !== "agent.end") push("status", e.status);
  if (e.error) parts.push(`error=${String(e.error).slice(0, 60)}`);
  return parts.join(" · ");
}

// ---------------------------------------------------------------------------
// Dashboard
// ---------------------------------------------------------------------------

export function TracesDashboard() {
  const [data, setData] = useState<TracesPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [auto, setAuto] = useState(true);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const r = await fetch("/api/traces", { cache: "no-store" });
      if (!r.ok) throw new Error(`/api/traces → ${r.status}`);
      setData((await r.json()) as TracesPayload);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!auto) return;
    const id = setInterval(load, 5000);
    return () => clearInterval(id);
  }, [auto, load]);

  const m = data?.agent.metrics;
  const ingest = data?.ingest.metrics;
  const hasAny =
    (m && m.total > 0) || (ingest && ingest.runs > 0);

  return (
    <div className="h-screen overflow-y-auto bg-[var(--bg-primary)]">
      {/* Header */}
      <header className="sticky top-0 z-10 border-b border-[var(--border)] bg-[var(--bg-primary)]/95 backdrop-blur px-6 py-4 flex items-center gap-4">
        <Link
          href="/"
          className="flex items-center gap-2 text-xs text-[var(--text-secondary)] hover:text-[var(--accent)] transition-colors"
        >
          <ArrowLeft className="w-3.5 h-3.5" /> Chat
        </Link>
        <div className="flex items-center gap-2">
          <Activity className="w-5 h-5 text-[var(--accent)]" />
          <h1 className="text-lg font-bold text-[var(--text-primary)]">
            Pipeline Traces
          </h1>
        </div>
        <div className="flex-1" />
        {data && (
          <span className="text-xs text-[var(--text-secondary)] font-mono hidden md:block truncate max-w-xs">
            {data.traceFile}
          </span>
        )}
        <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)] cursor-pointer">
          <input
            type="checkbox"
            checked={auto}
            onChange={(e) => setAuto(e.target.checked)}
            className="accent-[var(--accent)]"
          />
          Auto 5s
        </label>
        <button
          onClick={load}
          disabled={loading}
          className="flex items-center gap-2 text-xs px-3 py-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] hover:border-[var(--accent)] transition-colors disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </header>

      <div className="max-w-6xl mx-auto px-6 py-6 space-y-6">
        {error && (
          <div className="p-3 rounded-lg border border-[var(--error)] text-xs text-[var(--error)]">
            {error}
          </div>
        )}

        {loading && !data && (
          <p className="text-sm text-[var(--text-secondary)]">Loading traces…</p>
        )}

        {data && !hasAny && (
          <div className="p-8 rounded-xl bg-[var(--bg-card)] border border-[var(--border)] text-center">
            <Activity className="w-8 h-8 mx-auto text-[var(--text-secondary)] mb-3" />
            <p className="text-sm text-[var(--text-primary)] mb-2">
              No trace events yet
            </p>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed max-w-md mx-auto">
              Events appear here when the pipeline runs:{" "}
              <code className="font-mono">uv run python scripts/load_graph.py</code>{" "}
              writes ingestion events, and every question asked in the chat
              writes agent events to{" "}
              <code className="font-mono">{data.traceFile}</code>.
            </p>
          </div>
        )}

        {m && m.total > 0 && (
          <>
            {/* KPI row */}
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
              <Kpi label="Runs" value={String(m.total)} />
              <Kpi
                label="Answered"
                value={String(m.answered)}
                sub={`${Math.round((m.answered / m.total) * 100)}%`}
                color="var(--success)"
              />
              <Kpi
                label="Refused"
                value={String(m.refused)}
                sub={`${Math.round(m.refusalRate * 100)}% refusal rate`}
                color="var(--warning)"
              />
              <Kpi
                label="Errors"
                value={String(m.errors)}
                color={m.errors ? "var(--error)" : undefined}
              />
              <Kpi label="Avg latency" value={fmtMs(m.avgLatency)} />
              <Kpi label="P95 latency" value={fmtMs(m.p95Latency)} />
            </div>
            <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-[var(--text-secondary)]">
              <span className="flex items-center gap-1.5">
                <Timer className="w-3.5 h-3.5" /> avg {fmtMs(m.avgLatency)} ·
                p95 {fmtMs(m.p95Latency)}
              </span>
              <span className="flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5" /> avg citations{" "}
                {m.avgCitations}
              </span>
              <span className="flex items-center gap-1.5">
                <Database className="w-3.5 h-3.5" /> last ingestion{" "}
                {ingestLabel(ingest)}
              </span>
            </div>

            {/* Charts */}
            <div className="grid md:grid-cols-3 gap-4">
              <div className="md:col-span-2 p-4 rounded-xl bg-[var(--bg-card)] border border-[var(--border)]">
                <h2 className="text-sm font-semibold text-[var(--text-primary)] mb-3">
                  Latency — last 40 runs
                </h2>
                <LatencyChart runs={data.agent.runs} />
                <div className="flex gap-4 mt-2 text-xs text-[var(--text-secondary)]">
                  <span className="flex items-center gap-1.5">
                    <i className="w-2.5 h-2.5 rounded-sm inline-block" style={{ background: "var(--success)" }} /> answered
                  </span>
                  <span className="flex items-center gap-1.5">
                    <i className="w-2.5 h-2.5 rounded-sm inline-block" style={{ background: "var(--warning)" }} /> refused
                  </span>
                  <span className="flex items-center gap-1.5">
                    <i className="w-2.5 h-2.5 rounded-sm inline-block" style={{ background: "var(--error)" }} /> error
                  </span>
                </div>
              </div>
              <div className="p-4 rounded-xl bg-[var(--bg-card)] border border-[var(--border)]">
                <h2 className="text-sm font-semibold text-[var(--text-primary)] mb-3">
                  Avg per stage
                </h2>
                <StageBreakdown stageAvg={m.stageAvg} />
              </div>
            </div>

            {/* Runs table */}
            <div className="rounded-xl bg-[var(--bg-card)] border border-[var(--border)] overflow-hidden">
              <div className="px-4 py-3 border-b border-[var(--border)] flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                  Recent runs
                </h2>
                <span className="text-xs text-[var(--text-secondary)]">
                  click a row for the full trace-back
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-[var(--text-secondary)] border-b border-[var(--border)]">
                      <th className="text-left font-medium px-4 py-2">Time</th>
                      <th className="text-left font-medium px-4 py-2">Query</th>
                      <th className="text-left font-medium px-2 py-2">Path</th>
                      <th className="text-right font-medium px-2 py-2">Latency</th>
                      <th className="text-right font-medium px-2 py-2">Tries</th>
                      <th className="text-right font-medium px-2 py-2">Cites</th>
                      <th className="text-left font-medium px-4 py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.agent.runs.map((run) => {
                      const info = runInfo(run);
                      const runId = String(run[0]?.run_id ?? "");
                      const isOpen = selected === runId;
                      return (
                        <Fragment key={runId}>
                          <tr
                            onClick={() => setSelected(isOpen ? null : runId)}
                            className="cursor-pointer border-b border-[var(--border)] hover:bg-[var(--bg-secondary)] transition-colors"
                          >
                            <td className="px-4 py-2 font-mono text-[var(--text-secondary)] whitespace-nowrap">
                              {fmtTime(info.ts)}
                            </td>
                            <td className="px-4 py-2 text-[var(--text-primary)] max-w-xs truncate">
                              {info.query}
                            </td>
                            <td className="px-2 py-2 font-mono text-[var(--accent)]">
                              {info.path}
                            </td>
                            <td className="px-2 py-2 text-right font-mono text-[var(--text-primary)] whitespace-nowrap">
                              {fmtMs(info.latency)}
                            </td>
                            <td className="px-2 py-2 text-right font-mono text-[var(--text-secondary)]">
                              {info.attempts}
                            </td>
                            <td className="px-2 py-2 text-right font-mono text-[var(--text-secondary)]">
                              {info.citations}
                            </td>
                            <td className="px-4 py-2">
                              <StatusPill status={info.status} />
                            </td>
                          </tr>
                          {isOpen && (
                            <tr className="border-b border-[var(--border)]">
                              <td colSpan={7} className="px-4 py-2">
                                <RunDetail run={run} />
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {/* Ingestion summary */}
        {ingest && ingest.runs > 0 && (
          <div className="rounded-xl bg-[var(--bg-card)] border border-[var(--border)] p-4">
            <h2 className="text-sm font-semibold text-[var(--text-primary)] mb-3">
              Last ingestion (load_graph.py)
            </h2>
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-4 text-xs">
              {[
                ["Chunks", ingest.chunks],
                ["Entities", ingest.entities],
                ["Triples", ingest.triples],
                ["Violations", ingest.violations],
                ["Errors", ingest.errors],
              ].map(([label, v]) => (
                <div key={String(label)}>
                  <div className="text-[var(--text-secondary)] mb-0.5">{label}</div>
                  <div className="text-lg font-bold font-mono text-[var(--text-primary)]">
                    {String(v)}
                  </div>
                </div>
              ))}
              <div>
                <div className="text-[var(--text-secondary)] mb-0.5">Duration</div>
                <div className="text-lg font-bold font-mono text-[var(--text-primary)]">
                  {fmtMs(ingest.ms)}
                </div>
              </div>
              <div>
                <div className="text-[var(--text-secondary)] mb-0.5">Avg / chunk</div>
                <div className="text-lg font-bold font-mono text-[var(--text-primary)]">
                  {ingest.chunks ? fmtMs(ingest.ms / ingest.chunks) : "—"}
                </div>
              </div>
            </div>
          </div>
        )}

        <p className="text-xs text-[var(--text-secondary)] pb-6">
          Self-contained tracing — events are appended to{" "}
          <code className="font-mono">{data?.traceFile ?? "data/traces/traces.jsonl"}</code>{" "}
          by both the Python pipeline and the chat runtime. Rotate or truncate
          the file if it grows past a few MB.
        </p>
      </div>
    </div>
  );
}

function ingestLabel(ingest: IngestMetrics | undefined): string {
  if (!ingest || ingest.runs === 0) return "none yet";
  return `${ingest.chunks} chunks · ${ingest.triples} triples`;
}
