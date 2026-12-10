"use client";

import { useState } from "react";
import { BarChart3, Settings, BookOpen, Database } from "lucide-react";

interface SidebarProps {
  showGraph: boolean;
  setShowGraph: (v: boolean) => void;
  showTrace: boolean;
  setShowTrace: (v: boolean) => void;
  selectedCompany: string | null;
  setSelectedCompany: (v: string | null) => void;
}

const COMPANIES = ["AAPL", "NVDA", "MSFT", "TSLA"];

export function Sidebar({
  showGraph,
  setShowGraph,
  showTrace,
  setShowTrace,
  selectedCompany,
  setSelectedCompany,
}: SidebarProps) {
  const [stats, setStats] = useState<{
    chunks?: number;
    entities?: number;
    triples?: number;
  }>({});

  // Fetch graph stats on mount
  useState(() => {
    fetch("/api/graph-data")
      .then((r) => r.json())
      .then((data) => {
        if (!data.error) {
          setStats({
            chunks: data.chunks,
            entities: data.entities,
            triples: data.triples,
          });
        }
      })
      .catch(() => {});
  });

  return (
    <aside className="w-72 border-r border-[var(--border)] bg-[var(--bg-secondary)] flex flex-col overflow-y-auto">
      {/* Configuration */}
      <div className="p-4 border-b border-[var(--border)]">
        <div className="flex items-center gap-2 mb-3">
          <Settings className="w-4 h-4 text-[var(--text-secondary)]" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Configuration
          </h2>
        </div>

        {/* Company filter */}
        <label className="text-xs text-[var(--text-secondary)] block mb-2">
          Companies in scope
        </label>
        <div className="flex flex-wrap gap-2 mb-4">
          {COMPANIES.map((c) => (
            <button
              key={c}
              onClick={() =>
                setSelectedCompany(selectedCompany === c ? null : c)
              }
              className={`text-xs px-2.5 py-1 rounded-md font-mono transition-colors ${
                selectedCompany === c || (!selectedCompany && true)
                  ? "bg-[var(--accent)] text-white"
                  : "bg-[var(--bg-card)] text-[var(--text-secondary)] border border-[var(--border)] hover:border-[var(--accent)]"
              }`}
            >
              {c}
            </button>
          ))}
        </div>

        {/* Toggles */}
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)] cursor-pointer">
            <input
              type="checkbox"
              checked={showGraph}
              onChange={(e) => setShowGraph(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            Show subgraph visualization
          </label>
          <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)] cursor-pointer">
            <input
              type="checkbox"
              checked={showTrace}
              onChange={(e) => setShowTrace(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            Show Langfuse trace link
          </label>
        </div>
      </div>

      {/* Graph stats */}
      <div className="p-4 border-b border-[var(--border)]">
        <div className="flex items-center gap-2 mb-3">
          <Database className="w-4 h-4 text-[var(--text-secondary)]" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Graph Stats
          </h2>
        </div>
        <div className="space-y-1.5 text-xs">
          <div className="flex justify-between">
            <span className="text-[var(--text-secondary)]">Chunks</span>
            <span className="text-[var(--text-primary)] font-mono">
              {stats.chunks ?? "..."}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-[var(--text-secondary)]">Entities</span>
            <span className="text-[var(--text-primary)] font-mono">
              {stats.entities ?? "..."}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-[var(--text-secondary)]">Triples</span>
            <span className="text-[var(--text-primary)] font-mono">
              {stats.triples ?? "..."}
            </span>
          </div>
        </div>
      </div>

      {/* About */}
      <div className="p-4 mt-auto">
        <div className="flex items-center gap-2 mb-2">
          <BookOpen className="w-4 h-4 text-[var(--text-secondary)]" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            About
          </h2>
        </div>
        <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
          Production-pattern agentic GraphRAG over SEC 10-K filings. Built on
          Neo4j Aura&apos;s native vector + graph capabilities.
        </p>
        <div className="mt-3 text-xs text-[var(--text-secondary)] space-y-1">
          <div>Companies: AAPL, NVDA, MSFT, TSLA</div>
          <div>Filings: 4 (FY2023-FY2024)</div>
          <div>Ontology: 11 node types, 10 relations</div>
        </div>
      </div>
    </aside>
  );
}
