"use client";

import { Lightbulb } from "lucide-react";

interface ExampleQueriesProps {
  queries: { query: string; label: string }[];
  onSelect: (query: string) => void;
}

export function ExampleQueries({ queries, onSelect }: ExampleQueriesProps) {
  return (
    <div className="px-6 py-4 border-b border-[var(--border)]">
      <div className="flex items-center gap-2 mb-3">
        <Lightbulb className="w-4 h-4 text-[var(--warning)]" />
        <h2 className="text-sm font-semibold text-[var(--text-primary)]">
          Example queries (click to try)
        </h2>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {queries.map((q, i) => (
          <button
            key={i}
            onClick={() => onSelect(q.query)}
            className="text-left p-3 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border)] hover:border-[var(--accent)] transition-colors group"
          >
            <p className="text-sm text-[var(--text-primary)] mb-1 line-clamp-2">
              {q.query}
            </p>
            <p className="text-xs text-[var(--text-secondary)] group-hover:text-[var(--accent)] transition-colors">
              {q.label}
            </p>
          </button>
        ))}
      </div>
    </div>
  );
}
