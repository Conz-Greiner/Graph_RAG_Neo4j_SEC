"use client";

import { useState } from "react";
import { User, Bot, FileText, ExternalLink, CheckCircle, XCircle } from "lucide-react";
import type { AgentResponse, Citation, RetrievedChunk } from "@/lib/backend";
import { GraphView } from "./GraphView";

interface ChatMessageProps {
  message: {
    id: string;
    role: "user" | "assistant";
    content: string;
    response?: AgentResponse;
  };
  showGraph: boolean;
  showTrace: boolean;
}

export function ChatMessage({ message, showGraph, showTrace }: ChatMessageProps) {
  const [showChunks, setShowChunks] = useState(false);

  const isUser = message.role === "user";
  const response = message.response;

  return (
    <div className="chat-message flex gap-3">
      {/* Avatar */}
      <div
        className={`flex-shrink-0 w-8 h-8 rounded-lg flex items-center justify-center ${
          isUser
            ? "bg-[var(--accent)]"
            : "bg-[var(--bg-card)] border border-[var(--border)]"
        }`}
      >
        {isUser ? (
          <User className="w-4 h-4 text-white" />
        ) : (
          <Bot className="w-4 h-4 text-[var(--text-primary)]" />
        )}
      </div>

      {/* Content */}
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2 mb-1">
          <span className="text-sm font-semibold text-[var(--text-primary)]">
            {isUser ? "You" : "Assistant"}
          </span>
          {response && !isUser && (
            <>
              <span className="text-xs px-2 py-0.5 rounded-md bg-[var(--bg-card)] text-[var(--text-secondary)] border border-[var(--border)] font-mono">
                {response.path}
              </span>
              <span className="text-xs text-[var(--text-secondary)]">
                {response.latency_ms}ms
              </span>
              {response.validation_passed ? (
                <span className="flex items-center gap-1 text-xs text-[var(--success)]">
                  <CheckCircle className="w-3 h-3" /> Validated
                </span>
              ) : (
                <span className="flex items-center gap-1 text-xs text-[var(--error)]">
                  <XCircle className="w-3 h-3" /> Refused
                </span>
              )}
            </>
          )}
        </div>

        {/* Answer text with citations */}
        {!isUser && response ? (
          <AnswerWithCitations
            text={message.content}
            citations={response.citations}
          />
        ) : (
          <p className="text-sm text-[var(--text-primary)] leading-relaxed whitespace-pre-wrap">
            {message.content}
          </p>
        )}

        {/* Route reason */}
        {response && !isUser && response.route_reason && (
          <p className="text-xs text-[var(--text-secondary)] mt-2 italic">
            Route: {response.route_reason}
          </p>
        )}

        {/* Subgraph visualization */}
        {showGraph && response && !isUser && response.citations.length > 0 && (
          <div className="mt-3">
            <GraphView chunks={response.retrieved} citations={response.citations} />
          </div>
        )}

        {/* Retrieved chunks expander */}
        {response && !isUser && response.retrieved.length > 0 && (
          <div className="mt-3">
            <button
              onClick={() => setShowChunks(!showChunks)}
              className="flex items-center gap-2 text-xs text-[var(--text-secondary)] hover:text-[var(--accent)] transition-colors"
            >
              <FileText className="w-3.5 h-3.5" />
              Retrieved chunks ({response.retrieved.length})
              <span className="text-[var(--text-secondary)]">
                {showChunks ? "▼" : "▶"}
              </span>
            </button>
            {showChunks && (
              <div className="mt-2 space-y-2">
                {response.retrieved.map((chunk, i) => (
                  <ChunkCard key={i} index={i + 1} chunk={chunk} />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Answer with inline citations rendered as links
// ---------------------------------------------------------------------------

function AnswerWithCitations({
  text,
  citations,
}: {
  text: string;
  citations: Citation[];
}) {
  const citationMap = new Map(citations.map((c) => [c.n, c]));

  // Split on [n] markers
  const parts = text.split(/(\[\d+\])/);

  return (
    <div className="text-sm text-[var(--text-primary)] leading-relaxed">
      {parts.map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/);
        if (match) {
          const n = parseInt(match[1], 10);
          const citation = citationMap.get(n);
          if (citation && citation.valid && citation.source_url) {
            return (
              <a
                key={i}
                href={citation.source_url}
                target="_blank"
                rel="noopener noreferrer"
                className="citation-link"
              >
                [{n}]
              </a>
            );
          } else if (citation && !citation.valid) {
            return (
              <span key={i} className="citation-link citation-invalid">
                [{n}]
              </span>
            );
          }
          return (
            <span key={i} className="citation-link">
              [{n}]
            </span>
          );
        }
        // Render text, preserving line breaks
        return (
          <span key={i} className="whitespace-pre-wrap">
            {part}
          </span>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Retrieved chunk card
// ---------------------------------------------------------------------------

function ChunkCard({ index, chunk }: { index: number; chunk: RetrievedChunk }) {
  return (
    <div className="p-3 rounded-lg bg-[var(--bg-card)] border border-[var(--border)]">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-bold text-[var(--accent)]">
            [{index}]
          </span>
          <span className="text-xs text-[var(--text-secondary)] font-mono">
            score={chunk.score.toFixed(3)}
          </span>
          <span className="text-xs text-[var(--text-secondary)] font-mono">
            {chunk.path}
          </span>
        </div>
        {chunk.source_url && (
          <a
            href={chunk.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-xs text-[var(--accent)] hover:text-[var(--accent-hover)] flex items-center gap-1"
          >
            SEC filing <ExternalLink className="w-3 h-3" />
          </a>
        )}
      </div>
      <p className="text-xs text-[var(--text-secondary)] leading-relaxed line-clamp-3">
        {chunk.text}
      </p>
      <div className="mt-1 text-xs text-[var(--text-secondary)] font-mono">
        accession={chunk.accession_no} | item={chunk.item}
      </div>
    </div>
  );
}
