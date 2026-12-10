"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import { ChatMessage } from "@/components/ChatMessage";
import { Sidebar } from "@/components/Sidebar";
import { GraphView } from "@/components/GraphView";
import { ExampleQueries } from "@/components/ExampleQueries";
import type { AgentResponse } from "@/lib/backend";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: AgentResponse;
}

const EXAMPLE_QUERIES = [
  { query: "What was NVIDIA's R&D expense in FY2024?", label: "Hop-0 → VECTOR" },
  { query: "Who are the named competitors of Apple?", label: "Hop-1 → GRAPH" },
  { query: "What risks do NVIDIA and its suppliers share?", label: "Hop-2 → HYBRID" },
  { query: "Compare the risk factors of Tesla and Apple.", label: "Hop-2 → HYBRID" },
  { query: "List the executives of Microsoft.", label: "Hop-1 → GRAPH" },
];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [showGraph, setShowGraph] = useState(true);
  const [showTrace, setShowTrace] = useState(false);
  const [selectedCompany, setSelectedCompany] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleQuery = useCallback(async (query: string) => {
    if (!query.trim() || loading) return;

    const userMsg: Message = {
      id: `user-${Date.now()}`,
      role: "user",
      content: query,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });

      const data: AgentResponse = await resp.json();

      const assistantMsg: Message = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        content: data.answer,
        response: data,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      const errorMsg: Message = {
        id: `error-${Date.now()}`,
        role: "assistant",
        content: `Error: ${err instanceof Error ? err.message : "Unknown error"}`,
        response: {
          answer: "",
          citations: [],
          retrieved: [],
          validation_passed: false,
          path: "",
          route_reason: "",
          latency_ms: 0,
          error: String(err),
        },
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  }, [loading]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleQuery(input);
    }
  };

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar */}
      <Sidebar
        showGraph={showGraph}
        setShowGraph={setShowGraph}
        showTrace={showTrace}
        setShowTrace={setShowTrace}
        selectedCompany={selectedCompany}
        setSelectedCompany={setSelectedCompany}
      />

      {/* Main content */}
      <main className="flex-1 flex flex-col overflow-hidden">
        {/* Header */}
        <header className="border-b border-[var(--border)] px-6 py-4">
          <h1 className="text-xl font-bold text-[var(--text-primary)]">
            Neo4j GraphRAG for SEC Filings
          </h1>
          <p className="text-sm text-[var(--text-secondary)] mt-1">
            Adaptive retrieval routing · Closed-ontology knowledge graph · Citation-validated generation
          </p>
        </header>

        {/* Example queries */}
        {messages.length === 0 && (
          <ExampleQueries queries={EXAMPLE_QUERIES} onSelect={handleQuery} />
        )}

        {/* Chat messages */}
        <div className="flex-1 overflow-y-auto px-6 py-4 space-y-6">
          {messages.map((msg) => (
            <ChatMessage
              key={msg.id}
              message={msg}
              showGraph={showGraph}
              showTrace={showTrace}
            />
          ))}
          {loading && (
            <div className="flex items-center gap-3 text-[var(--text-secondary)]">
              <span className="spinner" />
              <span className="text-sm">
                Routing → Retrieving → Generating → Validating...
              </span>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Input */}
        <div className="border-t border-[var(--border)] px-6 py-4">
          <div className="flex items-end gap-3 max-w-4xl mx-auto">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask about SEC 10-K filings..."
              rows={1}
              className="flex-1 bg-[var(--bg-secondary)] text-[var(--text-primary)] border border-[var(--border)] rounded-lg px-4 py-3 text-sm resize-none focus:outline-none focus:border-[var(--accent)] transition-colors"
              style={{ minHeight: "44px", maxHeight: "120px" }}
              disabled={loading}
            />
            <button
              onClick={() => handleQuery(input)}
              disabled={loading || !input.trim()}
              className="bg-[var(--accent)] hover:bg-[var(--accent-hover)] disabled:opacity-50 disabled:cursor-not-allowed text-white font-medium px-5 py-3 rounded-lg text-sm transition-colors whitespace-nowrap"
            >
              Send
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}
