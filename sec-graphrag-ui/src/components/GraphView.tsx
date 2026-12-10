"use client";

import { useRef, useEffect, useMemo } from "react";
import type { Citation, RetrievedChunk } from "@/lib/backend";

interface GraphViewProps {
  chunks: RetrievedChunk[];
  citations: Citation[];
}

const NODE_COLORS: Record<string, string> = {
  RISK: "#EF5350",
  METRIC: "#FFF176",
  DEFAULT: "#4FC3F7",
};

interface GraphNode {
  id: string;
  label: string;
  color: string;
  size: number;
}

interface GraphEdge {
  source: string;
  target: string;
}

export function GraphView({ chunks, citations }: GraphViewProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Build the graph data: query node center + cited chunk nodes around it
  const { nodes, links } = useMemo(() => {
    const nodeList: GraphNode[] = [];
    const linkList: GraphEdge[] = [];
    const seenIds = new Set<string>();

    const queryId = "query";
    nodeList.push({
      id: queryId,
      label: "Query",
      color: "#FF6F00",
      size: 30,
    });

    for (const citation of citations) {
      if (!citation.valid || !citation.chunk_id) continue;
      if (seenIds.has(citation.chunk_id)) continue;
      seenIds.add(citation.chunk_id);

      const chunk = chunks.find((c) => c.chunk_id === citation.chunk_id);
      const item = chunk?.item || "";
      const isRisk = item.includes("1A");
      const color = isRisk ? NODE_COLORS.RISK : NODE_COLORS.METRIC;

      const text = chunk?.text || "";
      const label = `[${citation.n}] ${text.slice(0, 35)}${text.length > 35 ? "..." : ""}`;

      nodeList.push({
        id: citation.chunk_id,
        label,
        color,
        size: 20,
      });

      linkList.push({ source: queryId, target: citation.chunk_id });
    }

    return { nodes: nodeList, links: linkList };
  }, [chunks, citations]);

  // Render with react-force-graph-2d (dynamic import to avoid SSR issues)
  useEffect(() => {
    if (!containerRef.current || nodes.length <= 1) return;

    let cancelled = false;

    (async () => {
      try {
        const ForceGraph2DModule = await import("react-force-graph-2d");
        const ForceGraph2D = ForceGraph2DModule.default;
        const ReactDomClient = await import("react-dom/client");
        const ReactDOM = ReactDomClient.default;

        if (cancelled || !containerRef.current) return;

        const container = containerRef.current;
        container.innerHTML = "";

        const wrapper = document.createElement("div");
        wrapper.style.width = "100%";
        wrapper.style.height = "400px";
        container.appendChild(wrapper);

        const root = ReactDOM.createRoot(wrapper);

        // Build props as a plain object with `any` types to avoid TS friction
        // with the library's generic prop signatures
        const props: Record<string, unknown> = {
          graphData: { nodes, links },
          nodeRelSize: 8,
          nodeId: "id",
          nodeColor: (n: GraphNode) => n.color,
          nodeLabel: (n: GraphNode) => n.label,
          nodeVal: (n: GraphNode) => n.size,
          linkColor: () => "#94a3b8",
          linkWidth: () => 2,
          width: wrapper.clientWidth,
          height: 400,
          backgroundColor: "#ffffff",
          onNodeClick: (n: GraphNode) => {
            if (n.id !== "query") {
              const chunk = chunks.find((c) => c.chunk_id === n.id);
              if (chunk?.source_url) {
                window.open(chunk.source_url, "_blank");
              }
            }
          },
        };

        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const element = (ForceGraph2D as any)(props);
        root.render(element);

        return () => {
          root.unmount();
        };
      } catch (err) {
        console.error("[GraphView] Failed to render graph:", err);
        if (containerRef.current && !cancelled) {
          containerRef.current.innerHTML = `
            <div style="padding: 20px; color: #666; font-size: 14px; background: #fff; border-radius: 8px;">
              <p style="margin: 0 0 8px 0; font-weight: 600; color: #333;">Retrieved subgraph</p>
              <p style="margin: 0;">${nodes.length - 1} cited chunks (visualization unavailable — see retrieved chunks list below)</p>
            </div>
          `;
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [nodes, links, chunks]);

  if (nodes.length <= 1) {
    return null;
  }

  return (
    <div>
      <div className="text-xs text-[var(--text-secondary)] mb-1 flex items-center gap-2">
        <span className="font-semibold">Retrieved subgraph</span>
        <span>—</span>
        <span>
          {nodes.length - 1} cited chunks (red = Item 1A risk, yellow = Item 7
          MD&amp;A)
        </span>
      </div>
      <div
        ref={containerRef}
        className="graph-container"
        style={{ width: "100%", minHeight: "400px" }}
      />
    </div>
  );
}
