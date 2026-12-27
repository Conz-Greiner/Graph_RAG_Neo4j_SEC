import { NextRequest, NextResponse } from "next/server";
import {
  callAgent,
  embedderModelName,
  llmModelName,
  type AgentResponse,
} from "@/lib/backend";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 120; // 2 minutes for multi-hop queries

interface AskRequest {
  query: string;
}

export async function POST(req: NextRequest) {
  try {
    const body = (await req.json()) as AskRequest;
    const query = body.query?.trim();

    if (!query) {
      return NextResponse.json(
        { error: "Missing 'query' field" },
        { status: 400 }
      );
    }

    const result = await callAgent(query);
    return NextResponse.json(result);
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Unknown error";
    console.error("[/api/ask] Error:", message);
    return NextResponse.json(
      {
        error: message,
        answer: "",
        citations: [],
        retrieved: [],
        validation_passed: false,
        path: "",
        route_reason: "",
        latency_ms: 0,
      } satisfies AgentResponse,
      { status: 500 }
    );
  }
}

export async function GET() {
  // Return discovered model names + endpoint URLs (diagnostics)
  const llmModel = await llmModelName();
  const embedderModel = await embedderModelName();
  return NextResponse.json({
    llm_model: llmModel,
    embedder_model: embedderModel,
    llm_base_url: process.env.LLM_API_BASE_URL || "http://localhost:8000/v1",
    embedder_base_url: process.env.EMBEDDER_API_BASE_URL || "http://localhost:8002/v1",
  });
}
