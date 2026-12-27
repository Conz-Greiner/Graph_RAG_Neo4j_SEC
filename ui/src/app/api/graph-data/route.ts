import { NextResponse } from "next/server";
import { getGraphStats } from "@/lib/backend";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const stats = await getGraphStats();
    return NextResponse.json(stats);
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Unknown error";
    console.error("[/api/graph-data] Error:", message);
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
