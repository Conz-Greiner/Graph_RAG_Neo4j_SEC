import { NextRequest, NextResponse } from "next/server";
import { getGraphStats, getSubgraph } from "@/lib/backend";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(req: NextRequest) {
  const searchParams = req.nextUrl.searchParams;
  const company = searchParams.get("company");

  try {
    if (company) {
      // Return subgraph for a specific company
      const data = await getSubgraph(company);
      return NextResponse.json(data);
    } else {
      // Return overall graph stats
      const stats = await getGraphStats();
      return NextResponse.json(stats);
    }
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Unknown error";
    console.error("[/api/graph-data] Error:", message);
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
