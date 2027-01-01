/**
 * Backend integration layer for the SEC GraphRAG UI.
 *
 * Bridges the Next.js frontend directly to the system backend — no Python
 * process is required:
 *   - vLLM LLM server (default port 8000) — chat completions
 *   - vLLM embedder (default port 8002)   — text embeddings
 *   - Neo4j Aura                          — graph + vector search (HTTP API)
 *
 * The agent pipeline mirrors the Python implementation:
 *   route -> retrieve (vector | graph | hybrid) -> generate -> validate citations
 *   with MAX_ITERATIONS=2 retries and a deterministic refusal on failure.
 *
 * Every stage also emits a tracing event to data/traces/traces.jsonl
 * (see ./tracing.ts) — the same file the Python pipeline writes and the
 * /traces dashboard reads.
 */

import { emitTrace, newRunId } from "./tracing";

// ---------------------------------------------------------------------------
// Types (public API shape)
// ---------------------------------------------------------------------------

export interface Citation {
  n: number;
  chunk_id: string | null;
  source_url: string | null;
  valid: boolean;
}

export interface RetrievedChunk {
  chunk_id: string;
  text: string;
  score: number;
  source_url: string;
  accession_no: string;
  item: string;
  path: string;
}

export interface AgentResponse {
  answer: string;
  citations: Citation[];
  retrieved: RetrievedChunk[];
  validation_passed: boolean;
  path: string;
  route_reason: string;
  latency_ms: number;
  error?: string;
}

export interface GraphStats {
  chunks: number;
  entities: number;
  triples: number;
  relationTypes: { type: string; count: number }[];
}

// ---------------------------------------------------------------------------
// Configuration (env-driven)
// ---------------------------------------------------------------------------

const LLM_BASE_URL =
  process.env.LLM_API_BASE_URL || "http://localhost:8000/v1";
const LLM_API_KEY = process.env.LLM_API_KEY || "vllm-dummy";
const EMBEDDER_BASE_URL =
  process.env.EMBEDDER_API_BASE_URL || "http://localhost:8002/v1";
const EMBEDDER_API_KEY = process.env.EMBEDDER_API_KEY || "vllm-dummy";
const NEO4J_URI = process.env.NEO4J_URI || "";
const NEO4J_USER = process.env.NEO4J_USER || "neo4j";
const NEO4J_PASSWORD = process.env.NEO4J_PASSWORD || "";

const FETCH_TIMEOUT_MS = 10_000;

// ---------------------------------------------------------------------------
// Model name auto-discovery
//
// Queries vLLM's GET /v1/models at startup and uses whatever name vLLM is
// actually serving. This makes the system immune to model-name mismatches
// between .env files and the running vLLM --served-model-name flags.
// ---------------------------------------------------------------------------

let cachedLLMModel: string | null = null;
let cachedEmbedderModel: string | null = null;

async function fetchModelId(
  baseUrl: string,
  apiKey: string,
  fallback: string
): Promise<string> {
  try {
    const resp = await fetch(`${baseUrl}/models`, {
      headers: { Authorization: `Bearer ${apiKey}` },
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (resp.ok) {
      const data = (await resp.json()) as {
        data?: { id?: string }[];
      };
      const modelId = data?.data?.[0]?.id;
      if (modelId) return modelId;
    }
  } catch {
    // vLLM not reachable — fall through to the .env value
  }
  return fallback;
}

export async function llmModelName(): Promise<string> {
  if (cachedLLMModel) return cachedLLMModel;
  cachedLLMModel = await fetchModelId(
    LLM_BASE_URL,
    LLM_API_KEY,
    process.env.LLM_MODEL || "granite-4.2-8b"
  );
  return cachedLLMModel;
}

export async function embedderModelName(): Promise<string> {
  if (cachedEmbedderModel) return cachedEmbedderModel;
  cachedEmbedderModel = await fetchModelId(
    EMBEDDER_BASE_URL,
    EMBEDDER_API_KEY,
    process.env.EMBEDDER_MODEL || "granite-embedding"
  );
  return cachedEmbedderModel;
}

// ---------------------------------------------------------------------------
// Embedding (truncated to fit the embedder's 512-token context window)
// ---------------------------------------------------------------------------

export async function embed(text: string): Promise<number[]> {
  const model = await embedderModelName();
  const truncated = text.slice(0, 1500);

  const resp = await fetch(`${EMBEDDER_BASE_URL}/embeddings`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${EMBEDDER_API_KEY}`,
    },
    body: JSON.stringify({ model, input: truncated }),
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });

  if (!resp.ok) {
    throw new Error(
      `Embedding API error ${resp.status}: ${(await resp.text()).slice(0, 200)}`
    );
  }

  const data = (await resp.json()) as { data: { embedding: number[] }[] };
  return data.data[0].embedding;
}

// ---------------------------------------------------------------------------
// LLM generation
// ---------------------------------------------------------------------------

const GENERATE_SYSTEM_PROMPT = `You are a financial analyst answering questions about SEC 10-K filings.

You will be given numbered context chunks from real SEC filings. Each chunk is labeled [n] and includes its source accession number.

RULES:
1. Answer the question using ONLY the provided context chunks.
2. Cite every claim with [n] markers referring to the chunks you used.
3. If the context is insufficient, say "The provided filings do not contain sufficient information to answer this question."
4. Do NOT make up facts, numbers, dates, or entity names not present in the context.
5. Keep the answer concise (3-5 sentences for factual queries, 5-8 for comparisons).
6. Format citations inline, e.g. "Apple's R&D expense was $30 billion [1]."`;

/**
 * Ask the LLM to synthesize an answer over the numbered context chunks.
 *
 * NOTE: `chat_template_kwargs` is sent as a TOP-LEVEL request field. The
 * vLLM OpenAI-compatible server reads it directly there — wrapping it in an
 * `extra_body` object (a Python-SDK-only convention) would silently disable
 * thinking-mode suppression.
 */
async function generateAnswer(
  query: string,
  chunks: RetrievedChunk[]
): Promise<string> {
  const model = await llmModelName();

  const context = chunks
    .map(
      (c, i) =>
        `[${i + 1}] (accession=${c.accession_no}, item=${c.item})\n${c.text}`
    )
    .join("\n\n");

  const resp = await fetch(`${LLM_BASE_URL}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${LLM_API_KEY}`,
    },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: GENERATE_SYSTEM_PROMPT },
        {
          role: "user",
          content: `Question: ${query}\n\nContext:\n${context}\n\nAnswer:`,
        },
      ],
      temperature: 0,
      max_tokens: 2048,
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: AbortSignal.timeout(90_000),
  });

  if (!resp.ok) {
    throw new Error(
      `LLM API error ${resp.status}: ${(await resp.text()).slice(0, 200)}`
    );
  }

  const data = (await resp.json()) as {
    choices: { message: { content: string } }[];
  };
  return data.choices[0].message.content;
}

// ---------------------------------------------------------------------------
// Deterministic citation validation (regex + set membership — no LLM judge)
// ---------------------------------------------------------------------------

export function extractCitations(text: string): number[] {
  const nums = new Set<number>();
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    nums.add(parseInt(m[1], 10));
  }
  return [...nums].sort((a, b) => a - b);
}

function validateCitations(
  answer: string,
  retrievedChunkIds: Set<string>,
  citationMap: Map<number, string>
): { passed: boolean; entries: Citation[] } {
  const entries: Citation[] = [];
  let allValid = true;

  for (const n of extractCitations(answer)) {
    const chunkId = citationMap.get(n);
    if (!chunkId) {
      entries.push({ n, chunk_id: null, source_url: null, valid: false });
      allValid = false;
      continue;
    }
    const valid = retrievedChunkIds.has(chunkId);
    if (!valid) allValid = false;
    entries.push({ n, chunk_id: chunkId, source_url: null, valid });
  }

  return { passed: allValid, entries };
}

// ---------------------------------------------------------------------------
// Query routing (Hop-0 factual -> VECTOR, Hop-1 relational -> GRAPH,
// Hop-2+ multi-hop -> HYBRID; rules first, HYBRID as safe default)
// ---------------------------------------------------------------------------

export type RetrievalPath = "VECTOR" | "GRAPH" | "HYBRID";

const METRIC_RE =
  /(R&D|research and development|revenue|net income|expense|EPS|earnings per share|EBITDA|gross margin|operating income|cash flow|net sales|cost of sales)/i;
const YEAR_RE = /FY\s?\d{4}|fiscal\s+(?:year\s+)?\d{4}|20\d{2}/i;
const HOP1_RE =
  /\b(who\s+are|list(?:\s+of)?|named|show(?:\s+me)?|what\s+are\s+the)\b.{0,40}\b(competitors?|executives?|officers?|suppliers?|customers?|subsidiar(?:y|ies)|products?)\b/i;
const HOP2_RE =
  /\b(compare|comparison|both|and\s+its|relationship\s+between|shared?\s+risk|versus|vs\.?)\b/i;

export function routeQuery(query: string): {
  path: RetrievalPath;
  reason: string;
} {
  if (METRIC_RE.test(query) && YEAR_RE.test(query)) {
    return { path: "VECTOR", reason: "rule: financial-metric + year" };
  }
  if (HOP1_RE.test(query)) {
    return { path: "GRAPH", reason: "rule: list-style relation query" };
  }
  if (HOP2_RE.test(query)) {
    return { path: "HYBRID", reason: "rule: comparison / multi-entity" };
  }
  return { path: "HYBRID", reason: "no rule matched; defaulting to HYBRID" };
}

// ---------------------------------------------------------------------------
// Company extraction from the query (seeds graph traversals)
// ---------------------------------------------------------------------------

const TICKER_RE = /\b(AAPL|NVDA|MSFT|TSLA|GOOG|GOOGL|META|AMZN)\b/;
const COMPANY_RE =
  /\b(Apple|NVIDIA|Microsoft|Tesla|Alphabet|Google|Meta|Amazon)\b/;

function extractCompany(query: string): string | null {
  return query.match(TICKER_RE)?.[1] ?? query.match(COMPANY_RE)?.[1] ?? null;
}

// ---------------------------------------------------------------------------
// Reciprocal Rank Fusion (fuses vector + graph results for HYBRID queries)
// ---------------------------------------------------------------------------

const RRF_K = 60;

function reciprocalRankFusion(
  rankedLists: RetrievedChunk[][],
  topK = 12
): RetrievedChunk[] {
  const scores = new Map<string, number>();
  const best = new Map<string, RetrievedChunk>();

  rankedLists.forEach((ranked) => {
    ranked.forEach((chunk, idx) => {
      const prev = scores.get(chunk.chunk_id) ?? 0;
      scores.set(chunk.chunk_id, prev + 1 / (RRF_K + idx + 1));
      const existing = best.get(chunk.chunk_id);
      if (!existing || chunk.score > existing.score) {
        best.set(chunk.chunk_id, chunk);
      }
    });
  });

  return [...scores.entries()]
    .map(([chunkId, score]) => ({
      ...best.get(chunkId)!,
      score,
      path: "HYBRID" as const,
    }))
    .sort(
      (a, b) =>
        b.score - a.score || a.chunk_id.localeCompare(b.chunk_id)
    )
    .slice(0, topK);
}

// ---------------------------------------------------------------------------
// Neo4j HTTP API (transactional endpoint — no driver dependency)
// ---------------------------------------------------------------------------

interface Neo4jRecord {
  [key: string]: unknown;
}

async function neo4jQuery(
  cypher: string,
  params: Record<string, unknown> = {}
): Promise<Neo4jRecord[]> {
  if (!NEO4J_URI) {
    throw new Error("NEO4J_URI is not configured");
  }

  const httpUrl = NEO4J_URI
    .replace("neo4j+s://", "https://")
    .replace("neo4j+ssc://", "https://")
    .replace("neo4j://", "http://");
  const endpoint = `${httpUrl}/db/neo4j/tx/commit`;

  const resp = await fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization:
        "Basic " +
        Buffer.from(`${NEO4J_USER}:${NEO4J_PASSWORD}`).toString("base64"),
    },
    body: JSON.stringify({
      statements: [{ statement: cypher, parameters: params }],
    }),
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });

  if (!resp.ok) {
    throw new Error(
      `Neo4j HTTP error ${resp.status}: ${(await resp.text()).slice(0, 200)}`
    );
  }

  const data = (await resp.json()) as {
    errors?: unknown[];
    results?: { columns: string[]; data: { row: unknown[] }[] }[];
  };

  if (data.errors && data.errors.length > 0) {
    throw new Error(`Neo4j query error: ${JSON.stringify(data.errors[0])}`);
  }

  const result = data.results?.[0];
  if (!result) return [];

  return result.data.map((row) => {
    const obj: Neo4jRecord = {};
    result.columns.forEach((col, i) => {
      obj[col] = row.row[i];
    });
    return obj;
  });
}

// ---------------------------------------------------------------------------
// Retrieval queries
// ---------------------------------------------------------------------------

const VECTOR_SEARCH_CYPHER = `
CALL db.index.vector.queryNodes('chunk_embeddings', $k, $embedding)
YIELD node, score
WHERE node:Chunk
RETURN node.chunk_id AS chunk_id,
       node.text AS text,
       node.source_url AS source_url,
       node.accession_no AS accession_no,
       node.item AS item,
       score
ORDER BY score DESC
`;

async function vectorSearch(
  embedding: number[],
  k = 12
): Promise<RetrievedChunk[]> {
  const rows = await neo4jQuery(VECTOR_SEARCH_CYPHER, {
    embedding,
    k,
  });
  return rows.map((r, i) => ({
    chunk_id: String(r.chunk_id ?? ""),
    text: String(r.text ?? ""),
    score: Number(r.score ?? 1 / (i + 2)),
    source_url: String(r.source_url ?? ""),
    accession_no: String(r.accession_no ?? ""),
    item: String(r.item ?? ""),
    path: "VECTOR",
  }));
}

const GET_RISK_FACTORS = `
MATCH (c:Entity {type: 'COMPANY'})-[r:EXPOSED_TO_RISK]->(rf:Entity {type: 'RISK_FACTOR'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN r.chunk_id AS chunk_id, chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10`;

const GET_COMPETITORS = `
MATCH (c:Entity {type: 'COMPANY'})-[r:COMPETES_WITH]->(comp:Entity {type: 'COMPETITOR'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN r.chunk_id AS chunk_id, chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10`;

const GET_SUPPLIERS = `
MATCH (c:Entity {type: 'COMPANY'})-[r:SUPPLIED_BY]->(s:Entity {type: 'SUPPLIER'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN r.chunk_id AS chunk_id, chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10`;

const GET_EXECUTIVES = `
MATCH (exec:Entity {type: 'EXECUTIVE'})-[r:EXECUTIVE_OF]->(c:Entity {type: 'COMPANY'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN r.chunk_id AS chunk_id, chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10`;

const MULTI_HOP_SUPPLIER_RISKS = `
MATCH (c:Entity {type: 'COMPANY'})-[:SUPPLIED_BY]->(s:Entity {type: 'SUPPLIER'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (s)-[r:EXPOSED_TO_RISK]->(rf:Entity {type: 'RISK_FACTOR'})
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN r.chunk_id AS chunk_id, chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10`;

/** Run graph queries for a company in parallel and flatten the results. */
async function graphChunksForCompany(
  company: string,
  cyphers: string[]
): Promise<RetrievedChunk[]> {
  const results = await Promise.all(
    cyphers.map((cypher) => neo4jQuery(cypher, { company }))
  );
  const chunks: RetrievedChunk[] = [];
  for (const rows of results) {
    for (const r of rows) {
      chunks.push({
        chunk_id: String(r.chunk_id ?? ""),
        text: String(r.text ?? ""),
        score: 0.5,
        source_url: String(r.source_url ?? ""),
        accession_no: String(r.accession_no ?? ""),
        item: String(r.item ?? ""),
        path: "GRAPH",
      });
    }
  }
  return chunks;
}

// ---------------------------------------------------------------------------
// Retrieval dispatcher
// ---------------------------------------------------------------------------

const ONE_HOP_CYPHERS = [
  GET_RISK_FACTORS,
  GET_COMPETITORS,
  GET_SUPPLIERS,
  GET_EXECUTIVES,
];

async function retrieve(
  query: string
): Promise<{ chunks: RetrievedChunk[]; path: RetrievalPath; reason: string }> {
  const { path, reason } = routeQuery(query);
  const company = extractCompany(query);

  if (path === "VECTOR") {
    const chunks = await vectorSearch(await embed(query));
    return { chunks, path, reason };
  }

  if (path === "GRAPH") {
    if (!company) {
      const chunks = await vectorSearch(await embed(query));
      return {
        chunks,
        path: "VECTOR",
        reason: "no company detected in query; fell back to vector search",
      };
    }
    const chunks = await graphChunksForCompany(company, ONE_HOP_CYPHERS);
    if (chunks.length === 0) {
      const fallback = await vectorSearch(await embed(query));
      return {
        chunks: fallback,
        path: "VECTOR",
        reason: "graph returned 0 chunks; fell back to vector search",
      };
    }
    return { chunks, path, reason };
  }

  // HYBRID — vector + graph in parallel, fused with RRF
  const embeddingPromise = embed(query);
  const vectorPromise = embeddingPromise.then((emb) => vectorSearch(emb));
  const graphPromise = company
    ? graphChunksForCompany(company, [
        GET_RISK_FACTORS,
        GET_COMPETITORS,
        GET_SUPPLIERS,
        MULTI_HOP_SUPPLIER_RISKS,
      ])
    : Promise.resolve([] as RetrievedChunk[]);

  const [vectorChunks, graphPart] = await Promise.all([
    vectorPromise,
    graphPromise,
  ]);

  const chunks = reciprocalRankFusion([vectorChunks, graphPart]);
  return { chunks, path: "HYBRID", reason };
}

// ---------------------------------------------------------------------------
// Full agent pipeline: retrieve -> generate -> validate (retry x2) -> answer
// ---------------------------------------------------------------------------

const REFUSAL_MESSAGE =
  "I could not produce a fully-cited answer from the retrieved filings. " +
  "Please rephrase your question or broaden the company scope.";

const MAX_ITERATIONS = 2;

export async function callAgent(query: string): Promise<AgentResponse> {
  const startTime = Date.now();
  const runId = newRunId();
  emitTrace({ stage: "agent.start", run_id: runId, query });

  try {
    // Step 1 — retrieve
    const tRetrieve = Date.now();
    const { chunks, path, reason } = await retrieve(query);
    emitTrace({
      stage: "agent.retrieve",
      run_id: runId,
      path,
      reason,
      chunks: chunks.length,
      ms: Date.now() - tRetrieve,
    });

    if (chunks.length === 0) {
      emitTrace({
        stage: "agent.end",
        run_id: runId,
        status: "refused",
        ms: Date.now() - startTime,
        chunks: 0,
      });
      return {
        answer: REFUSAL_MESSAGE,
        citations: [],
        retrieved: [],
        validation_passed: false,
        path,
        route_reason: reason,
        latency_ms: Date.now() - startTime,
      };
    }

    // Step 2 — build the citation map (chunk #n -> chunk_id)
    const citationMap = new Map<number, string>();
    chunks.forEach((c, i) => citationMap.set(i + 1, c.chunk_id));
    const retrievedChunkIds = new Set(chunks.map((c) => c.chunk_id));
    const chunkById = new Map(chunks.map((c) => [c.chunk_id, c]));

    // Step 3 — generate + validate, retry on failed validation
    let draft = "";
    let validationPassed = false;
    let citations: Citation[] = [];
    let attemptsUsed = 0;

    for (let attempt = 1; attempt <= MAX_ITERATIONS; attempt++) {
      attemptsUsed = attempt;
      const tGenerate = Date.now();
      draft = await generateAnswer(query, chunks);
      emitTrace({
        stage: "agent.generate",
        run_id: runId,
        attempt,
        chars: draft.length,
        ms: Date.now() - tGenerate,
      });

      const { passed, entries } = validateCitations(
        draft,
        retrievedChunkIds,
        citationMap
      );
      emitTrace({
        stage: "agent.validate",
        run_id: runId,
        passed,
        citations: entries.length,
      });

      for (const entry of entries) {
        if (entry.valid && entry.chunk_id) {
          entry.source_url =
            chunkById.get(entry.chunk_id)?.source_url ?? null;
        }
      }

      citations = entries;
      validationPassed = passed;
      if (passed) break;
    }

    if (!validationPassed) {
      draft = REFUSAL_MESSAGE;
    }

    emitTrace({
      stage: "agent.end",
      run_id: runId,
      status: validationPassed ? "answered" : "refused",
      ms: Date.now() - startTime,
      validation_passed: validationPassed,
      attempts: attemptsUsed,
      citations: citations.length,
      answer: draft.slice(0, 200),
    });

    return {
      answer: draft,
      citations,
      retrieved: chunks,
      validation_passed: validationPassed,
      path,
      route_reason: reason,
      latency_ms: Date.now() - startTime,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    emitTrace({
      stage: "agent.end",
      run_id: runId,
      status: "error",
      ms: Date.now() - startTime,
      error: message.slice(0, 200),
    });
    return {
      answer: `Error: ${message}`,
      citations: [],
      retrieved: [],
      validation_passed: false,
      path: "",
      route_reason: "",
      latency_ms: Date.now() - startTime,
      error: message,
    };
  }
}

// ---------------------------------------------------------------------------
// Graph statistics (powers the sidebar)
// ---------------------------------------------------------------------------

export async function getGraphStats(): Promise<GraphStats> {
  // Three independent counts, run in parallel. (A single chained query would
  // drop the whole row when any MATCH returns zero rows.)
  const [chunkRows, entityRows, tripleRows, relRows] = await Promise.all([
    neo4jQuery("MATCH (c:Chunk) RETURN count(c) AS count"),
    neo4jQuery("MATCH (e:Entity) RETURN count(e) AS count"),
    neo4jQuery("MATCH ()-[r]->() RETURN count(r) AS count"),
    neo4jQuery(
      "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type, count(r) AS count ORDER BY count(r) DESC"
    ),
  ]);

  return {
    chunks: Number(chunkRows[0]?.count ?? 0),
    entities: Number(entityRows[0]?.count ?? 0),
    triples: Number(tripleRows[0]?.count ?? 0),
    relationTypes: relRows.map((r) => ({
      type: String(r.type),
      count: Number(r.count),
    })),
  };
}

// ---------------------------------------------------------------------------
// Backend health check (powers /api/health)
// ---------------------------------------------------------------------------

export interface BackendHealth {
  llm: boolean;
  embedder: boolean;
  neo4j: boolean;
}

export async function checkBackends(): Promise<BackendHealth> {
  const health: BackendHealth = {
    llm: false,
    embedder: false,
    neo4j: false,
  };

  await Promise.allSettled([
    (async () => {
      const r = await fetch(`${LLM_BASE_URL}/models`, {
        headers: { Authorization: `Bearer ${LLM_API_KEY}` },
        signal: AbortSignal.timeout(3000),
      });
      health.llm = r.ok;
    })(),
    (async () => {
      const r = await fetch(`${EMBEDDER_BASE_URL}/models`, {
        headers: { Authorization: `Bearer ${EMBEDDER_API_KEY}` },
        signal: AbortSignal.timeout(3000),
      });
      health.embedder = r.ok;
    })(),
    (async () => {
      await neo4jQuery("RETURN 1 AS ok");
      health.neo4j = true;
    })(),
  ]);

  return health;
}
