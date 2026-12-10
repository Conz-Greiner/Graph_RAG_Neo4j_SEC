/**
 * Backend integration layer.
 *
 * This module bridges the Next.js frontend to the Python backend components:
 * - vLLM LLM server (port 8000) — for chat completions + entity extraction
 * - vLLM embedder (port 8002) — for text embeddings
 * - Neo4j Aura — for graph storage + vector search
 *
 * All calls use the OpenAI-compatible API (vLLM exposes this) and the
 * Neo4j HTTP API (via the driver). No Python process is spawned —
 * everything is done via HTTP from Node.js.
 */

// ---------------------------------------------------------------------------
// Types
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
  metadata: Record<string, unknown>;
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

export interface SubgraphData {
  nodes: { id: string; label: string; type: string; color: string }[];
  edges: { source: string; target: string; label: string }[];
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

const LLM_BASE_URL = process.env.LLM_API_BASE_URL || "http://localhost:8000/v1";
const LLM_API_KEY = process.env.LLM_API_KEY || "vllm-dummy";
const EMBEDDER_BASE_URL = process.env.EMBEDDER_API_BASE_URL || "http://localhost:8002/v1";
const EMBEDDER_API_KEY = process.env.EMBEDDER_API_KEY || "vllm-dummy";
const NEO4J_URI = process.env.NEO4J_URI || "";
const NEO4J_USER = process.env.NEO4J_USER || "neo4j";
const NEO4J_PASSWORD = process.env.NEO4J_PASSWORD || "";

// ---------------------------------------------------------------------------
// Model name auto-discovery (queries vLLM /v1/models)
// ---------------------------------------------------------------------------

let cachedLLMModel: string | null = null;
let cachedEmbedderModel: string | null = null;

export async function discoverModelName(
  type: "llm" | "embedder"
): Promise<string> {
  if (type === "llm" && cachedLLMModel) return cachedLLMModel;
  if (type === "embedder" && cachedEmbedderModel) return cachedEmbedderModel;

  const baseUrl = type === "llm" ? LLM_BASE_URL : EMBEDDER_BASE_URL;
  const apiKey = type === "llm" ? LLM_API_KEY : EMBEDDER_API_KEY;

  try {
    const resp = await fetch(`${baseUrl}/models`, {
      headers: { Authorization: `Bearer ${apiKey}` },
    });
    if (resp.ok) {
      const data = await resp.json();
      const modelId = data?.data?.[0]?.id;
      if (modelId) {
        if (type === "llm") cachedLLMModel = modelId;
        else cachedEmbedderModel = modelId;
        console.log(`[backend] Discovered ${type} model: ${modelId}`);
        return modelId;
      }
    }
  } catch (err) {
    console.warn(`[backend] Could not discover ${type} model:`, err);
  }

  // Fallback to env var
  const fallback =
    type === "llm"
      ? process.env.LLM_MODEL || "granite-4.2-8b"
      : process.env.EMBEDDER_MODEL || "granite-embedding";
  return fallback;
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

export async function embed(text: string): Promise<number[]> {
  const model = await discoverModelName("embedder");
  const truncated = text.slice(0, 1500); // Fit 512-token limit

  const resp = await fetch(`${EMBEDDER_BASE_URL}/embeddings`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${EMBEDDER_API_KEY}`,
    },
    body: JSON.stringify({ model, input: truncated }),
  });

  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`Embedding API error ${resp.status}: ${errText}`);
  }

  const data = await resp.json();
  return data.data[0].embedding as number[];
}

// ---------------------------------------------------------------------------
// LLM chat completion (raw, for answer generation)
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

const EXTRA_BODY = {
  chat_template_kwargs: { enable_thinking: false },
};

export async function generateAnswer(
  query: string,
  chunks: RetrievedChunk[]
): Promise<string> {
  const model = await discoverModelName("llm");

  const contextLines = chunks.map((c, i) => {
    return `[${i + 1}] (accession=${c.accession_no}, item=${c.item})\n${c.text}`;
  });
  const context = contextLines.join("\n\n");
  const userPrompt = `Question: ${query}\n\nContext:\n${context}\n\nAnswer:`;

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
        { role: "user", content: userPrompt },
      ],
      temperature: 0,
      max_tokens: 2048,
      extra_body: EXTRA_BODY,
    }),
  });

  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`LLM API error ${resp.status}: ${errText}`);
  }

  const data = await resp.json();
  return data.choices[0].message.content as string;
}

// ---------------------------------------------------------------------------
// Citation extraction + validation
// ---------------------------------------------------------------------------

export function extractCitations(text: string): number[] {
  const matches = text.matchAll(/\[(\d+)\]/g);
  const nums = new Set<number>();
  for (const m of matches) nums.add(parseInt(m[1], 10));
  return [...nums].sort((a, b) => a - b);
}

export function validateCitations(
  answer: string,
  retrievedChunkIds: Set<string>,
  citationMap: Map<number, string>
): { passed: boolean; entries: Citation[] } {
  const used = extractCitations(answer);
  const entries: Citation[] = [];
  let allValid = true;

  for (const n of used) {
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

  // Fill in source_url from retrieved chunks
  return { passed: allValid, entries };
}

// ---------------------------------------------------------------------------
// Query routing
// ---------------------------------------------------------------------------

type RetrievalPath = "VECTOR" | "GRAPH" | "HYBRID";

export function routeQuery(query: string): { path: RetrievalPath; reason: string } {
  // Hop-0: financial metric + year
  const metricPattern =
    /(?:R&D|research and development|revenue|net income|expense|EPS|earnings per share|EBITDA|gross margin|operating income|cash flow|net sales|cost of sales)/i;
  const yearPattern = /FY\s?\d{4}|fiscal\s+(?:year\s+)?\d{4}|20\d{2}/i;
  if (
    (metricPattern.test(query) && yearPattern.test(query)) ||
    (yearPattern.test(query) && metricPattern.test(query))
  ) {
    return { path: "VECTOR", reason: "rule: financial-metric + year" };
  }

  // Hop-1: list-style query
  const hop1Pattern =
    /\b(?:who\s+are|list(?:\s+of)?|named|show(?:\s+me)?|what\s+are\s+the)\b.{0,40}\b(?:competitors?|executives?|officers?|suppliers?|customers?|subsidiar(?:y|ies)|products?)\b/i;
  if (hop1Pattern.test(query)) {
    return { path: "GRAPH", reason: "rule: list-style query for graph relation" };
  }

  // Hop-2: comparison / multi-entity
  const hop2Pattern =
    /\b(?:compare|comparison|both|and\s+its|relationship\s+between|shared?\s+risk|versus|vs\.?)\b/i;
  if (hop2Pattern.test(query)) {
    return { path: "HYBRID", reason: "rule: comparison / multi-entity" };
  }

  return { path: "HYBRID", reason: "no rule matched; defaulting to HYBRID" };
}

// ---------------------------------------------------------------------------
// Company extraction from query
// ---------------------------------------------------------------------------

const TICKER_PATTERN = /\b(AAPL|NVDA|MSFT|TSLA|GOOG|GOOGL|META|AMZN)\b/;
const COMPANY_PATTERN = /\b(Apple|NVIDIA|Microsoft|Tesla|Alphabet|Google|Meta|Amazon)\b/;

export function extractCompany(query: string): string | null {
  const tickerMatch = query.match(TICKER_PATTERN);
  if (tickerMatch) return tickerMatch[1];
  const companyMatch = query.match(COMPANY_PATTERN);
  if (companyMatch) return companyMatch[1];
  return null;
}

// ---------------------------------------------------------------------------
// Reciprocal Rank Fusion
// ---------------------------------------------------------------------------

const RRF_K = 60;

export function reciprocalRankFusion(
  rankedLists: RetrievedChunk[][],
  topK = 12
): RetrievedChunk[] {
  const scores = new Map<string, number>();
  const bestChunk = new Map<string, RetrievedChunk>();

  for (const ranked of rankedLists) {
    for (let rank = 0; rank < ranked.length; rank++) {
      const chunk = ranked[rank];
      const cid = chunk.chunk_id;
      const current = scores.get(cid) || 0;
      const contribution = 1 / (RRF_K + rank + 1);
      scores.set(cid, current + contribution);

      if (!bestChunk.has(cid) || chunk.score > bestChunk.get(cid)!.score) {
        bestChunk.set(cid, chunk);
      }
    }
  }

  const fused = [...scores.entries()]
    .map(([cid, score]) => ({
      ...bestChunk.get(cid)!,
      score,
      path: "HYBRID",
    }))
    .sort((a, b) => b.score - a.score || a.chunk_id.localeCompare(b.chunk_id))
    .slice(0, topK);

  return fused;
}

// ---------------------------------------------------------------------------
// Neo4j queries (via HTTP API — no Python driver needed)
// ---------------------------------------------------------------------------

interface Neo4jRecord {
  [key: string]: unknown;
}

async function neo4jQuery(
  cypher: string,
  params: Record<string, unknown> = {}
): Promise<Neo4jRecord[]> {
  if (!NEO4J_URI) {
    throw new Error("NEO4J_URI not configured");
  }

  // Neo4j Aura supports the HTTP transactional endpoint
  const dbUrl = NEO4J_URI.replace("neo4j+s://", "https://").replace(
    "neo4j://",
    "http://"
  );
  const endpoint = `${dbUrl}/db/neo4j/tx/commit`;

  const statements = [{ statement: cypher, parameters: params }];

  const resp = await fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization:
        "Basic " + Buffer.from(`${NEO4J_USER}:${NEO4J_PASSWORD}`).toString("base64"),
    },
    body: JSON.stringify({ statements }),
  });

  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`Neo4j HTTP error ${resp.status}: ${errText.slice(0, 200)}`);
  }

  const data = await resp.json();

  if (data.errors && data.errors.length > 0) {
    throw new Error(`Neo4j query error: ${JSON.stringify(data.errors[0])}`);
  }

  if (!data.results || !data.results[0]) {
    return [];
  }

  const columns: string[] = data.results[0].columns;
  const rows: unknown[][] = data.results[0].data.map((d: { row: unknown[] }) => d.row);

  return rows.map((row) => {
    const obj: Neo4jRecord = {};
    columns.forEach((col, i) => {
      obj[col] = row[i];
    });
    return obj;
  });
}

// ---------------------------------------------------------------------------
// Vector search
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

export async function vectorSearch(
  embedding: number[],
  k = 12
): Promise<RetrievedChunk[]> {
  const records = await neo4jQuery(VECTOR_SEARCH_CYPHER, { embedding, k });
  return records.map((r, i) => ({
    chunk_id: String(r.chunk_id || ""),
    text: String(r.text || ""),
    score: Number(r.score || 1 / (i + 2)),
    source_url: String(r.source_url || ""),
    accession_no: String(r.accession_no || ""),
    item: String(r.item || ""),
    path: "VECTOR",
    metadata: {},
  }));
}

// ---------------------------------------------------------------------------
// Graph traversal queries
// ---------------------------------------------------------------------------

async function graphQuery(
  company: string,
  cypher: string
): Promise<RetrievedChunk[]> {
  const records = await neo4jQuery(cypher, { company });
  return records.map((r) => ({
    chunk_id: String(r.chunk_id || ""),
    text: String(r.text || ""),
    score: 0.5,
    source_url: String(r.source_url || ""),
    accession_no: String(r.accession_no || ""),
    item: String(r.item || ""),
    path: "GRAPH",
    metadata: { name: r.name, evidence_span: r.evidence_span },
  }));
}

const GET_RISK_FACTORS = `
MATCH (c:Entity {type: 'COMPANY'})-[r:EXPOSED_TO_RISK]->(rf:Entity {type: 'RISK_FACTOR'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN rf.name AS name, r.evidence_span AS evidence_span, r.chunk_id AS chunk_id,
       chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10
`;

const GET_COMPETITORS = `
MATCH (c:Entity {type: 'COMPANY'})-[r:COMPETES_WITH]->(comp:Entity {type: 'COMPETITOR'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN comp.name AS name, r.evidence_span AS evidence_span, r.chunk_id AS chunk_id,
       chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10
`;

const GET_SUPPLIERS = `
MATCH (c:Entity {type: 'COMPANY'})-[r:SUPPLIED_BY]->(s:Entity {type: 'SUPPLIER'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN s.name AS name, r.evidence_span AS evidence_span, r.chunk_id AS chunk_id,
       chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10
`;

const GET_EXECUTIVES = `
MATCH (exec:Entity {type: 'EXECUTIVE'})-[r:EXECUTIVE_OF]->(c:Entity {type: 'COMPANY'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN exec.name AS name, r.evidence_span AS evidence_span, r.chunk_id AS chunk_id,
       chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10
`;

const MULTI_HOP_SUPPLIER_RISKS = `
MATCH (c:Entity {type: 'COMPANY'})-[:SUPPLIED_BY]->(s:Entity {type: 'SUPPLIER'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (s)-[r:EXPOSED_TO_RISK]->(rf:Entity {type: 'RISK_FACTOR'})
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN s.name AS supplier, rf.name AS risk, r.evidence_span AS evidence_span,
       r.chunk_id AS chunk_id, chunk.text AS text, chunk.source_url AS source_url,
       chunk.accession_no AS accession_no, chunk.item AS item
LIMIT 10
`;

// ---------------------------------------------------------------------------
// Retrieval dispatcher
// ---------------------------------------------------------------------------

export async function retrieve(
  query: string
): Promise<{ chunks: RetrievedChunk[]; path: RetrievalPath; reason: string }> {
  const { path, reason } = routeQuery(query);
  const company = extractCompany(query);

  if (path === "VECTOR") {
    const emb = await embed(query);
    const chunks = await vectorSearch(emb, 12);
    return { chunks, path, reason };
  }

  if (path === "GRAPH") {
    if (!company) {
      const emb = await embed(query);
      const chunks = await vectorSearch(emb, 12);
      return { chunks, path: "VECTOR", reason: "no company detected; fell back to vector" };
    }

    const [risks, competitors, suppliers, executives] = await Promise.all([
      graphQuery(company, GET_RISK_FACTORS),
      graphQuery(company, GET_COMPETITORS),
      graphQuery(company, GET_SUPPLIERS),
      graphQuery(company, GET_EXECUTIVES),
    ]);

    const all = [...risks, ...competitors, ...suppliers, ...executives];
    if (all.length === 0) {
      // Fall back to vector
      const emb = await embed(query);
      const vecChunks = await vectorSearch(emb, 12);
      return { chunks: vecChunks, path: "VECTOR", reason: "graph returned 0 chunks; fell back to vector" };
    }
    return { chunks: all, path, reason };
  }

  // HYBRID
  const emb = await embed(query);
  const [vectorChunks, graphChunks] = await Promise.all([
    vectorSearch(emb, 12),
    company
      ? Promise.all([
          graphQuery(company, GET_RISK_FACTORS),
          graphQuery(company, GET_COMPETITORS),
          graphQuery(company, GET_SUPPLIERS),
          graphQuery(company, MULTI_HOP_SUPPLIER_RISKS),
        ]).then((lists) => lists.flat())
      : Promise.resolve([] as RetrievedChunk[]),
  ]);

  const fused = reciprocalRankFusion([vectorChunks, graphChunks], 12);
  return { chunks: fused, path: "HYBRID", reason };
}

// ---------------------------------------------------------------------------
// Full agent pipeline
// ---------------------------------------------------------------------------

const REFUSAL_MESSAGE =
  "I could not produce a fully-cited answer from the retrieved filings. Please rephrase your question or broaden the company scope.";

const MAX_ITERATIONS = 2;

export async function callAgent(query: string): Promise<AgentResponse> {
  const startTime = Date.now();

  try {
    // Step 1: Retrieve
    const { chunks, path, reason } = await retrieve(query);

    if (chunks.length === 0) {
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

    // Build citation map
    const citationMap = new Map<number, string>();
    chunks.forEach((c, i) => {
      citationMap.set(i + 1, c.chunk_id);
    });
    const retrievedChunkIds = new Set(chunks.map((c) => c.chunk_id));

    // Step 2: Generate + validate (with retry)
    let draft = "";
    let validationPassed = false;
    let citations: Citation[] = [];

    for (let iter = 0; iter < MAX_ITERATIONS; iter++) {
      draft = await generateAnswer(query, chunks);

      const { passed, entries } = validateCitations(
        draft,
        retrievedChunkIds,
        citationMap
      );

      // Fill in source_url
      const chunkLookup = new Map(chunks.map((c) => [c.chunk_id, c]));
      for (const entry of entries) {
        if (entry.valid && entry.chunk_id) {
          const chunk = chunkLookup.get(entry.chunk_id);
          if (chunk) entry.source_url = chunk.source_url;
        }
      }

      citations = entries;
      validationPassed = passed;

      if (passed) break;

      // If failed and more retries left, the loop continues
      // The generateAnswer function will be called again
    }

    if (!validationPassed) {
      draft = REFUSAL_MESSAGE;
    }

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
    const message = err instanceof Error ? err.message : "Unknown error";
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
// Graph stats + subgraph (for the visualization)
// ---------------------------------------------------------------------------

export async function getGraphStats(): Promise<GraphStats> {
  const chunkRecords = await neo4jQuery(
    "MATCH (c:Chunk) RETURN count(c) AS count"
  );
  const entityRecords = await neo4jQuery(
    "MATCH (e:Entity) RETURN count(e) AS count"
  );
  const tripleRecords = await neo4jQuery(
    "MATCH ()-[r]->() RETURN count(r) AS count"
  );
  const relRecords = await neo4jQuery(
    "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type, count(r) AS count ORDER BY count(r) DESC"
  );

  return {
    chunks: Number(chunkRecords[0]?.count || 0),
    entities: Number(entityRecords[0]?.count || 0),
    triples: Number(tripleRecords[0]?.count || 0),
    relationTypes: relRecords.map((r) => ({
      type: String(r.type),
      count: Number(r.count),
    })),
  };
}

const NODE_COLORS: Record<string, string> = {
  COMPANY: "#4FC3F7",
  EXECUTIVE: "#81C784",
  RISK_FACTOR: "#EF5350",
  COMPETITOR: "#FFB74D",
  SUBSIDIARY: "#BA68C8",
  SUPPLIER: "#A1887F",
  CUSTOMER: "#F48FB1",
  PRODUCT: "#90A4AE",
  FACILITY: "#D4E157",
  GEOGRAPHY: "#4DD0E1",
  METRIC: "#FFF176",
};

export async function getSubgraph(company: string): Promise<SubgraphData> {
  const cypher = `
  MATCH (c:Entity {type: 'COMPANY'})-[r]->(e:Entity)
  WHERE toLower(c.name) CONTAINS toLower($company)
  RETURN c.name AS company_name, c.type AS company_type,
         type(r) AS rel_type,
         e.name AS entity_name, e.type AS entity_type,
         r.evidence_span AS evidence
  LIMIT 30
  `;

  const records = await neo4jQuery(cypher, { company });

  const nodes: SubgraphData["nodes"] = [];
  const edges: SubgraphData["edges"] = [];
  const nodeIds = new Set<string>();

  // Add the company node
  if (records.length > 0) {
    const companyName = String(records[0].company_name);
    const companyType = String(records[0].company_type);
    if (!nodeIds.has(companyName)) {
      nodes.push({
        id: companyName,
        label: companyName,
        type: companyType,
        color: NODE_COLORS[companyType] || "#888",
      });
      nodeIds.add(companyName);
    }

    for (const r of records) {
      const entityName = String(r.entity_name);
      const entityType = String(r.entity_type);
      const relType = String(r.rel_type);

      if (!nodeIds.has(entityName)) {
        nodes.push({
          id: entityName,
          label: entityName,
          type: entityType,
          color: NODE_COLORS[entityType] || "#888",
        });
        nodeIds.add(entityName);
      }

      edges.push({
        source: companyName,
        target: entityName,
        label: relType,
      });
    }
  }

  return { nodes, edges };
}
