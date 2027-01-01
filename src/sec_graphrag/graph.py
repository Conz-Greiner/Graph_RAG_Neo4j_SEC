"""Neo4j graph layer: schema setup, chunk loading, LLM-driven entity/triple
extraction, and retrieval queries.

Design principles:
  - ONE Neo4j database serves both the graph (nodes + edges) AND the vector
    index (chunk embeddings). This eliminates the need for a separate Qdrant.
  - Every Cypher template uses `$param` placeholders only; chunk fields are
    NEVER string-interpolated into the query. This guards against Cypher
    injection and lets Neo4j cache the query plan.
  - The extractor is constrained by the closed ontology in
    `sec_graphrag.ontology`. Triples violating the ontology raise
    `OntologyViolationError` and are NOT loaded into the graph.
  - Every node, edge, and chunk carries provenance: `chunk_id` and
    `accession_no` on every edge, so any answer can be traced back to its
    source filing.
"""
from __future__ import annotations

import re
from typing import Any

from neo4j import AsyncGraphDatabase

from sec_graphrag.models import (
    ExtractedTriple,
    ExtractionResult,
    SECChunk,
)
from sec_graphrag.ontology import (
    ALLOWED_TRIPLES,
    NodeType,
    OntologyViolationError,
    RelationType,
    parse_node_type,
    parse_relation_type,
    validate_triple,
)

# ---------------------------------------------------------------------------
# Cypher templates — parameterized, never string-interpolated.
# ---------------------------------------------------------------------------
# Each template is a module-level constant. The loader passes user/LLM data
# only via the `$param` mechanism provided by the Neo4j driver.

# Schema setup
CONSTRAINTS_CYPHER = [
    "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT entity_unique IF NOT EXISTS FOR (e:Entity) REQUIRE (e.name, e.type) IS UNIQUE",
]

# NOTE: `vector.dimensions` is filled from Settings.embedding_dim at schema
# creation time (1536 for text-embedding-3-small, 768 for granite-embedding).
# If you reload with a DIFFERENT embedder, drop the old index first —
# `scripts/clean_neo4j.py` does exactly that.
VECTOR_INDEX_TEMPLATE = """
CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
FOR (c:Chunk) ON (c.embedding)
OPTIONS {{
  indexConfig: {{
    `vector.dimensions`: {dim},
    `vector.similarity_function`: 'cosine'
  }}
}}
"""

# Chunk loading — MERGE on chunk_id so re-loading is idempotent.
MERGE_CHUNK_CYPHER = """
MERGE (c:Chunk {chunk_id: $chunk_id})
SET c.content_hash = $content_hash,
    c.accession_no = $accession_no,
    c.item = $item,
    c.ordinal = $ordinal,
    c.text = $text,
    c.source_url = $source_url,
    c.embedding = $embedding,
    c.loaded_at = timestamp()
RETURN c.chunk_id AS chunk_id
"""

# Entity loading — MERGE on (name, type) composite key.
MERGE_ENTITY_CYPHER = """
MERGE (e:Entity {name: $name, type: $type})
ON CREATE SET e.aliases = $aliases, e.created_at = timestamp()
ON MATCH  SET e.aliases = $aliases
RETURN e.name AS name, e.type AS type
"""

# Triple loading — MERGE both endpoints then create the edge with provenance.
# The edge carries chunk_id + accession_no so any answer citing the edge can
# trace back to the source SEC filing.
MERGE_TRIPLE_CYPHER = """
MATCH (head:Entity {name: $head_name, type: $head_type})
MATCH (tail:Entity {name: $tail_name, type: $tail_type})
MERGE (head)-[r:`%s`]->(tail)
SET r.evidence_span = $evidence_span,
    r.chunk_id = $chunk_id,
    r.accession_no = $accession_no
RETURN type(r) AS rel_type
"""  # NOTE: relation type is inserted at format time because Cypher requires
       # the relation type to be a literal in the query, not a parameter. This
       # is safe because `relation_type` is one of the 10 enum values defined
       # in ontology.py — never user input.

# Vector search — top-k cosine similarity over chunk embeddings.
VECTOR_SEARCH_CYPHER = """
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
"""

# Graph queries — all parameterized, no string interpolation of chunk fields.
GET_COMPETITORS_CYPHER = """
MATCH (c:Entity {type: 'COMPANY'})-[r:COMPETES_WITH]->(comp:Entity {type: 'COMPETITOR'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN comp.name AS name,
       r.evidence_span AS evidence_span,
       r.chunk_id AS chunk_id,
       chunk.text AS text,
       chunk.source_url AS source_url,
       chunk.accession_no AS accession_no,
       chunk.item AS item
"""

GET_SUPPLIERS_CYPHER = """
MATCH (c:Entity {type: 'COMPANY'})-[r:SUPPLIED_BY]->(s:Entity {type: 'SUPPLIER'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN s.name AS name,
       r.evidence_span AS evidence_span,
       r.chunk_id AS chunk_id,
       chunk.text AS text,
       chunk.source_url AS source_url,
       chunk.accession_no AS accession_no,
       chunk.item AS item
"""

GET_RISK_FACTORS_CYPHER = """
MATCH (c:Entity {type: 'COMPANY'})-[r:EXPOSED_TO_RISK]->(rf:Entity {type: 'RISK_FACTOR'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN rf.name AS name,
       r.evidence_span AS evidence_span,
       r.chunk_id AS chunk_id,
       chunk.text AS text,
       chunk.source_url AS source_url,
       chunk.accession_no AS accession_no,
       chunk.item AS item
"""

GET_EXECUTIVES_CYPHER = """
MATCH (exec:Entity {type: 'EXECUTIVE'})-[r:EXECUTIVE_OF]->(c:Entity {type: 'COMPANY'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN exec.name AS name,
       r.evidence_span AS evidence_span,
       r.chunk_id AS chunk_id,
       chunk.text AS text,
       chunk.source_url AS source_url,
       chunk.accession_no AS accession_no,
       chunk.item AS item
"""

# Multi-hop: company -> supplier -> supplier's risk factors.
# This is the benchmark query that justifies a graph over a pure vector store.
MULTI_HOP_COMPANY_TO_SUPPLIER_RISKS_CYPHER = """
MATCH (c:Entity {type: 'COMPANY'})-[:SUPPLIED_BY]->(s:Entity {type: 'SUPPLIER'})
WHERE toLower(c.name) CONTAINS toLower($company)
MATCH (s)-[r:EXPOSED_TO_RISK]->(rf:Entity {type: 'RISK_FACTOR'})
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN s.name AS supplier,
       rf.name AS risk,
       r.evidence_span AS evidence_span,
       r.chunk_id AS chunk_id,
       chunk.text AS text,
       chunk.source_url AS source_url,
       chunk.accession_no AS accession_no,
       chunk.item AS item
"""

# Hybrid: combine graph traversal (company -> risk_factors) with keyword filter.
HYBRID_SEARCH_CYPHER = """
MATCH (c:Entity {type: 'COMPANY'})-[r:EXPOSED_TO_RISK]->(rf:Entity {type: 'RISK_FACTOR'})
WHERE toLower(c.name) CONTAINS toLower($company)
  AND ANY(kw IN $keywords WHERE toLower(rf.name) CONTAINS toLower(kw) OR toLower(r.evidence_span) CONTAINS toLower(kw))
MATCH (chunk:Chunk {chunk_id: r.chunk_id})
RETURN rf.name AS name,
       r.evidence_span AS evidence_span,
       r.chunk_id AS chunk_id,
       chunk.text AS text,
       chunk.source_url AS source_url,
       chunk.accession_no AS accession_no,
       chunk.item AS item
"""


# ---------------------------------------------------------------------------
# Extraction LLM prompt
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """\
You are a knowledge-graph extractor for SEC 10-K filings.

Your job is to read a chunk of a 10-K filing and extract entities and
relationships (triples) that fit the CLOSED ONTOLOGY below. You MUST NOT
invent entities or relationships outside this ontology.

ALLOWED NODE TYPES (use exactly these strings as `type`):
{node_types}

ALLOWED RELATION TYPES (use exactly these strings as `relation`):
{relation_types}

ALLOWED TRIPLES (head_type, relation, tail_type) — only these combinations
are valid; do not produce a triple that is not in this list:
{allowed_triples}

RULES:
1. Every triple's `evidence_span` MUST be a VERBATIM substring of the chunk
   text. Do not paraphrase. If you cannot quote the source, do not produce
   the triple.
2. Use the most specific entity name from the text (e.g., "TSMC" not
   "supplier").
3. If the chunk contains no extractable triples, return empty lists.
4. Do not produce triples about the filing entity's general business unless
   the text explicitly states a relationship (e.g., "Apple competes with
   Samsung" — extractable; "Apple is a great company" — not extractable).
""".format(
    node_types="\n".join(f"  - {t.value}" for t in NodeType),
    relation_types="\n".join(f"  - {t.value}" for t in RelationType),
    allowed_triples="\n".join(
        f"  - ({h.value}, {r.value}, {t.value})" for h, r, t in sorted(ALLOWED_TRIPLES)
    ),
)


# ---------------------------------------------------------------------------
# Evidence grounding check
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _evidence_supported(evidence_span: str, chunk_text: str, min_overlap: int) -> bool:
    """Check that an extraction's evidence_span is grounded in the chunk text.

    - `min_overlap == 0` (strict, the OpenAI default): the span must appear
      VERBATIM in the chunk. GPT models follow the "quote exactly" prompt
      instruction well, so anything less is treated as a hallucination.
    - `min_overlap > 0` (relaxed, for local Granite models): at least N of
      the span's words must appear in the chunk. Granite paraphrases its
      evidence spans, so a verbatim check would discard nearly every valid
      triple; a >=3-word overlap keeps the hallucination guard while
      tolerating paraphrase.
    """
    if min_overlap <= 0:
        return evidence_span in chunk_text
    span_words = _WORD_RE.findall(evidence_span.lower())
    if not span_words:
        return True
    chunk_words = set(_WORD_RE.findall(chunk_text.lower()))
    overlap = sum(1 for w in span_words if w in chunk_words)
    return overlap >= min_overlap


# ---------------------------------------------------------------------------
# Neo4jGraph class
# ---------------------------------------------------------------------------


class Neo4jGraph:
    """Async Neo4j client for graph + vector operations.

    The driver is lazily created from Settings on first use, but may be
    injected for testing via the `driver` argument.
    """

    def __init__(
        self,
        driver: Any | None = None,
        *,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ) -> None:
        if driver is not None:
            self._driver = driver
            self._owns_driver = False
        else:
            from sec_graphrag.settings import get_settings

            s = get_settings()
            self._driver = AsyncGraphDatabase.driver(
                uri or s.neo4j_uri,
                auth=(user or s.neo4j_user, password or s.neo4j_password),
            )
            self._owns_driver = True

    async def close(self) -> None:
        if self._owns_driver:
            await self._driver.close()

    async def __aenter__(self) -> Neo4jGraph:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    # --- Schema -------------------------------------------------------------

    async def ensure_schema(self) -> None:
        """Create uniqueness constraints and the vector index.

        Idempotent — safe to call on every load. Required before any
        MERGE on Chunk/Entity or any vector search. The vector index
        dimensionality comes from `Settings.embedding_dim` so the same code
        serves text-embedding-3-small (1536) and granite-embedding (768).
        """
        from sec_graphrag.settings import get_settings

        dim = get_settings().embedding_dim
        async with self._driver.session() as session:
            for cypher in CONSTRAINTS_CYPHER:
                await session.run(cypher)
            await session.run(VECTOR_INDEX_TEMPLATE.format(dim=dim))

    # --- Chunk loading ------------------------------------------------------

    async def load_chunk(self, chunk: SECChunk, embedding: list[float]) -> None:
        """MERGE a single chunk + its embedding into Neo4j."""
        async with self._driver.session() as session:
            await session.run(
                MERGE_CHUNK_CYPHER,
                chunk_id=chunk.chunk_id,
                content_hash=chunk.content_hash,
                accession_no=chunk.accession_no,
                item=chunk.item.value,
                ordinal=chunk.ordinal,
                text=chunk.text,
                source_url=chunk.source_url,
                embedding=embedding,
            )

    # --- Entity + triple extraction ----------------------------------------

    async def extract_from_chunk(
        self,
        chunk: SECChunk,
        llm_client: Any,
    ) -> ExtractionResult:
        """Extract entities and triples from a chunk via the LLM.

        `llm_client` must be an `instructor`-wrapped async OpenAI-compatible
        client (i.e. `instructor.from_openai(AsyncOpenAI(...))`) — hosted
        OpenAI or a local vLLM server, both work. It must support
        `await llm_client.chat.completions.create(response_model=..., ...)`.

        Post-validation: every triple is checked against ALLOWED_TRIPLES.
        Violations are collected and a single OntologyViolationError is
        raised listing all violations; the caller decides whether to skip
        the chunk or abort the load.

        The model name and evidence-check strictness come from Settings:
        hosted OpenAI uses `extraction_model` (default gpt-4o-mini) with a
        verbatim evidence_span check; local Granite runs set
        `EVIDENCE_OVERLAP_WORDS=3` because Granite paraphrases evidence.
        """
        from sec_graphrag.settings import get_settings

        s = get_settings()
        # max_tokens is explicit: when it is omitted, vLLM applies the model
        # repo's DEFAULT generation limit, which can truncate a long
        # entity/triple JSON mid-stream ("The output is incomplete due to a
        # max_tokens length limit") and lose the whole chunk's triples.
        result = await llm_client.chat.completions.create(
            model=s.extraction_model,
            response_model=ExtractionResult,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Accession: {chunk.accession_no}\n"
                    f"Item: {chunk.item.value}\n\n"
                    f"Chunk text:\n{chunk.text}",
                },
            ],
            temperature=0.0,
            max_tokens=s.extraction_max_tokens,
        )

        # Validate every triple against the closed ontology.
        violations: list[str] = []
        valid_triples: list[ExtractedTriple] = []
        min_overlap = s.evidence_overlap_words
        for triple in result.triples:
            try:
                head_type = parse_node_type(triple.head.type)
                rel_type = parse_relation_type(triple.relation)
                tail_type = parse_node_type(triple.tail.type)
                validate_triple(head_type, rel_type, tail_type)
                # Verify the evidence_span is actually grounded in the chunk:
                #   - strict mode (min_overlap == 0): verbatim substring check
                #   - relaxed mode (min_overlap > 0): at least N evidence words
                #     appear in the chunk text (Granite paraphrases evidence)
                if triple.evidence_span and not _evidence_supported(
                    triple.evidence_span, chunk.text, min_overlap
                ):
                    violations.append(
                        f"evidence_span not grounded in chunk: "
                        f"'{triple.evidence_span[:60]}...'"
                    )
                    continue
                valid_triples.append(triple)
            except ValueError as e:
                violations.append(str(e))

        if violations:
            raise OntologyViolationError(chunk_id=chunk.chunk_id, violations=violations)

        return ExtractionResult(entities=result.entities, triples=valid_triples)

    async def load_extraction(
        self, result: ExtractionResult, chunk: SECChunk
    ) -> None:
        """Load entities and triples for one chunk into Neo4j.

        Triples that fail ontology validation are filtered out by
        `extract_from_chunk` before reaching this method.
        """
        async with self._driver.session() as session:
            # Load entities first
            for entity in result.entities:
                await session.run(
                    MERGE_ENTITY_CYPHER,
                    name=entity.name,
                    type=entity.type,
                    aliases=entity.aliases,
                )
            # Then load triples with provenance
            for triple in result.triples:
                # Relation type is one of 10 enum values; safe to format into Cypher.
                cypher = MERGE_TRIPLE_CYPHER % triple.relation
                await session.run(
                    cypher,
                    head_name=triple.head.name,
                    head_type=triple.head.type,
                    tail_name=triple.tail.name,
                    tail_type=triple.tail.type,
                    evidence_span=triple.evidence_span,
                    chunk_id=chunk.chunk_id,
                    accession_no=chunk.accession_no,
                )

    # --- Retrieval queries -------------------------------------------------

    async def _run_query(self, cypher: str, **params: Any) -> list[dict]:
        async with self._driver.session() as session:
            result = await session.run(cypher, **params)
            return [dict(r) async for r in result]

    async def vector_search(
        self, embedding: list[float], k: int = 8
    ) -> list[dict]:
        """Top-k cosine similarity search over chunk embeddings."""
        return await self._run_query(VECTOR_SEARCH_CYPHER, embedding=embedding, k=k)

    async def get_competitors(self, company: str) -> list[dict]:
        return await self._run_query(GET_COMPETITORS_CYPHER, company=company)

    async def get_suppliers(self, company: str) -> list[dict]:
        return await self._run_query(GET_SUPPLIERS_CYPHER, company=company)

    async def get_risk_factors(self, company: str) -> list[dict]:
        return await self._run_query(GET_RISK_FACTORS_CYPHER, company=company)

    async def get_executives(self, company: str) -> list[dict]:
        return await self._run_query(GET_EXECUTIVES_CYPHER, company=company)

    async def multi_hop_company_to_supplier_risks(self, company: str) -> list[dict]:
        """Hop-2: company -> supplier -> supplier's risk factors."""
        return await self._run_query(
            MULTI_HOP_COMPANY_TO_SUPPLIER_RISKS_CYPHER, company=company
        )

    async def hybrid_search(
        self, company: str, keywords: list[str]
    ) -> list[dict]:
        """Graph traversal + keyword filter on risk factor names."""
        return await self._run_query(
            HYBRID_SEARCH_CYPHER, company=company, keywords=keywords
        )
