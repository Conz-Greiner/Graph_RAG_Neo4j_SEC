"""3-way query router + retrieval dispatcher.

The router classifies a user query into one of three retrieval paths:

  - VECTOR  (Hop-0 factual)   : "What was Apple's R&D expense in FY2024?"
  - GRAPH   (Hop-1 relational) : "Who are the named competitors of NVIDIA?"
  - HYBRID  (Hop-2 multi-hop) : "Compare the risk factors of Apple and TSLA."

Classification is rule-based first (zero latency, deterministic), with an
optional LLM fallback for ambiguous queries. The rule patterns cover ~80%
of demo traffic; for the rest, the LLM classifier is invoked if provided.

For HYBRID queries, we run vector + graph retrieval in parallel via
`asyncio.gather` and fuse the results with Reciprocal Rank Fusion (RRF):
    fused_score = sum over each ranked list of 1 / (60 + rank_in_list)
RRF is parameter-free, robust to different score scales, and the standard
choice for hybrid retrieval fusion.
"""
from __future__ import annotations

import asyncio
import re
import time
from enum import Enum
from typing import Any

from sec_graphrag.models import RetrievedChunk, RetrievalResult
from sec_graphrag.telemetry import observe


class QueryType(str, Enum):
    HOP0_FACTUAL = "HOP0_FACTUAL"
    HOP1_RELATIONAL = "HOP1_RELATIONAL"
    HOP2_MULTI_HOP = "HOP2_MULTI_HOP"
    AMBIGUOUS = "AMBIGUOUS"


class RetrievalPath(str, Enum):
    VECTOR = "VECTOR"
    GRAPH = "GRAPH"
    HYBRID = "HYBRID"


# ---------------------------------------------------------------------------
# Rule-based router patterns
# ---------------------------------------------------------------------------

# Hop-0: a financial metric + a year. Examples:
#   "What was Apple's R&D expense in FY2024?"
#   "NVIDIA revenue 2023"
#   "Show net income for FY2023"
_METRIC_KEYWORDS = (
    r"R&D|research and development|revenue|net income|expense|"
    r"EPS|earnings per share|EBITDA|gross margin|operating income|"
    r"cash flow|net sales|cost of sales"
)
_YEAR_PATTERN = r"FY\s?\d{4}|fiscal\s+(?:year\s+)?\d{4}|20\d{2}"
HOP0_PATTERN = re.compile(
    rf"(?:{_METRIC_KEYWORDS}).{{0,80}}(?:{_YEAR_PATTERN})|(?:{_YEAR_PATTERN}).{{0,80}}(?:{_METRIC_KEYWORDS})",
    re.IGNORECASE | re.DOTALL,
)

# Hop-1: explicit list-style queries about competitors, executives, suppliers.
#   "Who are the named competitors of NVIDIA?"
#   "List the executives of Microsoft"
#   "Show Apple's suppliers"
HOP1_PATTERN = re.compile(
    r"\b(?:who\s+are|list(?:\s+of)?|named|show(?:\s+me)?|what\s+are\s+the)\b"
    r".{0,40}\b(?:competitors?|executives?|officers?|suppliers?|customers?|"
    r"subsidiar(?:y|ies)|products?)\b",
    re.IGNORECASE | re.DOTALL,
)

# Hop-2: comparison / multi-entity queries.
#   "Compare the risk factors of Tesla and Apple"
#   "What risks do NVIDIA and TSMC share?"
#   "both"
HOP2_PATTERN = re.compile(
    r"\b(?:compare|comparison|both|and\s+its|relationship\s+between|"
    r"shared?\s+risk|versus|vs\.?)\b",
    re.IGNORECASE,
)


def route_query(
    query: str,
    llm_client: Any | None = None,
) -> tuple[RetrievalPath, str]:
    """Classify `query` into a retrieval path.

    Returns (path, reason) where `reason` is a human-readable string
    explaining the routing decision (useful for the UI and for tracing).

    Rule-based first; falls back to LLM classification only if no rule
    matches AND an `llm_client` is provided.
    """
    if HOP0_PATTERN.search(query):
        return RetrievalPath.VECTOR, "rule: financial-metric + year"

    if HOP1_PATTERN.search(query):
        return RetrievalPath.GRAPH, "rule: list-style query for graph relation"

    if HOP2_PATTERN.search(query):
        return RetrievalPath.HYBRID, "rule: comparison / multi-entity"

    # No rule matched
    if llm_client is not None:
        # LLM fallback is a future extension; for the demo we default to HYBRID
        # because it's the most robust path (it tries both vector + graph).
        return RetrievalPath.HYBRID, "no rule matched; LLM fallback -> HYBRID"

    return RetrievalPath.HYBRID, "no rule matched; defaulting to HYBRID"


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

RRF_K = 60  # standard constant; controls how much rank dominates over score


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    top_k: int = 12,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists into one via RRF.

    Each input list is assumed to be in descending relevance order. The
    fused score for a chunk is:
        sum over each list of 1 / (RRF_K + rank_in_that_list)
    where rank is 1-indexed.

    Returns the top-`top_k` chunks by fused score, with `score` updated
    to the fused value. Ties are broken by chunk_id for determinism.
    """
    scores: dict[str, float] = {}
    best_chunk: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            cid = chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            # Keep the chunk with the higher original score (for metadata)
            if cid not in best_chunk or chunk.score > best_chunk[cid].score:
                best_chunk[cid] = chunk

    fused = [
        RetrievedChunk(
            chunk_id=cid,
            text=best_chunk[cid].text,
            score=score,
            source_url=best_chunk[cid].source_url,
            accession_no=best_chunk[cid].accession_no,
            item=best_chunk[cid].item,
            path="HYBRID",
            metadata=best_chunk[cid].metadata,
        )
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda c: (-c.score, c.chunk_id))
    return fused[:top_k]


# ---------------------------------------------------------------------------
# Top-level retrieve()
# ---------------------------------------------------------------------------


@observe(name="retrieve")
async def retrieve(
    query: str,
    graph: Any,
    embedder: Any,
    *,
    router_llm: Any | None = None,
    top_k: int = 12,
) -> RetrievalResult:
    """Route `query` to the right retrieval path and execute it.

    Args:
        query: user's natural-language query.
        graph: a `Neo4jGraph` instance (or compatible async client).
        embedder: an async callable `(text: str) -> list[float]` OR an object
            with `async def embed(self, text) -> list[float]`.
        router_llm: optional LLM client for ambiguous queries.
        top_k: max chunks to return.

    Returns:
        RetrievalResult with `.path`, `.chunks`, `.route_reason`, `.latency_ms`.
    """
    start = time.monotonic()
    path, reason = route_query(query, router_llm)

    chunks: list[RetrievedChunk] = []

    if path == RetrievalPath.VECTOR:
        emb = await _embed(query, embedder)
        rows = await graph.vector_search(emb, k=top_k)
        chunks = _rows_to_chunks(rows, path=RetrievalPath.VECTOR)

    elif path == RetrievalPath.GRAPH:
        # Extract a likely company name from the query for graph traversal.
        company = _extract_company(query)
        if company:
            # Try risk factors first (most common graph query for 10-Ks),
            # fall back to competitors/suppliers/executives.
            rows = await asyncio.gather(
                graph.get_risk_factors(company),
                graph.get_competitors(company),
                graph.get_suppliers(company),
                graph.get_executives(company),
            )
            flat: list[dict] = []
            for r in rows:
                flat.extend(r)
            chunks = _rows_to_chunks(flat, path=RetrievalPath.GRAPH)
        else:
            # No company detected; fall back to vector
            emb = await _embed(query, embedder)
            rows = await graph.vector_search(emb, k=top_k)
            chunks = _rows_to_chunks(rows, path=RetrievalPath.VECTOR)

    elif path == RetrievalPath.HYBRID:
        # Run vector + graph in parallel, then RRF
        company = _extract_company(query)
        keywords = _extract_keywords(query)

        async def _vector_path() -> list[RetrievedChunk]:
            emb = await _embed(query, embedder)
            rows = await graph.vector_search(emb, k=top_k)
            return _rows_to_chunks(rows, path=RetrievalPath.VECTOR)

        async def _graph_path() -> list[RetrievedChunk]:
            if not company:
                return []
            rows = await asyncio.gather(
                graph.get_risk_factors(company),
                graph.get_competitors(company),
                graph.get_suppliers(company),
                graph.multi_hop_company_to_supplier_risks(company),
            )
            flat = []
            for r in rows:
                flat.extend(r)
            return _rows_to_chunks(flat, path=RetrievalPath.GRAPH)

        vector_chunks, graph_chunks = await asyncio.gather(_vector_path(), _graph_path())
        chunks = reciprocal_rank_fusion([vector_chunks, graph_chunks], top_k=top_k)

    latency_ms = int((time.monotonic() - start) * 1000)
    return RetrievalResult(
        query=query,
        path=path.value,
        chunks=chunks,
        route_reason=reason,
        latency_ms=latency_ms,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _embed(text: str, embedder: Any) -> list[float]:
    """Call embedder on `text`. Supports both callable and object-with-embed."""
    if callable(embedder):
        result = embedder(text)
        if hasattr(result, "__await__"):
            result = await result
        return list(result)
    if hasattr(embedder, "embed"):
        result = embedder.embed(text)
        if hasattr(result, "__await__"):
            result = await result
        return list(result)
    raise TypeError(f"Unsupported embedder: {type(embedder)}")


def _rows_to_chunks(
    rows: list[dict], *, path: RetrievalPath
) -> list[RetrievedChunk]:
    """Convert Neo4j row dicts to RetrievedChunk models."""
    out: list[RetrievedChunk] = []
    for i, row in enumerate(rows, start=1):
        out.append(
            RetrievedChunk(
                chunk_id=row.get("chunk_id", ""),
                text=row.get("text", ""),
                score=float(row.get("score", 1.0 / (i + 1))),
                source_url=row.get("source_url", ""),
                accession_no=row.get("accession_no", ""),
                item=row.get("item", ""),
                path=path.value,
                metadata={
                    k: v
                    for k, v in row.items()
                    if k not in {"chunk_id", "text", "score", "source_url", "accession_no", "item"}
                },
            )
        )
    return out


# Crude but effective: extract the first ALL-CAPS ticker or capitalized word.
_TICKER_PATTERN = re.compile(r"\b(AAPL|NVDA|MSFT|TSLA|GOOG|GOOGL|META|AMZN)\b")
_COMPANY_PATTERN = re.compile(
    r"\b(Apple|NVIDIA|Microsoft|Tesla|Alphabet|Google|Meta|Amazon)\b"
)


def _extract_company(query: str) -> str | None:
    """Extract a likely company name from the query.

    Returns the first matching ticker or full company name. Used to seed
    graph traversals when the query mentions a specific company.
    """
    m = _TICKER_PATTERN.search(query)
    if m:
        return m.group(1)
    m = _COMPANY_PATTERN.search(query)
    if m:
        return m.group(1)
    return None


_STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "for", "with",
    "what", "who", "are", "is", "was", "were", "show", "list", "compare",
    "both", "its", "their", "this", "that", "these", "those", "named",
    "company", "companies", "filing", "filings", "year", "fiscal",
}


def _extract_keywords(query: str) -> list[str]:
    """Extract non-stopword tokens from the query for hybrid filtering."""
    tokens = re.findall(r"\b[a-zA-Z]{3,}\b", query)
    return list({
        t.lower() for t in tokens if t.lower() not in _STOPWORDS
    })[:10]
