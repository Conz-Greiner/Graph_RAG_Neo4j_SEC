"""Unit tests for the 3-way router and Reciprocal Rank Fusion."""
from __future__ import annotations

import pytest

from sec_graphrag.models import RetrievedChunk
from sec_graphrag.retrieve import (
    RetrievalPath,
    _extract_company,
    _extract_keywords,
    reciprocal_rank_fusion,
    route_query,
)


# ---------------------------------------------------------------------------
# Router: 12 queries, 4 per path
# ---------------------------------------------------------------------------


HOP0_QUERIES = [
    "What was Apple's R&D expense in FY2024?",
    "Show NVIDIA revenue for fiscal year 2023",
    "What was Microsoft's net income in FY2023?",
    "Tesla EPS 2023",
]

HOP1_QUERIES = [
    "Who are the named competitors of NVIDIA?",
    "List the executives of Microsoft",
    "Show Apple suppliers",
    "What are the subsidiaries of Tesla",
]

HOP2_QUERIES = [
    "Compare the risk factors of Tesla and Apple",
    "What risks do NVIDIA and TSMC share?",
    "Both Apple and Microsoft rely on China",
    "Relationship between AAPL and its suppliers",
]


class TestRouter:
    @pytest.mark.parametrize("query", HOP0_QUERIES)
    def test_hop0_queries_route_to_vector(self, query: str) -> None:
        path, reason = route_query(query)
        assert path == RetrievalPath.VECTOR, f"Expected VECTOR, got {path} for: {query}"
        assert "rule" in reason

    @pytest.mark.parametrize("query", HOP1_QUERIES)
    def test_hop1_queries_route_to_graph(self, query: str) -> None:
        path, reason = route_query(query)
        assert path == RetrievalPath.GRAPH, f"Expected GRAPH, got {path} for: {query}"

    @pytest.mark.parametrize("query", HOP2_QUERIES)
    def test_hop2_queries_route_to_hybrid(self, query: str) -> None:
        path, reason = route_query(query)
        assert path == RetrievalPath.HYBRID, f"Expected HYBRID, got {path} for: {query}"

    def test_ambiguous_query_defaults_to_hybrid_without_llm(self) -> None:
        path, reason = route_query("Tell me about Apple")
        assert path == RetrievalPath.HYBRID
        assert "default" in reason or "no rule" in reason

    def test_ambiguous_query_uses_llm_fallback_when_provided(self) -> None:
        # We pass a dummy llm_client; the router should still default to HYBRID
        # but with a different reason mentioning LLM fallback
        path, reason = route_query("Tell me about Apple", llm_client=object())
        assert path == RetrievalPath.HYBRID
        assert "LLM" in reason or "fallback" in reason


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def _chunk(cid: str, score: float = 0.5, path: str = "VECTOR") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        text=f"text-{cid}",
        score=score,
        source_url="",
        accession_no="",
        item="",
        path=path,
    )


class TestRRF:
    def test_empty_lists_returns_empty(self) -> None:
        assert reciprocal_rank_fusion([], top_k=10) == []

    def test_single_list_returns_top_k(self) -> None:
        chunks = [_chunk("a"), _chunk("b"), _chunk("c")]
        fused = reciprocal_rank_fusion([chunks], top_k=2)
        assert len(fused) == 2
        assert fused[0].chunk_id == "a"  # rank 1 has highest fused score
        assert fused[1].chunk_id == "b"

    def test_chunk_in_both_lists_gets_higher_fused_score(self) -> None:
        list_a = [_chunk("shared"), _chunk("only_a")]
        list_b = [_chunk("shared"), _chunk("only_b")]
        fused = reciprocal_rank_fusion([list_a, list_b], top_k=10)
        # "shared" appears in both lists at rank 1, so its fused score
        # is 2 * (1/(60+1)) = 0.0328, higher than only_a (0.0164) and only_b (0.0164)
        assert fused[0].chunk_id == "shared"
        assert fused[0].score > fused[1].score

    def test_top_k_limit(self) -> None:
        chunks = [_chunk(f"c{i}") for i in range(20)]
        fused = reciprocal_rank_fusion([chunks], top_k=5)
        assert len(fused) == 5

    def test_fused_chunks_have_path_hybrid(self) -> None:
        chunks = [_chunk("a")]
        fused = reciprocal_rank_fusion([chunks], top_k=10)
        assert fused[0].path == "HYBRID"

    def test_dedup_by_chunk_id(self) -> None:
        # Same chunk in both lists should produce ONE fused entry
        list_a = [_chunk("dup")]
        list_b = [_chunk("dup")]
        fused = reciprocal_rank_fusion([list_a, list_b], top_k=10)
        assert len(fused) == 1
        assert fused[0].chunk_id == "dup"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_extract_ticker(self) -> None:
        assert _extract_company("What about AAPL?") == "AAPL"
        assert _extract_company("Compare NVDA and TSLA") == "NVDA"  # first match

    def test_extract_company_name(self) -> None:
        assert _extract_company("Who are Apple's competitors?") == "Apple"
        assert _extract_company("NVIDIA suppliers") == "NVIDIA"

    def test_extract_company_returns_none_when_absent(self) -> None:
        assert _extract_company("What is revenue?") is None

    def test_extract_keywords_filters_stopwords(self) -> None:
        kws = _extract_keywords("What are the named competitors of Apple and Microsoft")
        assert "named" not in kws  # stopword
        assert "what" not in kws  # stopword
        assert "apple" in kws
        assert "microsoft" in kws
        assert "competitors" in kws

    def test_extract_keywords_returns_at_most_10(self) -> None:
        kws = _extract_keywords(" ".join(f"word{i}" for i in range(20)))
        assert len(kws) <= 10
