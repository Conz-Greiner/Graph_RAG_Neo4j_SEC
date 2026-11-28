"""Unit tests for the LangGraph agent with mocked LLM and graph.

These tests verify the agent's CONTROL FLOW (routing, retry, refusal) and
CITATION VALIDATION logic without calling real OpenAI or Neo4j services.
The mocks return canned responses that exercise each branch of the state
machine.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from sec_graphrag.agent import (
    AgentState,
    MAX_ITERATIONS,
    REFUSAL_MESSAGE,
    run_agent,
)
from sec_graphrag.models import RetrievedChunk


# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------


class MockLLMResponse:
    """Mimics the OpenAI chat completion response shape."""
    def __init__(self, content: str) -> None:
        self.choices = [type("Choice", (), {"message": type("Msg", (), {"content": content})()})()]


class MockLLMClient:
    """Async LLM client that returns canned answers based on a script.

    `scripts` is a list of strings; each `.chat.completions.create()` call
    pops the next string off the list. This lets us script multi-turn
    behavior (e.g., first answer fails validation, second answer passes).
    """
    def __init__(self, scripts: list[str]) -> None:
        self.scripts = list(scripts)
        self.call_count = 0

        outer = self

        class _Completions:
            async def create(self_inner, **kwargs: Any) -> MockLLMResponse:
                outer.call_count += 1
                content = outer.scripts.pop(0) if outer.scripts else REFUSAL_MESSAGE
                return MockLLMResponse(content)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


class MockGraph:
    """In-memory graph that returns canned rows for each query method."""
    def __init__(self, vector_rows: list[dict] | None = None) -> None:
        self._vector_rows = vector_rows or []
        self.calls: list[str] = []

    async def vector_search(self, embedding: list[float], k: int = 8) -> list[dict]:
        self.calls.append("vector_search")
        return self._vector_rows[:k]

    async def get_competitors(self, company: str) -> list[dict]:
        self.calls.append(f"competitors:{company}")
        return []

    async def get_suppliers(self, company: str) -> list[dict]:
        self.calls.append(f"suppliers:{company}")
        return []

    async def get_risk_factors(self, company: str) -> list[dict]:
        self.calls.append(f"risk_factors:{company}")
        return []

    async def get_executives(self, company: str) -> list[dict]:
        self.calls.append(f"executives:{company}")
        return []

    async def multi_hop_company_to_supplier_risks(self, company: str) -> list[dict]:
        self.calls.append(f"multi_hop:{company}")
        return []

    async def hybrid_search(self, company: str, keywords: list[str]) -> list[dict]:
        self.calls.append(f"hybrid:{company}")
        return []

    async def close(self) -> None:
        pass


class MockEmbedder:
    """Returns a fixed-length zero vector for any input."""
    async def embed(self, text: str) -> list[float]:
        return [0.0] * 1536


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _retrieved_chunk(cid: str, text: str = "Some text", accession: str = "ACC-001") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        text=text,
        score=0.9,
        source_url="https://example.com/filing",
        accession_no=accession,
        item="ITEM_1A",
        path="VECTOR",
    )


# Canned chunks returned by the mock graph for the agent tests
THREE_RETRIEVED_CHUNKS = [
    {
        "chunk_id": "c1",
        "text": "Apple's R&D expense was $30 billion in FY2023.",
        "source_url": "https://example.com/aapl",
        "accession_no": "ACC-001",
        "item": "ITEM_7",
        "score": 0.95,
    },
    {
        "chunk_id": "c2",
        "text": "Services revenue reached an all-time high of $85 billion.",
        "source_url": "https://example.com/aapl",
        "accession_no": "ACC-001",
        "item": "ITEM_7",
        "score": 0.88,
    },
    {
        "chunk_id": "c3",
        "text": "Mac revenue declined 27% year-over-year.",
        "source_url": "https://example.com/aapl",
        "accession_no": "ACC-001",
        "item": "ITEM_7",
        "score": 0.82,
    },
]


# ---------------------------------------------------------------------------
# Agent tests
# ---------------------------------------------------------------------------


class TestAgentEndToEnd:
    @pytest.mark.asyncio
    async def test_valid_answer_passes_citation_validation(self) -> None:
        """LLM cites [1] and [2] which are both in the retrieved set → pass."""
        llm = MockLLMClient(scripts=[
            "Apple's R&D expense was $30 billion [1]. Services revenue hit $85 billion [2]."
        ])
        graph = MockGraph(vector_rows=THREE_RETRIEVED_CHUNKS)
        embedder = MockEmbedder()

        final = await run_agent(
            "What was Apple's R&D expense in FY2023?",
            graph_db=graph,
            embedder=embedder,
            llm_client=llm,
        )

        assert final["validation_passed"] is True
        assert final["iterations"] == 1
        assert len(final["citations"]) == 2
        assert {c["n"] for c in final["citations"]} == {1, 2}
        assert all(c["valid"] for c in final["citations"])
        # Each valid citation should have a source_url filled in
        assert all(c["source_url"] for c in final["citations"])

    @pytest.mark.asyncio
    async def test_fabricated_citation_rejected_and_retried(self) -> None:
        """First answer cites [9] (not retrieved) → retry → second answer cites [1] → pass."""
        llm = MockLLMClient(scripts=[
            # First answer: cites [9] which doesn't exist
            "Apple acquired TSMC [9] for $50 billion.",
            # Second answer (after retry): cites [1] which is valid
            "Apple's R&D expense was $30 billion [1].",
        ])
        graph = MockGraph(vector_rows=THREE_RETRIEVED_CHUNKS)
        embedder = MockEmbedder()

        final = await run_agent(
            "What was Apple's R&D expense?",
            graph_db=graph,
            embedder=embedder,
            llm_client=llm,
        )

        assert final["iterations"] == 2
        assert final["validation_passed"] is True
        assert llm.call_count == 2  # one initial + one retry

    @pytest.mark.asyncio
    async def test_repeated_failures_trigger_refusal(self) -> None:
        """Both attempts cite [9] → after MAX_ITERATIONS, agent refuses."""
        llm = MockLLMClient(scripts=[
            "Bad answer [9].",
            "Still bad [9].",
        ])
        graph = MockGraph(vector_rows=THREE_RETRIEVED_CHUNKS)
        embedder = MockEmbedder()

        final = await run_agent(
            "What was Apple's R&D expense?",
            graph_db=graph,
            embedder=embedder,
            llm_client=llm,
        )

        # After MAX_ITERATIONS=2 retries with consistent failure, refuse
        assert final["iterations"] >= MAX_ITERATIONS
        assert final["validation_passed"] is False
        assert REFUSAL_MESSAGE in final["draft_answer"] or final["draft_answer"] == REFUSAL_MESSAGE

    @pytest.mark.asyncio
    async def test_empty_retrieval_returns_refusal(self) -> None:
        """No chunks retrieved → generate_node returns refusal immediately."""
        llm = MockLLMClient(scripts=[])
        graph = MockGraph(vector_rows=[])  # no chunks
        embedder = MockEmbedder()

        final = await run_agent(
            "What is the meaning of life?",
            graph_db=graph,
            embedder=embedder,
            llm_client=llm,
        )

        assert final["validation_passed"] is False
        assert REFUSAL_MESSAGE in final["draft_answer"]

    @pytest.mark.asyncio
    async def test_retrieved_chunks_are_numbered_correctly(self) -> None:
        """The citation_map should number retrieved chunks 1..N by their order."""
        llm = MockLLMClient(scripts=["Answer [1]."])
        graph = MockGraph(vector_rows=THREE_RETRIEVED_CHUNKS)
        embedder = MockEmbedder()

        final = await run_agent(
            "What was Apple's R&D expense?",
            graph_db=graph,
            embedder=embedder,
            llm_client=llm,
        )

        citation_map = final["citation_map"]
        assert set(citation_map.keys()) == {1, 2, 3}
        assert citation_map[1] == "c1"
        assert citation_map[2] == "c2"
        assert citation_map[3] == "c3"


class TestAgentState:
    def test_max_iterations_is_two(self) -> None:
        """Hard cap on generation retries — prevents unbounded LLM spend."""
        assert MAX_ITERATIONS == 2
