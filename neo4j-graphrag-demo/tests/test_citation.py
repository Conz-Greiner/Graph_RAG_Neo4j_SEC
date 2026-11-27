"""Unit tests for citation extraction and validation."""
from __future__ import annotations

from sec_graphrag.citation import extract_citations, validate_citations


class TestExtractCitations:
    def test_extracts_single_citation(self) -> None:
        assert extract_citations("Apple R&D grew [1].") == [1]

    def test_extracts_multiple_unique_citations(self) -> None:
        result = extract_citations("R&D [1] grew; services [3] hit $85B [1].")
        assert result == [1, 3]  # dedup + sort

    def test_extracts_double_digit_citations(self) -> None:
        assert extract_citations("See [12] and [3].") == [3, 12]

    def test_no_citations_returns_empty(self) -> None:
        assert extract_citations("Apple had a great year.") == []

    def test_ignores_non_numeric_brackets(self) -> None:
        # [abc] is not a numeric citation
        assert extract_citations("Footnote [abc] and [1].") == [1]


class TestValidateCitations:
    def test_all_valid_citations_pass(self) -> None:
        passed, entries = validate_citations(
            answer="R&D [1] and services [3] both grew.",
            retrieved_chunk_ids={"c1", "c3"},
            citation_map={1: "c1", 2: "c2", 3: "c3"},
        )
        assert passed is True
        assert len(entries) == 2
        assert all(e["valid"] for e in entries)
        assert entries[0]["n"] == 1
        assert entries[0]["chunk_id"] == "c1"
        assert entries[1]["n"] == 3

    def test_citing_nonexistent_number_fails(self) -> None:
        # [9] is not in citation_map
        passed, entries = validate_citations(
            answer="R&D [1] and [9] both grew.",
            retrieved_chunk_ids={"c1"},
            citation_map={1: "c1", 2: "c2", 3: "c3"},
        )
        assert passed is False
        # [1] is valid, [9] is invalid
        valid_ns = {e["n"] for e in entries if e["valid"]}
        invalid_ns = {e["n"] for e in entries if not e["valid"]}
        assert valid_ns == {1}
        assert invalid_ns == {9}
        # The invalid entry should have chunk_id=None
        invalid_entry = next(e for e in entries if e["n"] == 9)
        assert invalid_entry["chunk_id"] is None

    def test_citing_unretrieved_chunk_fails(self) -> None:
        # [2] is in citation_map but chunk_id c2 was NOT retrieved
        passed, entries = validate_citations(
            answer="R&D [2] grew.",
            retrieved_chunk_ids={"c1", "c3"},  # c2 not in retrieved set
            citation_map={1: "c1", 2: "c2", 3: "c3"},
        )
        assert passed is False
        entry = entries[0]
        assert entry["n"] == 2
        assert entry["chunk_id"] == "c2"
        assert entry["valid"] is False

    def test_no_citations_passes(self) -> None:
        """An answer with no citations is vacuously valid."""
        passed, entries = validate_citations(
            answer="Apple had a great year.",
            retrieved_chunk_ids={"c1"},
            citation_map={1: "c1"},
        )
        assert passed is True
        assert entries == []

    def test_entries_are_sorted_by_n(self) -> None:
        passed, entries = validate_citations(
            answer="[3] and [1] and [2].",
            retrieved_chunk_ids={"c1", "c2", "c3"},
            citation_map={1: "c1", 2: "c2", 3: "c3"},
        )
        assert passed is True
        assert [e["n"] for e in entries] == [1, 2, 3]

    def test_fabricated_citation_rejected(self) -> None:
        """Simulates the agent making up a citation out of thin air."""
        passed, entries = validate_citations(
            answer="Apple acquired TSMC [42] in 2025.",
            retrieved_chunk_ids={"c1"},
            citation_map={1: "c1"},
        )
        assert passed is False
        assert any(e["n"] == 42 and not e["valid"] for e in entries)
