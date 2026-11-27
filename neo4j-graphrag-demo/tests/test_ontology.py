"""Unit tests for the closed ontology module."""
from __future__ import annotations

import pytest

from sec_graphrag.ontology import (
    ALLOWED_TRIPLES,
    NodeType,
    OntologyViolationError,
    RelationType,
    parse_node_type,
    parse_relation_type,
    validate_triple,
)


class TestOntology:
    def test_has_11_node_types(self) -> None:
        assert len(list(NodeType)) == 11

    def test_has_10_relation_types(self) -> None:
        assert len(list(RelationType)) == 10

    def test_has_11_allowed_triples(self) -> None:
        assert len(ALLOWED_TRIPLES) == 11

    def test_valid_triple_passes(self) -> None:
        # Should not raise
        validate_triple(NodeType.COMPANY, RelationType.EXPOSED_TO_RISK, NodeType.RISK_FACTOR)
        validate_triple(NodeType.EXECUTIVE, RelationType.EXECUTIVE_OF, NodeType.COMPANY)
        validate_triple(NodeType.COMPANY, RelationType.SUPPLIED_BY, NodeType.SUPPLIER)

    def test_invalid_triple_raises_value_error(self) -> None:
        # EXECUTIVE cannot EXPOSED_TO_RISK (only COMPANY can)
        with pytest.raises(ValueError, match="Invalid triple"):
            validate_triple(
                NodeType.EXECUTIVE,
                RelationType.EXPOSED_TO_RISK,
                NodeType.RISK_FACTOR,
            )

    def test_invalid_tail_type_raises(self) -> None:
        # COMPETES_WITH requires tail=COMPETITOR, not SUPPLIER
        with pytest.raises(ValueError):
            validate_triple(
                NodeType.COMPANY,
                RelationType.COMPETES_WITH,
                NodeType.SUPPLIER,
            )

    def test_ontology_violation_error_carries_chunk_id(self) -> None:
        err = OntologyViolationError(
            chunk_id="abc-123",
            violations=["Invalid triple: (X, Y, Z)", "evidence_span not verbatim"],
        )
        assert err.chunk_id == "abc-123"
        assert len(err.violations) == 2
        assert "abc-123" in str(err)

    def test_parse_node_type_valid(self) -> None:
        assert parse_node_type("COMPANY") == NodeType.COMPANY
        assert parse_node_type("RISK_FACTOR") == NodeType.RISK_FACTOR

    def test_parse_node_type_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown NodeType"):
            parse_node_type("FINANCIAL_INSTRUMENT")  # not in the closed set

    def test_parse_relation_type_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown RelationType"):
            parse_relation_type("OWNED_BY")  # not in the closed set

    def test_all_allowed_triples_have_valid_types(self) -> None:
        """Sanity check: every triple in ALLOWED_TRIPLES uses valid enums."""
        for head, rel, tail in ALLOWED_TRIPLES:
            assert isinstance(head, NodeType)
            assert isinstance(rel, RelationType)
            assert isinstance(tail, NodeType)
