"""Closed ontology for the SEC 10-K knowledge graph.

A closed ontology means the extractor LLM is constrained to choose from a
fixed vocabulary of node types and relation types. Triples that don't fit
the allowed (head_type, relation, tail_type) combinations are rejected at
validation time, before they reach the graph database. This prevents
hallucinated graph structures — a critical property for financial
applications where every edge must be auditable.

Concretely: only the 11 (NodeType, RelationType, NodeType) combinations
listed in `ALLOWED_TRIPLES` can be loaded into Neo4j. The extraction LLM
is told this list verbatim in its system prompt, and `validate_triple`
enforces it deterministically after the LLM responds.
"""
from __future__ import annotations

from enum import Enum


class NodeType(str, Enum):
    """Closed vocabulary of node types in the SEC 10-K knowledge graph."""

    COMPANY = "COMPANY"
    EXECUTIVE = "EXECUTIVE"
    RISK_FACTOR = "RISK_FACTOR"
    COMPETITOR = "COMPETITOR"
    SUBSIDIARY = "SUBSIDIARY"
    SUPPLIER = "SUPPLIER"
    CUSTOMER = "CUSTOMER"
    PRODUCT = "PRODUCT"
    FACILITY = "FACILITY"
    GEOGRAPHY = "GEOGRAPHY"
    METRIC = "METRIC"


class RelationType(str, Enum):
    """Closed vocabulary of relation types between nodes."""

    EXPOSED_TO_RISK = "EXPOSED_TO_RISK"
    COMPETES_WITH = "COMPETES_WITH"
    SUBSIDIARY_OF = "SUBSIDIARY_OF"
    SUPPLIED_BY = "SUPPLIED_BY"
    CUSTOMER_OF = "CUSTOMER_OF"
    MANUFACTURES = "MANUFACTURES"
    OPERATES_IN = "OPERATES_IN"
    OPERATES_FACILITY = "OPERATES_FACILITY"
    REPORTS_METRIC = "REPORTS_METRIC"
    EXECUTIVE_OF = "EXECUTIVE_OF"


# The 11 valid (head_type, relation, tail_type) combinations.
# Adding a new triple here is the ONLY way to extend the ontology.
ALLOWED_TRIPLES: frozenset[tuple[NodeType, RelationType, NodeType]] = frozenset(
    {
        (NodeType.COMPANY, RelationType.EXPOSED_TO_RISK, NodeType.RISK_FACTOR),
        (NodeType.COMPANY, RelationType.COMPETES_WITH, NodeType.COMPETITOR),
        (NodeType.COMPANY, RelationType.SUBSIDIARY_OF, NodeType.COMPANY),
        (NodeType.COMPANY, RelationType.SUPPLIED_BY, NodeType.SUPPLIER),
        (NodeType.COMPANY, RelationType.CUSTOMER_OF, NodeType.CUSTOMER),
        (NodeType.COMPANY, RelationType.MANUFACTURES, NodeType.PRODUCT),
        (NodeType.COMPANY, RelationType.OPERATES_IN, NodeType.GEOGRAPHY),
        (NodeType.COMPANY, RelationType.OPERATES_FACILITY, NodeType.FACILITY),
        (NodeType.COMPANY, RelationType.REPORTS_METRIC, NodeType.METRIC),
        (NodeType.EXECUTIVE, RelationType.EXECUTIVE_OF, NodeType.COMPANY),
        (NodeType.RISK_FACTOR, RelationType.OPERATES_IN, NodeType.GEOGRAPHY),
    }
)


class OntologyViolationError(Exception):
    """Raised when an extracted triple does not match the closed ontology.

    Carries the `chunk_id` where the violation occurred and a list of
    human-readable violation messages so callers can log/telemetry the
    exact failure.
    """

    def __init__(self, chunk_id: str, violations: list[str]) -> None:
        self.chunk_id = chunk_id
        self.violations = violations
        super().__init__(
            f"Ontology violations in chunk {chunk_id}: {'; '.join(violations)}"
        )


def validate_triple(head: NodeType, relation: RelationType, tail: NodeType) -> None:
    """Raise ValueError if (head, relation, tail) is not in ALLOWED_TRIPLES.

    Used by the extractor after the LLM returns triples, before they are
    loaded into Neo4j. This is the deterministic gate that prevents
    hallucinated graph structures from polluting the database.
    """
    if (head, relation, tail) not in ALLOWED_TRIPLES:
        raise ValueError(
            f"Invalid triple: ({head.value}, {relation.value}, {tail.value}). "
            f"Allowed combinations: {sorted({(h.value, r.value, t.value) for h, r, t in ALLOWED_TRIPLES})}"
        )


def parse_node_type(value: str) -> NodeType:
    """Parse a string into NodeType, raising ValueError on unknown values.

    Used when reconstructing NodeType from LLM output / JSON / DB rows.
    """
    try:
        return NodeType(value)
    except ValueError:
        valid = [t.value for t in NodeType]
        raise ValueError(f"Unknown NodeType: {value!r}. Valid values: {valid}") from None


def parse_relation_type(value: str) -> RelationType:
    """Parse a string into RelationType, raising ValueError on unknown values."""
    try:
        return RelationType(value)
    except ValueError:
        valid = [t.value for t in RelationType]
        raise ValueError(
            f"Unknown RelationType: {value!r}. Valid values: {valid}"
        ) from None
