"""Pydantic models shared across the pipeline.

Key design choices:
- `chunk_id` is deterministic: UUIDv5 of `f"{accession_no}:{item}:{ordinal}"`
  under a fixed namespace UUID. Same input -> same ID, every run, every host.
- `content_hash` is the first 16 hex chars of SHA-256 over whitespace-normalized
  text. Cheap to compare, collision-resistant for chunk-level diffs.
- `chunk_id` and `content_hash` are computed fields, so they are always
  consistent with the source fields and never stale.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, computed_field

# RFC 4122 namespace UUID (the standard "DNS" namespace) used as a stable
# seed for uuid5. The exact value doesn't matter; it just has to be constant
# across runs and machines so chunk_ids are reproducible.
CHUNK_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


class ItemSection(StrEnum):
    """SEC 10-K sections we ingest. Only Items 1A and 7 are graph-worthy."""

    ITEM_1A = "ITEM_1A"  # Risk Factors
    ITEM_7 = "ITEM_7"  # Management's Discussion & Analysis


class FilingMeta(BaseModel):
    """Metadata identifying a single SEC filing."""

    ticker: str
    accession_no: str
    form: str
    filing_date: date
    cik: str
    primary_document_url: str


class SECChunk(BaseModel):
    """A chunk of an SEC filing that never crosses an Item boundary.

    The chunk_id and content_hash fields are derived from the other fields
    and are therefore always consistent; callers should not set them.
    """

    accession_no: str
    item: ItemSection
    ordinal: int  # 1-indexed position within the item
    text: str
    char_start: int  # offset of first char within the item text
    char_end: int  # offset of last char (exclusive) within the item text
    source_url: str

    @computed_field  # type: ignore[misc]
    @property
    def chunk_id(self) -> str:
        """Deterministic UUIDv5 over (accession_no, item, ordinal)."""
        return str(
            uuid.uuid5(
                CHUNK_NAMESPACE,
                f"{self.accession_no}:{self.item.value}:{self.ordinal}",
            )
        )

    @computed_field  # type: ignore[misc]
    @property
    def content_hash(self) -> str:
        """First 16 hex chars of SHA-256 over whitespace-normalized text."""
        normalized = " ".join(self.text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    @property
    def token_estimate(self) -> int:
        """Cheap proxy for token count: ~4 chars per token for English."""
        return max(1, len(self.text) // 4)


# --- Downstream types (defined here so prompts 2 and 3 can import them) ---


class ExtractedEntity(BaseModel):
    name: str
    type: str  # NodeType value, validated upstream against the ontology
    aliases: list[str] = Field(default_factory=list)


class ExtractedTriple(BaseModel):
    head: ExtractedEntity
    relation: str  # RelationType value
    tail: ExtractedEntity
    evidence_span: str  # verbatim text from the supporting chunk


class ExtractionResult(BaseModel):
    entities: list[ExtractedEntity]
    triples: list[ExtractedTriple]


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    source_url: str
    accession_no: str
    item: str
    path: str  # "VECTOR" | "GRAPH" | "HYBRID"
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    query: str
    path: str
    chunks: list[RetrievedChunk]
    route_reason: str
    latency_ms: int
