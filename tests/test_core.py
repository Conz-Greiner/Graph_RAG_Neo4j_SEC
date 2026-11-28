"""Unit tests for SEC chunker + Pydantic models.

Tests run without network access: they exercise the chunker and the model
contracts only. The fetcher is not tested here (it requires live EDGAR).
"""
from __future__ import annotations

import pytest

from sec_graphrag.ingest import chunk_item, html_to_text, parse_items
from sec_graphrag.models import ItemSection, SECChunk

# Synthetic 10-K HTML exercising every parser edge case:
#   - <b>Item</b> 1A wrapping
#   - &nbsp; between Item and number
#   - ALL-CAPS heading
#   - Item 1A text mentioning TSMC (a risk factor)
#   - Item 7 text mentioning R&D expense
#   - Item 1B and Item 7A as boundaries
SYNTHETIC_10K_HTML = """
<html>
<body>
<h1>Apple Inc. Form 10-K</h1>
<p>This is the cover page and table of contents.</p>
<h2><b>Item</b>&nbsp;1A. Risk Factors</h2>
<p>The Company faces risks related to global supply chain constraints.
Semiconductor shortages could materially impact product shipments.
The Company depends on TSMC for advanced process node manufacturing.</p>
<p>Geopolitical tensions between the United States and China may disrupt operations.
Tariffs could increase component costs and reduce gross margins.
Foreign currency fluctuations may adversely affect results.</p>
<h2>Item 1B. Unresolved Staff Comments</h2>
<p>None.</p>
<h2>ITEM 7. Management's Discussion and Analysis</h2>
<p>Net sales for fiscal 2023 were $383 billion compared to $394 billion in 2022.
The decline was primarily driven by lower iPhone revenue.
Research and development expense increased to $30 billion.</p>
<p>Mac revenue declined 27% year-over-year.
Services revenue reached an all-time high of $85 billion.
Wearables, home and accessories revenue declined 3%.</p>
<h2>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</h2>
<p>The Company is exposed to foreign currency risk and interest rate risk.</p>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# SECChunk model contract
# ---------------------------------------------------------------------------


class TestSECChunkModel:
    def test_chunk_id_is_deterministic(self) -> None:
        """Same accession + item + ordinal -> same chunk_id, regardless of text."""
        c1 = SECChunk(
            accession_no="0000320193-23-000106",
            item=ItemSection.ITEM_1A,
            ordinal=1,
            text="Apple depends on TSMC.",
            char_start=0,
            char_end=23,
            source_url="https://example.com/filing",
        )
        c2 = SECChunk(
            accession_no="0000320193-23-000106",
            item=ItemSection.ITEM_1A,
            ordinal=1,
            text="Completely different text content here.",
            char_start=0,
            char_end=40,
            source_url="https://example.com/filing",
        )
        assert c1.chunk_id == c2.chunk_id

    def test_chunk_id_changes_with_ordinal(self) -> None:
        c1 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=1,
            text="x", char_start=0, char_end=1, source_url="u",
        )
        c2 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=2,
            text="x", char_start=0, char_end=1, source_url="u",
        )
        assert c1.chunk_id != c2.chunk_id

    def test_chunk_id_changes_with_item(self) -> None:
        c1 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=1,
            text="x", char_start=0, char_end=1, source_url="u",
        )
        c2 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_7, ordinal=1,
            text="x", char_start=0, char_end=1, source_url="u",
        )
        assert c1.chunk_id != c2.chunk_id

    def test_content_hash_changes_on_one_char_edit(self) -> None:
        c1 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=1,
            text="Apple depends on TSMC.", char_start=0, char_end=23, source_url="u",
        )
        c2 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=1,
            text="Apple depends on TSMC,", char_start=0, char_end=23, source_url="u",
        )
        assert c1.content_hash != c2.content_hash

    def test_content_hash_normalizes_whitespace(self) -> None:
        """Whitespace differences should not change the hash."""
        c1 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=1,
            text="Apple depends on TSMC.", char_start=0, char_end=23, source_url="u",
        )
        c2 = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=1,
            text="Apple    depends    on    TSMC.", char_start=0, char_end=29, source_url="u",
        )
        assert c1.content_hash == c2.content_hash

    def test_chunk_id_and_hash_serialize_to_json(self) -> None:
        chunk = SECChunk(
            accession_no="A", item=ItemSection.ITEM_1A, ordinal=1,
            text="hello world", char_start=0, char_end=11, source_url="u",
        )
        dumped = chunk.model_dump_json()
        assert "chunk_id" in dumped
        assert "content_hash" in dumped

        # Round-trip: loaded chunk should recompute the same IDs
        loaded = SECChunk.model_validate_json(dumped)
        assert loaded.chunk_id == chunk.chunk_id
        assert loaded.content_hash == chunk.content_hash

    def test_token_estimate_is_positive(self) -> None:
        chunk = SECChunk(
            accession_no="A", item=ItemSection.ITEM_7, ordinal=1,
            text="a b c d e f g h", char_start=0, char_end=15, source_url="u",
        )
        assert chunk.token_estimate >= 1


# ---------------------------------------------------------------------------
# parse_items + html_to_text
# ---------------------------------------------------------------------------


class TestParseItems:
    def test_parses_both_items(self) -> None:
        items = parse_items(SYNTHETIC_10K_HTML)
        assert ItemSection.ITEM_1A in items
        assert ItemSection.ITEM_7 in items

    def test_item_1a_does_not_leak_into_item_7(self) -> None:
        items = parse_items(SYNTHETIC_10K_HTML)
        assert "TSMC" in items[ItemSection.ITEM_1A]
        assert "TSMC" not in items[ItemSection.ITEM_7]

    def test_item_7_does_not_leak_into_item_1a(self) -> None:
        items = parse_items(SYNTHETIC_10K_HTML)
        assert "Research and development" in items[ItemSection.ITEM_7]
        assert "Research and development" not in items[ItemSection.ITEM_1A]

    def test_item_1a_excludes_item_1b_content(self) -> None:
        items = parse_items(SYNTHETIC_10K_HTML)
        assert "Unresolved Staff Comments" not in items[ItemSection.ITEM_1A]

    def test_item_7_excludes_item_7a_content(self) -> None:
        items = parse_items(SYNTHETIC_10K_HTML)
        assert "interest rate risk" not in items[ItemSection.ITEM_7]

    def test_html_to_text_strips_tags(self) -> None:
        text = html_to_text("<p>Hello <b>world</b></p>")
        assert "Hello" in text
        assert "world" in text
        assert "<" not in text


# ---------------------------------------------------------------------------
# chunk_item
# ---------------------------------------------------------------------------


class TestChunkItem:
    def test_no_chunk_crosses_item_boundary(self) -> None:
        items = parse_items(SYNTHETIC_10K_HTML)
        for item, text in items.items():
            chunks = chunk_item(item, text, accession_no="A", source_url="u")
            assert chunks, f"No chunks produced for {item}"
            for c in chunks:
                assert c.item == item
                assert c.accession_no == "A"

    def test_chunks_respect_target_tokens(self) -> None:
        # Long text: ~200 sentences, ~50 tokens each
        long_text = ". ".join(
            f"The company reported strong growth in segment {i} of the business" for i in range(200)
        ) + "."
        chunks = chunk_item(
            ItemSection.ITEM_1A, long_text,
            accession_no="A", source_url="u",
            target_tokens=100, overlap_tokens=20,
        )
        assert len(chunks) >= 5
        for c in chunks:
            # Allow 20% headroom for the last packed sentence
            assert c.token_estimate <= 100 * 1.2, (
                f"Chunk {c.ordinal} exceeds target: {c.token_estimate} tokens"
            )

    def test_chunks_have_sequential_ordinals(self) -> None:
        text = ". ".join(f"Sentence {i}" for i in range(50)) + "."
        chunks = chunk_item(
            ItemSection.ITEM_7, text,
            accession_no="A", source_url="u",
            target_tokens=10, overlap_tokens=2,
        )
        assert len(chunks) >= 3
        for i, c in enumerate(chunks, start=1):
            assert c.ordinal == i

    def test_overlap_creates_shared_text_between_consecutive_chunks(self) -> None:
        # 30 distinct sentences; small target forces many chunks; overlap should
        # cause at least one sentence to appear at the tail of chunk N and the
        # head of chunk N+1.
        sentences = [f"Sentence number {i} is uniquely identifiable here." for i in range(30)]
        text = " ".join(sentences)
        chunks = chunk_item(
            ItemSection.ITEM_1A, text,
            accession_no="A", source_url="u",
            target_tokens=30, overlap_tokens=15,
        )
        assert len(chunks) >= 2
        for i in range(len(chunks) - 1):
            current_sentences = [s.strip() for s in chunks[i].text.split(".") if s.strip()]
            next_sentences = [s.strip() for s in chunks[i + 1].text.split(".") if s.strip()]
            if next_sentences and current_sentences:
                # The first sentence of chunk N+1 should appear in chunk N (overlap)
                assert any(
                    next_sentences[0] in cs for cs in current_sentences
                ), f"No overlap between chunk {i + 1} and chunk {i + 2}"

    def test_empty_text_returns_no_chunks(self) -> None:
        assert chunk_item(ItemSection.ITEM_1A, "", accession_no="A", source_url="u") == []
        assert chunk_item(ItemSection.ITEM_1A, "   ", accession_no="A", source_url="u") == []

    def test_single_sentence_produces_one_chunk(self) -> None:
        text = "One sentence only."
        chunks = chunk_item(
            ItemSection.ITEM_1A, text,
            accession_no="A", source_url="u",
            target_tokens=10, overlap_tokens=2,
        )
        assert len(chunks) == 1
        assert chunks[0].ordinal == 1

    def test_no_infinite_loop_on_long_single_sentence(self) -> None:
        """A sentence larger than target_tokens must not loop the chunker."""
        huge = " ".join(["word"] * 500) + "."
        chunks = chunk_item(
            ItemSection.ITEM_1A, huge,
            accession_no="A", source_url="u",
            target_tokens=10, overlap_tokens=2,
        )
        # Should produce exactly 1 chunk containing the whole huge sentence
        assert len(chunks) == 1

    def test_all_sentences_preserved(self) -> None:
        text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
        chunks = chunk_item(
            ItemSection.ITEM_7, text,
            accession_no="A", source_url="u",
            target_tokens=10, overlap_tokens=2,
        )
        all_chunk_text = " ".join(c.text for c in chunks)
        for phrase in ["First sentence", "Second sentence", "Third sentence", "Fourth sentence", "Fifth sentence"]:
            assert phrase in all_chunk_text

    def test_char_offsets_are_within_text(self) -> None:
        text = "First sentence here. Second one is longer than the first. Third is short."
        chunks = chunk_item(
            ItemSection.ITEM_7, text,
            accession_no="A", source_url="u",
            target_tokens=10, overlap_tokens=2,
        )
        for c in chunks:
            assert 0 <= c.char_start < len(text)
            assert c.char_start < c.char_end <= len(text)


# ---------------------------------------------------------------------------
# Sanity check on the synthetic end-to-end parse + chunk pipeline
# ---------------------------------------------------------------------------


def test_end_to_end_synthetic_filing() -> None:
    """Parse the synthetic 10-K, chunk both items, verify no Item leakage."""
    items = parse_items(SYNTHETIC_10K_HTML)
    all_chunks: list[SECChunk] = []
    for item, text in items.items():
        all_chunks.extend(chunk_item(item, text, accession_no="SYNTHETIC", source_url="u"))

    assert len(all_chunks) >= 2

    item_1a_chunks = [c for c in all_chunks if c.item == ItemSection.ITEM_1A]
    item_7_chunks = [c for c in all_chunks if c.item == ItemSection.ITEM_7]

    assert item_1a_chunks, "Expected at least one Item 1A chunk"
    assert item_7_chunks, "Expected at least one Item 7 chunk"

    # No Item 1A chunk should contain Item 7-specific content
    for c in item_1a_chunks:
        assert "Research and development" not in c.text
    # No Item 7 chunk should contain Item 1A-specific content
    for c in item_7_chunks:
        assert "TSMC" not in c.text
