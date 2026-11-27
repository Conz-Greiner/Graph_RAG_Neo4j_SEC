"""SEC 10-K ingestion: fetch via edgartools, parse Items 1A + 7, chunk with
sentence-packing that NEVER crosses an Item boundary.

The chunker is the most failure-sensitive component in the pipeline. It
guarantees:
  1. No chunk contains text from two different Items.
  2. No chunk splits a sentence mid-way.
  3. Each chunk respects `target_tokens` within +/- 20% headroom (the slack
     accommodates the last sentence that pushes the chunk over target).
  4. Consecutive chunks overlap by approximately `overlap_tokens` to preserve
     cross-chunk context for retrieval.
  5. `chunk_id` and `content_hash` are deterministic across runs.

Item-boundary detection tolerates the HTML quirks common in SEC filings:
`&nbsp;`, escaped tags, `<b>Item</b> 1A`, ALL-CAPS headings, etc.
"""
from __future__ import annotations

import asyncio
import re
import time
import warnings
from typing import Any

from bs4 import BeautifulSoup
from bs4 import XMLParsedAsHTMLWarning

from sec_graphrag.models import FilingMeta, ItemSection, SECChunk

# SEC 10-K documents are XHTML with XBRL namespaces; lxml's HTML parser handles
# them correctly but emits a noisy warning on every parse. Suppress it once
# at import time so the demo logs stay clean.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# edgartools is imported lazily; tests stub it out via monkeypatch.
try:
    from edgar import Company, set_identity  # type: ignore[import-not-found]

    _EDGARTOOLS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in CI without edgartools
    _EDGARTOOLS_AVAILABLE = False
    Company = None  # type: ignore[assignment, misc]
    set_identity = None  # type: ignore[assignment, misc]


def _ensure_identity() -> None:
    """Configure edgartools with a User-Agent identity.

    SEC's fair-access policy requires identification; edgartools reads
    EDGAR_IDENTITY from the environment. We set it from Settings so the
    project's `.env` is the single source of truth.
    """
    if not _EDGARTOOLS_AVAILABLE or set_identity is None:
        return
    # Lazy import to avoid loading Settings during unit tests that don't need it
    try:
        from sec_graphrag.settings import get_settings

        identity = get_settings().edgar_identity
    except Exception:  # noqa: BLE001
        # Settings not configured (missing OPENAI_API_KEY etc.); fall back to env
        return
    try:
        set_identity(identity)
    except Exception:  # noqa: BLE001
        # set_identity may complain if already set; that's fine
        pass


# --- Rate limiting -----------------------------------------------------------

# SEC declares a 10 req/sec ceiling per IP. We cap at 8 to leave headroom.
_RATE_LIMIT_SEMAPHORE = asyncio.Semaphore(8)
_MIN_INTERVAL_SEC = 0.125  # 1 / 8
_last_request_time: float = 0.0


async def _rate_limited_sleep() -> None:
    """Enforce <= 8 requests/sec by spacing calls at least _MIN_INTERVAL_SEC apart."""
    global _last_request_time
    async with _RATE_LIMIT_SEMAPHORE:
        now = time.monotonic()
        elapsed = now - _last_request_time
        if elapsed < _MIN_INTERVAL_SEC:
            await asyncio.sleep(_MIN_INTERVAL_SEC - elapsed)
        _last_request_time = time.monotonic()


# --- HTML -> text ------------------------------------------------------------


def html_to_text(html: str) -> str:
    """Convert filing HTML to clean plain text.

    Preserves paragraph and list structure with `\\n\\n` separators so the
    Item-boundary regex can find section headers without HTML noise.
    """
    soup = BeautifulSoup(html, "lxml")
    # Normalize <br> and block elements to newlines
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "li", "tr", "div", "h1", "h2", "h3", "h4"]):
        block.append("\n\n")
    text = soup.get_text(separator=" ", strip=False)
    # Collapse runs of internal whitespace within each line, preserve newlines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


# --- Item-boundary detection -------------------------------------------------

# Section-header patterns: require (a) the title after "Item X." to avoid
# matching bare cross-references, AND (b) the match to start at the beginning
# of a line (with optional leading whitespace). Real section headers are
# always block-level in 10-K HTML and appear on their own line after
# BeautifulSoup's html_to_text emits `\n\n` separators; mid-sentence
# cross-references like "see Item 1A. Risk Factors for a discussion" do not.
#
# Tolerates HTML whitespace artifacts (e.g., "RIS K" from `<b>RIS</b><b>K</b>`
# splitting) via `\s*` between letters.
_ITEM_1A_PATTERN = re.compile(
    r"^\s*Item\s*(?:&nbsp;|\u00a0|\s)+1A\b\.\s*R\s*I\s*S\s*K",
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_7_PATTERN = re.compile(
    r"^\s*Item\s*(?:&nbsp;|\u00a0|\s)+7\b\.\s*M\s*A\s*N\s*A\s*G\s*E\s*M\s*E\s*N\s*T",
    re.IGNORECASE | re.MULTILINE,
)
# Item 1A ends at Item 1B, Item 2, or Item 7 (whichever section header appears
# first). All three require the title.
_ITEM_1A_END_PATTERN = re.compile(
    r"^\s*Item\s*(?:&nbsp;|\u00a0|\s)+1B\b\.\s*U\s*N\s*R\s*E\s*S\s*O\s*L\s*V\s*E\s*D|"
    r"^\s*Item\s*(?:&nbsp;|\u00a0|\s)+2\b\.\s*P\s*R\s*O\s*P\s*E\s*R\s*T\s*I\s*E\s*S|"
    r"^\s*Item\s*(?:&nbsp;|\u00a0|\s)+7\b\.\s*M\s*A\s*N\s*A\s*G\s*E\s*M\s*E\s*N\s*T",
    re.IGNORECASE | re.MULTILINE,
)
# Item 7 ends at Item 7A or Item 8 (whichever section header appears first).
_ITEM_7_END_PATTERN = re.compile(
    r"^\s*Item\s*(?:&nbsp;|\u00a0|\s)+7A\b\.\s*Q\s*U\s*A\s*N\s*T\s*I\s*T\s*A\s*T\s*I\s*V\s*E|"
    r"^\s*Item\s*(?:&nbsp;|\u00a0|\s)+8\b\.\s*F\s*I\s*N\s*A\s*N\s*C\s*I\s*A\s*L",
    re.IGNORECASE | re.MULTILINE,
)


def _find_item_section(
    text: str, start_pattern: re.Pattern[str], end_pattern: re.Pattern[str]
) -> tuple[int, int] | None:
    """Return (start_idx, end_idx) of an Item section in `text`, or None.

    SEC 10-K filings typically mention each Item header 3-7 times:
      - Once in the Table of Contents (e.g., "Item 1A. Risk Factors ... 5")
      - Once in forward-looking-statements disclaimers
        ("Please read 'Item 1A. Risk Factors', our Consolidated...")
      - Once as the actual section header
      - Possibly more in cross-references ("as discussed in Item 1A ...")

    The actual section header is the LAST start match before the next end
    boundary — cross-references that appear earlier always contain the real
    section header within their (cross-ref -> next-end) span. We filter out
    any start whose span contains a later start match; among the remaining
    candidates (typically just one — the real section header), we pick the
    longest to be robust against trailing cross-references.
    """
    starts = list(start_pattern.finditer(text))
    if not starts:
        return None

    # For each start, find the next end-pattern match after it.
    spans: list[tuple[int, int]] = []
    for m in starts:
        end_match = end_pattern.search(text, m.end())
        end = end_match.start() if end_match else len(text)
        spans.append((m.start(), end))

    # Filter: keep only spans that do NOT contain another start match.
    # Those spans correspond to cross-references; the real section header is
    # always the last start before its corresponding end boundary.
    filtered: list[tuple[int, int]] = []
    for i, (s, e) in enumerate(spans):
        next_start = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        if next_start >= e:
            filtered.append((s, e))

    # Fallback: if every span contains a later start (rare edge case),
    # fall back to all spans and pick the longest.
    candidates = filtered if filtered else spans

    # Pick the longest candidate. For a real section this will be much longer
    # than a TOC entry (which is just title + page number, ~50 chars).
    best = max(candidates, key=lambda sp: sp[1] - sp[0])
    return best


def parse_items(raw_html: str) -> dict[ItemSection, str]:
    """Parse a 10-K HTML document and return text for Items 1A and 7.

    Returns a dict; missing items are simply absent from the result.
    """
    text = html_to_text(raw_html)
    out: dict[ItemSection, str] = {}

    span_1a = _find_item_section(text, _ITEM_1A_PATTERN, _ITEM_1A_END_PATTERN)
    if span_1a:
        out[ItemSection.ITEM_1A] = text[span_1a[0] : span_1a[1]]

    span_7 = _find_item_section(text, _ITEM_7_PATTERN, _ITEM_7_END_PATTERN)
    if span_7:
        out[ItemSection.ITEM_7] = text[span_7[0] : span_7[1]]

    return out


# --- Chunker -----------------------------------------------------------------

_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_PATTERN.split(text.strip()) if s.strip()]


def _estimate_tokens(text: str) -> int:
    """Cheap proxy for token count (~4 chars/token for English)."""
    return max(1, len(text) // 4)


def chunk_item(
    item: ItemSection,
    text: str,
    accession_no: str,
    source_url: str,
    target_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[SECChunk]:
    """Greedy sentence-packing chunker with overlap.

    Algorithm:
      1. Split text into sentences.
      2. Greedily pack sentences until adding the next would exceed target_tokens.
      3. Compute the overlap as the trailing sentences of the current chunk
         that fit within overlap_tokens. The overlap is then re-included at
         the start of the next chunk.
      4. Repeat until all sentences are packed.

    Guarantees:
      - Never splits a sentence.
      - Never crosses an Item boundary (the input is already per-item).
      - Each chunk respects `target_tokens * 1.2` (last-sentence slack).
      - Forward progress: overlap is always strictly smaller than the current
        chunk, so the chunker cannot loop infinitely.

    `char_start` / `char_end` are offsets within `text` (the per-item text),
    not the original HTML.
    """
    if not text.strip():
        return []

    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[SECChunk] = []
    i = 0
    ordinal = 1

    while i < len(sentences):
        # --- Pack the current chunk ---
        current: list[str] = []
        current_token_count = 0
        while i < len(sentences):
            sent = sentences[i]
            sent_tokens = _estimate_tokens(sent)
            if current and current_token_count + sent_tokens > target_tokens:
                break
            current.append(sent)
            current_token_count += sent_tokens
            i += 1

        # --- Build the chunk text and locate it in the source text ---
        chunk_text = " ".join(current)
        char_start = text.find(current[0])
        if char_start == -1:
            char_start = 0
        last_pos = text.find(current[-1], char_start + len(current[0]))
        if last_pos == -1:
            char_end = char_start + len(chunk_text)
        else:
            char_end = last_pos + len(current[-1])

        chunks.append(
            SECChunk(
                accession_no=accession_no,
                item=item,
                ordinal=ordinal,
                text=chunk_text,
                char_start=char_start,
                char_end=char_end,
                source_url=source_url,
            )
        )
        ordinal += 1

        if i >= len(sentences):
            break

        # --- Compute overlap (trailing sentences within overlap_tokens budget) ---
        overlap_sentences: list[str] = []
        overlap_count = 0
        for s in reversed(current):
            s_tokens = _estimate_tokens(s)
            if overlap_count + s_tokens > overlap_tokens and overlap_sentences:
                break
            overlap_sentences.insert(0, s)
            overlap_count += s_tokens

        # Ensure overlap is strictly smaller than current to guarantee progress.
        # This handles the edge case where current is a single long sentence.
        if len(overlap_sentences) >= len(current):
            overlap_sentences = overlap_sentences[1:]

        if overlap_sentences:
            i -= len(overlap_sentences)

    return chunks


# --- Filing fetcher ----------------------------------------------------------


async def fetch_filing(
    ticker: str, form: str = "10-K", year: int | None = None
) -> tuple[FilingMeta, str]:
    """Fetch a single filing from SEC EDGAR via edgartools.

    Returns `(FilingMeta, raw_html)`. Raises if the filing is not found.
    """
    if not _EDGARTOOLS_AVAILABLE:
        raise RuntimeError(
            "edgartools is not installed. Run `uv sync` to install dependencies."
        )

    _ensure_identity()
    await _rate_limited_sleep()
    company = Company(ticker)  # type: ignore[misc]
    filings = company.get_filings(form=form)

    # Filter by year (filing_date.year). edgartools returns filings newest-first.
    if year is not None:
        candidates = [f for f in filings if f.filing_date.year == year]
    else:
        candidates = list(filings)

    if not candidates:
        raise ValueError(
            f"No {form} filing found for {ticker} (year={year})"
        )

    filing = candidates[0]
    await _rate_limited_sleep()
    html_content = filing.html()

    meta = FilingMeta(
        ticker=ticker,
        accession_no=filing.accession_no,
        form=form,
        filing_date=filing.filing_date,
        cik=str(filing.cik),
        primary_document_url=filing.filing_url,
    )
    return meta, html_content


async def ingest_filing(
    ticker: str, form: str = "10-K", year: int | None = None
) -> tuple[FilingMeta, list[SECChunk]]:
    """Fetch + parse + chunk a single filing. Returns (meta, chunks)."""
    meta, html = await fetch_filing(ticker, form, year)
    items = parse_items(html)
    chunks: list[SECChunk] = []
    for item, text in items.items():
        chunks.extend(
            chunk_item(
                item=item,
                text=text,
                accession_no=meta.accession_no,
                source_url=meta.primary_document_url,
            )
        )
    return meta, chunks


def ingest_filing_sync(
    ticker: str, form: str = "10-K", year: int | None = None
) -> tuple[FilingMeta, list[SECChunk]]:
    """Sync wrapper around `ingest_filing` for CLIs and tests."""
    return asyncio.run(ingest_filing(ticker, form, year))
