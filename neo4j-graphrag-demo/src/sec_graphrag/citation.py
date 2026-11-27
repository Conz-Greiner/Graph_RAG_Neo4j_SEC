"""Citation extraction and validation.

The agent's final answer must cite every claim with `[n]` references that
map to chunks actually retrieved in the session. This module enforces that
contract deterministically — no LLM-as-judge, no fuzzy matching.

A citation `[n]` is valid iff:
  1. `n` appears in `citation_map` (i.e. the agent was given context chunk #n).
  2. The `chunk_id` associated with `n` is in `retrieved_chunk_ids`
     (i.e. that chunk was actually retrieved, not fabricated by the LLM).

This catches two failure modes:
  - The agent invents a citation number that doesn't exist (e.g. `[9]` when
    only chunks 1-3 were retrieved).
  - The agent cites a chunk_id that wasn't retrieved in this session
    (e.g. references a chunk from a previous turn).
"""
from __future__ import annotations

import re

# Matches `[1]`, `[12]`, etc. — numeric citations in square brackets.
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def extract_citations(text: str) -> list[int]:
    """Return the sorted unique citation numbers used in `text`.

    Example: "Apple's R&D grew [1] while services hit $85B [1][3]." -> [1, 3]
    """
    numbers = {int(m.group(1)) for m in _CITATION_PATTERN.finditer(text)}
    return sorted(numbers)


def validate_citations(
    answer: str,
    retrieved_chunk_ids: set[str],
    citation_map: dict[int, str],
) -> tuple[bool, list[dict]]:
    """Validate that every `[n]` citation in `answer` refers to a retrieved chunk.

    Args:
        answer: The agent's draft answer text containing `[n]` markers.
        retrieved_chunk_ids: The set of chunk_ids actually retrieved in this
            session. A citation is invalid if its mapped chunk_id is not here.
        citation_map: Mapping `{n: chunk_id}` from citation number to the
            chunk_id the agent was given as context. E.g. `{1: "abc-123",
            2: "def-456", 3: "ghi-789"}`.

    Returns:
        (passed, citation_entries) where:
          - passed: True iff every citation in `answer` is valid.
          - citation_entries: List of `{n, chunk_id, source_url?, valid}` dicts
            for every citation used in the answer, in citation-number order.
            `source_url` is None if the citation is invalid; callers can fill
            it in from the chunk store when valid.
    """
    used = extract_citations(answer)
    entries: list[dict] = []
    all_valid = True

    for n in used:
        if n not in citation_map:
            entries.append({"n": n, "chunk_id": None, "source_url": None, "valid": False})
            all_valid = False
            continue

        chunk_id = citation_map[n]
        valid = chunk_id in retrieved_chunk_ids
        if not valid:
            all_valid = False
        entries.append(
            {
                "n": n,
                "chunk_id": chunk_id,
                "source_url": None,  # caller fills from chunk store
                "valid": valid,
            }
        )

    return all_valid, entries
