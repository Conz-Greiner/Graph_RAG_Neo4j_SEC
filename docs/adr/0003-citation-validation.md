# ADR 0003: Deterministic Citation Validation Instead of LLM-as-Judge

- **Status**: Accepted
- **Date**: 2026-11-28
- **Decision makers**: Project author

## Context

A grounded RAG answer should cite its sources. The standard pattern is to give the LLM numbered context chunks (`[1] chunk text`, `[2] chunk text`, ...) and ask it to cite every claim with `[n]` markers. The question is: **how do we verify the citations are correct?**

Two approaches are common:

1. **LLM-as-judge**: ask a second LLM "does this answer correctly cite its sources?" The judge returns a faithfulness score (0.0-1.0). This is what RAGAS's `faithfulness` metric does.
2. **Deterministic validation**: parse the `[n]` markers out of the answer with a regex, and check each one against the set of chunk_ids actually retrieved in the session.

LLM-as-judge is more flexible — it can detect semantic mismatches ("the answer says Apple's R&D grew [1] but chunk [1] actually says R&D declined"). But it is also non-deterministic, slow, expensive (another LLM call per answer), and itself subject to hallucination.

## Decision

We use **deterministic citation validation** as the agent's hard gate before returning an answer. The `validate_citations` function:

1. Extracts all `[n]` markers from the draft answer via regex `r"\[(\d+)\]"`.
2. For each `n`, checks that `n` is in `citation_map` (the mapping from citation number to chunk_id that the agent was given as context).
3. If `n` is in `citation_map`, checks that the mapped `chunk_id` is in `retrieved_chunk_ids` (the set of chunks actually retrieved in this session — not a chunk from a previous turn or a fabricated ID).

If all citations pass, the answer is released. If any fail, the agent retries generation (up to `MAX_ITERATIONS=2`) with a stricter prompt. After retries are exhausted, the agent returns a refusal: "I could not produce a fully-cited answer from the retrieved filings."

LLM-as-judge (RAGAS `faithfulness`) is still used **offline** in the evaluation notebook to measure answer quality across the golden query set — but it is never in the request path.

## Consequences

**Positive**:
- **Determinism**: the same answer always validates the same way. No flaky test failures because the judge LLM was in a different mood.
- **Speed**: regex + set membership is sub-millisecond. LLM-as-judge adds 1-3 seconds per answer.
- **Cost**: zero marginal cost per validation. LLM-as-judge doubles the LLM spend per query.
- **Auditability**: a failed validation produces a structured list of which `[n]` markers were invalid and why — useful for debugging and for the UI to show the user.
- **Refusal contract**: when the agent can't produce a cited answer, it returns a deterministic refusal message rather than a hallucinated answer with fake citations. This is the right behavior for financial applications.

**Negative**:
- **Cannot detect semantic mismatches**: if the answer says "Apple's R&D grew [1]" but chunk [1] actually says "Apple's R&D declined", deterministic validation passes (the citation exists and points to a retrieved chunk) even though the claim is wrong. This is a real limitation.
- **Mitigation**: the generation prompt explicitly instructs the LLM to cite verbatim claims, and the offline RAGAS `faithfulness` metric catches semantic mismatches at evaluation time. In production, an NLI-based verifier would be added (see the "missing parts" analysis), but for the portfolio demo the deterministic gate plus offline RAGAS is sufficient.

**Trade-off accepted**: Catch the easy failures deterministically (fabricated citations, wrong chunk_ids, missing context) at zero cost; catch the hard failures (semantic mismatches) offline via RAGAS. Do not put a second LLM in the request path.
