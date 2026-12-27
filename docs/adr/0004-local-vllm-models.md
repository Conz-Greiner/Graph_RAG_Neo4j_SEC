ADR 0004: Local vLLM Models Instead of OpenAI API

    Status: Accepted
    Date: 2026-11-28

Context

The initial design used OpenAI's gpt-4o-mini for extraction, gpt-4o forsynthesis, and text-embedding-3-small for embeddings. This works butintroduces a hard dependency on OpenAI's API: cost per query, networklatency, rate limits, data residency concerns, and a vendor lock-in that'sunattractive for a portfolio demo targeting enterprise clients whotypically run on-prem or in their own VPC.

The target deployment environment is a GPU cluster (34-48 GPUs available)on rented infrastructure (runpod/vast.ai). Using those GPUs to serve localmodels eliminates the per-query cost and the network dependency.
Decision

We use vLLM to serve IBM Granite models locally:

    LLM: ibm-granite/granite-3.3-8b-instruct — 8B parameter instructmodel, Apache 2.0 license. Used for both extraction and synthesis.
    Embeddings: ibm-granite/granite-embedding-107m-multilingual — 107Mparameter embedding model producing 768-dim vectors.

vLLM exposes an OpenAI-compatible API at http://<host>:8000/v1. ThePython code uses the standard openai library with base_url pointed atthe vLLM server — no code changes to the agent, retrieval, or citationlogic. Only settings.py and the embedder/LLM factory functions change.
Consequences

