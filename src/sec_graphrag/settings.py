"""Application settings loaded from environment via pydantic-settings.

All secrets live in `.env` (gitignored). The cached `get_settings()` accessor
is the only entry point the rest of the codebase should use.

Model-agnostic endpoints: every LLM/embedding call goes through the
OpenAI-compatible SDK. Leaving `OPENAI_BASE_URL` empty uses the hosted OpenAI
API; pointing it at a local vLLM server (e.g. `http://localhost:8000/v1`)
switches the whole pipeline to local Granite models — see
`deploy/README.md` and `docs/adr/0004-local-vllm-models.md`.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed environment configuration.

    Empty defaults for Langfuse keys allow the system to run without
    observability (useful for local dev and tests); Neo4j credentials are
    required for any real work, and LLM credentials depend on the endpoint:

      - Hosted OpenAI mode: OPENAI_API_KEY is required, OPENAI_BASE_URL empty.
      - Local vLLM mode:    OPENAI_BASE_URL points at the vLLM server and
                            OPENAI_API_KEY can be any non-empty placeholder
                            ("vllm-dummy"), because vLLM ignores auth by default.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- SEC EDGAR identity (required by SEC fair-access policy) ---
    # Format: "Your Name your.email@example.com" — SEC does NOT validate the email,
    # but they require identification in the User-Agent string.
    # edgartools reads EDGAR_IDENTITY from env; we surface it here for visibility.
    edgar_identity: str = Field(
        default="Demo User demo@example.com",
        description="SEC requires a User-Agent identifying you; format: 'Name email@example.com'",
    )

    # --- LLM endpoints (OpenAI-compatible) ---
    openai_api_key: str = Field(
        ...,
        description="OpenAI API key, or any placeholder ('vllm-dummy') when using local vLLM",
    )
    openai_base_url: str = Field(
        default="",
        description=(
            "If non-empty (e.g. http://localhost:8000/v1), all OpenAI-SDK chat "
            "calls are routed to this OpenAI-compatible endpoint instead of "
            "api.openai.com. Set this to your vLLM LLM server to run fully local."
        ),
    )
    embedding_base_url: str = Field(
        default="",
        description=(
            "Endpoint for embeddings. Empty = same endpoint as OPENAI_BASE_URL "
            "(api.openai.com in the default hosted setup). In local vLLM mode "
            "the embedder runs as its own server — set e.g. "
            "http://localhost:8002/v1 (see deploy/vllm-embedder.sh)."
        ),
    )
    extraction_model: str = Field(
        default="gpt-4o-mini",
        description="Chat model used for closed-ontology entity/triple extraction (graph loading)",
    )
    synthesis_model: str = Field(
        default="gpt-4o",
        description="Chat model used for answer synthesis in the agent pipeline",
    )

    # --- Embeddings ---
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Embedding model name as served by the endpoint",
    )
    embedding_dim: int = Field(
        default=1536,
        description=(
            "Dimensionality of EMBEDDING_MODEL. Must match the Neo4j vector index: "
            "1536 for text-embedding-3-small, 768 for granite-embedding-125m-english"
        ),
    )
    embedding_max_chars: int = Field(
        default=0,
        description=(
            "Truncate embedding inputs to this many characters (0 = no truncation). "
            "granite-embedding-125m-english has a 512-token window, so set 1500 "
            "when using the local vLLM embedder"
        ),
    )

    # --- Extraction evidence validation ---
    evidence_overlap_words: int = Field(
        default=0,
        description=(
            "0 = strict mode: the LLM's evidence_span must appear verbatim in the "
            "chunk (recommended for OpenAI models). When > 0, a triple is accepted "
            "if at least this many evidence words appear in the chunk text — use "
            "3 for Granite, which paraphrases evidence spans"
        ),
    )

    # --- Neo4j Aura ---
    neo4j_uri: str = Field(
        ...,
        description="Neo4j Aura connection URI, e.g. neo4j+s://<uuid>.databases.neo4j.io",
    )
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(...)

    # --- Langfuse Cloud (optional; empty disables tracing) ---
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached `Settings` instance."""
    return Settings()
