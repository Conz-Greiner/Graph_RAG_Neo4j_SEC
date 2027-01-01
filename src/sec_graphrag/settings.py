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

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed environment configuration.

    Empty defaults for optional integrations allow the system to run without
    them (useful for local dev and tests); Neo4j credentials are required for
    any real work, and LLM credentials depend on the endpoint:

      - Hosted OpenAI mode: OPENAI_API_KEY is required, OPENAI_BASE_URL empty.
      - Local vLLM mode:    OPENAI_BASE_URL points at the vLLM server and
                            OPENAI_API_KEY can be any non-empty placeholder
                            ("vllm-dummy"), because vLLM ignores auth by default.

    The OpenAI SDK refuses to build a client with an empty key string even
    when the endpoint ignores auth (local vLLM), so the field must never be
    empty: in local mode (OPENAI_BASE_URL set) a missing key auto-fills to
    "vllm-dummy"; in hosted mode an empty key fails validation with an
    actionable message instead of a bare "Field required".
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
        default="",
        description="OpenAI API key; any placeholder ('vllm-dummy') when using local vLLM. Auto-filled in local mode.",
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
    extraction_max_tokens: int = Field(
        default=4096,
        description=(
            "Output token cap for extraction calls. When unspecified, vLLM "
            "applies the model repo's default generation limit, which can "
            "truncate a long entity/triple JSON mid-stream ('The output is "
            "incomplete due to a max_tokens length limit') and lose the chunk. "
            "4096 comfortably fits the largest extraction output for ~2k-token "
            "chunks within the 16k context."
        ),
    )

    # --- Neo4j Aura ---
    neo4j_uri: str = Field(
        ...,
        description="Neo4j Aura connection URI, e.g. neo4j+s://<uuid>.databases.neo4j.io",
    )
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(...)

    @model_validator(mode="after")
    def _resolve_openai_api_key(self) -> "Settings":
        """Guarantee a non-empty API key with a mode-aware default.

        Local vLLM servers ignore auth entirely, but the OpenAI SDK still
        requires a non-empty key string. Rather than failing with a cryptic
        "Field required" (which cost a debugging session when .env simply
        omitted the line in local mode), fill in the conventional
        placeholder when OPENAI_BASE_URL points at a local server. Hosted
        mode still fails fast, just with an actionable message.
        """
        if self.openai_api_key:
            return self
        if self.openai_base_url:
            object.__setattr__(self, "openai_api_key", "vllm-dummy")
            return self
        raise ValueError(
            "OPENAI_API_KEY is required in hosted mode (api.openai.com). "
            "Local vLLM mode needs no real key: set OPENAI_BASE_URL "
            "(e.g. http://localhost:8000/v1) and a placeholder key is "
            "auto-filled."
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached `Settings` instance."""
    return Settings()
