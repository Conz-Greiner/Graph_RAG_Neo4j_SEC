"""Application settings loaded from environment via pydantic-settings.

All secrets live in `.env` (gitignored). The cached `get_settings()` accessor
is the only entry point the rest of the codebase should use.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed environment configuration.

    Empty defaults for Langfuse keys allow the system to run without
    observability (useful for local dev and tests); OpenAI and Neo4j
    credentials are required for any real work.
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

    # --- OpenAI ---
    openai_api_key: str = Field(..., description="OpenAI API key for LLM + embeddings")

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
