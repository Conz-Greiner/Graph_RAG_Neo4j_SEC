"""Application settings loaded from environment via pydantic-settings.

Supports BOTH OpenAI API and local vLLM (OpenAI-compatible) endpoints.
The same codebase runs against either — just change the env vars.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed environment configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- SEC EDGAR identity ---
    edgar_identity: str = Field(
        default="Demo User demo@example.com",
        description="SEC fair-access User-Agent; format: 'Name email@example.com'",
    )

    # --- LLM serving (OpenAI-compatible: works with OpenAI API OR vLLM) ---
    llm_api_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI-compatible base URL. For vLLM: http://localhost:8000/v1",
    )
    llm_api_key: str = Field(
        default="dummy",
        description="API key. For vLLM: any non-empty string (e.g. 'vllm-dummy').",
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="Extraction model. For vLLM: ibm-granite/granite-3.3-8b-instruct",
    )
    llm_model_synthesis: str = Field(
        default="gpt-4o",
        description="Synthesis model (can be same as llm_model). For vLLM: ibm-granite/granite-3.3-8b-instruct",
    )

    # --- Embeddings (OpenAI-compatible) ---
    embedder_api_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Embedding API base URL. Often same as llm_api_base_url.",
    )
    embedder_api_key: str = Field(
        default="dummy",
        description="Embedding API key. For vLLM: any non-empty string.",
    )
    embedder_model: str = Field(
        default="text-embedding-3-small",
        description="Embedding model. For vLLM: ibm-granite/granite-embedding-107m-multilingual",
    )
    embedder_dimensions: int = Field(
        default=1536,
        description="Embedding vector dimensions. text-embedding-3-small=1536, granite-embedding-107m=768",
    )

    # --- Neo4j Aura ---
    neo4j_uri: str = Field(
        ...,
        description="Neo4j Aura connection URI, e.g. neo4j+s://<uuid>.databases.neo4j.io",
    )
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(...)

    # --- Langfuse Cloud (optional) ---
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    # --- Legacy OpenAI key (only for backward compat; prefer llm_api_key) ---
    openai_api_key: str = Field(default="")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached Settings instance."""
    return Settings()