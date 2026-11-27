"""Langfuse observability setup.

Langfuse v5 SDK provides a `@observe()` decorator that emits spans to the
Langfuse Cloud (or self-hosted Langfuse). When `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` are empty (e.g. during local dev or unit tests),
telemetry is a no-op: the decorator still runs the wrapped function but
emits nothing.

Usage pattern in the rest of the codebase:

    from sec_graphrag.telemetry import observe, get_langfuse

    @observe(name="graph.extract")
    async def extract_from_chunk(chunk, llm):
        ...

If Langfuse is configured, every call to `extract_from_chunk` appears as a
span in the Langfuse UI with the name `graph.extract`, nested under the
trace of the calling function.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from langfuse import Langfuse, observe

# Re-export `observe` so callers import from one place.
__all__ = ["observe", "get_langfuse", "is_telemetry_enabled", "flush"]


@lru_cache(maxsize=1)
def _get_langfuse_client() -> Langfuse | None:
    """Return the process-wide Langfuse client, or None if disabled.

    Reads configuration from `sec_graphrag.settings.get_settings()`. If
    either `LANGFUSE_PUBLIC_KEY` or `LANGFUSE_SECRET_KEY` is empty, we
    return None and telemetry becomes a no-op.
    """
    try:
        from sec_graphrag.settings import get_settings

        s = get_settings()
    except Exception:  # noqa: BLE001
        # Settings not configured (env vars missing); telemetry disabled
        return None

    if not s.langfuse_public_key or not s.langfuse_secret_key:
        return None

    try:
        return Langfuse(
            public_key=s.langfuse_public_key,
            secret_key=s.langfuse_secret_key,
            host=s.langfuse_host,
        )
    except Exception:  # noqa: BLE001
        # Misconfigured keys or network issue at startup; degrade gracefully
        return None


def get_langfuse() -> Langfuse | None:
    """Public accessor for the Langfuse client (None if disabled)."""
    return _get_langfuse_client()


def is_telemetry_enabled() -> bool:
    """Return True if Langfuse is configured and emitting spans."""
    return _get_langfuse_client() is not None


def flush() -> None:
    """Flush any pending spans to Langfuse. Call at process exit."""
    client = _get_langfuse_client()
    if client is not None:
        try:
            client.flush()
        except Exception:  # noqa: BLE001
            pass
