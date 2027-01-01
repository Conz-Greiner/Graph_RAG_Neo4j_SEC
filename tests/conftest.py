"""Pytest configuration shared across all test modules.

Two jobs:
  1. Provide placeholder secrets so `Settings()` can be instantiated by any
     module that calls `get_settings()` (agent.py, graph.py). Tests never make
     real network calls — every LLM/Neo4j client is mocked — but the settings
     object still validates required fields, so they must exist in the env.
  2. Point tracing at a throwaway directory so test runs never pollute the
     repo's data/traces/traces.jsonl.
"""
import os
import tempfile

# Placeholder credentials — required fields for Settings validation only;
# no test path reaches a real API with them.
os.environ.setdefault("OPENAI_API_KEY", "test-key-for-settings-validation")
os.environ.setdefault("NEO4J_URI", "neo4j+s://test.databases.neo4j.io")
os.environ.setdefault("NEO4J_PASSWORD", "test-password")

# Self-contained tracing (sec_graphrag.tracing): divert events to a temp dir.
os.environ.setdefault("TRACE_DIR", tempfile.mkdtemp(prefix="graphrag-traces-"))
