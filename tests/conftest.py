"""Pytest configuration shared across all test modules.

Two jobs:
  1. Silence the Langfuse no-key warning (the client is always no-op in tests).
  2. Provide placeholder secrets so `Settings()` can be instantiated by any
     module that calls `get_settings()` (agent.py, graph.py). Tests never make
     real network calls — every LLM/Neo4j client is mocked — but the settings
     object still validates required fields, so they must exist in the env.
"""
import logging
import os

# Langfuse emits a WARNING when its client is initialized without keys.
# In the test environment we have no .env, so the client is always no-op;
# suppress the warning to keep test output clean.
logging.getLogger("langfuse").setLevel(logging.ERROR)

# Placeholder credentials — required fields for Settings validation only;
# no test path reaches a real API with them.
os.environ.setdefault("OPENAI_API_KEY", "test-key-for-settings-validation")
os.environ.setdefault("NEO4J_URI", "neo4j+s://test.databases.neo4j.io")
os.environ.setdefault("NEO4J_PASSWORD", "test-password")
