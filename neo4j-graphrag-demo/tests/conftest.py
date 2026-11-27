"""Pytest configuration shared across all test modules."""
import logging

# Langfuse emits a WARNING when its client is initialized without keys.
# In the test environment we have no .env, so the client is always no-op;
# suppress the warning to keep test output clean.
logging.getLogger("langfuse").setLevel(logging.ERROR)
