"""Wipe the demo graph (and optionally the vector index) from Neo4j.

Usage:
    uv run python scripts/clean_neo4j.py           # delete nodes + relationships
    uv run python scripts/clean_neo4j.py --index    # also DROP the vector index

Why this exists:
  - Re-running `load_graph.py` is idempotent (MERGE semantics), so a normal
    re-load never duplicates. But switching EMBEDDING MODEL is NOT safe to
    MERGE over: the vector index is dimension-locked (1536 for
    text-embedding-3-small, 768 for granite-embedding). Loading 768-dim
    vectors against a 1536-dim index fails — and mixing two embedders'
    vectors in one index silently corrupts similarity scores.
  - For a clean demo reset (e.g. before a client meeting), the fast path is:
        clean  ->  load  ->  demo
    which takes ~3 min hosted, or ~10-15 min on a local A40.

Safety:
  - Requires --yes (or interactive confirmation) — the wipe is irreversible.
  - Only touches `Chunk` and `Entity` nodes + their relationships; other
    data in the same database is left alone.

Requirements: .env with NEO4J_URI, NEO4J_PASSWORD.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


async def main() -> int:
    parser = argparse.ArgumentParser(description="Wipe the demo graph from Neo4j")
    parser.add_argument(
        "--index",
        action="store_true",
        help="Also DROP the chunk_embeddings vector index (required before "
        "reloading with a different embedding model / dimension)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive confirmation",
    )
    args = parser.parse_args()

    if not args.yes:
        answer = input(
            "This will DELETE all Chunk/Entity nodes and relationships "
            f"{'and the vector index ' if args.index else ''}"
            "from your Neo4j database. Continue? [y/N] "
        )
        if answer.strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 0

    from neo4j import AsyncGraphDatabase

    from sec_graphrag.settings import get_settings

    s = get_settings()
    driver = AsyncGraphDatabase.driver(
        s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password)
    )

    statements = [
        "MATCH (n) WHERE n:Chunk OR n:Entity DETACH DELETE n",
    ]
    if args.index:
        statements.append("DROP INDEX chunk_embeddings IF EXISTS")

    try:
        async with driver.session() as session:
            for cypher in statements:
                result = await session.run(cypher)
                summary = await result.consume()
                print(f"[clean] {cypher}")
                print(
                    f"        nodes deleted: {summary.counters.nodes_deleted}, "
                    f"relationships deleted: {summary.counters.relationships_deleted}"
                )
    finally:
        await driver.close()

    print("\n[clean] Done. Re-load with: uv run python scripts/load_graph.py")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
