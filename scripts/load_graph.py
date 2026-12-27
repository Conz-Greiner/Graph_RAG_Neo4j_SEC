"""Load pre-fetched SEC 10-K chunks into Neo4j and extract the knowledge graph.

Usage:
    uv run python scripts/load_graph.py

Reads `data/chunks/*.jsonl`, and for each chunk:
  1. Computes an embedding via OpenAI text-embedding-3-small.
  2. MERGEs the chunk + embedding into Neo4j.
  3. Calls the extraction LLM (gpt-4o-mini) constrained to the closed ontology.
  4. MERGEs the entities and triples into Neo4j with full provenance.

Idempotent: re-running MERGEs existing nodes/edges instead of duplicating.

Requirements:
  - .env must contain OPENAI_API_KEY, NEO4J_URI, NEO4J_PASSWORD
  - data/chunks/*.jsonl must exist (run scripts/fetch_filings.py first)

Expected runtime: ~3 min for 295 chunks on a stable connection.
Expected cost: ~$1-2 in OpenAI API usage (mostly gpt-4o-mini for extraction).
"""
from __future__ import annotations

from dotenv import load_dotenv
load_dotenv(override=True)
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sec_graphrag.graph import Neo4jGraph  # noqa: E402
from sec_graphrag.models import SECChunk  # noqa: E402
from sec_graphrag.ontology import OntologyViolationError  # noqa: E402
from sec_graphrag.telemetry import flush as flush_telemetry  # noqa: E402
from openai import AsyncOpenAI
from sec_graphrag.settings import get_settings
import instructor
from openai import AsyncOpenAI
from sec_graphrag.settings import get_settings


async def _make_embedder() -> object:
    """Build an async embedder pointing at vLLM. Auto-discovers the model name."""


    s = get_settings()
    client = AsyncOpenAI(
        base_url=s.embedder_api_base_url,
        api_key=s.embedder_api_key,
    )

    # Auto-discover the served model name from vLLM — ignores .env model name
    try:
        models = await client.models.list()
        discovered_model = models.data[0].id if models.data else s.embedder_model
        print(f"[embedder] Discovered model from vLLM: {discovered_model}")
    except Exception as e:
        discovered_model = s.embedder_model
        print(f"[embedder] Could not auto-discover model ({e}), using .env: {discovered_model}")

    async def embed(text: str) -> list[float]:
        truncated = text[:1500]
        resp = await client.embeddings.create(
            model=discovered_model,
            input=truncated,
        )
        return list(resp.data[0].embedding)

    class _Embedder:
        async def embed(self, text: str) -> list[float]:
            return await embed(text)

    return _Embedder()


async def _make_llm_client() -> object:
    """Build an instructor-wrapped async OpenAI client. Auto-discovers the model name."""


    s = get_settings()
    raw = AsyncOpenAI(
        base_url=s.llm_api_base_url,
        api_key=s.llm_api_key,
    )

    # Auto-discover the served model name from vLLM — ignores .env model name
    try:
        models = await raw.models.list()
        discovered_model = models.data[0].id if models.data else s.llm_model
        print(f"[llm] Discovered model from vLLM: {discovered_model}")
    except Exception as e:
        discovered_model = s.llm_model
        print(f"[llm] Could not auto-discover model ({e}), using .env: {discovered_model}")

    client = instructor.from_openai(raw, mode=instructor.Mode.MD_JSON)
    # Store the discovered model name on the client so graph.py and agent.py can use it
    client.discovered_model = discovered_model
    return client

async def main() -> int:
    chunks_dir = ROOT / "data" / "chunks"
    if not chunks_dir.exists():
        print(f"[error] {chunks_dir} does not exist. Run fetch_filings.py first.", file=sys.stderr)
        return 1

    jsonl_files = sorted(chunks_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"[error] No .jsonl files in {chunks_dir}", file=sys.stderr)
        return 1

    total_chunks = 0
    for f in jsonl_files:
        total_chunks += sum(1 for _ in f.open(encoding="utf-8"))
    print(f"[load] Found {total_chunks} chunks across {len(jsonl_files)} filings")

    embedder = await _make_embedder()
    llm_client = await _make_llm_client()

    graph = Neo4jGraph()
    await graph.ensure_schema()
    print("[load] Schema ensured (constraints + vector index)")

    start = time.monotonic()
    loaded_chunks = 0
    loaded_entities = 0
    loaded_triples = 0
    skipped_violations = 0
    errors = 0

    try:
        for jsonl_path in jsonl_files:
            print(f"\n[load] {jsonl_path.name}")
            with jsonl_path.open(encoding="utf-8") as f:
                chunks = [SECChunk.model_validate_json(line) for line in f if line.strip()]

            for i, chunk in enumerate(chunks, start=1):
                try:
                    # 1. Embed + load chunk
                    emb = await embedder.embed(chunk.text)
                    await graph.load_chunk(chunk, emb)

                    # 2. Extract entities + triples via LLM
                    try:
                        result = await graph.extract_from_chunk(chunk, llm_client)
                    except OntologyViolationError as e:
                        print(
                            f"  [violation] chunk {chunk.chunk_id}: "
                            f"{len(e.violations)} violations, skipping triples"
                        )
                        skipped_violations += 1
                        continue

                    # 3. Load entities + triples with provenance
                    await graph.load_extraction(result, chunk)
                    loaded_entities += len(result.entities)
                    loaded_triples += len(result.triples)
                    loaded_chunks += 1

                    if i % 10 == 0 or i == len(chunks):
                        elapsed = time.monotonic() - start
                        print(
                            f"  [{i}/{len(chunks)}] chunks loaded this filing; "
                            f"totals so far: {loaded_chunks} chunks, "
                            f"{loaded_entities} entities, {loaded_triples} triples "
                            f"({elapsed:.1f}s elapsed)"
                        )

                except Exception as e:  # noqa: BLE001
                    errors += 1
                    print(f"  [error] chunk {chunk.chunk_id}: {e}", file=sys.stderr)
                    continue
    finally:
        await graph.close()
        flush_telemetry()

    elapsed = time.monotonic() - start
    print("\n=== Load Summary ===")
    print(f"  Chunks loaded:        {loaded_chunks}")
    print(f"  Entities extracted:   {loaded_entities}")
    print(f"  Triples extracted:    {loaded_triples}")
    print(f"  Ontology violations:  {skipped_violations} (chunks skipped)")
    print(f"  Errors:               {errors}")
    print(f"  Elapsed:              {elapsed:.1f}s")
    print(f"  Rate:                 {loaded_chunks / max(elapsed, 1):.1f} chunks/sec")
    return 0 if loaded_chunks > 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
