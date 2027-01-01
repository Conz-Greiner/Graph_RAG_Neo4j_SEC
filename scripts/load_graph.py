"""Load pre-fetched SEC 10-K chunks into Neo4j and extract the knowledge graph.

Usage:
    uv run python scripts/load_graph.py

Reads `data/chunks/*.jsonl`, and for each chunk:
  1. Computes an embedding via the configured embedding endpoint.
  2. MERGEs the chunk + embedding into Neo4j.
  3. Calls the extraction LLM constrained to the closed ontology.
  4. MERGEs the entities and triples into Neo4j with full provenance.

Idempotent: re-running MERGEs existing nodes/edges instead of duplicating.

Two model backends, switched purely by .env:

  A) Hosted OpenAI (default):
       OPENAI_API_KEY=sk-...           EMBEDDING_MODEL=text-embedding-3-small
       EMBEDDING_DIM=1536             EXTRACTION_MODEL=gpt-4o-mini

  B) Local vLLM (Granite) — zero external API calls, needs a GPU box with
     the models served by `deploy/vllm-llm.sh` + `deploy/vllm-embedder.sh`:
       OPENAI_API_KEY=vllm-dummy
       OPENAI_BASE_URL=http://localhost:8000/v1       # LLM + extraction
       EMBEDDING_BASE_URL=http://localhost:8002/v1     # embedder server
       EXTRACTION_MODEL=granite-4.2-8b                 # (or vLLM's served name)
       EMBEDDING_MODEL=granite-embedding-125m-english
       EMBEDDING_DIM=768
       EMBEDDING_MAX_CHARS=1500    # granite embedder has a 512-token window
       EVIDENCE_OVERLAP_WORDS=3    # Granite paraphrases evidence spans
     In this mode the instructor client is switched to MD_JSON mode, which
     prompts the model to emit JSON in a fenced code block — Granite does
     not reliably support OpenAI-style tool/function-calling.

Requirements:
  - .env must contain NEO4J_URI, NEO4J_PASSWORD; OPENAI_API_KEY is required
    in hosted mode and auto-fills "vllm-dummy" when OPENAI_BASE_URL is set
  - data/chunks/*.jsonl must exist (run scripts/fetch_filings.py first)

Expected runtime: ~3 min for 295 chunks on a stable connection (hosted) or
however fast your local GPU serves 295 extraction calls (an A40 does it in
roughly 10-15 min with an 8B model at 65% memory share).
Expected cost: ~$1-2 in OpenAI API usage, or $0 in local mode.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sec_graphrag import tracing
from sec_graphrag.graph import Neo4jGraph  # noqa: E402
from sec_graphrag.models import SECChunk  # noqa: E402
from sec_graphrag.ontology import OntologyViolationError  # noqa: E402


async def _make_embedder() -> object:
    """Build an async embedder against the configured endpoint.

    Honors EMBEDDING_BASE_URL (the embedder runs as its own vLLM server in
    local mode, port 8002) and EMBEDDING_MAX_CHARS — granite-embedding-
    125m-english only has a 512-token context window, so inputs are
    truncated to 1500 chars in local mode.
    """
    from openai import AsyncOpenAI

    from sec_graphrag.settings import get_settings

    s = get_settings()
    kwargs: dict = {"api_key": s.openai_api_key}
    emb_base = s.embedding_base_url or s.openai_base_url
    if emb_base:
        kwargs["base_url"] = emb_base
    client = AsyncOpenAI(**kwargs)

    max_chars = s.embedding_max_chars

    async def embed(text: str) -> list[float]:
        input_text = text[:max_chars] if max_chars > 0 else text
        resp = await client.embeddings.create(
            model=s.embedding_model,
            input=input_text,
        )
        return list(resp.data[0].embedding)

    class _Embedder:
        async def embed(self, text: str) -> list[float]:
            return await embed(text)

    return _Embedder()


async def _make_llm_client() -> object:
    """Build an instructor-wrapped async client for structured extraction.

    Local vLLM mode: Granite models don't reliably support OpenAI-style
    function calling, so the client is created with instructor's MD_JSON
    mode — the model is prompted to emit the schema as JSON in a fenced
    code block, which `instructor` parses deterministically.
    """
    import instructor
    from openai import AsyncOpenAI

    from sec_graphrag.settings import get_settings

    s = get_settings()
    kwargs: dict = {"api_key": s.openai_api_key}
    if s.openai_base_url:
        kwargs["base_url"] = s.openai_base_url
    raw = AsyncOpenAI(**kwargs)
    if s.openai_base_url:
        return instructor.from_openai(raw, mode=instructor.Mode.MD_JSON)
    return instructor.from_openai(raw)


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
    print(f"[load] Tracing events -> {tracing.trace_file()}")

    run_id = tracing.new_run_id()
    tracing.record(
        "ingest.start", run_id,
        files=len(jsonl_files), chunks=total_chunks,
    )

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
                t0 = time.monotonic()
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
                        tracing.record(
                            "ingest.chunk", run_id,
                            status="violation",
                            ms=int((time.monotonic() - t0) * 1000),
                            chunk_id=chunk.chunk_id, filing=jsonl_path.name,
                            violations=len(e.violations),
                        )
                        continue

                    # 3. Load entities + triples with provenance
                    await graph.load_extraction(result, chunk)
                    loaded_entities += len(result.entities)
                    loaded_triples += len(result.triples)
                    loaded_chunks += 1
                    tracing.record(
                        "ingest.chunk", run_id,
                        status="ok",
                        ms=int((time.monotonic() - t0) * 1000),
                        chunk_id=chunk.chunk_id, filing=jsonl_path.name,
                        entities=len(result.entities), triples=len(result.triples),
                    )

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
                    tracing.record(
                        "ingest.chunk", run_id,
                        status="error",
                        ms=int((time.monotonic() - t0) * 1000),
                        chunk_id=chunk.chunk_id, filing=jsonl_path.name,
                        error=str(e),
                    )
                    continue
    finally:
        await graph.close()

    elapsed = time.monotonic() - start
    tracing.record(
        "ingest.end", run_id,
        status="ok" if loaded_chunks > 0 else "error",
        ms=int(elapsed * 1000),
        chunks=loaded_chunks, entities=loaded_entities, triples=loaded_triples,
        violations=skipped_violations, errors=errors,
    )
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
