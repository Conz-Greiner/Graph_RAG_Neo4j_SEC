# ADR 0002: Neo4j Native Vector Index Instead of a Separate Vector Store

- **Status**: Accepted
- **Date**: 2026-11-28
- **Decision makers**: Project author

## Context

A hybrid GraphRAG system needs two retrieval mechanisms:

1. **Vector search** — embed the query, find the most similar chunks by cosine similarity. Best for Hop-0 factual queries ("What was Apple's R&D expense in FY2023?").
2. **Graph traversal** — start at a node, follow edges, return connected chunks. Best for Hop-1+ relational queries ("Who are NVIDIA's named competitors?").

The conventional architecture uses two databases: Neo4j for the graph, and a dedicated vector store (Qdrant, Weaviate, pgvector, Pinecone) for embeddings. Each chunk is stored twice: once in Neo4j (as a `Chunk` node with text and metadata), and once in the vector store (as an embedding vector with the same metadata). The retrieval layer queries both and fuses the results.

This works, but it adds operational complexity: two databases to deploy, two schemas to keep in sync, two clients to configure, two places for data to drift out of consistency when a chunk is updated.

## Decision

We use **Neo4j 5.11+'s native vector index** as the single database for both graph and vectors. Each `Chunk` node carries an `embedding` property (a 1536-dimensional float list) alongside its `text`, `accession_no`, `item`, and `source_url` properties. A vector index on `Chunk.embedding` enables `db.index.vector.queryNodes('chunk_embeddings', k, $embedding)` for cosine similarity search. Graph traversals use standard Cypher on the same nodes.

This eliminates the separate vector store entirely. One database, one driver, one schema, one source of truth per chunk.

## Consequences

**Positive**:
- **Operational simplicity**: one database to provision, back up, and monitor. For a portfolio demo on rented infrastructure (runpod/vast.ai with no Docker Compose), this is the difference between a 5-minute setup and a 30-minute setup.
- **Schema consistency**: a chunk's text and embedding can never drift apart because they live on the same node. Updates are atomic.
- **Hybrid queries in one Cypher statement**: you can traverse the graph AND do vector similarity in a single query (`MATCH (c:Company)-[:EXPOSED_TO_RISK]->(rf) ... CALL db.index.vector.queryNodes(...)`). With two databases this requires fusing results in application code.
- **Cost**: Neo4j Aura Free tier (200k nodes) covers the entire demo corpus with room to spare.

**Negative**:
- **Vector search performance**: Neo4j's vector index is newer and less optimized than Qdrant's HNSW implementation. At 10M+ vectors, Qdrant would win meaningfully on latency. At our scale (hundreds to low thousands of chunks), the difference is negligible (~10ms vs ~3ms).
- **Vector index limits**: Neo4j Community Edition historically limited vector indexes; Aura Free supports them but with size caps. For a portfolio demo this is fine; for a production corpus of 100k+ chunks, revisit.
- **Vendor coupling**: choosing Neo4j for both graph and vectors increases migration cost if we later want to swap the vector store. We accept this because the demo's whole point is to showcase Neo4j.

**Trade-off accepted**: Operational simplicity and single-database consistency over raw vector-search performance. For a portfolio demo targeting hundreds of chunks, this is clearly the right call. For a production system with millions of vectors, revisit and likely split.
