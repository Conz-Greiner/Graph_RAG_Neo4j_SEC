# ADR 0001: Closed Ontology for Knowledge Graph Extraction

- **Status**: Accepted
- **Date**: 2026-11-28
- **Decision makers**: Project author

## Context

SEC 10-K filings contain thousands of candidate entities and relationships — companies, executives, suppliers, customers, products, risk factors, geographies, financial metrics, and many more. An unconstrained extraction LLM asked to "extract entities and relationships from this chunk" will happily produce a graph with hundreds of ad-hoc node and edge types: `Apple -- MANUFACTURES_IN --> Taiwan`, `Tim Cook -- LEADS --> Apple`, `iPhone -- COMPETING_WITH --> Galaxy S23`. Each of these is plausible English but incompatible with each other, unqueryable in aggregate, and impossible to validate.

For a financial application where every answer must be auditable and every edge must be traceable to a source filing, an open ontology is a liability. The graph becomes a swamp of inconsistent edges, and the retrieval layer cannot write predictable Cypher queries because it doesn't know which relation types exist.

## Decision

We adopt a **closed ontology**: a finite, hand-curated vocabulary of 11 node types and 10 relation types, with only 11 valid `(head_type, relation, tail_type)` combinations. The extraction LLM is told this vocabulary verbatim in its system prompt, and every extracted triple is validated deterministically against `ALLOWED_TRIPLES` before it is loaded into Neo4j. Triples that don't fit raise `OntologyViolationError` and are skipped.

The ontology is small enough to reason about (one screen), large enough to cover the graph-worthy content in Items 1A and 7 of a 10-K, and strict enough that the retrieval layer's Cypher templates can be written against a known schema.

## Consequences

**Positive**:
- The graph database contains only sanctioned edge types. `MATCH (c:Company)-[r]->(e)` returns edges from a known set of 10 relation types, never a surprise.
- Retrieval Cypher templates can be written once and trusted. `GET_COMPETITORS_CYPHER` will never need to handle a `MANUFACTURES_IN` edge invented by the LLM.
- Hallucinated relationships are caught at load time, not discovered weeks later in a demo.
- The ontology is a form of domain modeling: choosing the 11 triples forced us to decide what matters in a 10-K (e.g., we included `OPERATES_IN` for geography risk but excluded `INVESTS_IN` because investment relationships in 10-Ks are too noisy).

**Negative**:
- The ontology is rigid. Adding a new relation type (e.g., `PARTNERS_WITH`) requires updating `NodeType`, `RelationType`, `ALLOWED_TRIPLES`, the extraction prompt, the Cypher templates, and the UI node-color map. This is intentional — it forces deliberate schema evolution.
- Some real relationships in 10-Ks don't fit. "Apple depends on TSMC for advanced process node manufacturing" maps to `COMPANY -- SUPPLIED_BY --> SUPPLIER` but loses the "advanced process node" specificity. We accept this; the `evidence_span` on the edge preserves the verbatim source text for full fidelity.

**Trade-off accepted**: Precision over recall. We'd rather miss a relationship than load a hallucinated one. For a financial demo, this is the right asymmetry.
