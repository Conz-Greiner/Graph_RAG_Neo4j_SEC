"""LangGraph agent: route -> retrieve -> generate -> validate -> (retry?) -> END.

The agent implements a self-correcting RAG pattern with citation validation
as the deterministic gate. If the LLM's draft answer cites a `[n]` that
wasn't in the retrieved context, the agent retries generation with a
stricter prompt (up to 2 retries). After retries are exhausted, the agent
returns a refusal instead of a hallucinated answer.

State machine:

  START
    |
    v
  route ──> retrieve ──> generate ──> validate
                              ^              |
                              |              |
                              +─ retry <2 ───+
                                             |
                              validate.passed?
                                yes ─────> END (answer)
                                no  ─────> (retry, or refuse if iterations >= 2)
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from sec_graphrag import tracing
from sec_graphrag.citation import validate_citations
from sec_graphrag.models import RetrievedChunk
from sec_graphrag.retrieve import retrieve as do_retrieve
from sec_graphrag.retrieve import route_query

MAX_ITERATIONS = 2  # max generation retries before refusing


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------


class AgentState(TypedDict, total=False):
    """Mutable state passed between nodes.

    `total=False` so each node returns only the keys it updates; LangGraph
    merges them into the running state.
    """

    query: str
    path: str
    route_reason: str
    retrieved: list[RetrievedChunk]
    citation_map: dict[int, str]  # {n: chunk_id}
    draft_answer: str
    citations: list[dict]
    validation_passed: bool
    iterations: int
    error: str | None
    run_id: str  # groups tracing events for this run (sec_graphrag.tracing)


# ---------------------------------------------------------------------------
# Generation prompt
# ---------------------------------------------------------------------------


GENERATE_SYSTEM_PROMPT = """\
You are a financial analyst answering questions about SEC 10-K filings.

You will be given numbered context chunks from real SEC filings. Each chunk
is labeled [n] and includes its source accession number.

RULES:
1. Answer the question using ONLY the provided context chunks.
2. Cite every claim with [n] markers referring to the chunks you used.
3. If the context is insufficient, say "The provided filings do not contain
   sufficient information to answer this question."
4. Do NOT make up facts, numbers, dates, or entity names not present in the
   context.
5. Keep the answer concise (3-5 sentences for factual queries, 5-8 for
   comparisons).
6. Format citations inline, e.g. "Apple's R&D expense was $30 billion [1]."
"""


REFUSAL_MESSAGE = (
    "I could not produce a fully-cited answer from the retrieved filings. "
    "Please rephrase your question or broaden the company scope."
)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


async def route_node(state: AgentState) -> dict[str, Any]:
    """Classify the query and record the chosen path + reason."""
    path, reason = route_query(state["query"])
    return {"path": path.value, "route_reason": reason}


async def retrieve_node(state: AgentState, *, graph: Any, embedder: Any) -> dict[str, Any]:
    """Execute the retrieval plan and build the numbered citation map."""
    result = await do_retrieve(state["query"], graph=graph, embedder=embedder)
    # Number chunks [1], [2], ... for the LLM's citation convenience.
    citation_map: dict[int, str] = {}
    for i, chunk in enumerate(result.chunks, start=1):
        citation_map[i] = chunk.chunk_id
    return {
        "retrieved": result.chunks,
        "citation_map": citation_map,
        "path": result.path,
        "route_reason": result.route_reason,
    }


async def generate_node(
    state: AgentState, *, llm_client: Any
) -> dict[str, Any]:
    """Ask the LLM to synthesize an answer citing [n] markers."""
    if not state.get("retrieved"):
        return {
            "draft_answer": REFUSAL_MESSAGE,
            "validation_passed": False,
            "iterations": state.get("iterations", 0) + 1,
        }

    # Build the numbered context block
    context_lines = []
    for i, chunk in enumerate(state["retrieved"], start=1):
        context_lines.append(
            f"[{i}] (accession={chunk.accession_no}, item={chunk.item})\n{chunk.text}"
        )
    context = "\n\n".join(context_lines)

    iterations = state.get("iterations", 0)
    user_prompt = f"Question: {state['query']}\n\nContext:\n{context}\n\nAnswer:"
    if iterations > 0:
        user_prompt = (
            "Your previous answer failed citation validation. "
            "Please ensure every [n] citation refers to a chunk listed above.\n\n" + user_prompt
        )

    from sec_graphrag.settings import get_settings

    model = get_settings().synthesis_model
    response = await llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": GENERATE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    draft = response.choices[0].message.content if hasattr(response, "choices") else response
    return {
        "draft_answer": draft,
        "iterations": iterations + 1,
    }


async def validate_node(state: AgentState) -> dict[str, Any]:
    """Deterministic citation validation — the gate before END.

    If nothing was retrieved, we short-circuit to validation_passed=False
    without running citation validation; the generate_node has already set
    the draft_answer to REFUSAL_MESSAGE.
    """
    retrieved = state.get("retrieved", [])
    if not retrieved:
        return {
            "validation_passed": False,
            "citations": [],
        }

    retrieved_chunk_ids = {c.chunk_id for c in retrieved}
    citation_map = state.get("citation_map", {})
    passed, entries = validate_citations(
        answer=state.get("draft_answer", ""),
        retrieved_chunk_ids=retrieved_chunk_ids,
        citation_map=citation_map,
    )
    # Fill in source_url for valid citations
    chunk_lookup = {c.chunk_id: c for c in retrieved}
    for entry in entries:
        if entry["valid"] and entry["chunk_id"] in chunk_lookup:
            entry["source_url"] = chunk_lookup[entry["chunk_id"]].source_url
    return {
        "validation_passed": passed,
        "citations": entries,
    }


async def refuse_node(state: AgentState) -> dict[str, Any]:
    """Terminal node for when validation fails after MAX_ITERATIONS."""
    return {
        "draft_answer": REFUSAL_MESSAGE,
        "validation_passed": False,
    }


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------


def _after_validate(state: AgentState) -> str:
    """Decide whether to END, retry generation, or refuse."""
    if state.get("validation_passed"):
        return END
    if state.get("iterations", 0) >= MAX_ITERATIONS:
        return "refuse"
    return "generate"


# ---------------------------------------------------------------------------
# Graph builder + runner
# ---------------------------------------------------------------------------


def build_agent_graph(
    *,
    graph_db: Any,
    embedder: Any,
    llm_client: Any,
) -> Any:
    """Compile the LangGraph StateGraph with all dependencies injected.

    The dependencies (graph_db, embedder, llm_client) are bound to the
    node functions via closures so LangGraph's runtime doesn't need to
    pass them through state. Each closure also emits a tracing event
    (stage, duration, key outcomes) to data/traces/traces.jsonl — see
    sec_graphrag.tracing and the /traces dashboard in the UI.
    """
    builder = StateGraph(AgentState)

    def _run_id(state: AgentState) -> str:
        return state.get("run_id", "")

    async def _route(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        out = await route_node(state)
        tracing.record(
            "agent.route", _run_id(state), ms=_since_ms(t0),
            query=state["query"], path=out.get("path"), reason=out.get("route_reason"),
        )
        return out

    async def _retrieve(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        out = await retrieve_node(state, graph=graph_db, embedder=embedder)
        retrieved = out.get("retrieved", [])
        tracing.record(
            "agent.retrieve", _run_id(state), ms=_since_ms(t0),
            path=out.get("path"), chunks=len(retrieved),
            top_score=retrieved[0].score if retrieved else None,
        )
        return out

    async def _generate(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        out = await generate_node(state, llm_client=llm_client)
        tracing.record(
            "agent.generate", _run_id(state), ms=_since_ms(t0),
            attempt=state.get("iterations", 0) + 1,
            chars=len(out.get("draft_answer", "")),
        )
        return out

    async def _validate(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        out = await validate_node(state)
        tracing.record(
            "agent.validate", _run_id(state), ms=_since_ms(t0),
            passed=out.get("validation_passed"),
            citations=len(out.get("citations", [])),
        )
        return out

    async def _refuse(state: AgentState) -> dict[str, Any]:
        out = await refuse_node(state)
        tracing.record("agent.refuse", _run_id(state), status="refused")
        return out

    builder.add_node("route", _route)
    builder.add_node("retrieve", _retrieve)
    builder.add_node("generate", _generate)
    builder.add_node("validate", _validate)
    builder.add_node("refuse", _refuse)

    builder.add_edge(START, "route")
    builder.add_edge("route", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "validate")
    builder.add_conditional_edges(
        "validate",
        _after_validate,
        {END: END, "generate": "generate", "refuse": "refuse"},
    )
    builder.add_edge("refuse", END)

    return builder.compile(checkpointer=MemorySaver())


def _since_ms(t0: float) -> int:
    """Milliseconds since t0 (a time.monotonic() timestamp)."""
    return int((time.monotonic() - t0) * 1000)


async def run_agent(
    query: str,
    *,
    graph_db: Any,
    embedder: Any,
    llm_client: Any,
) -> AgentState:
    """Run the full agent loop on a single query.

    Returns the final AgentState (including draft_answer, citations,
    validation_passed, path, route_reason, retrieved chunks). The run is
    traced: every stage event plus a summary agent.end event land in
    data/traces/traces.jsonl under one run_id.
    """
    run_id = tracing.new_run_id()
    t0 = time.monotonic()
    tracing.record("agent.start", run_id, query=query)

    compiled = build_agent_graph(
        graph_db=graph_db, embedder=embedder, llm_client=llm_client
    )
    config = {"configurable": {"thread_id": f"query-{hash(query)}"}}
    final_state: AgentState = await compiled.ainvoke(
        {"query": query, "iterations": 0, "run_id": run_id}, config=config
    )

    answer = final_state.get("draft_answer", "")
    passed = bool(final_state.get("validation_passed"))
    tracing.record(
        "agent.end", run_id,
        status="answered" if passed else "refused",
        ms=_since_ms(t0),
        validation_passed=passed,
        iterations=final_state.get("iterations", 0),
        citations=len(final_state.get("citations", [])),
        answer=answer,
    )
    return final_state
