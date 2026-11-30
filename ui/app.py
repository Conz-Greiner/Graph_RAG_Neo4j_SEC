"""Streamlit demo UI for the Neo4j GraphRAG SEC Filings system.

Run with:
    uv run streamlit run ui/app.py --server.address 0.0.0.0 --server.port 8501

Features:
  - Chat interface with the LangGraph agent
  - Clickable [n] citations that expand to show source chunk text + SEC EDGAR link
  - streamlit-agraph visualization of the retrieved entity/relation subgraph
  - "Retrieved chunks" expander listing each chunk with score + source URL
  - 5 example query chips for one-click demos
  - Sidebar: company filter, model toggle, "Show Langfuse trace" checkbox

If .env is not configured (no OPENAI_API_KEY / NEO4J_URI), the UI shows a
friendly configuration panel instead of crashing.
"""
from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()
import asyncio
import re
import sys
from pathlib import Path
from typing import Any

# Make the package importable when running from a source checkout
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402
from streamlit_agraph import Config, Edge, Node, agraph  # noqa: E402

from sec_graphrag.agent import run_agent  # noqa: E402
from sec_graphrag.ontology import NodeType  # noqa: E402

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Neo4j GraphRAG — SEC Filings",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXAMPLE_QUERIES = [
    ("What was NVIDIA's R&D expense in FY2024?", "Hop-0 → VECTOR"),
    ("Who are the named competitors of Apple?", "Hop-1 → GRAPH"),
    ("What risks do NVIDIA and its suppliers share?", "Hop-2 → HYBRID"),
    ("Compare the risk factors of Tesla and Apple.", "Hop-2 → HYBRID"),
    ("List the executives of Microsoft.", "Hop-1 → GRAPH"),
]

COMPANIES = ["AAPL", "NVDA", "MSFT", "TSLA"]

# Node colors for the agraph visualization, by NodeType
NODE_COLORS: dict[str, str] = {
    NodeType.COMPANY.value: "#1f77b4",
    NodeType.EXECUTIVE.value: "#2ca02c",
    NodeType.RISK_FACTOR.value: "#d62728",
    NodeType.COMPETITOR.value: "#ff7f0e",
    NodeType.SUBSIDIARY.value: "#9467bd",
    NodeType.SUPPLIER.value: "#8c564b",
    NodeType.CUSTOMER.value: "#e377c2",
    NodeType.PRODUCT.value: "#7f7f7f",
    NodeType.FACILITY.value: "#bcbd22",
    NodeType.GEOGRAPHY.value: "#17becf",
    NodeType.METRIC.value: "#aec7e8",
}


# ---------------------------------------------------------------------------
# Settings check
# ---------------------------------------------------------------------------


def _settings_configured() -> tuple[bool, str]:
    try:
        from sec_graphrag.settings import get_settings
        s = get_settings()
        missing: list[str] = []
        if not s.llm_api_key:
            missing.append("LLM_API_KEY")
        if not s.llm_api_base_url:
            missing.append("LLM_API_BASE_URL")
        if "your-aura" in s.neo4j_uri.lower() or not s.neo4j_uri:
            missing.append("NEO4J_URI")
        if not s.neo4j_password:
            missing.append("NEO4J_PASSWORD")
        if missing:
            return False, (
                f"Missing required configuration: {', '.join(missing)}. "
                f"Edit `.env` and restart."
            )
        return True, ""
    except Exception as e:
        return False, f"Could not load settings: {e}"

# ---------------------------------------------------------------------------
# Chat session state
# ---------------------------------------------------------------------------


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "show_trace" not in st.session_state:
        st.session_state.show_trace = False
    if "selected_companies" not in st.session_state:
        st.session_state.selected_companies = COMPANIES.copy()
    if "use_mini_model" not in st.session_state:
        st.session_state.use_mini_model = False


# ---------------------------------------------------------------------------
# Async runner (Streamlit is sync; we bridge with asyncio.run)
# ---------------------------------------------------------------------------


def _run_agent_sync(query: str) -> dict[str, Any]:
    """Run the async agent from sync Streamlit context."""
    from sec_graphrag.graph import Neo4jGraph
    from openai import AsyncOpenAI
    import instructor
    from sec_graphrag.settings import get_settings

    s = get_settings()
    raw_openai = AsyncOpenAI(
        base_url=s.llm_api_base_url,
        api_key=s.llm_api_key,
    )
    llm_client = instructor.from_openai(raw_openai)

    embedder_client = AsyncOpenAI(
        base_url=s.embedder_api_base_url,
        api_key=s.embedder_api_key,
    )

    class _Embedder:
        async def embed(self, text: str) -> list[float]:
            truncated = text[:2000]
            resp = await embedder_client.embeddings.create(
                model=s.embedder_model, input=truncated
            )
            return list(resp.data[0].embedding)

    graph = Neo4jGraph()
    try:
        result = asyncio.run(
            run_agent(
                query,
                graph_db=graph,
                embedder=_Embedder(),
                llm_client=llm_client,
            )
        )
        return dict(result)
    finally:
        try:
            asyncio.run(graph.close())
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Citation rendering
# ---------------------------------------------------------------------------


def _render_answer_with_citations(answer: str, citations: list[dict]) -> None:
    """Render the answer text, turning [n] markers into clickable links."""
    if not citations:
        st.markdown(answer)
        return

    citation_lookup = {c["n"]: c for c in citations}
    parts = re.split(r"(\[\d+\])", answer)

    for part in parts:
        m = re.fullmatch(r"\[(\d+)\]", part)
        if m:
            n = int(m.group(1))
            entry = citation_lookup.get(n)
            if entry and entry.get("valid"):
                src = entry.get("source_url", "")
                label = f"[{n}]"
                if src:
                    st.markdown(
                        f'<a href="{src}" target="_blank" '
                        f'style="color:#1f77b4;text-decoration:none;font-weight:bold;">'
                        f"{label}</a>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f"**{label}**")
            else:
                st.markdown(f"~~{part}~~")
        else:
            if part.strip():
                st.markdown(part)


# ---------------------------------------------------------------------------
# Subgraph visualization
# ---------------------------------------------------------------------------


def _build_subgraph(
    retrieved: list[dict], citations: list[dict]
) -> tuple[list[Node], list[Edge]]:
    """Build agraph nodes + edges from retrieved chunks and their citations.

    Visualizes the citation graph: the query is a central node, and each
    cited chunk is a connected node. Chunk color encodes whether the source
    is a risk-factor section (Item 1A, red) or MD&A (Item 7, blue).
    """
    nodes: list[Node] = []
    edges: list[Edge] = []
    seen_ids: set[str] = set()

    nodes.append(
        Node(
            id="query",
            label="Query",
            size=30,
            color="#ff0000",
        )
    )

    for entry in citations:
        if not entry.get("valid"):
            continue
        cid = entry.get("chunk_id", "")
        if not cid or cid in seen_ids:
            continue
        seen_ids.add(cid)

        # Find the matching retrieved chunk for metadata
        matching = next((c for c in retrieved if c.get("chunk_id") == cid), {})
        text = matching.get("text", "")
        item = matching.get("item", "")

        # Truncate text for node label
        label_text = (text[:35] + "...") if len(text) > 35 else text
        color = NODE_COLORS.get(
            NodeType.RISK_FACTOR.value if "1A" in item else NodeType.METRIC.value,
            "#888888",
        )

        nodes.append(
            Node(
                id=cid,
                label=f"[{entry['n']}] {label_text}",
                size=20,
                color=color,
            )
        )
        edges.append(
            Edge(
                source="query",
                target=cid,
                color="#aaa",
                width=2,
            )
        )

    return nodes, edges


def _render_subgraph(retrieved: list[dict], citations: list[dict]) -> None:
    """Render the streamlit-agraph visualization."""
    nodes, edges = _build_subgraph(retrieved, citations)
    if len(nodes) <= 1:
        st.info("No cited chunks to visualize.")
        return

    config = Config(
        width="100%",
        height=400,
        directed=True,
        physics=True,
        hierarchical=False,
        nodeHighlightColor="#fff",
        highlightColor="#1f77b4",
        collapsible=True,
    )
    agraph(nodes=nodes, edges=edges, config=config)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _render_sidebar() -> None:
    st.sidebar.title(":gear: Configuration")
    st.sidebar.multiselect(
        "Companies in scope",
        COMPANIES,
        default=st.session_state.selected_companies,
        key="selected_companies",
        help="Filter retrieval to chunks from the selected companies' filings.",
    )
    st.session_state.use_mini_model = st.sidebar.checkbox(
        "Use gpt-4o-mini (cheaper, slower)",
        value=st.session_state.use_mini_model,
        help="Default uses gpt-4o for synthesis, gpt-4o-mini for extraction.",
    )
    st.session_state.show_trace = st.sidebar.checkbox(
        "Show Langfuse trace link",
        value=st.session_state.show_trace,
        help="Each assistant response includes a link to the Langfuse trace.",
    )

    st.sidebar.divider()
    st.sidebar.subheader(":books: About")
    st.sidebar.markdown(
        "Production-pattern agentic GraphRAG over SEC 10-K filings. "
        "Built on Neo4j Aura's native vector + graph capabilities."
    )
    st.sidebar.markdown(
        f"**Companies**: {', '.join(COMPANIES)}  \n"
        f"**Filings**: 4 (FY2023-FY2024)  \n"
        f"**Ontology**: 11 node types, 10 relation types, 11 valid triples  \n"
        f"**Agent**: LangGraph route → retrieve → generate → validate"
    )


# ---------------------------------------------------------------------------
# Example chips + chat
# ---------------------------------------------------------------------------


def _render_example_chips() -> None:
    st.subheader(":bulb: Example queries (click to try)")
    cols = st.columns(len(EXAMPLE_QUERIES))
    for i, (query, label) in enumerate(EXAMPLE_QUERIES):
        with cols[i]:
            short = query[:32] + ("..." if len(query) > 32 else "")
            if st.button(short, key=f"example_{i}", help=f"{query}\n\nExpected: {label}"):
                st.session_state.pending_query = query
                st.rerun()


def _render_chat_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_answer_with_citations(msg["content"], msg.get("citations", []))
                if msg.get("citations"):
                    with st.expander(
                        f":mag: Retrieved subgraph ({len(msg['citations'])} citations)"
                    ):
                        _render_subgraph(msg.get("retrieved", []), msg["citations"])
                if msg.get("retrieved"):
                    with st.expander(
                        f":page_facing_up: Retrieved chunks ({len(msg['retrieved'])})"
                    ):
                        for i, chunk in enumerate(msg["retrieved"], start=1):
                            score = chunk.get("score", 0)
                            text = chunk.get("text", "")
                            acc = chunk.get("accession_no", "")
                            url = chunk.get("source_url", "")
                            path = chunk.get("path", "")
                            st.markdown(
                                f"**[{i}]** score={score:.3f} | accession=`{acc}` | path=`{path}`\n\n"
                                f"> {text[:300]}{'...' if len(text) > 300 else ''}"
                            )
                            if url:
                                st.markdown(f"[Open SEC filing]({url})")
                                st.markdown("---")
                if st.session_state.show_trace and msg.get("trace_url"):
                    st.markdown(f":link: [View Langfuse trace]({msg['trace_url']})")
                if not msg.get("validation_passed", True):
                    st.error(":x: Citation validation failed — this answer was refused.")


def _handle_input() -> None:
    pending = st.session_state.pop("pending_query", None)
    user_input = pending if pending else st.chat_input("Ask about SEC 10-K filings...")
    if not user_input:
        return

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Routing → Retrieving → Generating → Validating..."):
            try:
                result = _run_agent_sync(user_input)
            except Exception as e:  # noqa: BLE001
                st.error(f":x: Agent error: {e}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {e}",
                    "citations": [],
                    "retrieved": [],
                    "validation_passed": False,
                })
                return

        answer = result.get("draft_answer", "")
        citations = result.get("citations", [])
        retrieved_raw = result.get("retrieved", [])
        retrieved_dicts: list[dict] = []
        for c in retrieved_raw:
            if hasattr(c, "model_dump"):
                retrieved_dicts.append(c.model_dump())
            elif isinstance(c, dict):
                retrieved_dicts.append(c)

        _render_answer_with_citations(answer, citations)

        if citations:
            with st.expander(f":mag: Retrieved subgraph ({len(citations)} citations)"):
                _render_subgraph(retrieved_dicts, citations)
        if retrieved_dicts:
            with st.expander(
                f":page_facing_up: Retrieved chunks ({len(retrieved_dicts)})"
            ):
                for i, chunk in enumerate(retrieved_dicts, start=1):
                    score = chunk.get("score", 0)
                    text = chunk.get("text", "")
                    acc = chunk.get("accession_no", "")
                    url = chunk.get("source_url", "")
                    path = chunk.get("path", "")
                    st.markdown(
                        f"**[{i}]** score={score:.3f} | accession=`{acc}` | path=`{path}`\n\n"
                        f"> {text[:300]}{'...' if len(text) > 300 else ''}"
                    )
                    if url:
                        st.markdown(f"[Open SEC filing]({url})")
                        st.markdown("---")

        if not result.get("validation_passed", True):
            st.error(":x: Citation validation failed — answer was refused or retried.")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "citations": citations,
            "retrieved": retrieved_dicts,
            "validation_passed": result.get("validation_passed", False),
            "trace_url": result.get("trace_url"),
        })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    _init_state()
    st.title(":bar_chart: Neo4j GraphRAG for SEC Filings")
    st.caption(
        "Adaptive retrieval routing · Closed-ontology knowledge graph · "
        "Citation-validated generation · Langfuse observability"
    )

    _render_sidebar()

    configured, error = _settings_configured()
    if not configured:
        st.warning(":warning: Not configured")
        st.info(error)
        st.markdown(
            "### Quickstart\n"
            "1. `cp .env.example .env`\n"
            "2. Edit `.env`: set `OPENAI_API_KEY`, `NEO4J_URI`, `NEO4J_PASSWORD`\n"
            "3. `uv run python scripts/fetch_filings.py` (if `data/chunks/` is empty)\n"
            "4. `uv run python scripts/load_graph.py` (loads ~295 chunks into Neo4j)\n"
            "5. Restart this app\n\n"
            "See `README.md` for details."
        )
        _render_example_chips()
        return

    _render_example_chips()
    _render_chat_history()
    _handle_input()


if __name__ == "__main__":
    main()
