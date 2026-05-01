"""Scaffold LangGraph workflow: linear demo graph with per-step workflow metrics.

Production routing lives in `news_genie.graph`; this module is the v3 container/UI skeleton.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


class State(TypedDict, total=False):
    """Minimal graph state for the scaffold UI."""

    messages: list[Any]
    user_query: str
    category: str
    min_confidence: float
    workflow_metrics: dict[str, dict[str, int]]
    workflow_steps: list[str]
    retrieved_articles: list[dict[str, Any]]
    assistant_reply: str
    thread_id: str


def _append_step(state: State, node_name: str, **counts: int) -> dict[str, Any]:
    metrics = {**(state.get("workflow_metrics") or {})}
    base = {"articles_found": 0, "articles_considered": 0, "articles_excluded": 0, "sources_considered": 0}
    base.update(counts)
    metrics[node_name] = base
    steps = list(state.get("workflow_steps") or [])
    steps.append(node_name)
    return {"workflow_metrics": metrics, "workflow_steps": steps}


def Router(state: State) -> dict[str, Any]:
    q = (state.get("user_query") or "").strip()
    considered = max(1, min(len(q) // 8 + 1, 20))
    return _append_step(state, "Router", articles_found=0, articles_considered=considered, articles_excluded=0)


def News_Retrieval(state: State) -> dict[str, Any]:
    q = (state.get("user_query") or "").strip()
    n = 8 + (hash(q) % 8) if q else 10
    return _append_step(
        state,
        "News_Retrieval",
        articles_found=n + 2,
        articles_considered=n,
        articles_excluded=2,
        sources_considered=4,
    )


def Search_Fallback(state: State) -> dict[str, Any]:
    return _append_step(
        state,
        "Search_Fallback",
        articles_found=5,
        articles_considered=5,
        articles_excluded=1,
        sources_considered=3,
    )


def Verification_Node(state: State) -> dict[str, Any]:
    # TODO: Implement "Citations mandatory" enforcement and deterministic Grounding Score (see IMPLEMENTATION_PLAN_V2 §5).
    return _append_step(
        state,
        "Verification_Node",
        articles_found=0,
        articles_considered=10,
        articles_excluded=3,
        sources_considered=5,
    )


def Synthesis(state: State) -> dict[str, Any]:
    q = (state.get("user_query") or "").strip() or "(no search text)"
    cat = state.get("category") or "Technology"
    min_c = state.get("min_confidence")
    mc = float(min_c) if min_c is not None else 0.0
    short = q if len(q) <= 120 else q[:117] + "…"
    articles = [
        {
            "title": f"Scaffold article for: {short}",
            "url": "https://example.com/news",
            "source": "scaffold",
        }
    ]
    out = _append_step(state, "Synthesis", articles_found=len(articles), articles_considered=len(articles), articles_excluded=0)
    out["retrieved_articles"] = articles
    out["assistant_reply"] = (
        f"**(scaffold)** Category **{cat}** (min confidence **{mc:g}**).\n\n"
        f"Your search: _{q}_\n\n"
        "This response is a placeholder until the graph is wired to real retrieval + LLM synthesis. "
        "Workflow metrics above show how each node would report coverage."
    )
    return out


def build_scaffold_graph() -> StateGraph:
    g = StateGraph(State)
    g.add_node("Router", Router)
    g.add_node("News_Retrieval", News_Retrieval)
    g.add_node("Search_Fallback", Search_Fallback)
    g.add_node("Verification_Node", Verification_Node)
    g.add_node("Synthesis", Synthesis)
    g.add_edge(START, "Router")
    g.add_edge("Router", "News_Retrieval")
    g.add_edge("News_Retrieval", "Search_Fallback")
    g.add_edge("Search_Fallback", "Verification_Node")
    g.add_edge("Verification_Node", "Synthesis")
    g.add_edge("Synthesis", END)
    return g


def compile_scaffold_app(*, use_memory_checkpointer: bool = True):
    """Compile the demo graph; MemorySaver ties `thread_id` in config to checkpoints."""
    g = build_scaffold_graph()
    if use_memory_checkpointer:
        return g.compile(checkpointer=MemorySaver())
    return g.compile()
