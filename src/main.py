"""v3 optional scaffold: mock graph only (no live news).

For real NewsAPI/Tavily retrieval, grounding score, and per-article trust, run:
  streamlit run src/news_genie/streamlit_app.py
(Dockerfile / docker compose use that entry by default.)
"""

from __future__ import annotations

import os
import uuid

import streamlit as st
from dotenv import load_dotenv

from graph import State, compile_scaffold_app

load_dotenv()

DEFAULT_CONFIDENCE = {
    "Technology": 6,
    "Finance": 8,
    "Sports": 4,
    "Politics": 1,
}
CATEGORIES = tuple(DEFAULT_CONFIDENCE.keys())


def _init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "show_workflow_summary" not in st.session_state:
        st.session_state.show_workflow_summary = True
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "graph_app" not in st.session_state:
        st.session_state.graph_app = compile_scaffold_app()
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []


def _mermaid_for_steps(steps: list[str]) -> str:
    if not steps:
        return ""
    lines = ["flowchart LR"]
    prev = "startNode[START]"
    for i, s in enumerate(steps):
        nid = f"step{i}[{s}]"
        lines.append(f"  {prev} --> {nid}")
        prev = nid
    lines.append(f"  {prev} --> endNode[END]")
    return "\n".join(lines)


def _run_graph_for_prompt(prompt: str) -> None:
    app = st.session_state.graph_app
    initial: State = {
        "messages": [],
        "user_query": prompt,
        "category": st.session_state.selected_category,
        "min_confidence": st.session_state.min_confidence_active,
        "workflow_metrics": {},
        "workflow_steps": [],
        "retrieved_articles": [],
        "thread_id": st.session_state.thread_id,
    }
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    st.session_state.last_result = app.invoke(initial, cfg)


def main() -> None:
    st.set_page_config(page_title="NewsGenie (v3 scaffold)", layout="wide")
    _init_session()

    st.title("NewsGenie — v3 scaffold")
    st.caption(
        "Type a news search below. LangGraph checkpoints use `thread_id` in `config['configurable']`."
    )

    with st.sidebar:
        st.header("Controls")
        category = st.selectbox("Category", CATEGORIES, index=0)
        st.subheader("Minimum confidence (per category)")
        min_confidence: dict[str, int] = {}
        for cat in CATEGORIES:
            min_confidence[cat] = st.slider(
                cat,
                min_value=0,
                max_value=10,
                value=DEFAULT_CONFIDENCE[cat],
                key=f"conf_{cat}",
            )
        st.session_state.selected_category = category
        st.session_state.min_confidence_by_category = min_confidence
        st.session_state.min_confidence_active = float(min_confidence[category])

        tid = st.text_input("Thread ID (checkpoint key)", value=st.session_state.thread_id)
        if tid != st.session_state.thread_id:
            st.session_state.thread_id = tid

        st.session_state.show_workflow_summary = st.checkbox(
            "Show workflow step summary",
            value=st.session_state.show_workflow_summary,
        )

        st.sidebar.caption(
            f"Streamlit port from env: `{os.getenv('STREAMLIT_SERVER_PORT', '8555')}` — "
            "avoid 8501/8502 per deployment rules."
        )

    if prompt := st.chat_input("Search the news or ask what you want to read about…"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        _run_graph_for_prompt(prompt)
        result = st.session_state.last_result
        reply = (result or {}).get("assistant_reply") or "_(scaffold: no reply in state)_"
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    result = st.session_state.last_result

    if st.session_state.show_workflow_summary and result:
        st.subheader("Workflow rail")
        steps = result.get("workflow_steps") or []
        metrics = result.get("workflow_metrics") or {}
        for step in steps:
            m = metrics.get(step, {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Step", step)
            c2.metric("Found", m.get("articles_found", 0))
            c3.metric("Considered", m.get("articles_considered", 0))
            c4.metric("Excluded", m.get("articles_excluded", 0))
            st.caption(f"Sources considered: {m.get('sources_considered', 0)}")
        with st.expander("Last run — Mermaid topology"):
            st.markdown(f"```mermaid\n{_mermaid_for_steps(steps)}\n```")
        st.divider()

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if (
                msg["role"] == "assistant"
                and st.session_state.show_workflow_summary
                and st.session_state.last_result
                and msg["content"] == st.session_state.last_result.get("assistant_reply")
            ):
                with st.expander("Raw state (last reply only)"):
                    lr = st.session_state.last_result
                    st.json({k: lr[k] for k in ("workflow_steps", "retrieved_articles") if k in lr})


if __name__ == "__main__":
    main()
