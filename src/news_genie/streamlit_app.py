from __future__ import annotations

import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from news_genie.config import get_settings
from news_genie.graph.builder import compile_app, create_checkpointer
from news_genie.models import DEFAULT_MIN_CONFIDENCE_BY_CATEGORY, NewsCategory

# Validates STREAMLIT_SERVER_PORT policy when env is wired through settings.
get_settings()

_WORKFLOW_NODE_TITLE = {
    "prepare_turn": "Prepare turn",
    "router": "Router",
    "news_retrieval": "News retrieval",
    "search_fallback": "Web search fallback",
    "verification": "Verification",
    "synthesis": "Synthesis",
    "general_chat": "General chat",
}


def _workflow_step_summary(node: str, partial: dict) -> str:
    """Short one-line description for each LangGraph node completion."""
    title = _WORKFLOW_NODE_TITLE.get(node, node.replace("_", " ").title())
    if node == "prepare_turn":
        rc = partial.get("retrieval_category")
        if rc:
            return f"{title}: inferred retrieval category `{rc}`"
        return f"{title}: reset prior-turn artifacts"
    if node == "router":
        intent = partial.get("intent")
        if intent:
            return f"{title}: classified intent `{intent}`"
        return title
    if node == "news_retrieval":
        n = len(partial.get("retrieved_articles") or [])
        return f"{title}: News API returned {n} article(s)"
    if node == "search_fallback":
        n = len(partial.get("retrieved_articles") or [])
        return f"{title}: Tavily returned {n} article(s)"
    if node == "verification":
        gs = partial.get("grounding_score")
        below = partial.get("below_confidence_threshold")
        if gs is not None:
            gate = "below minimum confidence" if below else "meets minimum confidence"
            return f"{title}: grounding {gs}/10 ({gate})"
        return title
    if node == "synthesis":
        return f"{title}: generating answer with citations"
    if node == "general_chat":
        return f"{title}: direct model reply (skipped retrieval)"
    return title

st.set_page_config(page_title="NewsGenie", layout="wide")


def _init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "graph" not in st.session_state:
        st.session_state.graph = compile_app(create_checkpointer())
    if "min_confidence_by_category" not in st.session_state:
        st.session_state.min_confidence_by_category = dict(
            DEFAULT_MIN_CONFIDENCE_BY_CATEGORY
        )
    if "messages_ui" not in st.session_state:
        st.session_state.messages_ui = []
    if "last_run_meta" not in st.session_state:
        st.session_state.last_run_meta = {}


_init_session()

with st.sidebar:
    st.title("NewsGenie")
    _settings = get_settings()
    if not (_settings.get("openai_api_key") or "").strip():
        st.error(
            "**OPENAI_API_KEY is missing.** Add it to a `.env` file in the project root "
            "(copy from `.env.example`), then restart.\n\n"
            "- **Local:** stop Streamlit and run again from the repo root.\n"
            "- **Docker:** put the same vars in `.env` next to `docker-compose.yml`, then "
            "`docker compose up -d --force-recreate`.\n\n"
            "Compose reads `.env` automatically for variable substitution. "
            "Keys: [OpenAI](https://platform.openai.com/api-keys).",
            icon="🔑",
        )
    st.caption(
        "LangGraph assistant with news routing, verification, and Redis checkpoints."
    )
    if _settings.get("show_newsapi_freshness_hint"):
        st.caption(
            "NewsAPI.org **Developer (free)** feeds are typically **~24h delayed** vs live; "
            "paid plans advertise real-time delivery. "
            "See [pricing](https://newsapi.org/pricing). "
            "Results are trimmed to **NEWS_MAX_ARTICLE_AGE_DAYS** by `publishedAt` "
            "(undated rows dropped when **NEWS_DROP_MISSING_PUBLISHED_AT** is true)."
        )

    cat = st.radio(
        "News category (for news-classified turns)",
        options=[
            NewsCategory.technology.value,
            NewsCategory.finance.value,
            NewsCategory.sports.value,
        ],
        format_func=lambda x: x.title(),
        horizontal=False,
    )
    st.session_state.selected_category = cat

    st.subheader("Minimum confidence by category")
    st.caption("Defaults preserve Sports < Technology < Finance on the 0–10 scale.")
    for c in (
        NewsCategory.sports,
        NewsCategory.technology,
        NewsCategory.finance,
    ):
        default = float(DEFAULT_MIN_CONFIDENCE_BY_CATEGORY[c.value])
        current = float(st.session_state.min_confidence_by_category.get(c.value, default))
        val = st.slider(
            f"{c.value.title()}",
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            value=current,
            key=f"minconf_slider_{c.value}",
        )
        st.session_state.min_confidence_by_category[c.value] = val

    st.divider()
    st.text_area(
        "Conversation thread id",
        value=st.session_state.thread_id,
        height=70,
        disabled=True,
    )
    if st.button("Start new conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages_ui = []
        st.session_state.last_run_meta = {}
        st.rerun()

    meta = st.session_state.last_run_meta or {}
    wf = meta.get("workflow_steps") or []
    if wf:
        with st.expander("Last turn — LangGraph workflow", expanded=True):
            st.markdown("\n".join(f"{i}. {line}" for i, line in enumerate(wf, start=1)))
    src_rows = meta.get("sources_with_trust") or []
    if src_rows:
        with st.expander("Last turn — source trust scores", expanded=False):
            for row in src_rows:
                tr = row.get("Trust /10")
                title = row.get("Title") or ""
                url = row.get("URL") or ""
                st.markdown(f"- **{tr}/10** — [{title}]({url})")

    if meta:
        with st.expander("Last turn diagnostics (JSON)"):
            st.json(meta)

st.title("Chat")

prompt = st.chat_input("Ask for headlines or anything else…")
if prompt:
    st.session_state.messages_ui.append({"role": "user", "content": prompt})

_msgs_ui = st.session_state.messages_ui
for idx, msg in enumerate(_msgs_ui):
    with st.chat_message(msg["role"]):
        steps = msg.get("workflow_steps")
        if steps:
            st.markdown("##### LangGraph workflow")
            st.markdown("\n".join(f"- {line}" for line in steps))
            st.divider()
        st.markdown(msg["content"])

if prompt:
    graph = st.session_state.graph
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    input_state = {
        "messages": [HumanMessage(content=prompt)],
        "selected_category": st.session_state.selected_category,
        "min_confidence_by_category": dict(st.session_state.min_confidence_by_category),
    }

    assistant_text = ""
    workflow_steps: list[str] = []
    with st.chat_message("assistant"):
        try:
            for chunk in graph.stream(
                input_state, config, stream_mode="updates"
            ):
                for node_name, patch in chunk.items():
                    partial = patch if isinstance(patch, dict) else {}
                    line = _workflow_step_summary(str(node_name), partial)
                    workflow_steps.append(line)

            snap = graph.get_state(config)
            out = dict(snap.values or {})
            msgs = out.get("messages") or []
            last = msgs[-1] if msgs else None
            assistant_text = (
                last.content
                if last is not None
                and isinstance(getattr(last, "content", None), str)
                else (
                    str(getattr(last, "content", ""))
                    if last is not None
                    else "No assistant message was produced."
                )
            )
            arts_out = out.get("retrieved_articles") or []
            sources_view: list[dict[str, object]] = []
            for a in arts_out[:15]:
                if isinstance(a, dict):
                    sources_view.append(
                        {
                            "Trust /10": a.get("trust_score"),
                            "Title": (a.get("title") or "")[:120],
                            "URL": a.get("url") or "",
                        }
                    )
            st.session_state.last_run_meta = {
                "workflow_steps": workflow_steps,
                "intent": out.get("intent"),
                "retrieval_category": out.get("retrieval_category"),
                "grounding_score": out.get("grounding_score"),
                "below_confidence_threshold": out.get("below_confidence_threshold"),
                "used_web_search_fallback": out.get("used_web_search_fallback"),
                "selected_category": out.get("selected_category"),
                "min_confidence": out.get("min_confidence"),
                "tool_errors": out.get("tool_errors"),
                "verification_notes": out.get("verification_notes"),
                "source_conflicts": out.get("source_conflicts"),
                "sources_with_trust": sources_view,
            }
        except Exception as e:
            assistant_text = f"Unhandled error: `{e}`"
            prev = dict(st.session_state.last_run_meta or {})
            prev["workflow_steps"] = workflow_steps
            prev["workflow_error"] = repr(e)
            st.session_state.last_run_meta = prev

        if workflow_steps:
            st.markdown("##### LangGraph workflow")
            st.markdown("\n".join(f"- {line}" for line in workflow_steps))
            st.divider()
        st.markdown(assistant_text)

    st.session_state.messages_ui.append(
        {
            "role": "assistant",
            "content": assistant_text,
            "workflow_steps": workflow_steps,
        }
    )
