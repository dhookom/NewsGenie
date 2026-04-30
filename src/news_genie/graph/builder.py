from __future__ import annotations

import logging
from typing import Any, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from news_genie.config import get_settings
from news_genie.graph.nodes import (
    general_chat_node,
    news_retrieval_node,
    prepare_turn,
    router_node,
    route_after_news,
    route_after_router,
    search_fallback_node,
    synthesis_node,
    verification_node,
)
from news_genie.graph.state import GraphState

logger = logging.getLogger(__name__)


def build_graph() -> StateGraph:
    g = StateGraph(GraphState)
    g.add_node("prepare_turn", prepare_turn)
    g.add_node("router", router_node)
    g.add_node("news_retrieval", news_retrieval_node)
    g.add_node("search_fallback", search_fallback_node)
    g.add_node("verification", verification_node)
    g.add_node("synthesis", synthesis_node)
    g.add_node("general_chat", general_chat_node)

    g.add_edge(START, "prepare_turn")
    g.add_edge("prepare_turn", "router")
    g.add_conditional_edges(
        "router",
        route_after_router,
        {"news": "news_retrieval", "general": "general_chat"},
    )
    g.add_conditional_edges(
        "news_retrieval",
        route_after_news,
        {"verify": "verification", "fallback": "search_fallback"},
    )
    g.add_edge("search_fallback", "verification")
    g.add_edge("verification", "synthesis")
    g.add_edge("synthesis", END)
    g.add_edge("general_chat", END)
    return g


def create_checkpointer() -> Any:
    settings = get_settings()
    url = (str(settings.get("redis_url") or "")).strip()
    if settings.get("use_redis_checkpointer") and url:
        try:
            from langgraph.checkpoint.redis import RedisSaver

            saver = RedisSaver(redis_url=url)
            saver.setup()
            return saver
        except Exception:
            logger.exception("Falling back to MemorySaver; Redis checkpointer failed")
    return MemorySaver()


def compile_app(checkpointer: Optional[Any] = None):
    g = build_graph()
    cp = checkpointer if checkpointer is not None else create_checkpointer()
    return g.compile(checkpointer=cp)
