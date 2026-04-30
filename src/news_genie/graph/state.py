from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class GraphState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    selected_category: Optional[str]
    min_confidence_by_category: dict[str, float]
    min_confidence: float
    intent: Optional[Literal["news", "general"]]
    retrieved_articles: list[dict[str, Any]]
    tool_errors: list[str]
    grounding_score: float
    below_confidence_threshold: bool
    verification_notes: str
    source_conflicts: list[dict[str, Any]]
    used_web_search_fallback: bool
    retrieval_category: Optional[str]
