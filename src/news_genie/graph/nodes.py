from __future__ import annotations

import json
import logging
import re
from typing import Optional, Sequence

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from news_genie.config import get_settings
from news_genie.category_inference import resolve_news_category
from news_genie.graph.state import GraphState
from news_genie.models import (
    Article,
    DEFAULT_MIN_CONFIDENCE_BY_CATEGORY,
    NewsCategory,
    SourceConflict,
)
from news_genie.tools.news_client import fetch_top_headlines
from news_genie.tools.search_client import tavily_search_news

logger = logging.getLogger(__name__)

# Models often emit stale "as of my last update (Month YYYY)" text; forbid it for UX clarity.
_NO_FAKE_CUTOFF_INSTRUCTION = (
    "Forbidden boilerplate (never output): "
    '"As of my last update", "my knowledge cutoff", "I am trained on data up to [date]", '
    '"October 2023", or any invented model cutoff year.\n'
    "Instead: for timing/recency, cite only source timestamps supplied below; "
    "if none apply, say you do not have dated reporting in context—not an internal cutoff."
)

# Opening disclaimers models emit despite instructions; strip after generation.
_CUTOFF_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*As of my last update[^.\n]*\.\s*",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"^\s*As of my knowledge cutoff[^.\n]*\.\s*",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"^\s*My knowledge (?:is limited to|cuts off at|extends (?:only )?to)[^.\n]*\.\s*",
        re.IGNORECASE | re.MULTILINE,
    ),
)


def _scrub_cutoff_disclaimers(text: str) -> str:
    t = text.strip()
    for pat in _CUTOFF_BOILERPLATE_PATTERNS:
        t = pat.sub("", t).strip()
    # Same phrase sometimes appears mid-paragraph without a leading newline.
    t = re.sub(
        r"As of my last update[^.\n]{0,200}\.\s*",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    return t


_NEWS_ROUTE_HINT = re.compile(
    r"\b(?:"
    r"sack(?:ed|ing|s)?|be sacked|get sacked|will .*?\bsack\b|"
    r"fired?|dismiss(?:ed|al)?|axed\b|relieved of (?:his|her|their) duties|"
    r"(?:head )?coach (?:sack|fire)|manager (?:sack|fire)"
    r")\b",
    re.IGNORECASE,
)

_TIMELY_NEWS_CUE = re.compile(
    r"\b(latest|breaking|headlines?|news|updates?\s+(?:on|about|for)|what(?:'|’)s\s+new)\b",
    re.IGNORECASE,
)

# Industry / market questions ("why will X boost revenue next year?") need retrieval, not bare chat.
_INDUSTRY_MARKET_HINT = re.compile(
    r"\b("
    r"manufacturers?|manufacturing|chipmakers?|semiconductor|supply chain|"
    r"vendors?|\boems?\b|industry|market (?:opportunity|growth|demand)|"
    r"business (?:growth|opportunity|case)|revenue|sales growth|"
    r"increase (?:their )?(?:business|revenue|sales)"
    r")\b",
    re.IGNORECASE,
)
_FORWARD_OUTLOOK_HINT = re.compile(
    r"\b("
    r"next year|coming year|this year|in \d{4}|forecast|outlook|expect|expects?|"
    r"predicted|projection|why (?:are|is|do|will)|why might|going forward"
    r")\b",
    re.IGNORECASE,
)


def message_should_use_news_path(text: str) -> bool:
    """Heuristic: personnel / role-change questions should hit retrieval, not bare chat."""
    if not text.strip():
        return False
    if _NEWS_ROUTE_HINT.search(text):
        return True
    # Football / fixtures queries often misclassified as general if sidebar is wrong — force retrieval.
    if resolve_news_category(None, text) == NewsCategory.sports:
        return True
    inferred = resolve_news_category(None, text)
    if inferred in (NewsCategory.technology, NewsCategory.finance) and _TIMELY_NEWS_CUE.search(
        text
    ):
        return True
    if (
        inferred in (NewsCategory.technology, NewsCategory.finance)
        and _INDUSTRY_MARKET_HINT.search(text)
        and _FORWARD_OUTLOOK_HINT.search(text)
    ):
        return True
    return False


def _last_human_text(messages: Sequence) -> str:
    for m in reversed(list(messages)):
        if isinstance(m, HumanMessage):
            c = m.content
            return c if isinstance(c, str) else str(c)
    return ""


def _chat_model() -> Optional[ChatOpenAI]:
    s = get_settings()
    key = s["openai_api_key"]
    if not key:
        return None
    return ChatOpenAI(
        api_key=key,
        model=str(s["openai_model"]),
        temperature=0.2,
        timeout=60.0,
    )


class RouteDecision(BaseModel):
    intent: str = Field(description='"news" or "general"')


def prepare_turn(state: GraphState) -> dict:
    cat = state.get("selected_category") or NewsCategory.technology.value
    m = dict(state.get("min_confidence_by_category") or {})
    merged_defaults = {**DEFAULT_MIN_CONFIDENCE_BY_CATEGORY, **m}
    msg = _last_human_text(state["messages"])
    resolved = resolve_news_category(cat, msg)
    min_conf = float(merged_defaults.get(resolved.value, 6.0))
    return {
        "retrieved_articles": [],
        "tool_errors": [],
        "grounding_score": 0.0,
        "below_confidence_threshold": False,
        "verification_notes": "",
        "source_conflicts": [],
        "used_web_search_fallback": False,
        "intent": None,
        "min_confidence": min_conf,
        "min_confidence_by_category": merged_defaults,
        "retrieval_category": resolved.value,
    }


def router_node(state: GraphState) -> dict:
    text = _last_human_text(state["messages"]).strip()
    if message_should_use_news_path(text):
        return {"intent": "news"}

    llm = _chat_model()
    if not llm:
        return {"intent": "general"}

    structured = llm.with_structured_output(RouteDecision)
    sys = SystemMessage(
        content=(
            "Classify the user's latest message.\n"
            '- "news": headlines, breaking updates, markets/sports/tech stories, OR questions about '
            "real people's current job status at organizations (hired, fired, sacked, resignation "
            "rumors, 'when will X be sacked'), OR timely tech/science/industry topics "
            "(e.g. quantum computing, chips, AI launches), OR why companies/industries expect "
            "demand, revenue, or strategy shifts (e.g. CPUs and AI inference outlook)—these need "
            "retrieved reporting.\n"
            '- "general": definitions, math, coding help, hypotheticals with no live factual lookup.\n'
            "Respond with JSON matching the schema."
        )
    )
    try:
        decision: RouteDecision = structured.invoke(
            [sys, HumanMessage(content=text or "(empty)")]
        )
        intent = decision.intent.strip().lower()
        if intent not in ("news", "general"):
            intent = "general"
    except Exception:
        logger.exception("Router structured output failed; defaulting to general")
        intent = "general"

    return {"intent": intent}  # type: ignore[typeddict-item]


def route_after_router(state: GraphState) -> str:
    if state.get("intent") == "news":
        return "news"
    return "general"


def news_retrieval_node(state: GraphState) -> dict:
    rc = state.get("retrieval_category")
    cat_str = rc or state.get("selected_category") or NewsCategory.technology.value
    try:
        category = NewsCategory(cat_str)
    except ValueError:
        category = NewsCategory.technology

    q = _last_human_text(state["messages"])
    articles, note = fetch_top_headlines(category, q or None)
    errs = list(state.get("tool_errors") or [])
    if note:
        errs.append(note)
    return {
        "retrieved_articles": [a.model_dump(mode="json") for a in articles],
        "tool_errors": errs,
        "used_web_search_fallback": False,
    }


def route_after_news(state: GraphState) -> str:
    arts = state.get("retrieved_articles") or []
    if arts:
        return "verify"
    return "fallback"


def search_fallback_node(state: GraphState) -> dict:
    rc = state.get("retrieval_category")
    cat_str = rc or state.get("selected_category") or NewsCategory.technology.value
    try:
        category = NewsCategory(cat_str)
    except ValueError:
        category = NewsCategory.technology

    q = _last_human_text(state["messages"])
    articles, err = tavily_search_news(category, q or "")
    errs = list(state.get("tool_errors") or [])
    if err:
        errs.append(err)
    return {
        "retrieved_articles": [a.model_dump(mode="json") for a in articles],
        "tool_errors": errs,
        "used_web_search_fallback": True,
    }


class ConflictScan(BaseModel):
    conflicts: list[SourceConflict] = Field(default_factory=list)
    notes: str = ""


def _deterministic_grounding(
    articles: list[Article],
    conflicts: list[SourceConflict],
) -> float:
    domains = {a.domain_hint() for a in articles if a.domain_hint()}
    n = len(articles)
    dcount = len(domains)
    base = 2.0 + 0.75 * min(dcount, 8) + 0.12 * min(n, 15)
    base = min(10.0, base)
    penalty = 2.2 * len(conflicts)
    score = max(0.0, base - penalty)
    return round(score, 1)


def _urls_from_conflicts(conflicts: Sequence[SourceConflict]) -> set[str]:
    u: set[str] = set()
    for c in conflicts:
        u.update(x for x in (c.news_urls or []) if x)
        u.update(x for x in (c.search_urls or []) if x)
    return u


def _article_trust_score(
    article: Article,
    *,
    grounding_score: float,
    in_conflict: bool,
) -> float:
    """Per-source 0–10 score aligned with overall grounding (transparent heuristic)."""
    t = 3.2 + 0.42 * grounding_score
    if article.provenance == "news_api":
        t += 0.55
    else:
        t += 0.25
    if article.published_at:
        t += 0.35
    else:
        t -= 0.45
    if in_conflict:
        t -= 2.4
    return max(0.0, min(10.0, round(t, 1)))


def verification_node(state: GraphState) -> dict:
    raw = state.get("retrieved_articles") or []
    articles = [Article.model_validate(a) for a in raw]
    cat_str = (
        state.get("retrieval_category")
        or state.get("selected_category")
        or NewsCategory.technology.value
    )
    min_conf = float(state.get("min_confidence") or 6.0)

    allowed_urls = [a.url for a in articles if a.url]
    news_only = [a for a in articles if a.provenance == "news_api"]
    search_only = [a for a in articles if a.provenance == "web_search"]

    conflicts: list[SourceConflict] = []
    notes_parts: list[str] = []

    if cat_str in (NewsCategory.technology.value, NewsCategory.finance.value):
        if news_only and search_only and _chat_model():
            llm = _chat_model()
            assert llm is not None
            structured = llm.with_structured_output(ConflictScan)
            bullet_news = "\n".join(
                f"- {a.title} | {a.url}" for a in news_only[:8]
            )
            bullet_search = "\n".join(
                f"- {a.title} | {a.url}" for a in search_only[:8]
            )
            sys = SystemMessage(
                content=(
                    "Compare NEWS_API bullets vs WEB_SEARCH bullets. "
                    "Record conflicts only for contradictory factual claims "
                    "(dates, numbers, opposing outcomes). "
                    "If uncertain, return empty conflicts. "
                    "Each conflict must reference URLs from the bullets."
                )
            )
            try:
                scan = structured.invoke(
                    [
                        sys,
                        HumanMessage(
                            content=(
                                f"Category: {cat_str}\n\nNEWS_API:\n{bullet_news}\n\n"
                                f"WEB_SEARCH:\n{bullet_search}"
                            )
                        ),
                    ]
                )
                conflicts = scan.conflicts
                if scan.notes:
                    notes_parts.append(scan.notes)
            except Exception:
                logger.exception("Conflict scan failed")
                notes_parts.append("Cross-reference scan skipped due to model error.")
        elif news_only and search_only:
            notes_parts.append(
                "Cross-reference between News API and web search requires OPENAI_API_KEY."
            )

    if not articles:
        notes_parts.append("No articles retrieved; synthesis must avoid factual story claims.")

    if not articles:
        score = 0.0
    else:
        score = _deterministic_grounding(articles, conflicts)
    below = score < min_conf
    notes_parts.append(
        f"Grounding score {score}/10 vs minimum {min_conf} for category '{cat_str}'."
    )
    notes_parts.append(f"Allowed source URLs ({len(allowed_urls)}): citation gating active.")

    conflict_urls = _urls_from_conflicts(conflicts)
    enriched: list[dict] = []
    for a in articles:
        ts = _article_trust_score(
            a,
            grounding_score=score,
            in_conflict=bool(a.url and a.url in conflict_urls),
        )
        d = a.model_dump(mode="json")
        d["trust_score"] = ts
        enriched.append(d)

    return {
        "retrieved_articles": enriched,
        "grounding_score": score,
        "below_confidence_threshold": below,
        "verification_notes": "\n".join(notes_parts),
        "source_conflicts": [c.model_dump(mode="json") for c in conflicts],
    }


def synthesis_node(state: GraphState) -> dict:
    llm = _chat_model()
    raw = state.get("retrieved_articles") or []
    articles = [Article.model_validate(a) for a in raw]
    cat = state.get("retrieval_category") or state.get("selected_category") or "technology"
    q = _last_human_text(state["messages"])
    score = float(state.get("grounding_score") or 0.0)
    below = bool(state.get("below_confidence_threshold"))
    conflicts = state.get("source_conflicts") or []
    tool_errors = state.get("tool_errors") or []

    min_bar = float(state.get("min_confidence") or 6.0)
    src_lines: list[str] = []
    for i, a in enumerate(articles[:15]):
        ts = a.trust_score
        tier = ""
        if ts is not None:
            ok = ts >= min_bar
            tier = (
                f" — trust **{ts}/10** ({'meets' if ok else 'below'} category minimum **{min_bar}**)"
            )
        src_lines.append(
            f"{i+1}. {a.title} — {a.source_name}{tier} — {a.url} — "
            f"published: {a.published_at or 'n/a'}"
        )
    sources_block = "\n".join(src_lines)

    if not llm:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Cannot synthesize: OPENAI_API_KEY missing.\n\n"
                        f"Sources would have been:\n{sources_block or '(none)'}"
                    )
                )
            ]
        }

    low_conf = ""
    if below:
        low_conf = (
            "\nIMPORTANT: Grounding score is BELOW the user's minimum confidence for this category. "
            "Use cautious language, avoid definitive claims, prefer quoting headlines, "
            "and prominently warn that evidence is thin or disputed.\n"
        )

    conflict_txt = ""
    if conflicts:
        conflict_txt = (
            "\nConflicting signals across News API vs web search:\n"
            + json.dumps(conflicts, indent=2)[:4000]
            + "\nPresent multiple perspectives with URLs where applicable.\n"
        )

    err_txt = ""
    if tool_errors:
        err_txt = "\nTool notices for transparency:\n- " + "\n- ".join(tool_errors[:5])

    nonempty_articles_rule = ""
    if articles:
        nonempty_articles_rule = (
            "If the Articles list below contains numbered rows (title + URL), you MUST summarize "
            "them using each title and description snippet—treat them as the retrieval result. "
            "Do not claim that headlines could not be retrieved or that URLs contain no usable "
            "information when those rows are present; at minimum restate each title faithfully "
            "and link it to its URL.\n"
        )

    sys = SystemMessage(
        content=(
            "You are NewsGenie. Answer using ONLY the provided sources for factual claims "
            "about real-world events. Every concrete claim must be traceable to a listed URL. "
            "Do not invent publication years, timelines, or historical framing that do not appear "
            "in the supplied article metadata or body summaries. "
            "If sources are empty, explain that nothing was retrieved, summarize any tool/diagnostic "
            "lines provided in the user message verbatim (short bullets), and suggest fixes "
            "(API keys, quotas, NEWS_MAX_ARTICLE_AGE_DAYS, NEWS_DROP_MISSING_PUBLISHED_AT, "
            "NEWSAPI_EVERYTHING_LANGUAGE=omit). "
            "Always end with a 'Sources' section repeating key outlets, **trust scores**, and URLs.\n"
            f"{nonempty_articles_rule}"
            f"{_NO_FAKE_CUTOFF_INSTRUCTION}\n"
            f"{low_conf}{conflict_txt}{err_txt}"
        )
    )

    diag_block = ""
    if not articles and tool_errors:
        diag_block = (
            "\n\nRetrieval diagnostics (you MUST surface these clearly to the user in short bullets):\n"
            + "\n".join(f"- {e}" for e in tool_errors[:12])
        )

    human = HumanMessage(
        content=(
            f"Category: {cat}\nUser request:\n{q}\n\n"
            f"Grounding score (0-10): {score}\n\nArticles:\n{sources_block or '(none)'}"
            f"{diag_block}"
        )
    )

    try:
        resp = llm.invoke([sys, human])
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        content = _scrub_cutoff_disclaimers(content)
    except Exception as e:
        logger.exception("Synthesis failed")
        content = (
            f"Synthesis failed ({e}). Here are raw sources instead:\n\n{sources_block}"
        )

    return {"messages": [AIMessage(content=content)]}


def general_chat_node(state: GraphState) -> dict:
    llm = _chat_model()
    msgs = list(state["messages"])
    if not llm:
        return {
            "messages": [
                AIMessage(
                    content="OPENAI_API_KEY is not configured; general chat is unavailable."
                )
            ]
        }
    sys = SystemMessage(
        content=(
            "You are a helpful assistant. This turn was classified as general (not live news). "
            "Be concise and clear. "
            f"{_NO_FAKE_CUTOFF_INSTRUCTION} "
            "This path does not inject live headlines; if the user needs up-to-the-minute news, "
            "say they should ask for news so retrieval tools can run—still without naming a training cutoff."
        )
    )
    try:
        resp = llm.invoke([sys] + msgs[-12:])
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        content = _scrub_cutoff_disclaimers(content)
    except Exception as e:
        logger.exception("General chat failed")
        content = f"The model request failed: {e}"
    return {"messages": [AIMessage(content=content)]}


def stub_router_intent(text: str) -> str:
    """Lightweight heuristic for tests when LLM is unavailable."""
    t = text.lower()
    news_kw = (
        "news",
        "headline",
        "breaking",
        "stock",
        "market",
        "sport",
        "score",
        "tech ",
        "finance",
        "earnings",
        "today",
    )
    if message_should_use_news_path(text):
        return "news"
    if any(k in t for k in news_kw):
        return "news"
    return "general"
