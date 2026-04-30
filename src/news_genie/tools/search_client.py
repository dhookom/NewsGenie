from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

from news_genie.config import get_settings
from news_genie.models import Article, NewsCategory
from news_genie.category_inference import sharpen_news_query
from news_genie.tools.article_quality import filter_retrieval_articles
from news_genie.tools.freshness import filter_articles_max_age

logger = logging.getLogger(__name__)


def tavily_search_news(
    category: NewsCategory,
    user_query: str,
    *,
    timeout: float = 25.0,
) -> Tuple[list[Article], Optional[str]]:
    """Fallback web search mapped to Article-shaped rows."""
    settings = get_settings()
    key = settings["tavily_api_key"]
    if not key:
        return [], "TAVILY_API_KEY is not set (needed for web search fallback)."

    try:
        from tavily import TavilyClient  # type: ignore import-not-found
    except ImportError:
        return [], "tavily-python is not installed."

    topic = f"{category.value} news"
    raw_q = user_query.strip() or topic
    focused = sharpen_news_query(raw_q) or raw_q
    search_query = f"{topic}: {focused}"

    client = TavilyClient(api_key=key)
    max_age = int(settings["news_max_article_age_days"])
    max_results = min(int(settings["max_articles_for_llm"]), 15)

    def _run_search(topic: Optional[str]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "query": search_query,
            "search_depth": "advanced",
            "days": min(max_age, 90),
            "max_results": max_results,
            "timeout": timeout,
        }
        if topic:
            kwargs["topic"] = topic
        return client.search(**kwargs)

    try:
        resp: dict[str, Any] = _run_search("news")
        results = resp.get("results") or []
        if not results:
            resp = _run_search("general")
            results = resp.get("results") or []
    except Exception as e:
        logger.exception("Tavily search failed")
        return [], f"Web search failed: {e}"
    articles: list[Article] = []
    for row in results:
        url = row.get("url") or ""
        if not url:
            continue
        pub = (
            row.get("published_date")
            or row.get("published_time")
            or row.get("publishedDate")
        )
        if isinstance(pub, str):
            pub_s = pub
        else:
            pub_s = None
        articles.append(
            Article(
                title=row.get("title") or "Search result",
                url=url,
                source_name="Web search",
                published_at=pub_s,
                description=row.get("content"),
                provenance="web_search",
            )
        )
    blocked = tuple(get_settings()["news_blocked_domain_substr"])
    articles, qual_notes = filter_retrieval_articles(
        articles,
        blocked_domain_substrings=blocked,
    )
    extra_note = "; ".join(qual_notes) if qual_notes else None
    articles = filter_articles_max_age(
        articles,
        max_age_days=max_age,
        drop_missing_published_at=bool(settings["news_drop_missing_published_at"]),
    )
    cap = int(settings["max_articles_for_llm"])
    return articles[:cap], extra_note
