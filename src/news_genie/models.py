from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from urllib.parse import urlparse

from pydantic import BaseModel, Field


class NewsCategory(str, Enum):
    technology = "technology"
    finance = "finance"
    sports = "sports"


def newsapi_category(cat: NewsCategory) -> str:
    """Map LMS categories to NewsAPI.org category slugs."""
    if cat is NewsCategory.finance:
        return "business"
    return cat.value


ArticleProvenance = Literal["news_api", "web_search"]


class Article(BaseModel):
    title: str
    url: str = Field(..., description="Canonical article or result URL")
    source_name: str = ""
    published_at: Optional[str] = None
    description: Optional[str] = None
    provenance: ArticleProvenance = "news_api"
    trust_score: Optional[float] = Field(
        default=None,
        description="0–10 heuristic trust assigned during verification (provenance, grounding, conflicts).",
    )

    def domain_hint(self) -> str:
        try:
            h = urlparse(self.url).hostname or ""
            return h.lower().removeprefix("www.")
        except Exception:
            return ""


class SourceConflict(BaseModel):
    summary: str
    news_api_angle: Optional[str] = None
    web_search_angle: Optional[str] = None
    news_urls: list[str] = Field(default_factory=list)
    search_urls: list[str] = Field(default_factory=list)


DEFAULT_MIN_CONFIDENCE_BY_CATEGORY: dict[str, float] = {
    NewsCategory.sports.value: 4.0,
    NewsCategory.technology.value: 6.0,
    NewsCategory.finance.value: 8.0,
}
