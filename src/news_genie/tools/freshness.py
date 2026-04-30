"""Recency helpers — NewsAPI/Tavily occasionally return undated or very old rows."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from news_genie.models import Article


def published_utc(iso: Optional[str]) -> Optional[datetime]:
    if not iso:
        return None
    s = iso.strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        pass
    try:
        if len(s) >= 10 and s[4] == "-" and s[7] == "-":
            return datetime.fromisoformat(s[:10]).replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    return None


def filter_articles_max_age(
    articles: list[Article],
    *,
    max_age_days: int,
    drop_missing_published_at: bool,
    now: Optional[datetime] = None,
) -> list[Article]:
    """Keep articles with published_at >= now - max_age_days; optionally drop undated rows."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=max(1, max_age_days))
    out: list[Article] = []
    for a in articles:
        dt = published_utc(a.published_at)
        if dt is None:
            if drop_missing_published_at and a.provenance != "web_search":
                continue
            out.append(a)
            continue
        if dt >= cutoff:
            out.append(a)
    return out
