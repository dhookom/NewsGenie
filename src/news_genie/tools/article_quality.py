"""Drop category front-pages and blocked hosts so synthesis sees story-level URLs."""

from __future__ import annotations

from urllib.parse import urlparse

from news_genie.models import Article

# Final URL path segment that is only a vertical name → usually not a story.
_HUB_LAST = frozenset(
    {
        "technology",
        "tech",
        "business",
        "sport",
        "sports",
        "science",
        "finance",
        "world",
        "politics",
        "economy",
        "markets",
        "health",
        "culture",
        "media",
    }
)

_SECTION_PREFIX = frozenset({"news", "topic", "topics", "category", "section"})

# Sky Sports–style single-segment club landing paths (not …/football/news/… stories).
_SKY_STYLE_TEAM_SLUG = frozenset(
    {
        "liverpool",
        "arsenal",
        "chelsea",
        "tottenham-hotspur",
        "tottenham",
        "everton",
        "manchester-united",
        "manchester-city",
        "man-utd",
        "man-city",
        "west-ham-united",
        "west-ham",
        "fulham",
        "brentford",
        "crystal-palace",
        "aston-villa",
        "newcastle-united",
        "brighton-and-hove-albion",
        "brighton",
        "wolves",
        "wolverhampton-wanderers",
        "nottingham-forest",
        "afc-bournemouth",
        "bournemouth",
        "leeds-united",
        "leicester-city",
        "southampton",
        "ipswich-town",
    }
)


def _path_parts(url: str) -> list[str]:
    try:
        raw = urlparse(url).path.strip("/")
        if not raw:
            return []
        return [p.lower() for p in raw.split("/") if p]
    except Exception:
        return []


def url_looks_like_category_hub(url: str) -> bool:
    """True if URL points at a section front (no article slug), not a specific piece."""
    parts = _path_parts(url)
    if not parts:
        return True
    last = parts[-1]
    if len(parts) == 1 and last in _HUB_LAST:
        return True
    if len(parts) == 2:
        if parts[0] in _SECTION_PREFIX and last in _HUB_LAST:
            return True
        if parts[0] in _HUB_LAST and last in _HUB_LAST:
            return True
    return False


def url_looks_like_sports_hub(url: str) -> bool:
    """Team pages, live blogs, and aggregators — usually not a single news story."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        path_l = (parsed.path or "").lower()
        parts = _path_parts(url)
    except Exception:
        return False

    if "newsnow.com" in host:
        return True

    if host.endswith("bbc.co.uk") or host.endswith("bbc.com"):
        if "/sport/football/teams/" in path_l:
            return True

    # Reach / regional topic hubs (e.g. /all-about/liverpool-fc).
    if parts and parts[0] == "all-about":
        return True

    if "espn.com" in host and "/soccer/team/" in path_l:
        return True

    if ("theathletic.com" in host or "nytimes.com" in host) and "/team/" in path_l:
        if "athletic" in path_l or "/football/" in path_l:
            return True

    if "skysports.com" in host:
        if "/live-blog/" in path_l:
            return True
        if len(parts) == 1 and parts[0] in _SKY_STYLE_TEAM_SLUG:
            return True

    return False


def url_should_drop_as_hub(url: str) -> bool:
    return url_looks_like_category_hub(url) or url_looks_like_sports_hub(url)


def _host_matches_blocked(hostname: str, blocked: tuple[str, ...]) -> bool:
    h = hostname.lower()
    return any(b and b in h for b in blocked)


def filter_retrieval_articles(
    articles: list[Article],
    *,
    blocked_domain_substrings: tuple[str, ...] = (),
) -> tuple[list[Article], list[str]]:
    """Remove hubs and blocked hosts; return notes for tool_errors transparency."""
    out: list[Article] = []
    dropped_hub = 0
    dropped_block = 0
    for a in articles:
        try:
            host = urlparse(a.url).hostname or ""
        except Exception:
            host = ""
        if blocked_domain_substrings and _host_matches_blocked(
            host, blocked_domain_substrings
        ):
            dropped_block += 1
            continue
        if url_should_drop_as_hub(a.url):
            dropped_hub += 1
            continue
        out.append(a)
    notes: list[str] = []
    if dropped_hub:
        notes.append(
            f"Dropped {dropped_hub} section/team-hub URL(s) (not article-level links)."
        )
    if dropped_block:
        notes.append(
            f"Dropped {dropped_block} source row(s) matching NEWS_BLOCKED_DOMAIN_SUBSTR."
        )
    return out, notes
