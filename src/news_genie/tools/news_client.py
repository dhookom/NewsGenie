from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Tuple

import httpx

from news_genie.config import get_settings
from news_genie.category_inference import sharpen_news_query
from news_genie.models import Article, NewsCategory, newsapi_category
from news_genie.tools.article_quality import filter_retrieval_articles
from news_genie.tools.freshness import filter_articles_max_age

logger = logging.getLogger(__name__)

_CACHE: dict[tuple[str, str, str], tuple[float, list[Article]]] = {}

# Default broad queries when the user did not type keywords (NewsAPI /everything needs q).
_CATEGORY_SEARCH_Q: dict[NewsCategory, str] = {
    NewsCategory.technology: "technology OR software OR artificial intelligence",
    NewsCategory.finance: "finance OR economy OR stock market OR business",
    NewsCategory.sports: "sports OR football OR Premier League OR NBA OR NFL",
}


def _everything_query(category: NewsCategory, query: Optional[str]) -> str:
    if query and query.strip():
        return query.strip()
    return _CATEGORY_SEARCH_Q[category]


# NewsAPI `q` is strict: AND-like full sentences often miss. OR-recall helps.
_ENV_IMPACT = re.compile(
    r"\b("
    r"environmental|environment|climate|carbon|sustainability|"
    r"greenhouse|\bemissions?\b|energy|water\s+use|power\s+(?:use|consumption)|"
    r"drought|cooling"
    r")\b",
    re.IGNORECASE,
)
_DATACENTER = re.compile(
    r"\b("
    r"datacent(?:er|re)s?|data\s+cent(?:er|re)s?|data\s+centres?|"
    r"\bservers?\b|\bcloud\s+computing\b"
    r")\b",
    re.IGNORECASE,
)
_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "any",
        "can",
        "had",
        "her",
        "was",
        "one",
        "our",
        "out",
        "has",
        "have",
        "been",
        "were",
        "said",
        "what",
        "when",
        "with",
        "from",
        "that",
        "this",
        "will",
        "your",
        "how",
        "does",
        "did",
        "get",
        "may",
        "use",
        "using",
        "into",
        "than",
        "then",
        "some",
        "such",
        "about",
        "their",
        "them",
        "these",
        "those",
        "very",
        "just",
        "more",
        "most",
        "also",
        "only",
        "over",
        "being",
        "both",
        "other",
        "which",
        "who",
        "its",
    }
)


def _extra_everything_queries(needle: str) -> list[str]:
    if not needle or len(needle) < 8:
        return []
    n = needle.strip()
    out: list[str] = []
    if (_ENV_IMPACT.search(n) or re.search(r"\bimpact\b", n, re.I)) and (
        _DATACENTER.search(n) or re.search(r"\bAI\b", n, re.I)
    ):
        out.append(
            '("data center" OR datacenter OR datacentre OR "data centres") AND '
            "(artificial intelligence OR AI OR machine learning OR LLM) AND "
            "(environment OR environmental OR climate OR carbon OR energy OR "
            "sustainability OR emissions OR water OR cooling OR power)"
        )
    return out


def _loose_keyword_or_query(needle: str) -> Optional[str]:
    raw = (needle or "").lower()
    tokens = [
        p
        for p in re.split(r"[^\w+/]+", raw)
        if len(p) > 2 and p not in _STOP_WORDS and not p.isdigit()
    ]
    if len(tokens) < 3:
        return None
    unique: list[str] = []
    seen_t: set[str] = set()
    for tok in tokens:
        if tok not in seen_t:
            seen_t.add(tok)
            unique.append(tok)
    if len(unique) < 3:
        return None
    return " OR ".join(unique[:10])


def _headline_slugs_to_try(primary_slug: str) -> list[str]:
    extra = ("science", "general", "business", "health")
    seen = {primary_slug}
    order = [primary_slug]
    for s in extra:
        if s not in seen:
            seen.add(s)
            order.append(s)
    return order


def _published_dt(iso: Optional[str]) -> datetime:
    if not iso:
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


def _sort_newest_first(articles: list[Article]) -> list[Article]:
    return sorted(articles, key=lambda a: _published_dt(a.published_at), reverse=True)


def _dedupe_urls(articles: list[Article]) -> list[Article]:
    seen: set[str] = set()
    out: list[Article] = []
    for a in articles:
        if not a.url or a.url in seen:
            continue
        seen.add(a.url)
        out.append(a)
    return out


def _articles_from_newsapi_payload(raw_list: list[Any]) -> list[Article]:
    articles: list[Article] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        u = item.get("url") or ""
        if not u or u == "https://removed.com":
            continue
        articles.append(
            Article(
                title=item.get("title") or "Untitled",
                url=u,
                source_name=(item.get("source") or {}).get("name") or "",
                published_at=item.get("publishedAt"),
                description=item.get("description"),
                provenance="news_api",
            )
        )
    return articles


def _cache_get(key: tuple[str, str, str]) -> Optional[list[Article]]:
    ttl = get_settings()["news_cache_ttl_seconds"]
    if ttl <= 0:
        return None
    hit = _CACHE.get(key)
    if not hit:
        return None
    ts, articles = hit
    if time.monotonic() - ts > ttl:
        del _CACHE[key]
        return None
    return articles


def _cache_set(key: tuple[str, str, str], articles: list[Article]) -> None:
    ttl = get_settings()["news_cache_ttl_seconds"]
    if ttl <= 0:
        return
    _CACHE[key] = (time.monotonic(), articles)


def _fetch_everything(
    hc: httpx.Client,
    *,
    api_key: str,
    q: str,
    days_back: int,
    page_size: int,
    language: Optional[str],
) -> Tuple[list[Article], Optional[str]]:
    now = datetime.now(timezone.utc)
    window = max(1, days_back)
    from_day = (now - timedelta(days=window)).date().isoformat()
    to_day = now.date().isoformat()
    params: dict[str, Any] = {
        "q": q,
        "from": from_day,
        "to": to_day,
        "sortBy": "publishedAt",
        "pageSize": min(page_size, 100),
        "apiKey": api_key,
    }
    if language:
        params["language"] = language
    r = hc.get("https://newsapi.org/v2/everything", params=params)
    if r.status_code == 429:
        return [], "News API rate limited; try again shortly."
    if not r.is_success:
        return [], f"News API /everything HTTP {r.status_code}: {r.text[:200]}"
    data = r.json()
    if data.get("status") != "ok":
        return [], data.get("message") or "News API /everything returned non-ok status"
    raw_list = data.get("articles") or []
    return _articles_from_newsapi_payload(raw_list), None


def _fetch_top_headlines(
    hc: httpx.Client,
    *,
    api_key: str,
    slug: str,
    query: Optional[str],
    page_size: int,
) -> Tuple[list[Article], Optional[str]]:
    params: dict[str, Any] = {
        "category": slug,
        "apiKey": api_key,
        "pageSize": min(page_size, 100),
        "language": "en",
    }
    if query:
        params["q"] = query
    r = hc.get("https://newsapi.org/v2/top-headlines", params=params)
    if r.status_code == 429:
        return [], "News API rate limited; try again shortly."
    if not r.is_success:
        return [], f"News API /top-headlines HTTP {r.status_code}: {r.text[:200]}"
    data = r.json()
    if data.get("status") != "ok":
        return [], data.get("message") or "News API /top-headlines returned non-ok status"
    raw_list = data.get("articles") or []
    return _articles_from_newsapi_payload(raw_list), None


def _finalize_recency(
    raw: list[Article],
    *,
    max_age: int,
    drop_missing: bool,
    cap: int,
) -> Tuple[list[Article], bool]:
    raw = _dedupe_urls(_sort_newest_first(raw))
    if not raw:
        return [], False
    tiers = [
        (max_age, drop_missing),
        (max(max_age * 2, 35), False),
        (90, False),
    ]
    for i, (age_d, drop) in enumerate(tiers):
        filt = filter_articles_max_age(
            raw,
            max_age_days=max(1, age_d),
            drop_missing_published_at=drop,
        )
        if filt:
            return filt[:cap], i > 0
    return [], False


def fetch_top_headlines(
    category: NewsCategory,
    query: Optional[str] = None,
    *,
    client: Optional[httpx.Client] = None,
    timeout: float = 15.0,
) -> Tuple[list[Article], Optional[str]]:
    """Multi-strategy NewsAPI fetch with recency cascade and broader fallbacks."""
    settings = get_settings()
    api_key = settings["news_api_key"]
    if not api_key:
        return [], "NEWS_API_KEY is not set. Add a key from https://newsapi.org"

    slug = newsapi_category(category)
    needle = sharpen_news_query(query) if (query and query.strip()) else ""
    query_for_api = needle if needle else ((query or "").strip() or None)
    q_everything = _everything_query(category, query_for_api)
    lang = (settings["newsapi_everything_language"] or "").strip()
    lang_opt: Optional[str] = lang if lang else None

    cache_key = ("ev8", slug, q_everything.strip().lower(), lang or "all")
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached, None

    prefer_everything = bool(settings["newsapi_prefer_everything"])
    days_back = int(settings["news_recency_days"])
    max_age = int(settings["news_max_article_age_days"])
    # Fetch through `from=` at least as far back as post-filters allow; using min() previously
    # capped the API window at NEWS_RECENCY_DAYS and hid older-but-valid hits (e.g. 8–21 days).
    api_window = max(1, max(days_back, max_age))
    page_size = min(int(settings["max_articles_for_llm"]) + 16, 50)
    cap = int(settings["max_articles_for_llm"])
    drop_missing = bool(settings["news_drop_missing_published_at"])

    cat_default = _CATEGORY_SEARCH_Q[category]

    own_client = client is None
    hc = client or httpx.Client(timeout=timeout)

    try:
        backoff = 1.0
        last_err: Optional[str] = None
        for attempt in range(3):
            try:
                merged_raw: list[Article] = []
                err_parts: list[str] = []

                if prefer_everything:
                    ev, eev = _fetch_everything(
                        hc,
                        api_key=api_key,
                        q=q_everything,
                        days_back=api_window,
                        page_size=page_size,
                        language=lang_opt,
                    )
                    merged_raw.extend(ev)
                    if eev:
                        err_parts.append(eev)

                    if not merged_raw and q_everything.strip() != cat_default.strip():
                        broad_q = f"({q_everything}) OR ({cat_default})"
                        ev2, eev2 = _fetch_everything(
                            hc,
                            api_key=api_key,
                            q=broad_q,
                            days_back=api_window,
                            page_size=page_size,
                            language=lang_opt,
                        )
                        merged_raw.extend(ev2)
                        if eev2:
                            err_parts.append(f"/everything OR-query: {eev2}")

                    if not merged_raw and lang_opt:
                        ev3, eev3 = _fetch_everything(
                            hc,
                            api_key=api_key,
                            q=q_everything,
                            days_back=api_window,
                            page_size=page_size,
                            language=None,
                        )
                        merged_raw.extend(ev3)
                        if eev3:
                            err_parts.append(f"/everything multilingual retry: {eev3}")

                    if not merged_raw:
                        for alt_q in _extra_everything_queries(needle):
                            eva, eeva = _fetch_everything(
                                hc,
                                api_key=api_key,
                                q=alt_q,
                                days_back=api_window,
                                page_size=page_size,
                                language=lang_opt,
                            )
                            merged_raw.extend(eva)
                            if eeva:
                                err_parts.append(f"/everything niche broaden: {eeva}")
                            if merged_raw:
                                break

                    loose_kw: Optional[str] = None
                    if not merged_raw and needle:
                        loose_kw = _loose_keyword_or_query(needle)
                    if not merged_raw and loose_kw:
                        loose_l = loose_kw.strip().lower()
                        skip_loose = {
                            q_everything.strip().lower(),
                            cat_default.strip().lower(),
                        }
                        if loose_l not in skip_loose:
                            evl, eevl = _fetch_everything(
                                hc,
                                api_key=api_key,
                                q=loose_kw,
                                days_back=api_window,
                                page_size=page_size,
                                language=lang_opt,
                            )
                            merged_raw.extend(evl)
                            if eevl:
                                err_parts.append(f"/everything OR-keywords: {eevl}")

                    if not merged_raw and lang_opt and loose_kw:
                        loose_l = loose_kw.strip().lower()
                        skip_loose = {
                            q_everything.strip().lower(),
                            cat_default.strip().lower(),
                        }
                        if loose_l not in skip_loose:
                            evlm, eevlm = _fetch_everything(
                                hc,
                                api_key=api_key,
                                q=loose_kw,
                                days_back=api_window,
                                page_size=page_size,
                                language=None,
                            )
                            merged_raw.extend(evlm)
                            if eevlm:
                                err_parts.append(
                                    f"/everything OR-keywords multilingual: {eevlm}"
                                )

                if not merged_raw:
                    for hs in _headline_slugs_to_try(slug):
                        th, eth = _fetch_top_headlines(
                            hc,
                            api_key=api_key,
                            slug=hs,
                            query=query_for_api,
                            page_size=page_size,
                        )
                        merged_raw.extend(th)
                        if eth:
                            err_parts.append(f"/top-headlines {hs}: {eth}")
                        if merged_raw:
                            break

                if not merged_raw:
                    for hs in _headline_slugs_to_try(slug):
                        th2, eth2 = _fetch_top_headlines(
                            hc,
                            api_key=api_key,
                            slug=hs,
                            query=None,
                            page_size=page_size,
                        )
                        merged_raw.extend(th2)
                        if eth2:
                            err_parts.append(f"/top-headlines {hs} category-only: {eth2}")
                        if merged_raw:
                            break

                merged_raw, qual_notes = filter_retrieval_articles(
                    merged_raw,
                    blocked_domain_substrings=tuple(
                        settings["news_blocked_domain_substr"]
                    ),
                )
                err_parts.extend(qual_notes)

                merged, used_relaxed = _finalize_recency(
                    merged_raw,
                    max_age=max_age,
                    drop_missing=drop_missing,
                    cap=cap,
                )

                if merged:
                    _cache_set(cache_key, merged)
                    hint: Optional[str] = None
                    if used_relaxed:
                        hint = (
                            "Recency fallback: stricter filters removed every article; "
                            "showing matches within an expanded date window. "
                            "Adjust NEWS_MAX_ARTICLE_AGE_DAYS or NEWS_DROP_MISSING_PUBLISHED_AT if needed."
                        )
                    return merged, hint

                raw_n = len(_dedupe_urls(_sort_newest_first(merged_raw)))
                last_err = "; ".join(err_parts) if err_parts else "News API returned no rows."
                if raw_n > 0:
                    last_err += (
                        f" Received {raw_n} articles before filtering but none passed "
                        f"NEWS_MAX_ARTICLE_AGE_DAYS={max_age} "
                        f"(missing dates dropped={drop_missing})."
                    )

                time.sleep(backoff)
                backoff *= 2
            except httpx.TimeoutException:
                last_err = "News API request timed out."
                time.sleep(backoff)
                backoff *= 2
            except httpx.RequestError as e:
                last_err = f"News API network error: {e}"
                break
        return [], last_err
    finally:
        if own_client:
            hc.close()


def clear_news_cache() -> None:
    _CACHE.clear()
