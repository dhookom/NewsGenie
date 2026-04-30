from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Load `.env` from project root (parent of `src/`), then cwd — works for Streamlit and Docker WORKDIR=/app.
_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env")
load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_newsapi_lang(raw: str) -> str:
    """Return ISO language for NewsAPI `language=` or '' to omit (broader results)."""
    v = (raw or "").strip().lower()
    if v in ("", "none", "omit", "off"):
        return ""
    return raw.strip()


def _blocked_domain_substrings() -> tuple[str, ...]:
    raw = os.getenv("NEWS_BLOCKED_DOMAIN_SUBSTR", "")
    return tuple(x.strip().lower() for x in raw.split(",") if x.strip())


@lru_cache
def get_settings() -> dict[str, str | bool | int]:
    port = int(os.getenv("STREAMLIT_SERVER_PORT", "8555"))
    if port in (8501, 8502):
        raise ValueError(
            "STREAMLIT_SERVER_PORT must not be 8501 or 8502 per deployment policy."
        )
    return {
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        "openai_model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "news_api_key": os.getenv("NEWS_API_KEY", ""),
        "tavily_api_key": os.getenv("TAVILY_API_KEY", ""),
        "redis_url": os.getenv("REDIS_URL", ""),
        "use_redis_checkpointer": _env_bool("USE_REDIS_CHECKPOINTER", True),
        "news_cache_ttl_seconds": int(os.getenv("NEWS_CACHE_TTL_SECONDS", "120")),
        "max_articles_for_llm": int(os.getenv("MAX_ARTICLES_FOR_LLM", "12")),
        "streamlit_server_port": port,
        "newsapi_prefer_everything": _env_bool("NEWSAPI_PREFER_EVERYTHING", True),
        "news_recency_days": int(os.getenv("NEWS_RECENCY_DAYS", "7")),
        "news_max_article_age_days": int(os.getenv("NEWS_MAX_ARTICLE_AGE_DAYS", "21")),
        "news_drop_missing_published_at": _env_bool("NEWS_DROP_MISSING_PUBLISHED_AT", True),
        "show_newsapi_freshness_hint": _env_bool("SHOW_NEWSAPI_FRESHNESS_HINT", True),
        "newsapi_everything_language": _normalize_newsapi_lang(
            os.getenv("NEWSAPI_EVERYTHING_LANGUAGE", "en")
        ),
        "news_blocked_domain_substr": _blocked_domain_substrings(),
    }

