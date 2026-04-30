from datetime import datetime, timezone

from news_genie.models import Article
from news_genie.tools.freshness import filter_articles_max_age, published_utc


def test_filter_drops_ancient_and_optionally_undated():
    now = datetime(2026, 4, 30, 12, 0, 0, tzinfo=timezone.utc)
    recent = Article(
        title="r",
        url="https://a.example/x",
        published_at="2026-04-29T10:00:00Z",
        provenance="news_api",
    )
    old = Article(
        title="o",
        url="https://b.example/y",
        published_at="2023-01-01T10:00:00Z",
        provenance="news_api",
    )
    nodate = Article(
        title="n",
        url="https://c.example/z",
        published_at=None,
        provenance="news_api",
    )
    kept = filter_articles_max_age(
        [recent, old, nodate],
        max_age_days=21,
        drop_missing_published_at=True,
        now=now,
    )
    assert kept == [recent]


def test_web_search_undated_kept_when_drop_missing():
    now = datetime(2026, 4, 30, tzinfo=timezone.utc)
    ws = Article(
        title="w",
        url="https://news.example/w",
        published_at=None,
        provenance="web_search",
    )
    kept = filter_articles_max_age(
        [ws],
        max_age_days=7,
        drop_missing_published_at=True,
        now=now,
    )
    assert kept == [ws]


def test_date_only_published_at_parses():
    assert published_utc("2026-04-28") is not None
