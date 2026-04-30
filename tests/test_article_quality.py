from news_genie.models import Article
from news_genie.tools.article_quality import (
    filter_retrieval_articles,
    url_looks_like_category_hub,
    url_looks_like_sports_hub,
)


def test_hub_detection_common_fronts():
    assert url_looks_like_category_hub("https://www.reuters.com/technology")
    assert url_looks_like_category_hub("https://www.cnbc.com/technology/")
    assert url_looks_like_category_hub("https://www.bbc.co.uk/news/technology")
    assert not url_looks_like_category_hub(
        "https://www.reuters.com/technology/chip-stocks-rise-2025-04-01/"
    )


def test_filter_drops_hubs():
    rows = [
        Article(title="Tech", url="https://example.com/technology", source_name="x"),
        Article(title="Story", url="https://example.com/technology/a-real-slug", source_name="x"),
    ]
    kept, notes = filter_retrieval_articles(rows, blocked_domain_substrings=())
    assert len(kept) == 1
    assert kept[0].title == "Story"
    assert notes and "hub" in notes[0].lower()


def test_sports_hub_detection():
    assert url_looks_like_sports_hub(
        "https://www.bbc.co.uk/sport/football/teams/liverpool"
    )
    assert url_looks_like_sports_hub(
        "https://www.liverpoolecho.co.uk/all-about/liverpool-fc/"
    )
    assert url_looks_like_sports_hub("https://www.newsnow.com/us/Sports/Soccer/foo")
    assert url_looks_like_sports_hub("https://www.skysports.com/liverpool")
    assert url_looks_like_sports_hub(
        "https://www.skysports.com/football/live-blog/11669/123/foo"
    )
    assert not url_looks_like_sports_hub(
        "https://www.skysports.com/football/news/12345678/liverpool-open-talks"
    )


def test_liverpool_fc_query_drops_topic_hubs():
    rows = [
        Article(title="BBC team", url="https://www.bbc.co.uk/sport/football/teams/liverpool"),
        Article(title="Echo hub", url="https://www.liverpoolecho.co.uk/all-about/liverpool-fc"),
        Article(title="Story", url="https://www.skysports.com/football/news/999/reds-sign-player"),
    ]
    kept, _notes = filter_retrieval_articles(rows, blocked_domain_substrings=())
    assert len(kept) == 1
    assert "news/999" in kept[0].url
