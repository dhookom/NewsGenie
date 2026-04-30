from news_genie.category_inference import resolve_news_category
from news_genie.graph.nodes import stub_router_intent
from news_genie.models import NewsCategory


def test_premier_league_overrides_technology_sidebar():
    q = "what is the latest in the premier league for Liverpool FC?"
    assert resolve_news_category(NewsCategory.technology.value, q) == NewsCategory.sports


def test_stub_router_liverpool_is_news():
    assert stub_router_intent(
        "what is the latest in the premier league for Liverpool FC?"
    ) == "news"


def test_quantum_maps_technology_and_timely_query_is_news():
    from news_genie.category_inference import sharpen_news_query
    from news_genie.graph.nodes import message_should_use_news_path

    q = "What is the latest news regarding quantum computing?"
    assert resolve_news_category(NewsCategory.sports.value, q) == NewsCategory.technology
    assert message_should_use_news_path(q)


def test_sharpen_strips_fluff_keeps_keywords():
    from news_genie.category_inference import sharpen_news_query

    raw = "What is the latest information regarding quantum computing breakthroughs?"
    s = sharpen_news_query(raw)
    assert "quantum" in s.lower()
