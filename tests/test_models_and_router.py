from news_genie.graph.nodes import message_should_use_news_path, stub_router_intent
from news_genie.models import Article, NewsCategory, newsapi_category


def test_newsapi_category_maps_finance_to_business():
    assert newsapi_category(NewsCategory.finance) == "business"
    assert newsapi_category(NewsCategory.technology) == "technology"


def test_article_domain_hint():
    a = Article(title="t", url="https://www.example.com/a", source_name="x")
    assert a.domain_hint() == "example.com"


def test_stub_router_news_vs_general():
    assert stub_router_intent("Latest breaking tech headlines today") == "news"
    assert stub_router_intent("What is the capital of France?") == "general"


def test_coach_sacking_question_routes_news():
    q = "when will Arne Slot be sacked?"
    assert message_should_use_news_path(q)
    assert stub_router_intent(q) == "news"


def test_industry_outlook_question_routes_news():
    q = (
        "why are CPU manufacturers thinking AI Inference will increase their business "
        "in the next year"
    )
    assert message_should_use_news_path(q)


def test_scrub_training_cutoff_sentence():
    from news_genie.graph import nodes

    raw = (
        "As of my last update in October 2023, there is no official information. "
        "Check reputable outlets."
    )
    out = nodes._scrub_cutoff_disclaimers(raw)
    assert "October 2023" not in out
    assert "last update" not in out.lower()


def test_default_confidence_ordering():
    from news_genie.models import DEFAULT_MIN_CONFIDENCE_BY_CATEGORY

    s = DEFAULT_MIN_CONFIDENCE_BY_CATEGORY[NewsCategory.sports.value]
    t = DEFAULT_MIN_CONFIDENCE_BY_CATEGORY[NewsCategory.technology.value]
    f = DEFAULT_MIN_CONFIDENCE_BY_CATEGORY[NewsCategory.finance.value]
    assert s < t < f
