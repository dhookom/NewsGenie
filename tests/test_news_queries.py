"""Helpers that broaden NewsAPI recall for niche queries."""

from news_genie.tools.news_client import _extra_everything_queries, _loose_keyword_or_query


def test_extra_query_env_ai_datacenters():
    q = "environmental impact of AI datacenters"
    alt = _extra_everything_queries(q)
    assert len(alt) == 1
    assert "data center" in alt[0].lower()
    assert "climate" in alt[0].lower()


def test_loose_keyword_or_query_extracts_terms():
    q = "the environmental impact of AI datacenters"
    loose = _loose_keyword_or_query(q)
    assert loose is not None
    assert " OR " in loose
    assert "environmental" in loose

