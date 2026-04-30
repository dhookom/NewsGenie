"""Map user wording + sidebar to the NewsAPI/Tavily vertical actually being queried."""

from __future__ import annotations

import re

from news_genie.models import NewsCategory

_SPORTS = re.compile(
    r"\b("
    r"premier league|champions league|europa league|fac cup|world cup|"
    r"liverpool fc|\blfc\b|\bliverpool\b|"
    r"manchester city|manchester united|\bman utd\b|"
    r"\barsenal\b|chelsea\b|tottenham|\bspurs\b|everton|"
    r"real madrid|barcelona|bayern|serie a|bundesliga|la liga|"
    r"\bnba\b|\bnfl\b|\bnhl\b|\bmlb\b|super bowl|olympics"
    r")\b",
    re.IGNORECASE,
)

_FINANCE = re.compile(
    r"\b("
    r"s&p\s*500|nasdaq|dow jones|interest rates?\b|federal reserve|\bfed\b|"
    r"\bearnings\b|\bstocks?\b|\bshares?\b|ftse|crypto\b|bitcoin\b"
    r")\b",
    re.IGNORECASE,
)

_TECH = re.compile(
    r"\b("
    r"quantum computing|quantum\s+(?:computer|chip|processor)|\bqubits?\b|"
    r"\bai\b|machine learning|chatgpt|openai|anthropic|claude\b|"
    r"google\s*gemini|\bllm\b|semiconductor|\bgpu\b|\bcpu\b|"
    r"nvidia|intel\b|apple silicon|cybersecurity|ransomware"
    r")\b",
    re.IGNORECASE,
)


def sharpen_news_query(raw: str) -> str:
    """Strip chatty prefixes so NewsAPI `q=` stays keyword-heavy (full sentences often return 0 hits)."""
    t = (raw or "").strip()
    if not t:
        return ""
    original = t
    t = re.sub(
        r"(?i)^(what(?:'s| is| are)|could you|can you|please|tell me|give me|"
        r"i(?:'|')?d like to know|i want to know)\s*[,:]?\s*",
        "",
        t,
    )
    t = re.sub(
        r"(?i)^(find|show|get)\s+(me\s+)?(the\s+)?",
        "",
        t,
    )
    t = re.sub(
        r"(?i)\b(the\s+)?(latest|most recent|current)\s+(information|updates?|news|developments?)\s+"
        r"(on|about|around|regarding)\s+",
        "",
        t,
    )
    t = re.sub(
        r"(?i)\b(any\s+)?(new\s+)?(updates?|news)\s+(on|about|for)\s+",
        "",
        t,
    )
    t = re.sub(r"\s+", " ", t).strip("?.! ")
    t = re.sub(r"(?i)^(the|a|an)\s+", "", t)
    if not t:
        return original[:280]
    return t[:280]


def resolve_news_category(sidebar_value: str | None, user_message: str) -> NewsCategory:
    """Prefer signals from the user's words over a mismatched sidebar."""
    text = user_message or ""
    sidebar_value = sidebar_value or NewsCategory.technology.value
    if _SPORTS.search(text):
        return NewsCategory.sports
    if _FINANCE.search(text):
        return NewsCategory.finance
    if _TECH.search(text):
        return NewsCategory.technology
    try:
        return NewsCategory(sidebar_value)
    except ValueError:
        return NewsCategory.technology
