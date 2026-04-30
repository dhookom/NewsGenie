# NewsGenie — Implementation Plan v2

This document is the **living plan** for the LangGraph-based NewsGenie assistant. It reflects what is **implemented in this repository** as of the latest `main` branch (post–hub filtering, workflow UX, and per-source trust scores).

---

## 1. Goals

- Route user turns between **live news retrieval** (NewsAPI + optional Tavily fallback) and **general chat**.
- **Verify** retrieved items with a deterministic grounding score, optional cross-source conflict scan, and **per-article trust scores** for transparency.
- **Synthesize** answers grounded in listed URLs; avoid stale “model cutoff” boilerplate.
- Persist conversation **checkpoints** (Redis or in-memory) keyed by `thread_id`.
- Provide a **Streamlit** UI with category controls, diagnostics, and visible **LangGraph workflow** steps.

---

## 2. Stack

| Layer | Choice |
|--------|--------|
| UI | Streamlit (`streamlit_app.py`), port from `STREAMLIT_SERVER_PORT` (not 8501/8502) |
| Orchestration | LangGraph compiled graph + checkpointer |
| LLM | OpenAI via LangChain (`OPENAI_API_KEY`, `OPENAI_MODEL`) |
| Primary news | NewsAPI.org (`NEWS_API_KEY`) — `/everything` preferred + `/top-headlines` fallbacks |
| Web fallback | Tavily (`TAVILY_API_KEY`) |
| Session store | Redis Stack (`REDIS_URL`) via `RedisSaver`, or `MemorySaver` if Redis unavailable/disabled |
| HTTP | `httpx` |
| Models | Pydantic v2 (`Article`, `SourceConflict`, etc.) |

---

## 3. LangGraph topology

**Nodes** (see `src/news_genie/graph/builder.py`):

1. `prepare_turn` — reset turn-local fields; infer `retrieval_category`; compute `min_confidence`.
2. `router` — heuristic + structured LLM route: `intent` ∈ `news` | `general`.
3. `news_retrieval` — NewsAPI multi-strategy fetch (`news_client.fetch_top_headlines`).
4. `search_fallback` — Tavily if no articles (`search_client.tavily_search_news`).
5. `verification` — grounding score, conflicts (news vs web when both exist), **attach `trust_score` per article**.
6. `synthesis` — single-turn-style prompt with articles block + trust tiers; emit `AIMessage`.
7. `general_chat` — no retrieval; last ~12 messages to model.

**Edges:** `START → prepare_turn → router → (news_retrieval | general_chat)`; news path → verify → synthesize → `END`; empty news → fallback → verify → synthesize.

**State** (`graph/state.ts` pattern in `state.py`): messages via `add_messages`; `retrieved_articles` as JSON-serializable dicts; tooling errors list; grounding flags; etc.

---

## 4. Retrieval & URL quality

Implemented in `tools/news_client.py`, `tools/search_client.py`, and **`tools/article_quality.py`**:

- **NewsAPI**
  - Sharpened user query (`category_inference.sharpen_news_query`).
  - `from=` window uses `max(NEWS_RECENCY_DAYS, NEWS_MAX_ARTICLE_AGE_DAYS)` so older-but-allowed articles are not excluded upstream.
  - OR broadening, optional language omit retry, loose keyword OR-query, niche templates (e.g. environmental + datacenter).
  - Headline fallbacks across multiple category slugs (`technology`, `science`, `general`, …).
- **Tavily**
  - `topic=news` then `topic=general` if empty.
- **Post-fetch filter** (`filter_retrieval_articles`)
  - Drops **category section fronts** (e.g. `/technology`, `/news/technology`).
  - Drops **sports hubs**: BBC `/sport/football/teams/`, Reach `/all-about/…`, NewsNow, ESPN team hubs, Athletic/NYT team hubs, Sky `/live-blog/` and single-segment club landings.
  - Optional **`NEWS_BLOCKED_DOMAIN_SUBSTR`** (comma-separated hostname fragments).

Dropped rows are summarized in `tool_errors` for synthesis transparency.

---

## 5. Verification & trust

- **Global** `grounding_score` (0–10) from diversity/article count minus conflict penalty (`nodes._deterministic_grounding`).
- **Per-article** `trust_score` on each row after verification (provenance, date presence, conflict involvement, alignment with global score).
- **`below_confidence_threshold`** vs sidebar-derived `min_confidence` for the active category — influences synthesis tone.

---

## 6. Streamlit UX

- Sidebar: category, per-category minimum confidence, thread id, **last-turn workflow** (numbered steps), **source trust list**, JSON diagnostics.
- Chat: each assistant message can store **`workflow_steps`**; rendered as markdown bullets + divider above answer (persists across reruns).
- Live turn runs `graph.stream(..., stream_mode="updates")`, then `get_state` for final messages and article payloads.

---

## 7. Configuration

See **`.env.example`**. Critical variables:

- `OPENAI_API_KEY`, `OPENAI_MODEL`
- `NEWS_API_KEY`, `TAVILY_API_KEY`
- `NEWS_RECENCY_DAYS`, `NEWS_MAX_ARTICLE_AGE_DAYS`, `NEWS_DROP_MISSING_PUBLISHED_AT`
- `NEWSAPI_PREFER_EVERYTHING`, `NEWSAPI_EVERYTHING_LANGUAGE` (`omit` / `none` / `off` to omit language filter)
- `NEWS_BLOCKED_DOMAIN_SUBSTR`
- `REDIS_URL`, `USE_REDIS_CHECKPOINTER`
- `STREAMLIT_SERVER_PORT`

---

## 8. Docker

- `docker-compose.yml`: Redis Stack + app service; wires env from `.env`.
- `Dockerfile`: runnable Streamlit image.

---

## 9. Implementation checklist (v2 — status)

| Item | Status |
|------|--------|
| Pyproject / deps / pytest | Done |
| Domain models + NewsAPI/Tavily clients | Done |
| LangGraph state, nodes, compile + Redis checkpointer | Done |
| Category inference + query sharpening | Done |
| Router heuristics (sports, industry outlook, timely cues) | Done |
| Recency cascade + multi-headline slug fallback | Done |
| Tavily news→general retry | Done |
| Hub / sports-hub URL filtering + optional domain blocklist | Done |
| Verification + global + per-article trust | Done |
| Synthesis grounding rules + empty-vs-nonempty articles rule | Done |
| Streamlit UI + workflow persistence + diagnostics | Done |
| Docker + `.env.example` | Done |

---

## 10. Follow-ups (optional)

- Trim or summarize **long checkpointed message lists** for very long threads (today: full history in checkpoint; synthesis/news path mostly uses latest human + articles).
- Richer **per-article** signals (e.g. outlet tier, duplicate-story clustering).
- Optional **pandas**/`st.dataframe` for trust table if dependency is acceptable.
- README expansion (setup, env, run commands) linking to this plan.

---

## 11. Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill keys
PYTHONPATH=src streamlit run src/news_genie/streamlit_app.py --server.port 8555
```

Or: `docker compose up --build`.
