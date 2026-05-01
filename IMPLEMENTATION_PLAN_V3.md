# NewsGenie — Implementation Plan v3

Living plan for **containerized run** on Rancher Desktop plus an optional **linear scaffold** for demos.

- **Docker / Compose (default):** runs [`src/news_genie/streamlit_app.py`](src/news_genie/streamlit_app.py) — **real** NewsAPI + Tavily retrieval, **grounding score**, **per-article trust**, LangGraph workflow (see [IMPLEMENTATION_PLAN_V2.md](IMPLEMENTATION_PLAN_V2.md)).
- **Optional scaffold:** [`src/main.py`](src/main.py) + [`src/graph.py`](src/graph.py) — placeholder graph only (no live news); use for UI/graph experiments or local `streamlit run src/main.py`.

---

## 1. Goals

- One-command bring-up: `docker compose up --build` (Rancher Desktop or Docker Desktop).
- **Streamlit** UI on **`STREAMLIT_SERVER_PORT`** (default **8555**; **not** `8501` / `8502`).
- **LangGraph** skeleton with **`thread_id`** tied to checkpointer config and **`st.session_state`**.
- Optional **per-step summary**: articles found / considered / excluded / sources considered per node.

---

## 2. Stack (scaffold)

| Layer | Choice |
|--------|--------|
| UI (Docker) | Streamlit — [`src/news_genie/streamlit_app.py`](src/news_genie/streamlit_app.py) |
| UI (scaffold) | Streamlit — [`src/main.py`](src/main.py) |
| Orchestration | LangGraph `StateGraph` — [`src/graph.py`](src/graph.py) |
| Checkpointer (scaffold) | `MemorySaver` (in-process; demo threads) |
| Session / cache (Compose) | **Redis Stack** service — LangGraph **RedisSaver** in production needs modules (see §8) |
| Runtime image | `python:3.12-slim`; deps from [`requirements.txt`](requirements.txt) |

---

## 3. LangGraph topology (scaffold)

Linear demo graph (distinct from [`news_genie.graph`](src/news_genie/graph/builder.py)):

1. **Router** — route placeholder; records metrics.
2. **News_Retrieval** — mock fetch metrics.
3. **Search_Fallback** — mock web fallback metrics.
4. **Verification_Node** — mock verification; **TODO**: implement **Citations mandatory** and **Grounding score** (see v2 §5).
5. **Synthesis** — attaches mock `retrieved_articles`.

```mermaid
flowchart LR
  startNode[START] --> router[Router]
  router --> newsRetrieval[News_Retrieval]
  newsRetrieval --> searchFallback[Search_Fallback]
  searchFallback --> verification[Verification_Node]
  verification --> synthesis[Synthesis]
  synthesis --> endNode[END]
```

**State** (`State` in `graph.py`): `messages`, `workflow_metrics`, `workflow_steps`, `retrieved_articles`, `thread_id`.

---

## 4. Streamlit UX (scaffold)

- **Sidebar:** categories **Technology, Finance, Sports, Politics**; **minimum confidence** sliders per category (defaults: Technology **6**, Finance **8**, Sports **4**, Politics **1**); **Thread ID**; checkbox **Show workflow step summary**.
- **Main:** **Run mock workflow** invokes the compiled graph with `configurable.thread_id ==` sidebar thread id.
- **Summary on:** “workflow rail” metrics per step; expander with **Mermaid** source for the last run’s step order (copy/render in a Mermaid-capable viewer if desired).

---

## 5. Rancher Desktop

- Enable **dockerd (Moby)**; use **Docker Compose v2** (`docker compose`, not legacy `docker-compose`).
- Project directory must be on a path **shared** with the VM (default file shares usually include your home directory).
- Published ports are available on **`127.0.0.1`** on the host (e.g. `http://localhost:8555`).
- Kubernetes inside Rancher is **optional**; this scaffold uses **Compose only**, not K8s manifests.

---

## 6. Security & secrets

- **Never** commit secrets. Copy [`.env.example`](.env.example) to `.env` and fill values locally.
- **Do not** paste real API keys into this or any markdown in the repo.
- If keys were ever exposed, **rotate** them at the provider.

---

## 7. Configuration

Compose loads **`env_file: .env`** beside [`docker-compose.yml`](docker-compose.yml). Relevant variables (names only):

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | OpenAI API |
| `OPENAI_MODEL` | Model id (default `gpt-4o-mini` in compose) |
| `NEWS_API_KEY` | NewsAPI.org |
| `TAVILY_API_KEY` | Tavily web search |
| `REDIS_URL` | Overridden in Compose to `redis://redis:6379/0` for the **app** container |
| `USE_REDIS_CHECKPOINTER` | Used by full app (`news_genie`); scaffold uses `MemorySaver` unless you extend it |
| `STREAMLIT_SERVER_PORT` | Host + container Streamlit port (default **8555**) |

**Free port check (host):** e.g. `lsof -nP -iTCP:8555` — pick another value in `.env` if occupied.

---

## 8. Docker

### Services

- **`redis`**: default image **`redis/redis-stack-server:latest`** so **RedisSaver** + index setup matches [v2](IMPLEMENTATION_PLAN_V2.md) / production. Published `6379` for optional host access.
- **`app`**: build from [Dockerfile](Dockerfile); **`ENTRYPOINT`** runs `streamlit run src/news_genie/streamlit_app.py` bound to `0.0.0.0` and `STREAMLIT_SERVER_PORT`.

### Redis image tradeoff

| Option | When |
|--------|------|
| **`redis/redis-stack-server`** (default in compose) | LangGraph **RedisSaver** / RediSearch-style setup; parity with v2 |
| **`redis:alpine`** + **MemorySaver** only in app | Minimal dev if you **do not** call `RedisSaver.setup()` against that Redis |

The v3 **scaffold graph** compiles with **`MemorySaver`**; the Redis service is still started so `.env` and networking match the full app and future checkpoint wiring.

### Commands

```bash
cp .env.example .env   # fill keys locally; never commit .env
docker compose up --build
```

Open `http://localhost:${STREAMLIT_SERVER_PORT:-8555}`.

---

## 9. Local run (without Docker)

```bash
cd /path/to/News_Genie
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
streamlit run src/news_genie/streamlit_app.py --server.port 8555
```

---

## 10. Implementation checklist (v3)

| Item | Status |
|------|--------|
| [`IMPLEMENTATION_PLAN_V3.md`](IMPLEMENTATION_PLAN_V3.md) | Done |
| [`docker-compose.yml`](docker-compose.yml) — `env_file`, app + redis, port **8555** | Done |
| [`Dockerfile`](Dockerfile) — slim Python, `ENTRYPOINT` → `streamlit_app.py` | Done |
| [`requirements.txt`](requirements.txt) — scaffold deps + `langchain-community` | Done |
| [`src/main.py`](src/main.py) — sidebar, sliders, thread id, workflow summary | Done |
| [`src/graph.py`](src/graph.py) — `State`, nodes, `MemorySaver` compile | Done |

**Note:** **`docker compose up --build`** runs **production** [`streamlit_app.py`](src/news_genie/streamlit_app.py). The [`src/main.py`](src/main.py) + [`src/graph.py`](src/graph.py) pair is an optional **mock** graph for development only.

---

## 11. Relation to v2 / v4

- **v2**: canonical feature behavior, retrieval, verification, and `news_genie` graph.
- **v3**: runnable **scaffold** + **Compose** story for Rancher Desktop.
- **v4** (optional): Gradio variant — see separate plan if you adopt it; not part of v3.
