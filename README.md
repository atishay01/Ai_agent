# Olist E-Commerce Data Chatbot

[![CI](https://github.com/atishay01/Ai_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/atishay01/Ai_agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-SQL%20Agent-1C3C3C?logo=langchain)](https://python.langchain.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An AI-powered data-query app over the public
[Brazilian E-Commerce (Olist)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
dataset. **Two interfaces** on the same Postgres warehouse:

- **💬 Chat** — users ask business questions in plain English; a LangChain
  SQL agent writes the SQL, queries Postgres, optionally calls web APIs
  for currency / geographic info, and returns a readable answer.
- **📊 Dashboard** — a BI-style KPI view that queries Postgres directly
  (no LLM) for fast, deterministic loads. Total revenue, monthly trend,
  top categories / states, payment mix, review-score distribution.

The split is deliberate: the chatbot is for non-analysts who want ad-hoc
answers; the dashboard is for analysts who want shape-at-a-glance.

## Architecture

```
9 CSVs ─► ETL (Pandas) ─► PostgreSQL (8 tables, ~570K rows)
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
       LangChain SQL Agent (Groq)     Dashboard SQL (cached)
       ├── SQL Toolkit                ├── KPIs (revenue, AOV, on-time)
       ├── get_usd_brl_rate           ├── Monthly trend
       ├── lookup_brazilian_state     ├── Category / state breakdowns
       └── calculate                  └── Payment mix, reviews
                 │                             │
                 ▼                             ▼
              FastAPI  ────────►  Streamlit UI (tabbed)
               :8000                    :8501
                                  💬 Chat  |  📊 Dashboard
```

## Tech stack

| Layer         | Choice                                       |
|---------------|----------------------------------------------|
| Language      | Python 3.11                                  |
| Warehouse     | PostgreSQL 16                                |
| ETL           | Pandas, SQLAlchemy                           |
| LLM           | Groq (`openai/gpt-oss-20b`)                  |
| Agent         | LangChain `create_sql_agent` + custom tools  |
| Backend       | FastAPI + slowapi rate-limiting              |
| Frontend      | Streamlit (Chat + Dashboard tabs)            |
| Web data      | Requests, BeautifulSoup                      |
| Tests         | pytest: 180 unit tests (mocked externals) + PostgreSQL integration tests |
| Lint / types  | ruff + black + mypy, enforced in CI          |
| Packaging     | Multi-stage Dockerfile + docker-compose      |

## Data model

8 tables in 3NF:

- `customers`, `sellers`, `products`, `geolocation` — dimensions
- `orders`, `order_items`, `order_payments`, `order_reviews` — facts

Foreign keys and indexes on all join columns. Full DDL in
[`src/schema.sql`](src/schema.sql).

## Production features

| Feature                  | Where it lives                                            |
|--------------------------|-----------------------------------------------------------|
| **Per-session memory**   | `src/session_history.py` — SQLite-backed, configurable turn count, survives restarts. |
| **LRU response cache**   | `src/cache.py` — SQLite-backed, normalized-question key, survives restarts. |
| **SQL self-repair**      | `src/sql_guardrail.py` formats DBAPI errors as `SQL_ERROR: ... Hint: ...` so the agent retries with a corrected query. |
| **Per-user rate limits** | `src/api.py` keys slowapi by `X-API-Key` header (falling back to IP), so users behind a shared NAT have isolated budgets. |
| **SQL guardrail**        | `src/sql_guardrail.py` blocks DDL/DML, stacked statements, and row-fan-out aggregations (`array_agg`, `json_agg`, …); wraps every SELECT in a subquery before applying `LIMIT`, so trailing comments and inner LIMITs can't bypass the row cap. |
| **Token + cost tracking**| `src/callbacks.py` reads the three token-usage shapes ChatGroq emits. |
| **JSON `/metrics`**      | `GET /metrics` → queries, failures, tokens, cache hits / size, session count, guardrail blocks, SQL errors, p50/p95/p99 latency, and $ estimate. |
| **Session reset API**    | `DELETE /session/{session_id}` drops server-side history. |
| **Rate limiting**        | slowapi on `/query`, 30 req/min default (configurable).   |
| **Structured logging**   | Loguru JSON to `logs/app.log`, with end-to-end `trace_id` correlation across api → agent → outbound LLM calls. Question text and `session_id` are sha256-hashed (12-char prefix) before binding — the literal value never lands on disk. |
| **Health check**         | `/health` endpoint used by the Docker `HEALTHCHECK`.      |
| **Trace panel**          | Streamlit renders `intermediate_steps` with SQL syntax highlighting. |
| **Golden eval suite**    | `eval/run_eval.py` runs 30 cases end-to-end, prints pass/fail + latency + $. |
| **Read-only DB role**    | `src/seed_readonly_user.sql` — the agent and dashboard connect as `olist_agent`: `SELECT` only, read-only transactions, 30 s statement timeout. Created automatically by docker compose; verified against a real PostgreSQL in CI (`tests/integration`). |
| **Authentication**       | Optional `X-API-Key` on `/query`, `/metrics` and `/session/*` (the Streamlit UI forwards it). The API logs a warning at start-up for every insecure default (no key, admin DB role, wildcard CORS). |
| **CI**                   | GitHub Actions: ruff + black + mypy + pytest, a PostgreSQL integration job, and gitleaks secret scanning. Dependabot keeps dependencies current. |

## Quick start — Docker (recommended)

One command brings up Postgres + FastAPI + Streamlit:

```
cp .env.example .env         # then edit GROQ_API_KEY, PG_PASSWORD, PG_PASSWORD_AGENT, API_KEY
docker compose up --build
```

On the first start of an empty volume the database container creates the
read-only `olist_agent` role. The `api` and `ui` containers connect with
that role; only the one-off ETL below holds the admin credentials.

Load the data (one-off, after `olist_db` is healthy and the Olist CSVs are
in `data/raw/`):

```
docker compose run --rm etl
```

Open http://localhost:8501 for the UI and http://localhost:8000/health
for the API. Postgres is published on `127.0.0.1:5432` only. Tear down
with `docker compose down -v`.

Upgrading an existing volume? The init script only runs on an empty
volume; create the role on yours with
`docker compose exec db sh /docker-entrypoint-initdb.d/10-agent-role.sh`.

## Manual setup (without Docker)

1. Install Python 3.11, PostgreSQL 16, and Git.
2. `git clone https://github.com/atishay01/Ai_agent.git && cd Ai_agent`
3. `py -3.11 -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt`
4. Download the 9 Olist CSVs from
   [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
   into `data/raw/`.
5. `psql -U postgres -c "CREATE DATABASE olist_db;"`
6. Copy `.env.example` to `.env` and fill in `PG_PASSWORD`, `PG_PASSWORD_AGENT`
   and `GROQ_API_KEY`.
7. `python src/etl.py` — loads ~570K rows across 8 tables in ~90 s.
   Then create the read-only role (no extra quotes around the password):
   `psql -U postgres -d olist_db -v agent_password='<PG_PASSWORD_AGENT>' -f src/seed_readonly_user.sql`
8. In two terminals:
   ```
   python src/api.py              # FastAPI on :8000
   streamlit run src/app.py       # Streamlit on :8501
   ```
9. Open http://localhost:8501. The **📊 Dashboard** tab works even
   without FastAPI — it queries Postgres directly.

## Sample questions

- How many orders are in the database?
- Top 5 product categories by revenue?
- Which state has the most late deliveries?
- What is the total revenue in US dollars?
- What is the capital of state RJ?
- Top 5 states by revenue — show full names and capitals.

## Design notes

- **Prompt design**: the agent gets a concise system prompt listing the
  schema and a few column-usage rules (e.g. `category_name_en` for
  category filters, `is_late = TRUE` for late deliveries). This trims
  the LLM's search space and produces much more reliable SQL than
  a schema-only prompt.

- **LLM math drift**: multiplying a 7-digit BRL total by an exchange
  rate gives LLMs trouble — they often drift by 0.1–1%. The
  `calculate` tool evaluates arithmetic through Python's `ast` module,
  so currency conversions are exact.

- **Web data**: the agent can fetch the live BRL/USD rate from
  Frankfurter (TTL-cached, single-flight, last-known-good fallback)
  and look up Brazilian state full names and capitals. State lookups
  answer from a bundled IBGE table first (canonical, O(1)); Wikipedia
  is only consulted for codes outside that table — i.e. essentially
  never — which removes per-call HTTP latency and scraping fragility
  for the common path.

- **Cache key normalization**: the LRU cache keys questions by their
  lower-cased, whitespace-collapsed form so "How many orders?" and
  "how   many orders?" hit the same slot. Cache hits skip the LLM
  entirely and return in <5 ms, which the /metrics endpoint surfaces.

- **Token accounting**: ChatGroq emits usage metadata in three
  different shapes across model versions (`LLMResult.llm_output`,
  `AIMessage.usage_metadata`, `AIMessage.response_metadata`). The
  callback handler reads all three with a priority order so the
  counters are never silently zero.

## Testing

```
pytest -q                          # 180 unit tests, fully mocked, runs offline
pytest tests/test_sql_guardrail.py -v   # one module
pytest tests/integration -v        # real PostgreSQL (see below)
```

External services (Groq, Wikipedia, Frankfurter) are mocked with
`unittest.mock`, so the unit suite needs no credentials. Ruff, Black and
mypy run in the same CI job.

The integration tests need a PostgreSQL server and the `psql` client:

```
TEST_PG_HOST=localhost TEST_PG_USER=postgres TEST_PG_PASSWORD=postgres \
    pytest tests/integration -v
```

They apply the real `schema.sql`, `marts.sql` and `seed_readonly_user.sql`
and check, on a live database, that the agent role can read the tables and
`mart_*` views, cannot write or create anything, survives an ETL re-run, and
that a runaway query is cancelled by the statement timeout. CI runs them
against a `postgres:16` service container.

## Evaluation

A small golden set of questions with expected-substring assertions
(and per-case latency budgets):

```
# inside the container:
docker compose exec api python eval/run_eval.py

# subset:
python eval/run_eval.py --only orders_count,top_revenue_category

# machine-readable:
python eval/run_eval.py --json report.json
```

Exits non-zero on any failure, so it slots into CI once Postgres +
Groq are reachable from the runner.

## Limitations

- The free Groq tier has a daily token cap; heavy use falls back to a
  friendly error message from FastAPI.
- Wikipedia scraping is structure-dependent; the scraper falls back to
  a hardcoded IBGE state table if the page layout changes or the
  network is unreachable, so state-name and capital lookups keep
  working — but new states/territories would need a code update.
- Frankfurter (BRL/USD rate) is cached for one hour and falls back to
  the last-known-good rate if the API is down, so currency answers are
  resilient to transient outages but may go stale during long ones.
- Persistent state lives in SQLite (`STATE_DB_PATH`, default
  `data/state.db`). One file = one process or one shared volume; for a
  truly horizontally-scaled deployment with many workers behind a
  load balancer, swap to Redis. Memory window is bounded (default 6
  turns, configurable via `SESSION_HISTORY_TURNS`).
- Static dataset: the Olist data is a 2016–2018 snapshot. Questions
  like "this month's revenue" can't be answered against live data.
- The golden eval (`eval/run_eval.py`) needs a live database and a Groq
  key, so it is not run in CI and no pass rate is published here yet; run
  it yourself and record the result before relying on it.
- Runs locally only; there is no hosted demo. For production, Postgres,
  FastAPI, and Streamlit would each need their own host (e.g. Supabase +
  Render + Streamlit Cloud).

## Project layout

```
.
├── data/raw/              # 9 Olist CSVs (gitignored)
├── queries/               # sample SQL for pgAdmin demos
├── src/
│   ├── schema.sql         # DDL
│   ├── db.py              # Postgres connection helper
│   ├── etl.py             # Pandas ETL pipeline
│   ├── web_tools.py       # currency, Wikipedia, calculator
│   ├── agent.py           # LangChain SQL agent + per-session memory
│   ├── callbacks.py       # TokenUsageCallback — reads 3 LLM usage shapes
│   ├── cache.py           # Bounded LRU response cache
│   ├── metrics.py         # Thread-safe counters for /metrics
│   ├── api.py             # FastAPI backend (/query, /metrics, /session, /health)
│   ├── app.py             # Streamlit UI — Chat + Dashboard tabs
│   └── dashboard.py       # Dashboard queries + rendering (direct Postgres)
├── tests/                 # 180 unit tests (external services mocked)
│   └── integration/       # real-PostgreSQL tests for the read-only role
├── docker/initdb/         # creates the read-only DB role on first start
├── SECURITY.md            # security design + production checklist
├── eval/
│   ├── golden.yaml        # 30-case golden set
│   └── run_eval.py        # CLI harness, prints report + exits non-zero on fail
├── .github/workflows/ci.yml   # ruff + black + pytest on every push
├── Dockerfile             # Multi-stage (builder + slim runtime, non-root user)
├── docker-compose.yml     # db + api + ui with healthchecks
├── .dockerignore
├── .env.example
├── .gitignore
└── requirements.txt
```
