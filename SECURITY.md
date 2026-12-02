# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately through GitHub's
**Security → Report a vulnerability** form on this repository rather than
opening a public issue. You can expect an acknowledgement within a few days.

## Security design (summary)

| Layer | Control |
|---|---|
| Database | The agent and dashboard connect as `olist_agent`: `SELECT` only, read-only transactions, 30 s statement timeout. Only the one-off ETL uses admin credentials. |
| SQL | `src/sql_guardrail.py` allows a single `SELECT`/CTE, blocks DDL/DML and row fan-out aggregates, and enforces a row cap. |
| API | Optional `X-API-Key` on `/query`, `/metrics`, `/session/*`; per-key rate limits. The API logs a warning at start-up when a key is not set. |
| Logging | Question text and session ids are hashed before they reach the log. |
| Supply chain | Pinned dependencies, Dependabot, gitleaks in CI. |

## Production checklist

- Set a strong `API_KEY` and `PG_PASSWORD_AGENT`; never reuse the admin password.
- Restrict `CORS_ORIGINS` to the origins that call the API.
- Keep PostgreSQL off the public internet (compose binds it to `127.0.0.1`).
- Rotate any credential that was ever pasted into a notebook, issue or chat.
