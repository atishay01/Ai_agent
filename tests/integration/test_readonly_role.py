"""Integration test: the read-only role against a real PostgreSQL.

Skipped unless TEST_PG_HOST is set (CI provides a service container).
It applies the real ``schema.sql`` / ``marts.sql`` / ``seed_readonly_user.sql``
and proves, on a live database, that the ``olist_agent`` role:

  * can read base tables and the ``mart_*`` views,
  * cannot write or create anything,
  * keeps working after the ETL drops and recreates the objects,
  * is created idempotently, in either order relative to the ETL.

Run locally:
    TEST_PG_HOST=localhost TEST_PG_USER=postgres TEST_PG_PASSWORD=postgres \
        pytest tests/integration -v
Needs the ``psql`` client (the seed script uses psql variables).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PSQL = os.environ.get("PSQL_BIN") or shutil.which("psql")

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_PG_HOST") or not PSQL,
    reason="set TEST_PG_HOST (and install psql) to run PostgreSQL integration tests",
)


def _psql(
    db: str,
    *,
    user: str | None = None,
    sql: str | None = None,
    file: Path | None = None,
    variables=(),
):
    cmd = [
        PSQL,
        "-h", os.environ["TEST_PG_HOST"],
        "-p", os.environ.get("TEST_PG_PORT", "5432"),
        "-U", user or os.environ.get("TEST_PG_USER", "postgres"),
        "-d", db, "-X", "-q", "-At", "-v", "ON_ERROR_STOP=0",
    ]  # fmt: skip
    for v in variables:
        cmd += ["-v", v]
    cmd += ["-f", str(file)] if file else ["-c", sql]
    env = dict(os.environ, PGPASSWORD=os.environ.get("TEST_PG_PASSWORD", ""))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    return r.stdout + r.stderr


def _errors(out: str) -> list[str]:
    return [line for line in out.splitlines() if "ERROR" in line]


@pytest.fixture()
def db():
    name = f"olist_test_{uuid.uuid4().hex[:8]}"
    assert not _errors(_psql("postgres", sql=f"CREATE DATABASE {name}"))
    # Roles are cluster-wide: start from a clean slate for this test.
    yield name
    _psql("postgres", sql=f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
    _psql("postgres", sql="DROP ROLE IF EXISTS olist_agent")


def _etl(db):
    return _errors(_psql(db, file=ROOT / "src" / "schema.sql")) + _errors(
        _psql(db, file=ROOT / "src" / "marts.sql")
    )


def _seed(db):
    return _errors(
        _psql(db, file=ROOT / "src" / "seed_readonly_user.sql", variables=["agent_password=S3cret-pw"])
    )  # fmt: skip


def _agent(db, sql):
    return _psql(db, user="olist_agent", sql=sql)


def _assert_role_is_read_only(db):
    assert not _errors(_agent(db, "SELECT count(*) FROM orders"))
    for view in ("mart_revenue_by_month", "mart_revenue_by_category", "mart_state_performance"):
        assert not _errors(_agent(db, f"SELECT * FROM {view} LIMIT 1")), view
    assert _errors(_agent(db, "INSERT INTO customers(customer_id) VALUES ('x')"))
    assert _errors(_agent(db, "CREATE TABLE sneaky(a int)"))
    assert _errors(_agent(db, "DROP TABLE orders"))


def test_seed_after_etl(db):
    assert _etl(db) == []
    assert _seed(db) == []
    _assert_role_is_read_only(db)


def test_seed_before_etl_matches_docker_init_order(db):
    assert _seed(db) == []
    assert _etl(db) == []
    _assert_role_is_read_only(db)


def test_seed_is_idempotent_and_survives_etl_rerun(db):
    assert _etl(db) == []
    assert _seed(db) == []
    assert _seed(db) == []  # second run used to fail: "role cannot be dropped"
    assert _etl(db) == []  # ETL drops/recreates; default privileges re-grant
    _assert_role_is_read_only(db)


def test_runaway_query_is_cancelled(db):
    assert _etl(db) == [] and _seed(db) == []
    out = _agent(db, "SELECT pg_sleep(35)")
    assert "statement timeout" in out
