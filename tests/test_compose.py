"""Regression guards for docker-compose.yml.

These encode the security posture so a refactor can't silently put the
admin database credentials back into the long-running services.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

COMPOSE = Path(__file__).resolve().parent.parent / "docker-compose.yml"


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


@pytest.mark.parametrize("name", ["api", "ui"])
def test_long_running_services_use_readonly_role(services, name) -> None:
    env = services[name]["environment"]
    assert env["PG_USER_AGENT"] == "olist_agent"
    assert "PG_PASSWORD_AGENT" in env


@pytest.mark.parametrize("name", ["api", "ui"])
def test_long_running_services_hold_no_admin_credentials(services, name) -> None:
    env = services[name]["environment"]
    assert "PG_USER" not in env
    assert "PG_PASSWORD" not in env


def test_only_etl_holds_admin_credentials(services) -> None:
    env = services["etl"]["environment"]
    assert "PG_USER" in env and "PG_PASSWORD" in env
    assert services["etl"]["profiles"] == ["etl"]  # never started by plain `up`


def test_database_port_is_loopback_only(services) -> None:
    ports = services["db"]["ports"]
    assert ports and all(str(p).startswith("127.0.0.1:") for p in ports)


def test_db_creates_readonly_role_on_first_start(services) -> None:
    db = services["db"]
    assert "PG_PASSWORD_AGENT" in db["environment"]
    mounts = " ".join(db["volumes"])
    assert "/docker-entrypoint-initdb.d" in mounts
    assert "seed_readonly_user.sql" in mounts


def test_initdb_script_is_executable() -> None:
    # The postgres image *sources* non-executable .sh files, where a stray
    # `exit` would abort the whole entrypoint, so the exec bit matters.
    script = COMPOSE.parent / "docker" / "initdb" / "10-agent-role.sh"
    assert script.exists()
    assert script.stat().st_mode & 0o111
