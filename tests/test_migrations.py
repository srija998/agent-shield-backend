"""Alembic migrations against a real, throwaway PostgreSQL database.

Creates its own scratch database next to the one in DATABASE_URL and drops it afterwards;
your real database is never touched. Skipped when PostgreSQL isn't reachable.
"""
import os

import psycopg
import pytest

from app.config import DATABASE_URL
from app.db_migrations import (
    alembic_config,
    current_revision,
    ensure_schema_current,
    head_revision,
    sqlalchemy_url,
    upgrade_to_head,
)

EXPECTED_TABLES = {
    "agents", "runs", "scenarios", "conversations", "messages", "customers",
    "customer_agents", "test_cases", "run_groups", "agent_flows", "flow_scenarios",
}


def test_sqlalchemy_url_uses_psycopg3_driver():
    assert sqlalchemy_url("postgresql://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert sqlalchemy_url("postgres://h/db") == "postgresql+psycopg://h/db"
    assert sqlalchemy_url("postgresql+psycopg://h/db") == "postgresql+psycopg://h/db"


def _with_dbname(url: str, dbname: str) -> str:
    base, _, _ = url.rpartition("/")
    return f"{base}/{dbname}"


@pytest.fixture
def scratch_db_url():
    admin_url = _with_dbname(DATABASE_URL, "postgres")
    name = f"agentshield_test_migrations_{os.getpid()}"
    try:
        admin = psycopg.connect(admin_url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable: {exc}")
    admin.execute(f'DROP DATABASE IF EXISTS "{name}"')
    admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield _with_dbname(DATABASE_URL, name)
    finally:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.close()


def _tables(url: str) -> set[str]:
    with psycopg.connect(url) as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        ).fetchall()
    return {r[0] for r in rows} - {"alembic_version"}


def test_upgrade_creates_schema_and_downgrade_removes_it(scratch_db_url):
    from alembic import command

    with pytest.raises(RuntimeError, match="alembic upgrade head"):
        ensure_schema_current(scratch_db_url)

    upgrade_to_head(scratch_db_url)
    assert _tables(scratch_db_url) == EXPECTED_TABLES
    assert current_revision(scratch_db_url) == head_revision()
    ensure_schema_current(scratch_db_url)

    # Running it again is a no-op.
    upgrade_to_head(scratch_db_url)
    assert current_revision(scratch_db_url) == head_revision()

    command.downgrade(alembic_config(scratch_db_url), "base")
    assert _tables(scratch_db_url) == set()
    assert current_revision(scratch_db_url) is None


def test_baseline_upgrades_a_database_made_by_the_old_init_schema(scratch_db_url):
    """A pre-Alembic database (older columns, data in it) is brought up to date in place."""
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute(
            """
            CREATE TABLE agents (
                id SERIAL PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                endpoint_url TEXT, auth_header TEXT, request_template TEXT,
                response_path TEXT, description TEXT, created_at TEXT NOT NULL
            );
            INSERT INTO agents (name, kind, created_at) VALUES ('legacy', 'custom', 'x');
            """
        )

    upgrade_to_head(scratch_db_url)

    assert _tables(scratch_db_url) == EXPECTED_TABLES
    with psycopg.connect(scratch_db_url) as conn:
        row = conn.execute(
            "SELECT name, modality, voice_protocol, http_method FROM agents"
        ).fetchone()
    assert row == ("legacy", "chat", "http_json", "POST")


def test_migrations_use_db_schema_when_set(scratch_db_url):
    """DB_SCHEMA puts every table (and alembic_version) in that schema, not public."""
    import subprocess
    import sys

    env = {**os.environ, "DATABASE_URL": scratch_db_url, "DB_SCHEMA": "agentshield_t"}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env, cwd=root, check=True, capture_output=True,
    )
    with psycopg.connect(scratch_db_url) as conn:
        rows = conn.execute(
            "SELECT table_schema, count(*) FROM information_schema.tables "
            "WHERE table_schema IN ('public', 'agentshield_t') GROUP BY 1"
        ).fetchall()
    assert dict(rows) == {"agentshield_t": len(EXPECTED_TABLES) + 1}
