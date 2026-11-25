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
    "call_sources", "imported_calls", "agent_environments", "tenants", "api_tokens",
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


def _columns(url: str, table: str) -> set[str]:
    with psycopg.connect(url) as conn:
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = %s", (table,)
        ).fetchall()
    return {r[0] for r in rows}


def test_call_import_migration_up_and_down_keeps_existing_runs(scratch_db_url):
    """0002 adds call_sources + runs.source + scenarios.external_ref; existing runs become
    'test'; downgrading to 0001 removes exactly those and keeps the data."""
    from alembic import command

    command.upgrade(alembic_config(scratch_db_url), "0001")
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute("INSERT INTO agents (name, kind, created_at) VALUES ('a', 'custom', 'x')")
        conn.execute("INSERT INTO runs (agent_id, status) VALUES (1, 'done')")

    command.upgrade(alembic_config(scratch_db_url), "0002")
    assert "call_sources" in _tables(scratch_db_url)
    assert "source" in _columns(scratch_db_url, "runs")
    assert "external_ref" in _columns(scratch_db_url, "scenarios")
    with psycopg.connect(scratch_db_url) as conn:
        assert conn.execute("SELECT source FROM runs").fetchone() == ("test",)

    command.downgrade(alembic_config(scratch_db_url), "0001")
    assert "call_sources" not in _tables(scratch_db_url)
    assert "source" not in _columns(scratch_db_url, "runs")
    assert "external_ref" not in _columns(scratch_db_url, "scenarios")
    with psycopg.connect(scratch_db_url) as conn:
        assert conn.execute("SELECT status FROM runs").fetchone() == ("done",)


def test_imported_calls_migration_moves_call_ids_and_downgrades(scratch_db_url):
    """0003 moves scenarios.external_ref into imported_calls (one row per call), links the
    conversations, drops the column; downgrading puts the call ids back."""
    from alembic import command

    command.upgrade(alembic_config(scratch_db_url), "0002")
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute("INSERT INTO agents (name, kind, created_at) VALUES ('a', 'call_log', 'x')")
        conn.execute("INSERT INTO runs (agent_id, status, started_at, source) VALUES (1, 'done', 't1', 'imported')")
        conn.execute("INSERT INTO runs (agent_id, status, started_at, source) VALUES (1, 'done', 't2', 'imported')")
        # The same call analysed in two runs, plus a second call.
        for run_id, ref in ((1, "call-1"), (1, "call-2"), (2, "call-1")):
            sid = conn.execute(
                "INSERT INTO scenarios (run_id, title, external_ref) VALUES (%s, 't', %s) RETURNING id",
                (run_id, ref),
            ).fetchone()[0]
            conn.execute("INSERT INTO conversations (run_id, scenario_id) VALUES (%s, %s)", (run_id, sid))

    command.upgrade(alembic_config(scratch_db_url), "0003")
    assert "external_ref" not in _columns(scratch_db_url, "scenarios")
    with psycopg.connect(scratch_db_url) as conn:
        calls = conn.execute(
            "SELECT external_id, imported_at, last_imported_at FROM imported_calls ORDER BY external_id"
        ).fetchall()
        links = conn.execute(
            "SELECT c.id, ic.external_id FROM conversations c "
            "JOIN imported_calls ic ON ic.id = c.imported_call_id ORDER BY c.id"
        ).fetchall()
    assert calls == [("call-1", "t1", "t2"), ("call-2", "t1", "t1")]
    assert links == [(1, "call-1"), (2, "call-2"), (3, "call-1")]

    command.downgrade(alembic_config(scratch_db_url), "0002")
    assert "imported_calls" not in _tables(scratch_db_url)
    assert "imported_call_id" not in _columns(scratch_db_url, "conversations")
    with psycopg.connect(scratch_db_url) as conn:
        refs = conn.execute("SELECT external_ref FROM scenarios ORDER BY id").fetchall()
    assert refs == [("call-1",), ("call-2",), ("call-1",)]


def test_call_source_mapping_migration_carries_old_sources_over(scratch_db_url):
    """0004 replaces the per-platform `format` with paths + a mapping; an existing source
    keeps working (the old format's paths and mapping are filled in); downgrade reverses."""
    import json as _j

    from alembic import command

    from app.core.call_sources import json_api

    command.upgrade(alembic_config(scratch_db_url), "0003")
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute("INSERT INTO agents (name, kind, created_at) VALUES ('a', 'call_log', 'x')")
        conn.execute(
            "INSERT INTO call_sources (agent_id, name, format, base_url, token, created_at, updated_at) "
            "VALUES (1, 'dev', 'maya_replay', 'https://voice.example.test', 'tok', 't', 't')"
        )

    command.upgrade(alembic_config(scratch_db_url), "0004")
    cols = _columns(scratch_db_url, "call_sources")
    assert "format" not in cols and {"list_path", "call_path", "mapping_json"} <= cols
    with psycopg.connect(scratch_db_url) as conn:
        lp, cp, mj, token = conn.execute(
            "SELECT list_path, call_path, mapping_json, token FROM call_sources"
        ).fetchone()
    assert (lp, cp, token) == ("/admin/calls?limit={limit}", "/admin/calls/{id}", "tok")
    mapping = json_api.validate_mapping(_j.loads(mj))
    assert mapping["call"]["turns"] == "turns" and mapping["list"]["id"] == "call_id"

    command.downgrade(alembic_config(scratch_db_url), "0003")
    cols = _columns(scratch_db_url, "call_sources")
    assert "format" in cols and "mapping_json" not in cols
    with psycopg.connect(scratch_db_url) as conn:
        assert conn.execute("SELECT format, token FROM call_sources").fetchone() == ("maya_replay", "tok")


def test_call_source_headers_migration(scratch_db_url):
    from alembic import command

    command.upgrade(alembic_config(scratch_db_url), "0004")
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute("INSERT INTO agents (name, kind, created_at) VALUES ('a', 'call_log', 'x')")
        conn.execute(
            "INSERT INTO call_sources (agent_id, name, base_url, token, list_path, call_path, "
            "mapping_json, created_at, updated_at) VALUES (1, 'n', 'https://x', 't', '/c', '/c/{id}', '{}', 't', 't')"
        )
    command.upgrade(alembic_config(scratch_db_url), "0005")
    with psycopg.connect(scratch_db_url) as conn:
        assert conn.execute("SELECT headers_json FROM call_sources").fetchone() == ("{}",)
    command.downgrade(alembic_config(scratch_db_url), "0004")
    assert "headers_json" not in _columns(scratch_db_url, "call_sources")


def test_run_group_request_id_makes_batch_insert_idempotent(scratch_db_url, monkeypatch):
    """0006 adds run_groups.request_id; insert_run_batch with the same request id returns
    the batch it already made instead of inserting a second one (a retried Temporal
    activity relies on this). Downgrading to 0005 drops the column."""
    from alembic import command

    from app import db

    upgrade_to_head(scratch_db_url)
    assert "request_id" in _columns(scratch_db_url, "run_groups")

    monkeypatch.setattr(db, "DATABASE_URL", scratch_db_url)
    monkeypatch.setattr(db, "DB_SCHEMA", "public")
    with psycopg.connect(scratch_db_url) as conn:
        a1 = conn.execute(
            "INSERT INTO agents (name, kind, created_at) VALUES ('a', 'custom', 'x') RETURNING id"
        ).fetchone()[0]
        a2 = conn.execute(
            "INSERT INTO agents (name, kind, created_at) VALUES ('b', 'custom', 'x') RETURNING id"
        ).fetchone()[0]

    gid, runs, created = db.insert_run_batch("temporal:run-1", [(a1, None), (a2, None)])
    assert created and len(runs) == 2
    again = db.insert_run_batch("temporal:run-1", [(a1, None), (a2, None)])
    assert again == (gid, runs, False)
    other = db.insert_run_batch("temporal:run-2", [(a1, None)])
    assert other[0] != gid and other[2] is True
    with psycopg.connect(scratch_db_url) as conn:
        assert conn.execute("SELECT count(*) FROM runs").fetchone()[0] == 3
        assert conn.execute("SELECT count(*) FROM run_groups").fetchone()[0] == 2

    command.downgrade(alembic_config(scratch_db_url), "0005")
    assert "request_id" not in _columns(scratch_db_url, "run_groups")


def test_environments_migration_labels_existing_data_dev_and_downgrades(scratch_db_url):
    """0007 copies each agent's settings into a 'dev' agent_environments row, labels every
    existing row 'dev', and lets the same agent hold one context / call source / imported
    call per environment. Downgrade refuses while non-dev data exists, then reverses."""
    from alembic import command

    cfg = alembic_config(scratch_db_url)
    command.upgrade(cfg, "0006")
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute(
            "INSERT INTO agents (name, kind, endpoint_url, auth_header, knowledge, created_at) "
            "VALUES ('maya', 'custom', 'https://dev.example.test/chat', 'Bearer d', 'docs', 't0')"
        )
        conn.execute("INSERT INTO customers (name, created_at) VALUES ('c', 't')")
        conn.execute("INSERT INTO customer_agents (customer_id, agent_id, created_at) VALUES (1, 1, 't')")
        conn.execute("INSERT INTO runs (agent_id, status) VALUES (1, 'done')")
        conn.execute(
            "INSERT INTO call_sources (agent_id, name, base_url, list_path, call_path, "
            "mapping_json, created_at, updated_at) VALUES (1, 'n', 'https://x', '/c', '/c/{id}', '{}', 't', 't')"
        )
        conn.execute(
            "INSERT INTO imported_calls (agent_id, external_id, imported_at, last_imported_at) "
            "VALUES (1, 'call-1', 't', 't')"
        )

    command.upgrade(cfg, "0007")
    with psycopg.connect(scratch_db_url) as conn:
        env_row = conn.execute(
            "SELECT environment, endpoint_url, auth_header, knowledge, http_method, voice_protocol "
            "FROM agent_environments WHERE agent_id = 1"
        ).fetchone()
        assert env_row == ("dev", "https://dev.example.test/chat", "Bearer d", "docs", "POST", "http_json")
        for table in ("customer_agents", "runs", "call_sources", "imported_calls"):
            assert conn.execute(f"SELECT environment FROM {table}").fetchone() == ("dev",)

        # The same agent can now be set up separately for QA.
        conn.execute(
            "INSERT INTO agent_environments (agent_id, environment, endpoint_url, created_at, updated_at) "
            "VALUES (1, 'qa', 'https://qa.example.test/chat', 't', 't')"
        )
        conn.execute(
            "INSERT INTO customer_agents (customer_id, agent_id, environment, created_at) VALUES (1, 1, 'qa', 't')"
        )
        conn.execute(
            "INSERT INTO call_sources (agent_id, environment, name, base_url, list_path, call_path, "
            "mapping_json, created_at, updated_at) VALUES (1, 'qa', 'n', 'https://q', '/c', '/c/{id}', '{}', 't', 't')"
        )
        conn.execute(
            "INSERT INTO imported_calls (agent_id, environment, external_id, imported_at, last_imported_at) "
            "VALUES (1, 'qa', 'call-1', 't', 't')"
        )
        # ...but still only once per environment.
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                "INSERT INTO customer_agents (customer_id, agent_id, environment, created_at) VALUES (1, 1, 'qa', 't')"
            )

    with pytest.raises(Exception, match="non-dev environment data"):
        command.downgrade(cfg, "0006")
    assert current_revision(scratch_db_url) == "0007"

    with psycopg.connect(scratch_db_url) as conn:
        for table in ("imported_calls", "call_sources", "customer_agents", "agent_environments"):
            conn.execute(f"DELETE FROM {table} WHERE environment = 'qa'")
    command.downgrade(cfg, "0006")
    assert "agent_environments" not in _tables(scratch_db_url)
    for table in ("customer_agents", "runs", "call_sources", "imported_calls", "agent_flows", "run_groups"):
        assert "environment" not in _columns(scratch_db_url, table)
    with psycopg.connect(scratch_db_url) as conn:
        assert conn.execute("SELECT endpoint_url FROM agents").fetchone() == ("https://dev.example.test/chat",)
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("INSERT INTO customer_agents (customer_id, agent_id, created_at) VALUES (1, 1, 't')")



def test_tenant_access_migration_and_token_helpers(scratch_db_url, monkeypatch):
    """0008: existing agents go to the "default" tenant; tokens are stored by fingerprint,
    a non-admin token needs a tenant, an admin has none; downgrade refuses while agents
    belong to more than one tenant."""
    from alembic import command

    from app import db

    cfg = alembic_config(scratch_db_url)
    command.upgrade(cfg, "0007")
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute("INSERT INTO agents (name, kind, created_at) VALUES ('old', 'custom', 't')")
    command.upgrade(cfg, "0008")

    monkeypatch.setattr(db, "DATABASE_URL", scratch_db_url)
    monkeypatch.setattr(db, "DB_SCHEMA", "public")
    [default] = db.list_tenants()
    assert default["name"] == "default" and db.get_agent(1)["tenant_id"] == default["id"]
    assert db.get_agent(db.insert_agent("new", "custom", "", "reply", "{}"))["tenant_id"] == default["id"]

    acme = db.save_tenant("client_a")
    tok = db.insert_api_token("Asha", "a" * 64, acme["id"], False, ["dev", "qa"], None)
    assert (tok["tenant_name"], tok["environments"], tok["is_admin"]) == ("client_a", ["dev", "qa"], False)
    assert db.get_api_token_by_hash("a" * 64)["id"] == tok["id"]
    assert db.update_api_token(tok["id"], {"is_admin": True})["tenant_id"] is None
    with pytest.raises(psycopg.errors.CheckViolation):
        db.insert_api_token("nobody", "b" * 64, None, False, ["dev"], None)

    db.insert_agent("theirs", "custom", "", "reply", "{}", tenant_id=acme["id"])
    with pytest.raises(Exception, match="more than one tenant"):
        command.downgrade(cfg, "0007")
    with psycopg.connect(scratch_db_url) as conn:
        conn.execute("DELETE FROM agent_environments WHERE agent_id IN (SELECT id FROM agents WHERE tenant_id = %s)", (acme["id"],))
        conn.execute("DELETE FROM agents WHERE tenant_id = %s", (acme["id"],))
    command.downgrade(cfg, "0007")
    assert {"tenants", "api_tokens"}.isdisjoint(_tables(scratch_db_url))
    assert "tenant_id" not in _columns(scratch_db_url, "agents")
