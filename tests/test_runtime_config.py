"""Environment-driven settings: CORS, readiness probe, Temporal TLS, env overrides."""
import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import app.db_migrations as db_migrations
import app.temporal.client as temporal_client
from app.main import app


def _run_python(code: str, **env: str) -> str:
    """Run `code` in a fresh interpreter (config is read at import) with extra env."""
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    return out.stdout.strip()


# --- CORS ---------------------------------------------------------------------
def test_cors_allows_configured_origin_only():
    client = TestClient(app)  # no `with`: startup (DB check, seeding) doesn't run
    allowed = client.options(
        "/health",
        headers={"Origin": "http://localhost:3100", "Access-Control-Request-Method": "GET"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3100"

    denied = client.options(
        "/health",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in denied.headers


def test_cors_origins_come_from_env():
    out = _run_python(
        "from app.config import CORS_ALLOWED_ORIGINS as o; print('|'.join(o))",
        CORS_ALLOWED_ORIGINS=" https://a.example ,https://b.example,",
    )
    assert out == "https://a.example|https://b.example"


# --- probes -------------------------------------------------------------------
def test_health_checks_nothing_external():
    assert TestClient(app).get("/health").json() == {"ok": True}


def test_ready_ok_when_db_current_and_temporal_reachable(monkeypatch):
    monkeypatch.setattr(db_migrations, "current_revision", lambda: "0001")
    monkeypatch.setattr(db_migrations, "head_revision", lambda: "0001")

    async def fake_client():
        return object()

    monkeypatch.setattr(temporal_client, "get_client", fake_client)
    resp = TestClient(app).get("/ready")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "checks": {"database": "ok", "temporal": "ok"}}


def test_ready_503_when_schema_behind_or_temporal_down(monkeypatch):
    monkeypatch.setattr(db_migrations, "current_revision", lambda: None)
    monkeypatch.setattr(db_migrations, "head_revision", lambda: "0001")

    async def down():
        raise ConnectionError("no temporal")

    monkeypatch.setattr(temporal_client, "get_client", down)
    resp = TestClient(app).get("/ready")
    assert resp.status_code == 503
    checks = resp.json()["checks"]
    assert checks["database"] == "schema at None, expected 0001"
    assert checks["temporal"] == "error: ConnectionError"


# --- Temporal TLS -------------------------------------------------------------
@pytest.fixture
def tls_env(monkeypatch):
    for name in ("TEMPORAL_TLS", "TEMPORAL_API_KEY", "TEMPORAL_TLS_CERT_PATH",
                 "TEMPORAL_TLS_KEY_PATH", "TEMPORAL_TLS_CA_PATH", "TEMPORAL_TLS_SERVER_NAME"):
        monkeypatch.setattr(temporal_client, name, False if name == "TEMPORAL_TLS" else "")
    return monkeypatch


def test_temporal_plain_connection_by_default(tls_env):
    assert temporal_client.tls_config() is False


def test_temporal_api_key_implies_tls(tls_env):
    tls_env.setattr(temporal_client, "TEMPORAL_API_KEY", "secret")
    assert temporal_client.tls_config() is True


def test_temporal_mtls_from_files(tls_env, tmp_path):
    cert, key = tmp_path / "c.pem", tmp_path / "k.pem"
    cert.write_bytes(b"CERT")
    key.write_bytes(b"KEY")
    tls_env.setattr(temporal_client, "TEMPORAL_TLS_CERT_PATH", str(cert))
    tls_env.setattr(temporal_client, "TEMPORAL_TLS_KEY_PATH", str(key))
    tls_env.setattr(temporal_client, "TEMPORAL_TLS_SERVER_NAME", "temporal.internal")
    cfg = temporal_client.tls_config()
    assert cfg.client_cert == b"CERT"
    assert cfg.client_private_key == b"KEY"
    assert cfg.domain == "temporal.internal"


# --- env overrides of former hardcoded values ---------------------------------
def test_timeouts_and_limits_come_from_env():
    out = _run_python(
        "import app.core.adapter as a, app.core.runner as r, app.core.flow_graph as g;"
        "print(a.DEFAULT_TIMEOUT_S, r.MAX_TESTER_TURNS, r.DEFAULT_MAX_TURNS,"
        " g.DEFAULT_MAX_SCENARIOS, g.HARD_MAX_SCENARIOS)",
        AGENT_TIMEOUT_S="12.5", MAX_TESTER_TURNS="3", DYNAMIC_MAX_TURNS="4",
        FLOW_DEFAULT_MAX_SCENARIOS="7", FLOW_HARD_MAX_SCENARIOS="9",
    )
    assert out == "12.5 3 4 7 9"


def test_yaml_paths_come_from_env(tmp_path):
    mapping = tmp_path / "m.yaml"
    mapping.write_text("agents:\n  banking_bot: Custom Bank\n")
    out = _run_python(
        "from app.config import agent_display_name; print(agent_display_name('banking_bot'))",
        MAPPING_PATH=str(mapping),
    )
    assert out == "Custom Bank"


def test_db_schema_must_be_a_plain_identifier():
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _run_python("import app.config", DB_SCHEMA="x; drop table agents")
    assert "DB_SCHEMA must be a lowercase SQL identifier" in exc.value.stderr
