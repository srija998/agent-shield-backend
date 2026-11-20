"""API-token auth (app/auth.py): hash parsing, the dependency, and /auth/me."""
import hashlib

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import app.auth as auth

TOKEN = "ash_test-token"
DIGEST = hashlib.sha256(TOKEN.encode()).hexdigest()


def test_parse_token_hashes_names_and_skips_bad_entries():
    parsed = auth.parse_token_hashes([f"alice:{DIGEST}", DIGEST.upper(), "bob:not-a-hash"])
    assert parsed == {DIGEST: "token-2"}  # same hash twice: the later entry wins
    assert auth.parse_token_hashes([f"alice:{DIGEST}"]) == {DIGEST: "alice"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "_TOKENS", {DIGEST: "alice"})
    app = FastAPI()
    app.include_router(auth.router)

    @app.get("/private", dependencies=[Depends(auth.require_token)])
    def private() -> dict:
        return {"ok": True}

    return TestClient(app)


def test_valid_token_is_accepted(client):
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    assert r.json() == {"name": "alice", "auth_enabled": True}
    assert client.get("/private", headers={"Authorization": f"bearer {TOKEN}"}).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}, {"Authorization": "Bearer "}],
)
def test_missing_or_wrong_token_is_401(client, headers):
    r = client.get("/private", headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_auth_off_when_no_hashes(monkeypatch):
    monkeypatch.setattr(auth, "_TOKENS", {})
    app = FastAPI()
    app.include_router(auth.router)
    r = TestClient(app).get("/auth/me")
    assert r.json() == {"name": "anonymous", "auth_enabled": False}


def test_main_app_protects_routes_but_not_probes(monkeypatch):
    from app.main import app

    monkeypatch.setattr(auth, "_TOKENS", {DIGEST: "alice"})
    client = TestClient(app)  # no `with`: startup (DB check) doesn't run
    assert client.get("/health").status_code == 200
    assert client.get("/agents").status_code == 401
    assert client.get("/inventory").status_code == 401
    # CORS preflight still works without a token
    pre = client.options(
        "/agents",
        headers={"Origin": "http://localhost:3100", "Access-Control-Request-Method": "GET"},
    )
    assert pre.status_code == 200


def test_create_token_script_output_matches_hash(capsys, monkeypatch):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["create_api_token.py", "ci"])
    runpy.run_path("scripts/create_api_token.py", run_name="__main__")
    out = capsys.readouterr().out
    token = next(line.strip() for line in out.splitlines() if line.strip().startswith("ash_"))
    entry = next(line.strip() for line in out.splitlines() if line.strip().startswith("ci:"))
    assert entry == f"ci:{hashlib.sha256(token.encode()).hexdigest()}"
