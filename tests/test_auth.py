"""API-token auth (app/auth.py): token parsing, the dependency, and /auth/me."""
import base64
import hashlib

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import app.auth as auth

TOKEN = "ash_test-token-0123456789"
DIGEST = hashlib.sha256(TOKEN.encode()).hexdigest()
# Same shape as `openssl rand -base64 32` (44 chars, may contain + / =), built at run time
# from fixed bytes so no secret-looking literal sits in the source for secret scanners.
OPENSSL_TOKEN = base64.b64encode(bytes(range(200, 232))).decode()


def test_parse_token_hashes_names_and_skips_bad_entries():
    parsed = auth.parse_token_hashes([f"alice:{DIGEST}", DIGEST.upper(), "bob:not-a-hash"])
    assert parsed == {DIGEST: "token-2"}  # same hash twice: the later entry wins
    assert auth.parse_token_hashes([f"alice:{DIGEST}"]) == {DIGEST: "alice"}


def test_parse_plain_tokens_hashes_them_and_skips_short_ones():
    parsed = auth.parse_plain_tokens([OPENSSL_TOKEN, "short"])
    assert parsed == {auth.hash_token(OPENSSL_TOKEN): "api-token-1"}


def _app() -> TestClient:
    app = FastAPI()
    app.include_router(auth.router)

    @app.get("/private", dependencies=[Depends(auth.require_token)])
    def private() -> dict:
        return {"ok": True}

    return TestClient(app)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(
        auth, "_TOKENS", {DIGEST: "alice", auth.hash_token(OPENSSL_TOKEN): "api-token-1"}
    )
    return _app()


def test_valid_token_is_accepted(client):
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    assert r.json().items() >= {"name": "alice", "auth_enabled": True}.items()
    assert client.get("/private", headers={"Authorization": f"bearer {TOKEN}"}).status_code == 200


def test_plain_openssl_token_is_accepted(client):
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {OPENSSL_TOKEN}"})
    assert r.status_code == 200
    assert r.json()["name"] == "api-token-1"


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer asdfghjkl;'qwerty"},
        {"Authorization": TOKEN},
        {"Authorization": "Bearer "},
        {"Authorization": f"Bearer {OPENSSL_TOKEN[:-1]}"},  # one character off
        {"Authorization": f"Bearer {DIGEST}"},  # the hash itself is not a token
    ],
)
def test_missing_or_wrong_token_is_401(client, headers):
    r = client.get("/private", headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_auth_off_when_nothing_configured(monkeypatch):
    monkeypatch.setattr(auth, "_CONFIGURED", False)
    monkeypatch.setattr(auth, "_TOKENS", {})
    r = _app().get("/auth/me")
    assert r.json().items() >= {"name": "anonymous", "auth_enabled": False}.items()


def test_fails_closed_when_configured_but_nothing_usable(monkeypatch):
    # e.g. a raw token pasted into API_TOKEN_HASHES: rejected, but auth must stay ON.
    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(auth, "_TOKENS", {})
    client = _app()
    assert client.get("/auth/me").status_code == 401
    assert client.get("/private", headers={"Authorization": "Bearer anything"}).status_code == 401


def test_env_vars_are_read_at_import():
    """Real env -> config -> auth wiring, in a fresh interpreter."""
    import os
    import subprocess
    import sys

    code = (
        "import app.auth as a; "
        f"print(a.auth_enabled(), a.token_name({OPENSSL_TOKEN!r}), a.token_name('nope'))"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run = lambda **env: subprocess.run(  # noqa: E731
        [sys.executable, "-c", code], env={**os.environ, "API_TOKENS": "", "API_TOKEN_HASHES": "", **env},
        capture_output=True, text=True, check=True, cwd=root,
    ).stdout.strip()
    assert run(API_TOKENS=OPENSSL_TOKEN) == "True api-token-1 None"
    assert run(API_TOKEN_HASHES=OPENSSL_TOKEN) == "True None None"  # raw token in wrong var: closed
    assert run() == "False None None"


def test_main_app_protects_routes_but_not_probes(monkeypatch):
    from app.main import app

    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(auth, "_TOKENS", {DIGEST: "alice"})
    client = TestClient(app)  # no `with`: startup (DB check) doesn't run
    assert client.get("/health").status_code == 200
    assert client.get("/agents").status_code == 401
    assert client.get("/inventory").status_code == 401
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
