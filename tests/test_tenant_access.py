"""Tenant access, through the real app (app.main) against a throwaway PostgreSQL database:
a token sees only its tenant's data and only its allowed environments; revoked and expired
tokens are refused; admins see everything; Maya's Temporal path follows the same rules."""
import pytest
from fastapi.testclient import TestClient
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from app import auth, db
from app.core import storage
from app.core.activities import create_test_batch
from app.db_migrations import upgrade_to_head
from app.main import app
from tests.test_migrations import scratch_db_url  # noqa: F401  (pytest fixture)

ADMIN = "admin-token-0123456789abcdef"
QA = {"X-AgentShield-Env": "qa"}


def _bearer(token: str, **headers) -> dict:
    return {"Authorization": f"Bearer {token}", **headers}


@pytest.fixture
def world(scratch_db_url, monkeypatch):  # noqa: F811
    """Two tenants with one agent each; a dev-only token for tenant A, a token for B."""
    upgrade_to_head(scratch_db_url)
    monkeypatch.setattr(db, "DATABASE_URL", scratch_db_url)
    monkeypatch.setattr(db, "DB_SCHEMA", "public")
    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(auth, "_TOKENS", auth.parse_plain_tokens([ADMIN]))
    a, b = db.save_tenant("client_a"), db.save_tenant("client_b")
    w = {
        "a": a["id"], "b": b["id"],
        "agent_a": db.insert_agent("A bot", "custom", "https://a.test/chat", "reply", "{}", tenant_id=a["id"]),
        "agent_b": db.insert_agent("B bot", "custom", "https://b.test/chat", "reply", "{}", tenant_id=b["id"]),
    }
    for name, tenant, envs in (("asha", a, ["dev"]), ("bob", b, ["dev", "qa"])):
        token = f"{name}-token-0123456789abcdef"
        w[name] = token
        w[f"{name}_row"] = db.insert_api_token(name, auth.hash_token(token), tenant["id"], False, envs, None)
    return w


@pytest.fixture
def client():
    return TestClient(app)


def test_token_sees_only_its_environments(world, client):
    me = client.get("/auth/me", headers=_bearer(world["asha"])).json()
    assert (me["is_admin"], me["tenant_name"], me["environments"]) == (False, "client_a", ["dev"])
    assert client.get("/environments", headers=_bearer(world["asha"])).json() == {
        "environments": ["dev"], "default": "dev"}
    res = client.get("/agents", headers=_bearer(world["asha"], **QA))
    assert res.status_code == 403 and "not allowed in qa" in res.json()["detail"]

    # A QA run of its own tenant is refused too, even when opened by id.
    run_id = db.insert_run(world["agent_a"], environment="qa")
    assert client.get(f"/runs/{run_id}/report", headers=_bearer(world["asha"])).status_code == 403


def test_tenant_never_sees_another_tenants_data(world, client):
    h = _bearer(world["asha"])
    assert [a["id"] for a in client.get("/agents", headers=h).json()["agents"]] == [world["agent_a"]]
    assert client.get(f"/agents/{world['agent_b']}", headers=h).status_code == 404
    run_b = db.insert_run(world["agent_b"])
    assert client.get(f"/runs/{run_b}/report", headers=h).status_code == 404
    res = client.post("/runs/test-cases", headers=h, json={
        "agent_id": world["agent_b"],
        "scenarios": [{"title": "t", "user_goal": "g", "test_type": "support", "seed_turns": ["hi"]}],
    })
    assert res.status_code == 404
    # A new agent lands in the caller's tenant.
    new = client.post("/agents", headers=h, json={"name": "A2", "endpoint_url": "https://a2.test"}).json()
    assert db.get_agent(new["agent_id"])["tenant_id"] == world["a"]


def test_pdf_report_downloads_only_inside_the_tenant(world, client, monkeypatch):
    monkeypatch.setattr(storage, "enabled", lambda: True)
    monkeypatch.setattr(storage, "download_report", lambda key: b"%PDF-" + key.encode())
    run_a, run_b = db.insert_run(world["agent_a"]), db.insert_run(world["agent_b"])
    for run_id in (run_a, run_b):
        db.update_run(run_id, report_pdf_key=f"bucket/dev/agent-shield/reports/run-{run_id}.pdf")
    h = _bearer(world["asha"])

    own = client.get(f"/runs/{run_a}/report.pdf", headers=h)
    assert own.status_code == 200 and own.headers["content-type"] == "application/pdf"
    assert own.content == f"%PDF-bucket/dev/agent-shield/reports/run-{run_a}.pdf".encode()
    assert client.get(f"/runs/{run_b}/report.pdf", headers=h).status_code == 404


def test_revoked_and_expired_tokens_are_refused(world, client):
    db.update_api_token(world["asha_row"]["id"], {"revoked_at": db.now_iso()})
    db.update_api_token(world["bob_row"]["id"], {"expires_at": "2000-01-01T00:00:00+00:00"})
    for token in (world["asha"], world["bob"]):
        assert client.get("/agents", headers=_bearer(token)).status_code == 401


def test_admin_sees_every_tenant_or_the_one_picked(world, client):
    ids = {a["id"] for a in client.get("/agents", headers=_bearer(ADMIN)).json()["agents"]}
    assert {world["agent_a"], world["agent_b"]} <= ids
    picked = client.get("/agents", headers=_bearer(ADMIN, **{"X-AgentShield-Tenant": str(world["b"])}))
    assert [a["id"] for a in picked.json()["agents"]] == [world["agent_b"]]


async def test_temporal_batch_follows_the_same_rules(world):
    asha = auth.Caller.from_dict(auth.caller_from_token(world["asha"]).to_dict())
    run = ActivityEnvironment().run
    for request, message in (
        ({"agent_id": world["agent_a"], "environment": "qa"}, "not allowed in qa"),
        ({"agent_id": world["agent_b"], "environment": "dev"}, "not found"),
        ({"agent_id": world["agent_a"], "environment": "dev", "tests": ["supprt"]}, "unknown test types"),
    ):
        with pytest.raises(ApplicationError, match=message):
            await run(create_test_batch, {**request, "caller": asha.to_dict()})


def test_admin_manages_tenants_and_tokens(world, client):
    admin = _bearer(ADMIN)
    assert client.get("/admin/tokens", headers=_bearer(world["asha"])).status_code == 403

    tenant = client.post("/admin/tenants", headers=admin, json={"name": " client_c "}).json()
    assert tenant["name"] == "client_c"
    assert client.post("/admin/tenants", headers=admin, json={"name": "client_c"}).status_code == 409
    assert client.post("/admin/tokens", headers=admin, json={
        "name": "x", "tenant_id": tenant["id"], "environments": ["prod"]}).status_code == 422

    made = client.post("/admin/tokens", headers=admin, json={
        "name": "Ravi", "tenant_id": tenant["id"], "environments": ["qa", "dev"],
        "expires_at": "2999-12-31"}).json()
    token, token_id = made["token"], made["id"]
    assert token.startswith("ash_") and made["environments"] == ["dev", "qa"]
    me = client.get("/auth/me", headers=_bearer(token)).json()
    assert (me["tenant_name"], me["environments"]) == ("client_c", ["dev", "qa"])
    listed = client.get("/admin/tokens", headers=admin).text
    assert token not in listed and auth.hash_token(token) not in listed

    client.patch(f"/admin/tokens/{token_id}", headers=admin, json={"environments": ["uat"]})
    assert client.get("/auth/me", headers=_bearer(token)).json()["environments"] == ["uat"]
    client.patch(f"/admin/tokens/{token_id}", headers=admin, json={"is_admin": True})
    assert client.get("/admin/tokens", headers=_bearer(token)).status_code == 200  # now an admin
    client.post(f"/admin/tokens/{token_id}/revoke", headers=admin)
    assert client.get("/auth/me", headers=_bearer(token)).status_code == 401
