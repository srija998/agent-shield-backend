"""Environments of the agent under test (dev / qa / uat), against a real throwaway
PostgreSQL database (same scratch-database fixture as the migration tests)."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import db, environment
from app.core import launch
from app.core.activities import load_agent
from app.core.report import result_summary
from app.db_migrations import upgrade_to_head
from app.routers import agents as agents_router
from app.routers import inventory as inventory_router
from app.routers import runs as runs_router
from tests.test_migrations import scratch_db_url  # noqa: F401  (pytest fixture)

QA = {"X-AgentShield-Env": "qa"}
SUITE = [{"title": "Reschedule", "user_goal": "Move my visit", "test_type": "support",
          "seed_turns": ["hi"], "source": "user"}]


@pytest.fixture
def client(scratch_db_url, monkeypatch):  # noqa: F811
    upgrade_to_head(scratch_db_url)
    monkeypatch.setattr(db, "DATABASE_URL", scratch_db_url)
    monkeypatch.setattr(db, "DB_SCHEMA", "public")
    app = FastAPI()
    for r in (environment.router, agents_router.router, runs_router.router, inventory_router.router):
        app.include_router(r)
    return TestClient(app)


def _maya(client) -> int:
    res = client.post("/agents", json={"name": "Maya", "endpoint_url": "https://dev.test/chat",
                                       "auth_header": "Bearer dev"})
    return res.json()["agent_id"]


def test_header_defaults_to_dev_and_rejects_unknown(client):
    assert client.get("/environments").json() == {"environments": ["dev", "qa", "uat"], "default": "dev"}
    assert client.get("/agents").json()["environment"] == "dev"
    assert client.get("/agents", headers={"X-AgentShield-Env": "prod"}).status_code == 400


def test_agent_is_set_up_per_environment_and_never_falls_back(client):
    aid = _maya(client)
    assert client.get(f"/agents/{aid}", headers=QA).json()["environment_configured"] is False
    assert client.post(f"/agents/{aid}/probe", headers=QA).status_code == 409

    res = client.put(f"/agents/{aid}/environments/qa",
                     json={"endpoint_url": "https://qa.test/chat", "auth_header": "Bearer qa"})
    assert res.status_code == 200 and "auth_header" not in res.json()
    client.post(f"/agents/{aid}/knowledge", headers=QA, json={"text": "qa docs"})

    qa, dev = db.get_agent(aid, "qa"), db.get_agent(aid, "dev")
    assert (qa["endpoint_url"], qa["auth_header"], qa["knowledge"]) == ("https://qa.test/chat", "Bearer qa", "qa docs")
    assert (dev["endpoint_url"], dev["auth_header"], dev["knowledge"]) == ("https://dev.test/chat", "Bearer dev", None)


def test_test_cases_are_per_environment(client):
    aid = _maya(client)
    client.put(f"/agents/{aid}/environments/qa", json={"endpoint_url": "https://qa.test/chat"})
    dev = client.post("/runs/test-cases", json={"agent_id": aid, "scenarios": SUITE}).json()
    qa = client.post("/runs/test-cases", headers=QA,
                     json={"agent_id": aid, "scenarios": [{**SUITE[0], "title": "QA only"}]}).json()

    got = client.get(f"/inventory/{qa['customer_agent_id']}/test-cases", headers=QA).json()
    assert [c["title"] for c in got["scenarios"]] == ["QA only"]
    # Another environment's context is refused, not used.
    assert client.get(f"/inventory/{dev['customer_agent_id']}/test-cases", headers=QA).status_code == 400


def test_run_is_made_loaded_and_reported_in_its_environment(client):
    aid = _maya(client)
    client.put(f"/agents/{aid}/environments/qa", json={"endpoint_url": "https://qa.test/chat"})
    batch = launch.create_batch([launch.Target(aid, None, SUITE)], [], "", "", environment="qa")
    run_id = batch["runs"][0]["run_id"]

    assert db.get_run(run_id)["environment"] == "qa"
    assert load_agent(aid, "qa")["endpoint_url"] == "https://qa.test/chat"
    assert result_summary(run_id)["environment"] == "qa"
    with pytest.raises(launch.LaunchError) as e:
        launch.create_batch([launch.Target(aid)], [], "", "", environment="uat")
    assert e.value.status_code == 409


def test_copy_from_dev_needs_own_endpoint_and_skips_call_source(client):
    aid = _maya(client)
    client.post("/runs/test-cases", json={"agent_id": aid, "scenarios": SUITE})
    db.upsert_call_source(aid, "dev log", "https://dev.test", "tok", "/c", "/c/{id}", {})
    url = f"/agents/{aid}/environments/qa/copy-from/dev"

    assert client.post(url, json={}).status_code == 422
    res = client.post(url, json={"endpoint_url": "https://qa.test/chat"})
    assert res.status_code == 200 and res.json()["test_cases"] == 1
    assert db.get_agent(aid, "qa")["endpoint_url"] == "https://qa.test/chat"
    assert db.get_call_source_for_agent(aid, "qa") is None
    assert client.post(url, json={"endpoint_url": "https://x"}).status_code == 409  # already set up
