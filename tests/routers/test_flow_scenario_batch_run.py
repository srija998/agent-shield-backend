"""Router-level tests for POST /flows/{flow_id}/scenarios/run-batch — run the selected
(or all) saved flow scenarios as ONE run, so they share one report.

Reuses the single-scenario run fixtures (faked app.db + Temporal client) and the REAL
path verification / script validation code.
"""
import json

import pytest

from app.routers import flows as flows_router
from tests.routers.test_flow_scenario_run import (  # noqa: F401  (pytest fixtures)
    RECOVERY,
    RECOVERY_ID,
    _row,
    client,
    rec,
)

HAPPY = ["greeting", "ask_name", "validate_name", "ask_dob", "ask_email", "complete"]
HAPPY_ID = flows_router._scenario_key(HAPPY)


@pytest.fixture
def saved(rec, monkeypatch):
    """Three saved scenarios for flow 1: two runnable paths and one with no script."""
    happy = _row(key=HAPPY_ID, path=HAPPY, test_goal="Verify happy path.")
    happy.update(id=11, category="happy_path", name="Happy Path")
    no_script = _row(key="feedfeedfeedfeed", path=HAPPY, turns=None)
    no_script.update(id=12, name="Happy Path")
    rec.saved[(1, HAPPY_ID)] = happy
    rec.saved[(1, "feedfeedfeedfeed")] = no_script
    monkeypatch.setattr(
        flows_router, "list_flow_scenarios",
        lambda fid: [r for (f, _), r in sorted(rec.saved.items(), key=lambda kv: kv[1]["id"]) if f == fid],
    )
    return rec


def _batch(client, flow_id=1, **kw):
    return client.post(f"/flows/{flow_id}/scenarios/run-batch", **kw)


def test_run_all_puts_every_runnable_scenario_in_one_run(client, saved):
    res = _batch(client)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["run_id"] == 901 and body["group_id"] == 501
    assert [s["id"] for s in body["scenarios"]] == [RECOVERY_ID, HAPPY_ID]
    assert body["skipped"] == [{
        "id": "feedfeedfeedfeed", "name": "Happy Path",
        "reason": "scenario 'feedfeedfeedfeed' has no saved script — generate and save one before running",
    }]

    [started] = saved.started  # one workflow, one run
    [target] = started["input"].targets
    assert target.run_id == 901
    assert [json.loads(s["node_script_json"])["path"] for s in target.scenarios] == [RECOVERY, HAPPY]
    assert [s["title"] for s in target.scenarios] == [s["title"] for s in body["scenarios"]]


def test_run_selected_runs_only_those(client, saved):
    res = _batch(client, json={"scenario_ids": [HAPPY_ID]})
    assert res.status_code == 200, res.text
    assert [s["id"] for s in res.json()["scenarios"]] == [HAPPY_ID]
    assert res.json()["skipped"] == []
    [target] = saved.started[0]["input"].targets
    assert len(target.scenarios) == 1


def test_duplicate_selection_runs_once(client, saved):
    res = _batch(client, json={"scenario_ids": [HAPPY_ID, HAPPY_ID]})
    assert len(saved.started[0]["input"].targets[0].scenarios) == 1
    assert res.status_code == 200


def test_repeated_names_get_numbered_titles(client, saved):
    saved.saved[(1, RECOVERY_ID)]["name"] = "Happy Path"
    res = _batch(client)
    titles = [s["title"] for s in res.json()["scenarios"]]
    assert titles == ["Flow scenario: Happy Path (1)", "Flow scenario: Happy Path (2)"]


def test_unknown_or_unsaved_id_is_422_and_nothing_starts(client, saved):
    res = _batch(client, json={"scenario_ids": [HAPPY_ID, "0000000000000000"]})
    assert res.status_code == 422
    assert saved.started == []


def test_empty_selection_is_422(client, saved):
    assert _batch(client, json={"scenario_ids": []}).status_code == 422
    assert saved.started == []


def test_nothing_runnable_is_409_with_reasons(client, saved):
    res = _batch(client, json={"scenario_ids": ["feedfeedfeedfeed"]})
    assert res.status_code == 409
    assert res.json()["detail"]["skipped"][0]["id"] == "feedfeedfeedfeed"
    assert saved.started == []


def test_flow_without_saved_scenarios_is_409(client, rec, monkeypatch):
    monkeypatch.setattr(flows_router, "list_flow_scenarios", lambda fid: [])
    assert _batch(client).status_code == 409
    assert rec.started == []


def test_missing_flow_is_404(client, saved):
    assert _batch(client, flow_id=999).status_code == 404


def test_temporal_down_is_503(client, saved, monkeypatch):
    async def down():
        raise ConnectionError("nope")

    monkeypatch.setattr(flows_router, "get_client", down)
    assert _batch(client).status_code == 503
    assert ("update_run", {"status": "error", "finished": True}) in saved.calls
