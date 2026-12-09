"""Router-level tests for POST /flows/{flow_id}/scenarios/run-batch — run the selected
(or all) saved flow scenarios as ONE run, so they share one report.

Reuses the single-scenario run fixtures (faked app.db + Temporal client) and the REAL
path verification / script validation code.
"""
import json

import pytest
from fastapi import HTTPException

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


# ---------------------------------------------------------------------------
# prepare: scenarios without a saved script get one generated + saved, then run
# ---------------------------------------------------------------------------
@pytest.fixture
def prep(saved, monkeypatch):
    """Fakes the per-scenario generate + save endpoints the preparing step calls (both
    are tested on their own); records what was generated and with which test data."""
    del saved.saved[(1, HAPPY_ID)]  # planned, but not saved at all yet
    saved.generated, saved.fail = [], set()

    async def generate(flow_id, scenario_id, body):
        saved.generated.append((scenario_id, body.test_data))
        if scenario_id in saved.fail:
            raise HTTPException(status_code=422, detail={"errors": ["model returned an invalid script"]})
        return {"test_goal": "Verify happy path.", "turns": [{"step": 1, "node_id": "greeting"}]}

    def save(flow_id, scenario_id, body):
        row = _row(key=scenario_id, path=HAPPY, test_goal=body.test_goal)
        row.update(id=20 + len(saved.saved), category="happy_path", name="Happy Path")
        saved.saved[(flow_id, scenario_id)] = row

    monkeypatch.setattr(flows_router, "generate_flow_scenario_script", generate)
    monkeypatch.setattr(flows_router, "save_flow_scenario_script", save)
    return saved


def test_prepare_generates_saves_and_runs_an_unsaved_scenario(client, prep):
    res = _batch(client, json={"scenario_ids": [HAPPY_ID, RECOVERY_ID], "prepare": True,
                               "test_data": {"user.first_name": "Daniel"}})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["prepared"] == [HAPPY_ID]
    assert prep.generated == [(HAPPY_ID, {"user.first_name": "Daniel"})]  # saved script not regenerated
    assert [s["id"] for s in body["scenarios"]] == [HAPPY_ID, RECOVERY_ID]
    [target] = prep.started[0]["input"].targets
    assert len(target.scenarios) == 2


def test_prepare_also_fills_in_a_saved_scenario_without_a_script(client, prep):
    row = _row(key=HAPPY_ID, path=HAPPY, turns=None)
    row.update(id=11, category="happy_path", name="Happy Path")
    prep.saved[(1, HAPPY_ID)] = row  # saved earlier, no script yet
    res = _batch(client, json={"scenario_ids": [HAPPY_ID], "prepare": True})
    assert res.status_code == 200, res.text
    assert res.json()["prepared"] == [HAPPY_ID]
    assert [s["id"] for s in res.json()["scenarios"]] == [HAPPY_ID]


def test_a_script_that_cannot_be_generated_is_skipped_and_the_rest_run(client, prep):
    prep.fail = {HAPPY_ID}
    res = _batch(client, json={"scenario_ids": [HAPPY_ID, RECOVERY_ID], "prepare": True})
    assert res.status_code == 200, res.text
    body = res.json()
    assert [s["id"] for s in body["scenarios"]] == [RECOVERY_ID]
    assert body["skipped"] == [{
        "id": HAPPY_ID, "name": HAPPY_ID,
        "reason": "Could not generate a script: model returned an invalid script",
    }]


def test_nothing_preparable_is_409_and_nothing_starts(client, prep):
    prep.fail = {HAPPY_ID}
    res = _batch(client, json={"scenario_ids": [HAPPY_ID], "prepare": True})
    assert res.status_code == 409
    assert res.json()["detail"]["skipped"][0]["id"] == HAPPY_ID
    assert prep.started == []


def test_prepare_needs_chosen_scenarios(client, prep):
    assert _batch(client, json={"prepare": True}).status_code == 422
    assert prep.generated == [] and prep.started == []
