"""Router tests for app.routers.imports — format detection, call-source CRUD that never
leaks the token, new agents (with docs/flow), and imports handed to Temporal. All external
pieces (the platform's API, the DB, Temporal) are faked; redaction is real."""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.call_sources import CallSourceError, json_api
from app.core.redact import RedactionUnavailable
from app.routers import imports as imports_router

TOKEN = "eyJhbGciOi.secret-token-value-9f3a"

LIST = {"data": [{"id": "c-100200", "startedAt": "2026-11-20T06:00:00Z", "status": "ended",
                  "customer": {"number": "+15559998888"}}]}
CALL = {
    "id": "c-100200", "startedAt": "2026-11-20T06:00:00Z", "endedReason": "hangup",
    "customer": {"number": "+15559998888"},
    "messages": [
        {"role": "bot", "message": "Hello, this is the clinic. Am I speaking with Maria Gonzalez?"},
        {"role": "user", "message": "Yes, call me back at (810) 555-0142."},
    ],
}
MAPPING = {
    "list": {"items": "data", "id": "id", "fields": {"started_at": "startedAt", "status": "status"}},
    "call": {"turns": "messages", "speaker": "role", "text": "message", "order": None,
             "agent_values": ["bot"], "ignore_values": [], "latency": None, "tokens": [],
             "fields": {"started_at": "startedAt", "end_status": "endedReason"}, "collected": None},
}
CONN = {"base_url": "https://voice.example.test/", "list_path": "/v1/calls?limit={limit}",
        "call_path": "/v1/calls/{id}"}


@pytest.fixture
def platform(monkeypatch):
    """The tester's platform API: what the list and one call return."""
    s = {"list": LIST, "call": CALL, "error": None, "fetched": []}

    async def fake_get_json(source, path, params=None):
        s["fetched"].append((path, params, source.get("token")))
        s["headers"] = dict(source.get("headers") or {})
        if s["error"]:
            raise s["error"]
        return s["list"] if path == "/v1/calls" else s["call"]

    monkeypatch.setattr(json_api, "get_json", fake_get_json)
    return s


@pytest.fixture
def state(monkeypatch):
    s = {"source": None, "run_updates": [], "started": [], "temporal_up": True}

    monkeypatch.setattr(imports_router, "get_agent",
                        lambda agent_id, *_: {"id": agent_id, "name": "Maya"} if agent_id == 7 else None)
    monkeypatch.setattr(imports_router, "get_call_source_for_agent", lambda agent_id, *_: s["source"])

    def upsert(agent_id, name, base_url, token, list_path, call_path, mapping, headers=None, **_):
        old = s["source"] or {}
        s["source"] = {"id": 1, "agent_id": agent_id, "name": name, "base_url": base_url,
                       "token": token or old.get("token"), "list_path": list_path,
                       "call_path": call_path, "mapping_json": json.dumps(mapping),
                       "headers_json": json.dumps(headers or {}), "updated_at": "t"}
        return s["source"]

    monkeypatch.setattr(imports_router, "upsert_call_source", upsert)
    monkeypatch.setattr(imports_router, "delete_call_source", lambda agent_id, *_: True)
    monkeypatch.setattr(imports_router, "imported_call_history", lambda agent_id, ids, *_: {})
    monkeypatch.setattr(imports_router, "update_run",
                        lambda run_id, **kw: s["run_updates"].append((run_id, kw)))

    class FakeClient:
        async def start_workflow(self, fn, inp, id, task_queue):
            s["started"].append((id, inp.run_id))

    async def get_client():
        if not s["temporal_up"]:
            raise ConnectionError("down")
        return FakeClient()

    monkeypatch.setattr(imports_router, "get_client", get_client)
    return s


@pytest.fixture
def client(state, platform):
    app = FastAPI()
    app.include_router(imports_router.router)
    return TestClient(app)


def _save(client, **over):
    body = {"name": "Clinic voice log", **CONN, "token": "Bearer " + TOKEN, "mapping": MAPPING, **over}
    return client.put("/agents/7/call-source", json=body)


# ---- detection ---------------------------------------------------------------------

def test_detect_learns_the_layout_and_previews_redacted_text(client, platform):
    res = client.post("/call-sources/detect", json={**CONN, "token": TOKEN, "agent_name": "Maya",
                                                    "headers": {"X-Tenant": "acme"}})
    assert res.status_code == 200, res.text
    assert platform["headers"] == {"X-Tenant": "acme"}           # extra headers are sent
    body = res.json()
    assert body["ok"] is True and body["warnings"] == []
    assert body["mapping"]["list"]["items"] == "data" and body["mapping"]["list"]["id"] == "id"
    c = body["mapping"]["call"]
    assert (c["turns"], c["speaker"], c["text"], c["agent_values"]) == ("messages", "role", "message", ["bot"])
    assert body["speaker_values"] == ["bot", "user"]
    assert body["list_preview"][0]["id"] == "c-100200"
    turns = body["call_preview"]["turns"]
    assert turns[0] == {"role": "agent", "text": "Hello, this is the clinic. Am I speaking with [PERSON]?"}
    assert "[PHONE]" in turns[1]["text"]
    # Nothing raw goes back to the browser: no caller number, no name, no token.
    for secret in ("Maria", "555-0142", "+15559998888", TOKEN):
        assert secret not in res.text
    # The list was fetched with {limit} filled in, then one call by its id.
    assert platform["fetched"][0][:2] == ("/v1/calls", {"limit": "5"})
    assert platform["fetched"][1][0] == "/v1/calls/c-100200"
    assert "customer.number" in body["suggestions"]["call"]


def test_detect_uses_a_pasted_example_call_instead_of_fetching(client, platform):
    example = {"transcript": [{"speaker": "assistant", "text": "Hi there, how can I help today?"},
                              {"speaker": "user", "text": "Move my visit please."}]}
    res = client.post("/call-sources/detect",
                      json={**CONN, "token": TOKEN, "example_call": json.dumps(example)})
    body = res.json()
    assert body["ok"] is True and body["mapping"]["call"]["turns"] == "transcript"
    assert len(platform["fetched"]) == 1          # only the list; no call fetched


def test_detect_with_a_corrected_mapping_only_previews(client):
    corrected = {**MAPPING, "call": {**MAPPING["call"], "agent_values": ["user"]}}
    body = client.post("/call-sources/detect", json={**CONN, "token": TOKEN, "mapping": corrected}).json()
    assert body["mapping"]["call"]["agent_values"] == ["user"]
    assert [t["role"] for t in body["call_preview"]["turns"]] == ["caller", "agent"]


def test_detect_reports_what_it_could_not_find(client, platform):
    platform["call"] = {"nothing": "here"}
    body = client.post("/call-sources/detect", json={**CONN, "token": TOKEN}).json()
    assert body["ok"] is False and body["call_preview"] is None
    assert any("couldn't find the conversation turns" in w for w in body["warnings"])


def _no_redaction(*a):
    raise RedactionUnavailable("redaction is unavailable")


@pytest.mark.parametrize("over,setup,status,match", [
    ({"token": ""}, None, 400, "token is required"),
    ({"base_url": "ftp://x"}, None, 400, "base URL"),
    ({"call_path": "/v1/calls"}, None, 400, "{id}"),
    ({"example_call": "{not json"}, None, 400, "isn't valid JSON"),
    ({}, lambda p, m: p.update(list={"data": []}), 422, "paste an example call"),
    ({}, lambda p, m: p.update(error=CallSourceError("the call source refused the token", 400)),
     400, "refused the token"),
    ({}, lambda p, m: m.setattr(imports_router, "redact_call", _no_redaction), 503, "unavailable"),
])
def test_detect_refusals(client, platform, monkeypatch, over, setup, status, match):
    if setup:
        setup(platform, monkeypatch)
    res = client.post("/call-sources/detect", json={**CONN, "token": TOKEN, **over})
    assert res.status_code == status and match in res.json()["detail"]


# ---- saving / reading a source -----------------------------------------------------

def test_save_and_read_never_return_the_token(client, state):
    res = _save(client)
    assert res.status_code == 200, res.text
    assert state["source"]["token"] == TOKEN                     # "Bearer " stripped
    assert state["source"]["base_url"] == "https://voice.example.test"
    for body in (res.json(), client.get("/agents/7/call-source").json()):
        cs = body["call_source"]
        assert TOKEN not in repr(body)
        assert cs["has_token"] is True and cs["token_hint"] == "9f3a"
        assert cs["list_path"] == "/v1/calls?limit={limit}" and cs["mapping"] == MAPPING
    # Editing without re-typing the token keeps the saved one.
    res = _save(client, name="renamed", token=None)
    assert res.status_code == 200 and state["source"]["token"] == TOKEN
    assert state["source"]["name"] == "renamed"


@pytest.mark.parametrize("over", [
    {"token": ""},                                   # the first save needs a token
    {"base_url": "ftp://x"}, {"base_url": "not a url"}, {"call_path": "/calls"},
    {"list_path": "https://evil.test/calls"}, {"mapping": {"list": {}, "call": {}}},
    {"headers": {"Authorization": "Bearer other"}},  # can't replace the token
])
def test_save_validation(client, state, over):
    assert _save(client, **over).status_code == 400 and state["source"] is None


def test_save_refuses_a_mapping_that_does_not_read_the_list(client, state):
    bad = {**MAPPING, "list": {**MAPPING["list"], "items": "calls"}}
    res = _save(client, mapping=bad)
    assert res.status_code == 502 and "couldn't find the list of calls at 'calls'" in res.json()["detail"]
    assert state["source"] is None


def test_test_connection_uses_saved_token(client, state, platform):
    _save(client)
    res = client.post("/agents/7/call-source/test", json={**CONN, "mapping": MAPPING})
    assert res.json() == {"ok": True, "calls_seen": 1}
    assert platform["fetched"][-1][2] == TOKEN


def test_list_calls_uses_the_mapping_and_shows_earlier_analyses(client, monkeypatch):
    assert client.get("/agents/7/call-source/calls").status_code == 404   # nothing saved yet
    _save(client)
    c = client.get("/agents/7/call-source/calls").json()["calls"][0]
    assert c["id"] == "c-100200" and c["status"] == "ended" and "+15559998888" not in repr(c)
    assert c["times_analysed"] == 0 and c["last_run_id"] is None
    monkeypatch.setattr(imports_router, "imported_call_history", lambda agent_id, ids, *_: {
        "c-100200": {"times_analysed": 2, "last_verdict": "fail", "last_severity": "high", "last_run_id": 41},
    })
    c = client.get("/agents/7/call-source/calls").json()["calls"][0]
    assert (c["times_analysed"], c["last_verdict"], c["last_run_id"]) == (2, "fail", 41)


def test_list_all_sources_hides_tokens(client, monkeypatch):
    monkeypatch.setattr(imports_router, "list_call_sources", lambda *_: [{
        "id": 1, "agent_id": 301, "name": "Clinic log", "base_url": "https://voice.example.test",
        "token": TOKEN, "list_path": "/v1/calls", "call_path": "/v1/calls/{id}",
        "mapping_json": json.dumps(MAPPING), "updated_at": "t",
        "agent_name": "Maya Rescheduler", "agent_kind": "call_log",
    }])
    body = client.get("/call-sources").json()
    assert TOKEN not in repr(body)
    cs = body["call_sources"][0]
    assert cs["agent_name"] == "Maya Rescheduler" and cs["call_log_only"] is True


# ---- imports -------------------------------------------------------------------------

@pytest.mark.parametrize("agent_id,ids,saved,status,match", [
    (999, ["abcdef12"], True, 404, ""),
    (7, ["abcdef12"], False, 400, "call source"),
    (7, [], True, 400, ""),
    (7, ["../../admin"], True, 400, "not a valid call id"),
    (7, [f"call{i:06d}" for i in range(imports_router.CALL_IMPORT_MAX_CALLS + 1)], True, 400, ""),
])
def test_import_refusals(client, agent_id, ids, saved, status, match):
    if saved:
        _save(client)
    res = client.post("/imports", json={"agent_id": agent_id, "call_ids": ids})
    assert res.status_code == status and match in str(res.json()["detail"])


def test_import_starts_the_analysis_workflow(client, state, monkeypatch):
    _save(client)
    got = {}

    async def fake_import(source, agent, call_ids):
        got.update(source=source, call_ids=call_ids)
        return 55

    monkeypatch.setattr(imports_router, "import_calls", fake_import)
    res = client.post("/imports", json={"agent_id": 7, "call_ids": ["abcdef12", " abcdef12 ", "abcdef34"]})
    assert res.json() == {"run_id": 55, "calls": 2, "environment": "dev"}
    assert got["call_ids"] == ["abcdef12", "abcdef34"] and got["source"]["mapping"] == MAPPING
    assert state["started"] == [("agentshield-analysis-55", 55)]


def test_import_errors(client, state, monkeypatch):
    _save(client)

    async def no_redaction(*a):
        _no_redaction()

    monkeypatch.setattr(imports_router, "import_calls", no_redaction)
    assert client.post("/imports", json={"agent_id": 7, "call_ids": ["abcdef12"]}).status_code == 503

    async def ok(*a):
        return 56

    monkeypatch.setattr(imports_router, "import_calls", ok)
    state["temporal_up"] = False
    res = client.post("/imports", json={"agent_id": 7, "call_ids": ["abcdef12"]})
    assert res.status_code == 503 and "Temporal" in res.json()["detail"]
    assert state["run_updates"] == [(56, {"status": "error", "finished": True})]


# ---- new agent + call source in one step --------------------------------------------

@pytest.fixture
def new_agent(state, monkeypatch):
    s = {"agents": [], "knowledge": None, "flows": []}

    def insert_agent(**kw):
        s["agents"].append(kw)
        return 300 + len(s["agents"])

    def insert_flow(**kw):
        s["flows"].append(kw)
        return 77

    async def parse(content, filename=None, source_format=None):
        from fastapi import HTTPException

        if "broken" in content:
            raise HTTPException(status_code=422, detail={"errors": ["no steps found"]})
        return {"agent_name": "Maya", "source_format": "yaml", "extraction_method": "deterministic",
                "nodes": [{"id": "a"}, {"id": "b"}], "edges": []}

    monkeypatch.setattr(imports_router, "insert_agent", insert_agent)
    monkeypatch.setattr(imports_router, "get_agent_by_name_and_kind",
                        lambda name, kind: {"id": 1} if name.lower() == "taken" else None)
    monkeypatch.setattr(imports_router, "get_call_source_for_agent",
                        lambda agent_id, *_: {"id": 9} if agent_id == 1 else None)
    monkeypatch.setattr(imports_router, "set_agent_knowledge",
                        lambda agent_id, text, name, *_: s.update(knowledge=(agent_id, text, name)))
    monkeypatch.setattr(imports_router, "insert_agent_flow", insert_flow)
    monkeypatch.setattr(imports_router, "parse_uploaded_flow", parse)
    return s


def _new(client, **over):
    body = {"agent_name": "  Maya   Rescheduler ", "description": "Reschedules visits.",
            "source": {"name": "", **CONN, "token": TOKEN, "mapping": MAPPING}}
    body.update(over)
    return client.post("/call-sources/agents", json=body)


def test_new_agent_is_created_as_call_log_with_its_source(client, state, new_agent):
    res = _new(client)
    assert res.status_code == 200, res.text
    assert res.json()["agent_id"] == 301
    a = new_agent["agents"][0]
    assert a["name"] == "Maya Rescheduler" and a["kind"] == "call_log"
    assert a["endpoint_url"] == "" and a["modality"] == "voice"
    src = state["source"]
    assert src["agent_id"] == 301 and src["token"] == TOKEN and src["name"] == "voice.example.test"
    assert src["call_path"] == "/v1/calls/{id}"
    assert TOKEN not in res.text


def test_new_agent_saves_nothing_when_the_connection_fails(client, state, new_agent, platform):
    platform["error"] = CallSourceError("the call source refused the token (expired or no access)", 400)
    res = _new(client)
    assert res.status_code == 400 and "refused the token" in res.json()["detail"]
    assert new_agent["agents"] == [] and state["source"] is None


@pytest.mark.parametrize("over,status", [
    ({"agent_name": "   "}, 400),
    ({"agent_name": "Taken"}, 409),
    ({"modality": "fax"}, 400),
    ({"source": {**CONN, "token": "", "mapping": MAPPING}}, 400),
    ({"source": {**CONN, "token": TOKEN, "mapping": {"list": {}, "call": {}}}}, 400),
    ({"flow": {"name": "maya.yaml", "text": "broken"}}, 422),                  # unreadable flow
    ({"docs": [{"name": "a.md", "text": "a"}, {"name": "b.md", "text": "b"}],  # 3 files > 2
      "flow": {"name": "f.yaml", "text": "x"}}, 400),
])
def test_new_agent_refusals_save_nothing(client, state, new_agent, over, status):
    assert _new(client, **over).status_code == status
    assert new_agent["agents"] == [] and state["source"] is None
    assert new_agent["flows"] == [] and new_agent["knowledge"] is None


def test_new_agent_saves_docs_and_flow(client, state, new_agent):
    res = _new(client, docs=[{"name": "faq.md", "text": "Hours 8-5."}],
               flow={"name": "maya.yaml", "text": "steps: ..."})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["docs"] == ["faq.md"] and body["flow"] == {"name": "maya.yaml", "steps": 2}
    assert new_agent["knowledge"] == (301, "### faq.md\nHours 8-5.", "faq.md")
    f = new_agent["flows"][0]
    assert f["agent_id"] == 301 and f["name"] == "maya.yaml" and f["raw_source"] == "steps: ..."


# ---- extra headers -----------------------------------------------------------------

def test_saved_headers_are_shown_masked_and_kept_when_left_empty(client, state, platform):
    res = _save(client, headers={"X-Tenant": "acme", "X-API-Key": "secret-key-value-1234"})
    assert res.status_code == 200, res.text
    assert "secret-key-value-1234" not in res.text
    assert res.json()["call_source"]["headers"] == [
        {"name": "X-Tenant", "value": "acme", "secret": False, "hint": ""},
        {"name": "X-API-Key", "value": None, "secret": True, "hint": "1234"},
    ]
    # Edit without re-typing the secret: it is kept; the tenant changes.
    res = _save(client, token=None, headers={"X-Tenant": "beta", "X-API-Key": ""})
    assert res.status_code == 200, res.text
    assert json.loads(state["source"]["headers_json"]) == {"X-Tenant": "beta", "X-API-Key": "secret-key-value-1234"}
    # The saved headers are used when testing with the key left empty.
    client.post("/agents/7/call-source/test", json={**CONN, "mapping": MAPPING, "headers": {"X-Tenant": "", "X-API-Key": ""}})
    assert platform["headers"] == {"X-Tenant": "beta", "X-API-Key": "secret-key-value-1234"}
