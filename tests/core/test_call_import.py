"""app.core.call_import — redacted calls become an 'imported' run; failures get grouped.

Database writes and the LLM are faked; redaction is real (it is the safety property).
"""
import pytest

from app.core import call_import
from app.core.redact import RedactionUnavailable

AGENT = {"id": 7, "name": "Maya Rescheduler", "description": "Reschedules clinic visits."}

RAW = {
    "snapshot": {"flow": "maya_rescheduling", "flow_version": 12, "direction": "outbound",
                 "user": {"user_id": "u-1"}},
    "outcome": {"end_status": "Completed"},
    "turns": [
        {"turn_index": 0, "role": "agent", "text": "Hi, this is Maya. Is this Maria Gonzalez?",
         "latency_ms": {"end_to_end_ms": 900}, "prompt_tokens": 50, "completion_tokens": 10},
        {"turn_index": 1, "role": "caller", "text": "Yes, born March 9th, 1985."},
    ],
    "values": [{"field_key": "dob", "value": "1985-03-09", "status": "confirmed", "attempts": 1}],
}


# The mapping the generic reader would learn for RAW's layout.
MAPPING = {
    "list": {"items": "calls", "id": "call_id", "fields": {}},
    "call": {
        "turns": "turns", "speaker": "role", "text": "text", "order": "turn_index",
        "agent_values": ["agent"], "ignore_values": [], "latency": "latency_ms",
        "tokens": ["prompt_tokens", "completion_tokens"],
        "fields": {"flow": "snapshot.flow", "flow_version": "snapshot.flow_version",
                   "direction": "snapshot.direction", "end_status": "outcome.end_status"},
        "collected": {"items": "values", "key": "field_key", "value": "value",
                      "status": "status", "attempts": "attempts"},
    },
}
SOURCE = {"id": 9, "base_url": "https://x.test", "token": "t", "list_path": "/calls",
          "call_path": "/calls/{id}", "mapping": MAPPING}


class FakeReader:
    """Stands in for json_api.get_call: serves RAW, optionally failing one id."""

    def __init__(self, raw=RAW, fail_on=None):
        self.raw, self.fail_on, self.fetched = raw, fail_on, []

    async def get_call(self, source, call_id):
        from app.core.call_sources import CallSourceError

        self.fetched.append(call_id)
        if call_id == self.fail_on:
            raise CallSourceError("not found on the call source", 404)
        return self.raw


def _use(monkeypatch, reader):
    monkeypatch.setattr(call_import.json_api, "get_call", reader.get_call)
    return reader


@pytest.fixture
def fake_db(monkeypatch):
    db = {"runs": [], "scenarios": [], "conversations": [], "messages": [], "calls": {}}

    def insert_run(agent_id, group_id=None, customer_agent_id=None, source="test"):
        db["runs"].append({"agent_id": agent_id, "source": source})
        return 100 + len(db["runs"])

    def insert_scenario(run_id, s):
        db["scenarios"].append({"run_id": run_id, **s})
        return len(db["scenarios"])

    def insert_conversation(run_id, scenario_id, imported_call_id=None):
        db["conversations"].append((run_id, scenario_id, imported_call_id))
        return len(db["conversations"])

    def upsert_imported_call(agent_id, external_id, call_source_id, source_format, facts):
        key = (agent_id, external_id)
        rec = db["calls"].setdefault(key, {"id": 500 + len(db["calls"])})
        rec.update(call_source_id=call_source_id, source_format=source_format, **facts)
        return rec["id"]

    def insert_message(conv_id, i, role, content, trace):
        db["messages"].append({"conv": conv_id, "i": i, "role": role, "content": content, "trace": trace})
        return len(db["messages"])

    monkeypatch.setattr(call_import, "insert_run", insert_run)
    monkeypatch.setattr(call_import, "insert_scenario", insert_scenario)
    monkeypatch.setattr(call_import, "insert_conversation", insert_conversation)
    monkeypatch.setattr(call_import, "insert_message", insert_message)
    monkeypatch.setattr(call_import, "upsert_imported_call", upsert_imported_call)
    monkeypatch.setattr(call_import, "get_agent", lambda agent_id: AGENT)
    return db


async def test_import_stores_redacted_calls_as_an_imported_run(monkeypatch, fake_db):
    reader = _use(monkeypatch, FakeReader())
    run_id = await call_import.import_calls(SOURCE, AGENT, ["abcdef12", "abcdef34"])

    assert run_id == 101 and fake_db["runs"] == [{"agent_id": 7, "source": "imported"}]
    assert reader.fetched == ["abcdef12", "abcdef34"]
    assert len(fake_db["scenarios"]) == 2
    s = fake_db["scenarios"][0]
    assert "external_ref" not in s
    # One record per call, each analysis linked to it.
    assert set(fake_db["calls"]) == {(7, "abcdef12"), (7, "abcdef34")}
    rec = fake_db["calls"][(7, "abcdef12")]
    assert rec["call_source_id"] == 9 and rec["source_format"] == "json_api"
    assert rec["flow"] == "maya_rescheduling" and rec["flow_version"] == "12"
    assert rec["end_status"] == "Completed" and rec["people_hidden"] == 1
    assert "[DOB]" in rec["fields_json"] and "1985" not in rec["fields_json"]
    assert fake_db["conversations"] == [(101, 1, rec["id"]), (101, 2, fake_db["calls"][(7, "abcdef34")]["id"])]
    assert s["title"] == "Real call abcdef12 · maya_rescheduling v12"
    assert s["test_type"] == "support" and s["assigned_fault"] == "none"
    assert "dob=[DOB] (confirmed, 1 attempts)" in s["user_goal"]
    assert "Reschedules clinic visits." in s["expected_behavior"]

    msgs = [m for m in fake_db["messages"] if m["conv"] == 1]
    assert [m["role"] for m in msgs] == ["agent", "tester"]
    assert msgs[0]["content"] == "Hi, this is Maya. Is this [PERSON]?"
    assert msgs[1]["content"] == "Yes, born [DOB]."
    assert msgs[0]["trace"]["latency_ms"] == 900 and msgs[0]["trace"]["tokens"] == 60

    everything = repr(fake_db)
    for secret in ("Maria", "Gonzalez", "1985", "u-1"):
        assert secret not in everything


async def test_one_bad_call_stores_nothing(monkeypatch, fake_db):
    _use(monkeypatch, FakeReader(fail_on="abcdef34"))
    from app.core.call_sources import CallSourceError

    with pytest.raises(CallSourceError):
        await call_import.import_calls(SOURCE, AGENT, ["abcdef12", "abcdef34"])
    assert fake_db["runs"] == [] and fake_db["messages"] == []


async def test_redaction_unavailable_stores_and_fetches_nothing(monkeypatch, fake_db):
    reader = _use(monkeypatch, FakeReader())

    def unavailable():
        raise RedactionUnavailable("no presidio")

    monkeypatch.setattr(call_import, "check_available", unavailable)
    with pytest.raises(RedactionUnavailable):
        await call_import.import_calls(SOURCE, AGENT, ["abcdef12"])
    assert reader.fetched == [] and fake_db["runs"] == []


def test_agent_name_words_are_allowed():
    assert call_import._allow_words({"name": "Maya Rescheduler - CMC"}) == {"Maya", "Rescheduler", "CMC"}


async def test_group_failures_keeps_only_known_ids_and_sorts(monkeypatch):
    monkeypatch.setattr(call_import, "_failures", lambda run_id: [
        {"id": 1, "title": "a", "explanation": "x", "fix": "y"},
        {"id": 2, "title": "b", "explanation": "x", "fix": "y"},
        {"id": 3, "title": "c", "explanation": "z", "fix": "w"},
    ])

    async def fake_chat(system, messages, json_mode=False, temperature=0.2, **kw):
        assert json_mode and temperature == 0
        return {"groups": [
            {"title": "Skips DOB check", "cause": "c1", "fix": "f1", "conversation_ids": [3]},
            {"title": "Repeats question", "cause": "c2", "fix": "f2", "conversation_ids": [1, "2", 99, 1]},
            {"title": "Empty", "conversation_ids": [42]},
        ]}

    monkeypatch.setattr(call_import, "chat", fake_chat)
    groups = await call_import.group_failures(5)
    assert [(g["title"], g["count"], g["conversation_ids"]) for g in groups] == [
        ("Repeats question", 2, [1, 2]),
        ("Skips DOB check", 1, [3]),
    ]


async def test_group_failures_needs_two_failures(monkeypatch):
    monkeypatch.setattr(call_import, "_failures", lambda run_id: [{"id": 1}])

    async def never(*a, **k):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(call_import, "chat", never)
    assert await call_import.group_failures(5) == []


async def test_reanalysing_a_call_reuses_its_record(monkeypatch, fake_db):
    _use(monkeypatch, FakeReader())
    src = SOURCE
    await call_import.import_calls(src, AGENT, ["abcdef12"])
    await call_import.import_calls(src, AGENT, ["abcdef12"])
    assert len(fake_db["calls"]) == 1 and len(fake_db["runs"]) == 2
    rec_id = fake_db["calls"][(7, "abcdef12")]["id"]
    assert [c[2] for c in fake_db["conversations"]] == [rec_id, rec_id]


def test_call_facts_duration():
    facts = call_import.call_facts({
        "started_at": "2026-11-20T05:02:54.297318+00:00", "ended_at": "2026-11-20T05:05:37Z",
        "outcome": {"end_status": "Done", "disposition": "Booked"}, "fields": [],
    })
    assert facts["duration_s"] == 163 and facts["disposition"] == "Booked"
    assert call_import.call_facts({"started_at": "x", "ended_at": None})["duration_s"] is None


async def test_import_refuses_a_source_without_a_mapping(monkeypatch, fake_db):
    from app.core.call_sources import CallSourceError

    reader = _use(monkeypatch, FakeReader())
    with pytest.raises(CallSourceError, match="isn't set up"):
        await call_import.import_calls({**SOURCE, "mapping": None}, AGENT, ["abcdef12"])
    assert reader.fetched == [] and fake_db["runs"] == []
