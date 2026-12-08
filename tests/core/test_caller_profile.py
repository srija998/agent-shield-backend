"""The caller simulation plays the person the call is to, with their real details.

A flow scenario's script often starts after the agent's identity check, so the runner
improvises the caller's answers there (runner._reactive_scripted_line). Without the
person's details it made up a date of birth ("January 15, 1985"), the agent rightly
rejected it, and the scenario failed for the test's own mistake. The details come from
the agent's create-call response (Maya: {"user": {"name": ..., "dob": ...}}).
"""
import pytest

from app.core import runner, voice_native_ws
from app.core.voice_caller import voice_caller_profile

MAYA_CREATE_CALL = {
    "call_id": "c1", "client": "laclinica", "flow": "maya_renewal",
    "user": {"name": "Daniel Alvarez", "external_ref": "adult-en", "dob": "1985-03-09"},
}


# --- reading the person from the create-call response ---------------------------------
def test_the_profile_is_read_from_the_create_call_response():
    profile = voice_native_ws._caller_profile(MAYA_CREATE_CALL, dict(voice_native_ws.NATIVE_WS_DEFAULTS))
    assert profile == {"name": "Daniel Alvarez", "external_ref": "adult-en", "dob": "1985-03-09"}


def test_only_plain_values_are_kept_and_it_is_bounded():
    data = {"user": {"name": "A", "nested": {"x": 1}, "tags": ["a"], "blank": " ", "age": 41,
                     **{f"f{i}": "v" * 500 for i in range(30)}}}
    profile = voice_native_ws._caller_profile(data, dict(voice_native_ws.NATIVE_WS_DEFAULTS))
    assert profile["name"] == "A" and profile["age"] == "41"
    assert "nested" not in profile and "tags" not in profile and "blank" not in profile
    assert len(profile) <= voice_native_ws.CALLER_PROFILE_MAX_FIELDS
    assert all(len(v) <= voice_native_ws.CALLER_PROFILE_MAX_VALUE_CHARS for v in profile.values())


@pytest.mark.parametrize("data,path", [
    ({"call_id": "c1"}, "user"),                 # the response names no one
    ({"user": "Daniel"}, "user"),               # not an object
    (MAYA_CREATE_CALL, None),                   # turned off in protocol_config
])
def test_no_profile_when_there_is_none(data, path):
    config = {**voice_native_ws.NATIVE_WS_DEFAULTS, "caller_profile_path": path}
    assert voice_native_ws._caller_profile(data, config) == {}


def test_protocol_config_accepts_another_path_or_none():
    assert voice_native_ws.protocol_config({"protocol_config": '{"caller_profile_path": "patient"}'})[
        "caller_profile_path"] == "patient"
    assert voice_native_ws.protocol_config({"protocol_config": '{"caller_profile_path": null}'})[
        "caller_profile_path"] is None


def test_the_session_profile_is_read_by_conversation(monkeypatch):
    session = voice_native_ws._Session()
    session.caller_profile = {"name": "Daniel Alvarez"}
    monkeypatch.setitem(voice_native_ws._SESSIONS, 77, session)
    assert voice_caller_profile({"voice_protocol": "native_ws"}, 77) == {"name": "Daniel Alvarez"}
    assert voice_caller_profile({"voice_protocol": "native_ws"}, 78) == {}
    assert voice_caller_profile({"voice_protocol": "http_json"}, 77) == {}


# --- the caller simulation uses it ----------------------------------------------------
def test_the_details_block_lists_the_person():
    block = runner.caller_details_block({"name": "Daniel Alvarez", "dob": "1985-03-09"})
    assert "dob: 1985-03-09" in block and "name: Daniel Alvarez" in block
    assert "Never invent a different value" in block
    assert runner.caller_details_block({}) == "" and runner.caller_details_block(None) == ""


async def test_an_improvised_flow_line_is_told_who_the_caller_is(monkeypatch):
    systems = []

    async def chat(system, messages, **kw):
        systems.append(system)
        return {"line": "March 9th, 1985."}

    monkeypatch.setattr(runner, "chat", chat)
    line = await runner._reactive_scripted_line(
        "No, I haven't received it.",
        [{"role": "agent", "content": "Could you please share your date of birth?"}],
        {"name": "Daniel Alvarez", "dob": "1985-03-09"},
    )
    assert line == "March 9th, 1985."
    assert "dob: 1985-03-09" in systems[0]


async def test_without_a_profile_the_improvised_line_prompt_is_unchanged(monkeypatch):
    systems = []

    async def chat(system, messages, **kw):
        systems.append(system)
        return {"line": "ok"}

    monkeypatch.setattr(runner, "chat", chat)
    await runner._reactive_scripted_line("x", [{"role": "agent", "content": "hi"}])
    assert "YOU ARE THIS PERSON" not in systems[0]


class _FakeDB:
    def __init__(self):
        self.messages = []

    def insert_message(self, conversation_id, turn_index, role, content, trace):
        self.messages.append((role, content))


@pytest.fixture
def db(monkeypatch):
    fake = _FakeDB()
    monkeypatch.setattr(runner, "get_or_create_conversation", lambda *a: 1)
    monkeypatch.setattr(runner, "clear_messages", lambda *a: None)
    monkeypatch.setattr(runner, "insert_message", fake.insert_message)
    return fake


async def _greeting(agent, key):
    return "Hello, this is Maya. Do you have a couple of minutes?"


def _profile(agent, key):
    return {"name": "Daniel Alvarez", "dob": "1985-03-09"}


async def test_a_flow_scenario_passes_the_profile_to_each_improvised_line(monkeypatch, db):
    seen = []

    async def reactive(line, transcript, profile=None):
        seen.append(profile)
        return line

    async def send(agent, message, history, faults, **kw):
        return {"reply": "ok", "trace": {}}

    monkeypatch.setattr(runner, "_reactive_scripted_line", reactive)
    await runner.run_scenario(
        1, {"_id": 1, "test_type": "flow_path", "seed_turns": ["Yes.", "Speaking."]},
        {"voice_protocol": "native_ws"}, send_fn=send, greeting_fn=_greeting,
        session_ended_fn=lambda *a: False, caller_profile_fn=_profile,
    )
    assert seen == [_profile(None, None)] * 2


async def test_an_uploaded_case_never_rephrases_even_with_a_profile(monkeypatch, db):
    async def boom(*a, **kw):
        raise AssertionError("an uploaded case is sent as written")

    sent = []

    async def send(agent, message, history, faults, **kw):
        sent.append(message)
        return {"reply": "ok", "trace": {}}

    monkeypatch.setattr(runner, "chat", boom)
    await runner.run_scenario(
        1, {"_id": 1, "test_type": "support", "verbatim": True, "seed_turns": ["January 1st, 1990."]},
        {"voice_protocol": "native_ws"}, send_fn=send, greeting_fn=_greeting,
        session_ended_fn=lambda *a: False, caller_profile_fn=_profile,
    )
    assert sent == ["January 1st, 1990."]


async def test_the_ai_caller_plays_the_person_too(monkeypatch, db):
    contexts = []

    async def next_utterance(**kw):
        contexts.append(kw["customer_context"])
        return {"utterance": "", "done": True}

    async def send(agent, message, history, faults, **kw):
        return {"reply": "ok", "trace": {}}

    monkeypatch.setattr(runner, "next_utterance", next_utterance)
    await runner.run_scenario(
        1, {"_id": 1, "test_type": "support", "customer_context": "A busy parent."},
        {"voice_protocol": "native_ws"}, send_fn=send, greeting_fn=_greeting,
        caller_profile_fn=_profile,
    )
    assert contexts[0].startswith("A busy parent.") and "dob: 1985-03-09" in contexts[0]
