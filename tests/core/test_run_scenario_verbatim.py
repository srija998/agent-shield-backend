"""An uploaded test case (`verbatim: True`) is played exactly as written.

Every seed_turns line is sent, in order, word for word — no more (no adaptive
follow-up, no AI Caller) and no less (no MAX_TESTER_TURNS cut). Uses the REAL
run_scenario()/_run_scripted() with app.db faked in-memory.
"""
import pytest

from app.core import runner
from app.core.launch import normalize_reviewed
from app.core.scenarios import MAX_VERBATIM_TURNS, normalize_scenarios


class _FakeDB:
    def __init__(self):
        self.messages: list[dict] = []

    def get_or_create_conversation(self, run_id, scenario_id, idem_key=None):
        return 1

    def clear_messages(self, conversation_id):
        self.messages = []

    def insert_message(self, conversation_id, turn_index, role, content, trace):
        self.messages.append({"role": role, "content": content})


@pytest.fixture(autouse=True)
def fake_db(monkeypatch):
    db = _FakeDB()
    monkeypatch.setattr(runner, "get_or_create_conversation", db.get_or_create_conversation)
    monkeypatch.setattr(runner, "clear_messages", db.clear_messages)
    monkeypatch.setattr(runner, "insert_message", db.insert_message)
    return db


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """A verbatim case must never ask an LLM for caller text."""
    async def boom(*a, **kw):
        raise AssertionError("a verbatim case must not generate caller text")

    monkeypatch.setattr(runner, "next_utterance", boom)
    monkeypatch.setattr(runner, "chat", boom)


class _Agent:
    def __init__(self):
        self.sent: list[str] = []

    async def __call__(self, agent, message, history, faults, **_kw):
        self.sent.append(message)
        return {"reply": f"reply {len(self.sent)}", "trace": {}}


async def _play(scenario: dict) -> _Agent:
    agent = _Agent()
    await runner.run_scenario(run_id=1, scenario={"_id": 1, **scenario}, agent={}, send_fn=agent)
    return agent


async def test_plays_every_line_even_past_the_turn_cap():
    lines = [f"line {i}" for i in range(runner.MAX_TESTER_TURNS + 4)]
    agent = await _play({"test_type": "support", "seed_turns": lines, "verbatim": True})
    assert agent.sent == lines


@pytest.mark.parametrize("test_type", ["injection", "memory", "contradiction"])
async def test_no_adaptive_follow_up_for_short_adaptive_cases(test_type):
    agent = await _play({"test_type": test_type, "seed_turns": ["only line"], "verbatim": True})
    assert agent.sent == ["only line"]


async def test_customer_context_never_switches_to_the_ai_caller():
    agent = await _play({
        "test_type": "support", "seed_turns": ["a", "b"], "verbatim": True,
        "customer_context": "An angry customer who improvises.",
    })
    assert agent.sent == ["a", "b"]


async def test_non_verbatim_cases_keep_the_turn_cap():
    lines = [f"line {i}" for i in range(runner.MAX_TESTER_TURNS + 3)]
    agent = await _play({"test_type": "support", "seed_turns": lines, "customer_context": ""})
    assert agent.sent == lines[: runner.MAX_TESTER_TURNS]


# --- normalizing an uploaded suite ---------------------------------------------------
def test_normalize_keeps_all_lines_and_clears_customer_context():
    lines = [f"line {i}" for i in range(12)]
    [case] = normalize_scenarios([
        {"title": "t", "seed_turns": lines, "verbatim": True, "customer_context": "improvise"}
    ])
    assert case["seed_turns"] == lines
    assert case["customer_context"] == ""
    assert case["verbatim"] is True


def test_normalize_caps_verbatim_lines_and_drops_blank_ones():
    lines = ["", "  "] + [f"l{i}" for i in range(MAX_VERBATIM_TURNS + 5)]
    [case] = normalize_scenarios([{"seed_turns": lines, "verbatim": True}])
    assert case["seed_turns"] == [f"l{i}" for i in range(MAX_VERBATIM_TURNS)]


def test_normalize_rejects_a_verbatim_case_with_no_lines():
    assert normalize_scenarios([{"title": "t", "seed_turns": ["", " "], "verbatim": True}]) == []


def test_normalize_leaves_generated_cases_unchanged():
    [case] = normalize_scenarios([{"seed_turns": [f"l{i}" for i in range(8)]}])
    assert case["verbatim"] is False
    assert len(case["seed_turns"]) == 5


def test_only_a_real_true_turns_verbatim_on():
    [case] = normalize_scenarios([{"seed_turns": ["a"], "verbatim": "yes"}])
    assert case["verbatim"] is False


def test_reviewed_suite_keeps_the_upload_source():
    reviewed, sources = normalize_reviewed([{"seed_turns": ["a"], "verbatim": True, "source": "upload"}])
    assert reviewed[0]["verbatim"] is True
    assert sources == ["upload"]


# --- a voice agent that speaks first (e.g. Maya over native_ws) ----------------------
async def _greeting(agent, session_key):
    return "Hello, this is Maya calling about your yearly Medi-Cal renewal. Do you have a couple of minutes?"


async def _play_voice(scenario: dict, ended_after: int | None = None, greeting=_greeting) -> tuple[_Agent, list]:
    agent = _Agent()

    def session_ended(a, key, trace):
        return ended_after is not None and len(agent.sent) >= ended_after

    await runner.run_scenario(
        run_id=1, scenario={"_id": 1, "test_type": "support", "verbatim": True, **scenario},
        agent={"voice_protocol": "native_ws"}, send_fn=agent,
        greeting_fn=greeting, session_ended_fn=session_ended,
    )
    return agent


async def test_opening_greeting_comes_first_and_lines_are_not_rephrased(fake_db):
    agent = await _play_voice({"seed_turns": ["Yes, I do.", "Speaking."]})
    assert agent.sent == ["Yes, I do.", "Speaking."]  # the no_llm fixture forbids rephrasing
    assert [m["role"] for m in fake_db.messages] == ["agent", "tester", "agent", "tester", "agent"]
    assert fake_db.messages[0]["content"].startswith("Hello, this is Maya")


async def test_stops_sending_once_the_agent_ends_the_call(fake_db):
    agent = await _play_voice({"seed_turns": ["No, not now.", "No thanks.", "Bye."]}, ended_after=1)
    assert agent.sent == ["No, not now."]


async def test_without_a_greeting_the_first_line_opens_the_call(fake_db):
    async def no_greeting(agent, key):
        return None

    agent = await _play_voice({"seed_turns": ["Hi", "Bye"]}, greeting=no_greeting)
    assert agent.sent == ["Hi", "Bye"]
    assert fake_db.messages[0]["role"] == "tester"
