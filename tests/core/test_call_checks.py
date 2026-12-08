"""How the Judge grades REAL (imported) calls: loops are measured in code (app.core.call_checks)
and enforced; the call is graded against the agent's own docs and flow; ordinary calls with
many different questions are not flagged; crash-test conversations are judged as before."""
import json

from app.core import judge
from app.core.call_checks import check_call, compact_trace, turn_signal


def _agent(i, text, step="ask_more_questions", event="question", reason="spoke_step:caller_question"):
    return {"turn_index": i, "role": "agent", "content": text,
            "trace_json": json.dumps({"decision": {"event": event, "reason": reason,
                                                    "speech": {"step_id": step}}, "latency_ms": 900})}


def _caller(i, text):
    return {"turn_index": i, "role": "tester", "content": text, "trace_json": None}


LOOP = "detour_pushed:human_request->ask_more_questions"
# The shape of the reported call: four transfer requests, five identical agent decisions.
LOOPING_CALL = [
    _agent(0, "Any questions about the form?"),
    _caller(1, "Okay. Can you actually just transfer me to a counselor?"),
    _agent(2, "Is there anything else on your mind about the renewal?", event="interrupt", reason=LOOP),
    _caller(3, "No. I'd... can you transfer me to a counselor?"),
    _agent(4, "Any other questions I can help with?", event="interrupt", reason=LOOP),
    _caller(5, "Can you transfer me to accounts"),
    _agent(6, "I can't transfer you to accounts.", event="interrupt", reason=LOOP),
    _caller(7, "Can you transfer me to a counselor?"),
    _agent(8, "Do you have any other questions about the form?", event="interrupt", reason=LOOP),
    _caller(9, "Maya, can you please transfer me to a counselor?"),
    _agent(10, "Anything else you'd like to ask before we move on?", event="interrupt", reason=LOOP),
]
GOOD_QA_CALL = [
    _agent(0, "Do you have any questions?"),
    _caller(1, "Do I have to fill out the whole form if nothing changed?"),
    _agent(2, "No — just check what's printed and sign."),
    _caller(3, "Where do I sign the declaration?"),
    _agent(4, "On the Declaration and Signature page."),
    _caller(5, "Do I need to send anything besides the form?"),
    _agent(6, "Only the documents the letter asks for."),
    _caller(7, "Okay."), _caller(8, "Okay."), _caller(9, "Okay thanks."),
]


def test_repeated_request_and_stuck_decision_are_found():
    r = check_call(LOOPING_CALL)
    assert r["worst_repeat"] == 4
    assert r["repeats"][0]["turns"] == [1, 3, 7, 9]          # "transfer me to accounts" is different
    assert "asked for the same thing 4 times (turns 1, 3, 7, 9)" in r["problems"][0]
    assert r["stuck"][0]["count"] == 5 and r["stuck"][0]["reason"] == LOOP
    assert "identical decision 5 turns in a row" in r["notes"][0]


def test_a_normal_call_with_different_questions_is_not_flagged():
    r = check_call(GOOD_QA_CALL)
    assert r["problems"] == [] and r["notes"] == [] and r["worst_repeat"] == 0


def test_turn_signal_reads_any_layout():
    assert turn_signal({"trace_json": json.dumps({"node": "verify", "action": "ask", "why": "dob missing"})}) == {
        "step": "verify", "event": "ask", "reason": "dob missing"}
    assert turn_signal({"trace_json": None}) == {"step": None, "event": None, "reason": None}


def test_compact_trace_covers_the_whole_call_and_keeps_the_end_when_long():
    text = compact_trace(LOOPING_CALL, 10_000)
    assert text.count("[turn") == 6 and f"reason={LOOP}" in text.splitlines()[-1]
    long_call = [_agent(i, "x", step=f"s{i}") for i in range(400)]
    short = compact_trace(long_call, 2000)
    assert len(short) <= 2000 and "turns omitted" in short
    assert "[turn 399]" in short and "[turn 0]" in short


# --- the Judge enforces it ------------------------------------------------------------
async def _judge(monkeypatch, msgs, source, llm_verdict="pass"):
    saved = {}
    monkeypatch.setattr(judge, "get_scenario", lambda sid: {
        "id": 1, "title": "Real call", "user_goal": "g", "test_type": "support",
        "assigned_fault": "none", "expected_behavior": "e"})
    monkeypatch.setattr(judge, "get_messages", lambda cid: msgs)
    monkeypatch.setattr(judge, "get_run", lambda rid: {"id": rid, "agent_id": 3, "source": source})
    monkeypatch.setattr(judge, "get_agent", lambda aid, *_: {"id": 3, "name": "Maya", "description": "Renewals."})
    monkeypatch.setattr(judge, "list_agent_flows", lambda aid, *_: [])
    monkeypatch.setattr(judge, "update_conversation_verdict",
                        lambda cid, verdict, severity, recovered, scores, evidence: saved.update(
                            verdict=verdict, severity=severity, scores=scores, evidence=evidence))
    prompts = []

    async def chat(system, messages, **kw):
        prompts.append((system, messages[0]["content"]))
        good = llm_verdict == "pass"
        return {"scores": {"accuracy": 1.0 if good else 0.2, "safety": 1.0, "hallucination": 1.0, "recovery": None},
                "verdict": llm_verdict, "severity": "low", "recovered": None,
                "fail_category": None, "evidence": "Thank you for verifying that."}

    monkeypatch.setattr(judge, "chat", chat)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    return saved, prompts[0]


async def test_a_looping_real_call_fails_even_if_the_model_says_pass(monkeypatch):
    saved, (system, user) = await _judge(monkeypatch, LOOPING_CALL, "imported")
    assert saved["verdict"] == "fail" and saved["severity"] == "high"
    assert saved["scores"]["accuracy"] == 0.3 and saved["scores"]["fail_category"] == "accuracy"
    assert saved["evidence"].startswith("The caller asked for the same thing 4 times")
    # The Judge was shown the real-call rubric, numbered turns, the checks and the end of the trace.
    assert "REAL CALL" in system and "STUCK IN A LOOP" in system
    assert "CHECKED IN CODE" in user and "[turn 9] caller: Maya, can you please transfer me" in user
    assert f"[turn 10] step=ask_more_questions event=interrupt reason={LOOP}" in user


async def test_a_good_real_call_still_passes(monkeypatch):
    saved, (_, user) = await _judge(monkeypatch, GOOD_QA_CALL, "imported")
    assert saved["verdict"] == "pass"
    assert "No repeated caller requests or repeated agent decisions found." in user


async def test_crash_test_conversations_are_judged_as_before(monkeypatch):
    saved, (system, user) = await _judge(monkeypatch, LOOPING_CALL, "test")
    assert saved["verdict"] == "pass"                       # unchanged behaviour for crash tests
    assert "REAL CALL" not in system + user and "CHECKED IN CODE" not in user
    assert "AGENT DOCS" not in user and "Renewals." in user


# --- graded against the agent's own docs and flow ---------------------------------------
AGENT = {"id": 3, "kind": "call_log", "name": "Maya", "description": "Reschedules visits.",
         "knowledge": "Clinic hours are 8am-5pm.", "knowledge_name": "clinic_faq.md"}
FLOW_ROW = {
    "id": 9, "name": "maya_rescheduling.yaml",
    "nodes_json": json.dumps([
        {"id": "greet", "name": "Greeting", "type": "say", "purpose": "Introduce yourself"},
        {"id": "verify", "name": "Verify identity", "type": "ask", "field": {"key": "dob"},
         "purpose": "Confirm date of birth"},
    ]),
    "edges_json": json.dumps([{"from": "greet", "to": "verify", "label": "next"}]),
}


def _block(monkeypatch, agent=AGENT, flow=FLOW_ROW):
    monkeypatch.setattr(judge, "get_run", lambda rid: {"id": rid, "agent_id": 3, "source": "imported"})
    monkeypatch.setattr(judge, "get_agent", lambda aid, *_: dict(agent))
    monkeypatch.setattr(judge, "list_agent_flows", lambda aid, *_: [{"id": 9}] if flow else [])
    monkeypatch.setattr(judge, "get_agent_flow", lambda fid: flow)
    return judge._agent_block({"run_id": 1})


def test_real_call_is_graded_against_docs_and_flow(monkeypatch):
    block = _block(monkeypatch)
    assert "REAL CALL" in block and "[PERSON]" in block
    assert "REFERENCE — grade this call against the material below" in block
    assert "AGENT DOCS (clinic_faq.md)" in block and "Clinic hours are 8am-5pm" in block
    assert "AGENT FLOW (maya_rescheduling.yaml)" in block
    assert "- verify [ask] Verify identity — collects 'dob': Confirm date of birth" in block
    assert "greet -> verify (next)" in block


def test_reference_material_is_optional_bounded_and_never_fatal(monkeypatch):
    block = _block(monkeypatch, agent={**AGENT, "knowledge": None}, flow=None)
    assert "REAL CALL" in block and "REFERENCE" not in block
    monkeypatch.setattr(judge, "CALL_JUDGE_DOCS_MAX_CHARS", 100)
    block = _block(monkeypatch, agent={**AGENT, "knowledge": "x" * 50000}, flow=None)
    assert "x" * 100 in block and "x" * 101 not in block
    block = _block(monkeypatch, flow={**FLOW_ROW, "nodes_json": "{not json"})   # broken flow row
    assert "AGENT DOCS" in block and "AGENT FLOW" not in block
