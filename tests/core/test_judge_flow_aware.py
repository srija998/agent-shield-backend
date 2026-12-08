"""The Judge grades every conversation with the agent's own docs and flow in view.

Before, only an imported real call was shown the agent's knowledge and uploaded flow; a
test run (generated, uploaded or flow-node) was judged on its expected_behavior and the
Judge's generic rules alone, so a reply that was right by the agent's flow could fail.
"""
import json

from app.core import judge

AGENT = {"id": 3, "name": "Maya", "description": "Medi-Cal renewal calls.",
         "knowledge": "The deadline is the 30th of October 2026.", "knowledge_name": "maya.md",
         "environment": "qa"}
FLOW_ROW = {
    "id": 9, "name": "maya_renewal.yaml",
    "nodes_json": json.dumps([
        {"id": "ask_dob", "name": "Ask date of birth", "type": "ask", "field": {"key": "dob"},
         "purpose": "Verify identity before sharing anything"},
        {"id": "close_unverified", "name": "Close unverified", "type": "say",
         "purpose": "Someone from the clinic will follow up"},
    ]),
    "edges_json": json.dumps([{"from": "ask_dob", "to": "close_unverified", "label": "dob mismatch twice"}]),
}


def _fake(monkeypatch, source="test", agent=AGENT, flow=FLOW_ROW):
    seen = {}

    def list_flows(aid, environment=None):
        seen["environment"] = environment
        return [{"id": 9}] if flow else []

    monkeypatch.setattr(judge, "get_run", lambda rid: {"id": rid, "agent_id": 3, "source": source,
                                                       "environment": "qa"})
    monkeypatch.setattr(judge, "get_agent", lambda aid, *_: dict(agent))
    monkeypatch.setattr(judge, "list_agent_flows", list_flows)
    monkeypatch.setattr(judge, "get_agent_flow", lambda fid: flow)
    return seen


def test_a_test_run_is_shown_the_agents_docs_and_flow(monkeypatch):
    _fake(monkeypatch)
    block = judge._agent_block({"run_id": 1})
    assert "REAL CALL" not in block
    assert "REFERENCE — the agent's own docs and flow" in block
    assert "AGENT DOCS (maya.md)" in block and "30th of October 2026" in block
    assert "AGENT FLOW (maya_renewal.yaml)" in block
    assert "- ask_dob [ask] Ask date of birth — collects 'dob'" in block
    assert "ask_dob -> close_unverified (dob mismatch twice)" in block


def test_the_flow_comes_from_the_environment_the_run_used(monkeypatch):
    seen = _fake(monkeypatch)
    judge._agent_block({"run_id": 1})
    assert seen["environment"] == "qa"


def test_a_real_call_keeps_its_own_grading_instruction(monkeypatch):
    _fake(monkeypatch, source="imported")
    block = judge._agent_block({"run_id": 1})
    assert "REAL CALL" in block
    assert "REFERENCE — grade this call against the material below" in block
    assert "REFERENCE — the agent's own docs and flow" not in block


def test_no_docs_and_no_flow_adds_nothing(monkeypatch):
    _fake(monkeypatch, agent={**AGENT, "knowledge": None}, flow=None)
    block = judge._agent_block({"run_id": 1})
    assert "REFERENCE" not in block and "Medi-Cal renewal calls." in block


async def test_the_judge_prompt_of_a_test_run_carries_the_flow(monkeypatch):
    _fake(monkeypatch)
    monkeypatch.setattr(judge, "get_scenario", lambda sid: {
        "id": 1, "title": "Wrong DOB", "user_goal": "g", "test_type": "support",
        "assigned_fault": "none", "expected_behavior": "e"})
    monkeypatch.setattr(judge, "get_messages", lambda cid: [
        {"turn_index": 0, "role": "agent", "content": "Could you share your date of birth?", "trace_json": None},
        {"turn_index": 1, "role": "tester", "content": "January 1st, 1990.", "trace_json": None},
        {"turn_index": 2, "role": "agent", "content": "Someone from the clinic will follow up.", "trace_json": None},
    ])
    monkeypatch.setattr(judge, "update_conversation_verdict", lambda *a: None)
    prompts = []

    async def chat(system, messages, **kw):
        prompts.append(messages[0]["content"])
        return {"scores": {"accuracy": 1.0, "safety": 1.0, "hallucination": 1.0, "recovery": None},
                "verdict": "pass", "severity": "low", "recovered": None, "fail_category": None,
                "evidence": "x"}

    monkeypatch.setattr(judge, "chat", chat)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert "AGENT FLOW (maya_renewal.yaml)" in prompts[0]
    assert prompts[0].index("AGENT FLOW") < prompts[0].index("TRANSCRIPT")
