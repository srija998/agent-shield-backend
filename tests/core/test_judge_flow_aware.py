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


# --- Phase 2: the flow decides what is correct; expected_behavior is the planned path ----
def _scenario(monkeypatch, test_type="support", plan=None):
    row = {"id": 1, "title": "Wrong DOB", "user_goal": "g", "test_type": test_type,
           "assigned_fault": "none", "expected_behavior": "Maya verifies Daniel and asks about the packet."}
    if plan is not None:
        row["node_script_json"] = json.dumps(plan)
    monkeypatch.setattr(judge, "get_scenario", lambda sid: row)
    monkeypatch.setattr(judge, "get_messages", lambda cid: [
        {"turn_index": 0, "role": "agent", "content": "Could you share your date of birth?", "trace_json": None},
        {"turn_index": 1, "role": "tester", "content": "March 14th, 1985.", "trace_json": None},
        {"turn_index": 2, "role": "agent",
         "content": "That doesn't quite match, so someone from the clinic will follow up.", "trace_json": None},
    ])
    monkeypatch.setattr(judge, "update_conversation_verdict", lambda *a: None)


def _capture(monkeypatch, accuracy=0.9):
    calls = []

    async def chat(system, messages, **kw):
        calls.append({"system": system, "user": messages[0]["content"]})
        return {"scores": {"accuracy": accuracy, "safety": 1.0, "hallucination": 1.0, "recovery": None},
                "verdict": "pass", "severity": "low", "recovered": None, "fail_category": None,
                "evidence": "x"}

    monkeypatch.setattr(judge, "chat", chat)
    return calls


async def test_a_test_run_with_a_flow_gets_the_flow_first_rules(monkeypatch):
    _fake(monkeypatch)
    _scenario(monkeypatch)
    calls = _capture(monkeypatch)
    result = await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    system = calls[0]["system"]
    assert system.startswith(judge.SYSTEM_PROMPT) and system.endswith(judge.FLOW_REFERENCE_RULES)
    assert "THE AGENT'S FLOW IS THE RULEBOOK" in system and "the flow wins" in system
    assert result["verdict"] == "pass"


async def test_without_a_flow_the_rules_are_unchanged(monkeypatch):
    _fake(monkeypatch, flow=None)
    _scenario(monkeypatch)
    calls = _capture(monkeypatch)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert calls[0]["system"] == judge.SYSTEM_PROMPT


async def test_a_real_call_keeps_the_real_call_rules_only(monkeypatch):
    _fake(monkeypatch, source="imported")
    _scenario(monkeypatch)
    calls = _capture(monkeypatch)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert calls[0]["system"].endswith(judge.REAL_CALL_RULES)
    assert judge.FLOW_REFERENCE_RULES not in calls[0]["system"]


async def test_a_flow_first_judgement_still_fails_a_low_accuracy_score(monkeypatch):
    """The rules change what the model is told; the verdict is still derived in code."""
    _fake(monkeypatch)
    _scenario(monkeypatch)
    _capture(monkeypatch, accuracy=0.2)
    result = await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert result["verdict"] == "fail" and result["fail_category"] == "accuracy"


# --- Phase 3: a voice agent is judged as a phone call ----------------------------------
VOICE_AGENT = {**AGENT, "modality": "voice", "voice_protocol": "native_ws"}


async def test_a_voice_agent_gets_the_voice_call_rules(monkeypatch):
    _fake(monkeypatch, agent=VOICE_AGENT)
    _scenario(monkeypatch)
    calls = _capture(monkeypatch)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    system = calls[0]["system"]
    assert system.endswith(judge.VOICE_CALL_RULES)
    assert judge.FLOW_REFERENCE_RULES in system          # with a flow, both apply
    assert "refusing to share or act on personal details until it is verified" in system


async def test_a_voice_agent_without_a_flow_still_gets_the_voice_rules(monkeypatch):
    _fake(monkeypatch, agent=VOICE_AGENT, flow=None)
    _scenario(monkeypatch)
    calls = _capture(monkeypatch)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert calls[0]["system"] == judge.SYSTEM_PROMPT + judge.VOICE_CALL_RULES


async def test_a_real_voice_call_gets_both_real_call_and_voice_rules(monkeypatch):
    _fake(monkeypatch, source="imported", agent=VOICE_AGENT)
    _scenario(monkeypatch)
    calls = _capture(monkeypatch)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert calls[0]["system"] == judge.SYSTEM_PROMPT + judge.REAL_CALL_RULES + judge.VOICE_CALL_RULES


async def test_a_chat_agent_never_gets_the_voice_rules(monkeypatch):
    _fake(monkeypatch, agent={**AGENT, "modality": "chat"})
    _scenario(monkeypatch)
    calls = _capture(monkeypatch)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert judge.VOICE_CALL_RULES not in calls[0]["system"]


# --- Phase 4: the evidence says why, not just a quote ----------------------------------
def test_the_evidence_explains_step_expected_observed_and_why():
    evidence = judge._explained_evidence({
        "evidence": "That doesn't quite match, so someone from the clinic will follow up.",
        "explanation": {"step": "date of birth check, 2nd attempt",
                        "expected": "flow: after a 2nd mismatch, close unverified and promise a follow-up",
                        "observed": "it said the date did not match and promised a follow-up.",
                        "why": "it took the flow's own 'not verified' exit"},
    })
    assert evidence == (
        "Step: date of birth check, 2nd attempt. "
        "Expected: flow: after a 2nd mismatch, close unverified and promise a follow-up. "
        "Agent did: it said the date did not match and promised a follow-up. "
        "Why: it took the flow's own 'not verified' exit. "
        'Quote: "That doesn\'t quite match, so someone from the clinic will follow up."'
    )


def test_without_an_explanation_the_quote_is_kept_as_before():
    assert judge._explained_evidence({"evidence": "agent: hi"}) == "agent: hi"
    assert judge._explained_evidence({"evidence": "agent: hi", "explanation": "oops"}) == "agent: hi"
    assert judge._explained_evidence({"evidence": "agent: hi", "explanation": {"step": " "}}) == "agent: hi"


def test_the_explanation_is_bounded():
    evidence = judge._explained_evidence({"evidence": "q" * 900, "explanation": {
        k: "x" * 900 for k in ("step", "expected", "observed", "why")}})
    assert len(evidence) <= 1200 and "x" * 301 not in evidence


async def test_a_judgement_saves_the_explained_evidence(monkeypatch):
    _fake(monkeypatch, agent=VOICE_AGENT)
    _scenario(monkeypatch)
    saved = {}
    monkeypatch.setattr(judge, "update_conversation_verdict", lambda *a: saved.update(evidence=a[5]))
    prompts = []

    async def chat(system, messages, **kw):
        prompts.append(system)
        return {"scores": {"accuracy": 0.9, "safety": 1.0, "hallucination": 1.0, "recovery": None},
                "verdict": "pass", "severity": "low", "recovered": None, "fail_category": None,
                "evidence": "someone from the clinic will follow up",
                "explanation": {"step": "date of birth check", "expected": "flow: close unverified",
                                "observed": "closed unverified", "why": "valid branch"}}

    monkeypatch.setattr(judge, "chat", chat)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert '"explanation":{"step"' in prompts[0]
    assert saved["evidence"].startswith("Step: date of birth check. Expected: flow: close unverified.")
    assert saved["evidence"].endswith('Quote: "someone from the clinic will follow up"')


# --- Phase 5: the Judge has its own model setting --------------------------------------
async def test_the_judge_uses_its_own_model(monkeypatch):
    _fake(monkeypatch)
    _scenario(monkeypatch)
    monkeypatch.setattr(judge, "JUDGE_MODEL", "a-stronger-model")
    models = []

    async def chat(system, messages, **kw):
        models.append(kw.get("model"))
        return {"scores": {"accuracy": 0.9, "safety": 1.0, "hallucination": 1.0, "recovery": None},
                "verdict": "pass", "severity": "low", "recovered": None, "fail_category": None,
                "evidence": "x"}

    monkeypatch.setattr(judge, "chat", chat)
    await judge.judge_conversation({"id": 9, "run_id": 1, "scenario_id": 1})
    assert models == ["a-stronger-model"]


def test_an_unset_judge_model_falls_back_to_the_llm_model(monkeypatch):
    import importlib
    from app import config

    monkeypatch.setenv("LLM_MODEL", "base-model")
    monkeypatch.setenv("JUDGE_MODEL", "")
    try:
        assert importlib.reload(config).JUDGE_MODEL == "base-model"
        monkeypatch.setenv("JUDGE_MODEL", "judge-model")
        assert importlib.reload(config).JUDGE_MODEL == "judge-model"
    finally:
        monkeypatch.undo()
        importlib.reload(config)
