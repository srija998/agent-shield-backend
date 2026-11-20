"""Real (imported) calls are graded against the agent's own docs and flow, and told what
the redaction tags mean; crash-test conversations are left exactly as they were."""
import json

from app.core import judge

AGENT = {
    "id": 3, "kind": "call_log", "name": "Maya", "description": "Reschedules visits.",
    "knowledge": "Clinic hours are 8am-5pm. Rescheduling is free up to 24h before.",
    "knowledge_name": "clinic_faq.md",
}
FLOW_ROW = {
    "id": 9, "name": "maya_rescheduling.yaml",
    "nodes_json": json.dumps([
        {"id": "greet", "name": "Greeting", "type": "say", "purpose": "Introduce yourself"},
        {"id": "verify", "name": "Verify identity", "type": "ask", "field": {"key": "dob"},
         "purpose": "Confirm date of birth"},
    ]),
    "edges_json": json.dumps([{"from": "greet", "to": "verify", "label": "next"}]),
}


def _fake(monkeypatch, source="imported", agent=AGENT, flows=True):
    monkeypatch.setattr(judge, "get_run", lambda rid: {"id": rid, "agent_id": 3, "source": source})
    monkeypatch.setattr(judge, "get_agent", lambda aid: dict(agent))
    monkeypatch.setattr(judge, "list_agent_flows", lambda aid: [{"id": 9}] if flows else [])
    monkeypatch.setattr(judge, "get_agent_flow", lambda fid: FLOW_ROW)


def test_real_call_block_has_docs_flow_and_rules(monkeypatch):
    _fake(monkeypatch)
    block = judge._agent_block({"run_id": 1})
    assert "REAL CALL" in block and "[PERSON]" in block
    assert "REFERENCE — grade this call against the material below" in block
    assert "AGENT DOCS (clinic_faq.md)" in block and "Clinic hours are 8am-5pm" in block
    assert "AGENT FLOW (maya_rescheduling.yaml)" in block
    assert "- greet [say] Greeting: Introduce yourself" in block
    assert "- verify [ask] Verify identity — collects 'dob': Confirm date of birth" in block
    assert "greet -> verify (next)" in block


def test_real_call_without_docs_or_flow_has_no_reference_section(monkeypatch):
    _fake(monkeypatch, agent={**AGENT, "knowledge": None}, flows=False)
    block = judge._agent_block({"run_id": 1})
    assert "REAL CALL" in block and "REFERENCE" not in block and "AGENT DOCS" not in block


def test_docs_are_truncated_to_the_configured_size(monkeypatch):
    _fake(monkeypatch, agent={**AGENT, "knowledge": "x" * 50000}, flows=False)
    monkeypatch.setattr(judge, "CALL_JUDGE_DOCS_MAX_CHARS", 100)
    block = judge._agent_block({"run_id": 1})
    assert "x" * 100 in block and "x" * 101 not in block


def test_crash_test_conversations_are_unchanged(monkeypatch):
    _fake(monkeypatch, source="test")
    block = judge._agent_block({"run_id": 1})
    assert "REAL CALL" not in block and "AGENT DOCS" not in block and "AGENT FLOW" not in block
    assert "Reschedules visits." in block


def test_broken_flow_row_is_skipped_not_fatal(monkeypatch):
    _fake(monkeypatch)
    monkeypatch.setattr(judge, "get_agent_flow", lambda fid: {**FLOW_ROW, "nodes_json": "{not json"})
    block = judge._agent_block({"run_id": 1})
    assert "AGENT DOCS" in block and "AGENT FLOW" not in block
