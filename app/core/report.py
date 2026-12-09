"""Run reports: the full one the UI shows, and the short one a Temporal caller gets back.

`report_payload` is the nested report behind GET /runs/{id}/report (moved here from the
/runs router so the workflow side can share it). `result_summary` is what
`AgentShieldTestWorkflow` returns: the score, every failure with its cause and suggested
fix, and the suite that was run, so a self-healing loop can act on the failures and test
its next attempt with the same suite. Full transcripts stay in the database, because a
Temporal payload is limited to about 2 MB; `run_id` points at the full report.
"""
import json

from app.core import storage
from app.core.mock_agent import is_mock
from app.core.report_pdf import build_report_pdf
from app.db import (
    build_conversation_payload,
    get_agent,
    get_conversations_for_run,
    get_run,
    get_scenarios_for_run,
    get_tenant,
    update_run,
)

# Long free-text fields are cut to this many characters in the summary. Together with
# MAX_SCENARIOS this keeps a result far below Temporal's payload limit.
SUMMARY_TEXT_LIMIT = 2000


def _breakdown(run: dict) -> dict | None:
    if not run.get("breakdown_json"):
        return None
    try:
        return json.loads(run["breakdown_json"])
    except (json.JSONDecodeError, TypeError):
        return None


def report_payload(run: dict) -> dict:
    """Full nested report for one run: run + score + breakdown + conversations."""
    conversations = [
        build_conversation_payload(c["id"]) for c in get_conversations_for_run(run["id"])
    ]
    return {
        "run": {
            "id": run["id"],
            "agent_id": run["agent_id"],
            "status": run["status"],
            "started_at": run["started_at"],
            "finished_at": run["finished_at"],
        },
        "reliability_score": run["reliability_score"],
        "breakdown": _breakdown(run),
        "conversations": [c for c in conversations if c],
        # Dry run: an LLM played the agent, so these results are a prediction.
        "simulated": is_mock(get_agent(run["agent_id"])),
        # Which environment of the agent was tested (dev / qa / uat ...).
        "environment": run.get("environment") or "dev",
        # Recorded real calls imported from a call source, personal details hidden.
        "imported": run.get("source") == "imported",
        # A PDF of this report is saved in object storage (GET /runs/{id}/report.pdf).
        "pdf_saved": bool(run.get("report_pdf_key")),
    }


def report_pdf(run: dict) -> bytes:
    """The run's report as a PDF, built from its stored results."""
    agent = get_agent(run["agent_id"])
    return build_report_pdf(report_payload(run), agent["name"] if agent else f"Agent {run['agent_id']}")


def store_report_pdf(run: dict, pdf: bytes) -> str | None:
    """Upload the run's PDF to its tenant's bucket (app.core.storage) and remember where
    on the run. Returns that `<bucket>/<key>` location, or None when the run's agent is
    gone (no tenant, so no bucket). Raises when the upload fails. Callers check
    storage.enabled() first."""
    agent = get_agent(run["agent_id"])
    tenant = get_tenant(agent["tenant_id"]) if agent else None
    if tenant is None:
        return None
    location = storage.upload_report(tenant["name"], run.get("environment") or "dev", run["id"], pdf)
    update_run(run["id"], report_pdf_key=location)
    return location


def _cut(text: str | None) -> str | None:
    if text is None or len(text) <= SUMMARY_TEXT_LIMIT:
        return text
    return text[:SUMMARY_TEXT_LIMIT] + "…"


def _suite(run_id: int) -> list[dict]:
    """The run's scenarios in the same shape a caller passes back in as `scenarios`."""
    suite = []
    for s in get_scenarios_for_run(run_id):
        s = dict(s)
        try:
            seed_turns = json.loads(s.get("seed_turns_json") or "[]")
        except (json.JSONDecodeError, TypeError):
            seed_turns = []
        suite.append({
            "title": s.get("title"),
            "user_goal": s.get("user_goal"),
            "test_type": s.get("test_type"),
            "assigned_fault": s.get("assigned_fault"),
            "expected_behavior": s.get("expected_behavior"),
            "seed_turns": seed_turns,
        })
    return suite


def result_summary(run_id: int) -> dict:
    """The short result a Temporal caller gets back for one run."""
    run = get_run(run_id)
    if run is None:
        return {"run_id": run_id, "status": "error", "reason": "run not found"}
    run = dict(run)

    conversations = [build_conversation_payload(c["id"]) for c in get_conversations_for_run(run_id)]
    conversations = [c for c in conversations if c]
    failures = [{
        "conversation_id": c["id"],
        "scenario": c["scenario_title"],
        "test_type": c["test_type"],
        "severity": c["severity"],
        "cause": _cut(c["explanation"]),
        "suggested_fix": _cut(c["suggested_fix"]),
        "evidence": _cut(c["evidence"]),
    } for c in conversations if c["verdict"] == "fail"]

    return {
        "run_id": run_id,
        "agent_id": run["agent_id"],
        "status": run["status"],
        "reliability_score": run["reliability_score"],
        "total": len(conversations),
        "passed": sum(1 for c in conversations if c["verdict"] == "pass"),
        "failed": len(failures),
        "failures": failures,
        # Pass this back as `scenarios` to test the next attempt with the same suite.
        "suite": _suite(run_id),
        "simulated": is_mock(get_agent(run["agent_id"])),
        "environment": run.get("environment") or "dev",
    }
