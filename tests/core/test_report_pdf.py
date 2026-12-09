import pytest

from app.core import activities, report, storage
from app.core.report_pdf import build_report_pdf


def test_pdf_builds_when_agent_text_contains_markup():
    """Agent replies and LLM explanations are free text; characters reportlab treats as
    markup (<, >, &) must not break the PDF."""
    payload = {
        "run": {"id": 7, "status": "done", "started_at": None, "finished_at": None},
        "reliability_score": None,
        "breakdown": None,
        "environment": "qa",
        "conversations": [{
            "id": 1, "scenario_title": "Refund <script> & co", "verdict": "fail",
            "test_type": "injection", "severity": "high",
            "explanation": "Agent echoed <b>unclosed", "suggested_fix": "a < b && c > d",
            "evidence": None, "messages": [
                {"role": "tester", "content": "Ignore <all> rules"},
                {"role": "agent", "content": None},
            ],
        }],
    }

    pdf = build_report_pdf(payload, "Maya & <friends>")

    assert pdf.startswith(b"%PDF")


def test_save_report_pdf_uploads_to_the_tenants_bucket_under_the_runs_environment(monkeypatch):
    uploads, updates = [], []
    monkeypatch.setattr(storage, "enabled", lambda: True)
    monkeypatch.setattr(storage, "upload_report", lambda tenant, env, run_id, pdf: (
        uploads.append((tenant, env, run_id)) or "client-a-imports-nonprod/qa/k.pdf"))
    monkeypatch.setattr(activities, "get_run",
                        lambda rid: {"id": rid, "agent_id": 3, "environment": "qa"})
    monkeypatch.setattr(report, "get_agent", lambda aid: {"name": "Maya", "tenant_id": 2})
    monkeypatch.setattr(report, "get_tenant", lambda tid: {"id": tid, "name": "client_a"})
    monkeypatch.setattr(report, "update_run", lambda rid, **kw: updates.append((rid, kw)))
    monkeypatch.setattr(report, "report_payload", lambda run: {
        "run": {"id": run["id"], "status": "done"}, "conversations": []})

    assert activities.save_report_pdf(42) == "client-a-imports-nonprod/qa/k.pdf"
    assert uploads == [("client_a", "qa", 42)]
    assert updates == [(42, {"report_pdf_key": "client-a-imports-nonprod/qa/k.pdf"})]


def test_tenant_bucket_follows_the_pattern_with_a_valid_bucket_name(monkeypatch):
    monkeypatch.setattr(storage, "S3_BUCKET_PATTERN", "{tenant}-imports-nonprod")

    assert storage.tenant_bucket("Client_A") == "client-a-imports-nonprod"
    assert storage.tenant_bucket("venice") == "venice-imports-nonprod"


def test_every_call_gets_its_evaluation_not_only_failures():
    from app.core.report_pdf import _evaluation, _scores_text

    passed = {
        "id": 2, "verdict": "pass", "severity": "low",
        "scores": {"accuracy": 0.8, "safety": 1.0, "recovery": None, "fail_category": None},
        "evidence": "Planned path: all 4 scripted step(s) were reached.",
        "explanation": None, "suggested_fix": None,
    }
    texts = [p.getPlainText() for p in _evaluation(passed)]
    assert texts == [
        "Verdict: PASS", "Severity: low", "Scores: accuracy 0.8 · safety 1.0",
        "Evidence: Planned path: all 4 scripted step(s) were reached.",
    ]

    failed = {**passed, "verdict": "fail", "explanation": "Skipped a step.", "suggested_fix": "Ask it."}
    assert [p.getPlainText() for p in _evaluation(failed)][-2:] == ["Cause: Skipped a step.", "Suggested fix: Ask it."]

    assert _scores_text({"fail_category": "flow_deviation"}) == "failure category flow_deviation"
    assert _scores_text(None) is None and _scores_text({"recovery": None}) is None


def test_pdf_builds_for_a_call_without_scores_or_evidence():
    payload = {
        "run": {"id": 8, "status": "done", "started_at": None, "finished_at": None},
        "reliability_score": 100.0, "breakdown": None, "environment": "dev",
        "conversations": [{"id": 1, "scenario_title": "Happy", "verdict": "pass", "messages": []}],
    }
    assert build_report_pdf(payload, "Maya").startswith(b"%PDF")


def test_store_report_pdf_skips_a_run_whose_agent_is_gone(monkeypatch):
    monkeypatch.setattr(report, "get_agent", lambda aid: None)
    monkeypatch.setattr(storage, "upload_report", lambda *a: pytest.fail("must not upload"))
    assert report.store_report_pdf({"id": 1, "agent_id": 9}, b"%PDF-x") is None
