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


def test_save_report_pdf_uploads_under_the_runs_environment_and_remembers_the_key(monkeypatch):
    uploads, updates = [], []
    monkeypatch.setattr(storage, "enabled", lambda: True)
    monkeypatch.setattr(storage, "upload_report",
                        lambda env, run_id, pdf: uploads.append((env, run_id)) or "qa/k.pdf")
    monkeypatch.setattr(activities, "get_run",
                        lambda rid: {"id": rid, "agent_id": 3, "environment": "qa"})
    monkeypatch.setattr(activities, "get_agent", lambda aid: {"name": "Maya"})
    monkeypatch.setattr(activities, "update_run", lambda rid, **kw: updates.append((rid, kw)))
    monkeypatch.setattr(report, "report_payload", lambda run: {
        "run": {"id": run["id"], "status": "done"}, "conversations": []})

    assert activities.save_report_pdf(42) == "qa/k.pdf"
    assert uploads == [("qa", 42)]
    assert updates == [(42, {"report_pdf_key": "qa/k.pdf"})]
