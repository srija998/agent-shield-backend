from app.core.report_pdf import build_report_pdf


def test_pdf_builds_when_agent_text_contains_markup():
    """Agent replies and LLM explanations are free text; characters reportlab treats as
    markup (<, >, &) must not break the PDF."""
    report = {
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

    pdf = build_report_pdf(report, "Maya & <friends>")

    assert pdf.startswith(b"%PDF")
